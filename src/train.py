"""Training loop: fp16 autocast + GradScaler, gradient accumulation,
warm-up + inverse-sqrt learning rate, gradient clipping, periodic dev
BLEU/chrF and exact-resume checkpoints.

Exact resume: `last.pt` holds model, optimiser, GradScaler, RNG state and the
position (epoch, batch index) in the deterministic batch stream, and is only
written on optimiser-step boundaries. Restarting the same command continues as
if the run had never stopped (bit-exact on CPU; on GPU up to the usual
non-determinism of CUDA kernels).

Usage:
    python -m src.train --config configs/base_small.yaml
    python -m src.train --config configs/base_small.yaml --set train.out_dir=/content/drive/MyDrive/translator/runs/base_small
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader

from .average import CKPT_PATTERN, list_step_checkpoints
from .batching import BatchDataset, BidirectionalData, make_batches
from .config import Config
from .model import build_model, count_parameters, label_smoothed_nll
from .tokenizer import Tokenizer


def lr_at(step: int, peak_lr: float, warmup_steps: int) -> float:
    """Linear warm-up to `peak_lr`, then decay proportional to 1/sqrt(step)."""
    step = max(step, 1)
    warmup_steps = max(warmup_steps, 1)
    if step < warmup_steps:
        return peak_lr * step / warmup_steps
    return peak_lr * math.sqrt(warmup_steps / step)


def save_atomic(obj: Dict[str, object], path: str) -> None:
    """Write to a temp file in the same directory, then rename over the target.

    A session that dies mid-write leaves the previous checkpoint intact.
    """
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # older PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)


HUB_PATTERNS = ["last.pt", "best.pt", CKPT_PATTERN, "log.jsonl"]


def hub_upload(out_dir: str, repo_id: str) -> None:
    """Mirror the run directory (resume state + averaging checkpoints).

    Old ckpt_step files deleted locally are deleted on the hub as well, so
    the hub copy always matches the local window of `keep_avg` checkpoints.
    """
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id, private=True, exist_ok=True)
        api.upload_folder(
            folder_path=out_dir,
            repo_id=repo_id,
            allow_patterns=HUB_PATTERNS,
            delete_patterns=[CKPT_PATTERN],
            commit_message="checkpoint",
        )
        print(f"[train] mirrored {out_dir} to hub repo {repo_id}")
    except Exception as exc:
        print(f"[train] WARNING: hub upload failed ({type(exc).__name__}: {exc})")


def hub_download(repo_id: str, out_dir: str) -> None:
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id, local_dir=out_dir, allow_patterns=HUB_PATTERNS)
        print(f"[train] restored run directory from hub repo {repo_id}")
    except Exception as exc:
        print(f"[train] nothing to restore from the hub ({type(exc).__name__}: {exc})")


@torch.no_grad()
def evaluate_dev(model, tokenizer, dev_data, dev_text, cfg: Config, device: torch.device, use_amp: bool) -> Dict[str, float]:
    """Dev loss/perplexity plus greedy BLEU and chrF in both directions."""
    from .eval import compute_metrics
    from .translator import Translator

    tcfg = cfg.train
    model.eval()
    metrics: Dict[str, float] = {}

    nll_total, tok_total = 0.0, 0
    batches = make_batches(dev_data.src_lens, dev_data.tgt_lens, tcfg.max_tokens, tcfg.max_sentences, shuffle=False)
    for idx in batches:
        batch = dev_data.collate(idx)
        src, tgt_in, tgt_out = (batch[k].to(device) for k in ("src", "tgt_in", "tgt_out"))
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(src, tgt_in)
        _, nll, ntok = label_smoothed_nll(logits, tgt_out, 0.0, model.pad_id)
        nll_total += float(nll)
        tok_total += int(ntok)
    metrics["dev_nll"] = nll_total / max(tok_total, 1)
    metrics["dev_ppl"] = math.exp(min(metrics["dev_nll"], 20.0))

    translator = Translator(model, tokenizer, str(device))
    n = tcfg.eval_sentences
    for src_lang, tgt_lang in ((cfg.data.src_lang, cfg.data.tgt_lang), (cfg.data.tgt_lang, cfg.data.src_lang)):
        hyps = translator.translate(
            dev_text[src_lang][:n], src_lang, tgt_lang, beam_size=1, batch_size=tcfg.eval_batch_size, amp=use_amp
        )
        scores = compute_metrics(hyps, dev_text[tgt_lang][:n], tgt_lang)
        metrics[f"bleu_{src_lang}{tgt_lang}"] = scores["bleu"]
        metrics[f"chrf_{src_lang}{tgt_lang}"] = scores["chrf"]
    metrics["bleu_avg"] = sum(v for k, v in metrics.items() if k.startswith("bleu_")) / 2
    metrics["chrf_avg"] = sum(v for k, v in metrics.items() if k.startswith("chrf_")) / 2
    model.train()
    return metrics


def train(cfg: Config, fresh: bool = False) -> Dict[str, object]:
    tcfg, dcfg = cfg.train, cfg.data
    os.makedirs(tcfg.out_dir, exist_ok=True)
    if tcfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(tcfg.device)
    use_amp = bool(tcfg.amp) and device.type == "cuda"
    last_path = os.path.join(tcfg.out_dir, "last.pt")

    tokenizer = Tokenizer(cfg.spm_path)
    if tokenizer.vocab_size != cfg.model.vocab_size:
        raise ValueError(f"tokenizer vocab {tokenizer.vocab_size} != model.vocab_size {cfg.model.vocab_size}")
    bin_dir = os.path.join(dcfg.data_dir, "bin")
    ids = dict(pad_id=tokenizer.pad_id, bos_id=tokenizer.bos_id, eos_id=tokenizer.eos_id)
    data = BidirectionalData(bin_dir, "train", dcfg.src_lang, dcfg.tgt_lang, tokenizer.tag_ids, **ids)
    dev_data = BidirectionalData(bin_dir, "dev", dcfg.src_lang, dcfg.tgt_lang, tokenizer.tag_ids, **ids)
    from .data import read_lines

    clean_dir = os.path.join(dcfg.data_dir, "clean")
    dev_text = {lang: read_lines(os.path.join(clean_dir, f"dev.{lang}")) for lang in (dcfg.src_lang, dcfg.tgt_lang)}

    torch.manual_seed(tcfg.seed)
    model = build_model(cfg.model).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.0, betas=tuple(tcfg.betas), eps=tcfg.adam_eps, weight_decay=tcfg.weight_decay
    )
    scaler = make_scaler(use_amp)
    print(
        f"[train] device={device} amp={use_amp} params={count_parameters(model) / 1e6:.1f}M "
        f"train_pairs={data.n_pairs} (x2 directions) out_dir={tcfg.out_dir}"
    )

    # ------------------------------------------------------------------ resume
    step, epoch, batch_in_epoch, best_metric, wandb_id = 0, 0, 0, -1.0, None
    if not fresh and not os.path.exists(last_path) and tcfg.hub_repo:
        hub_download(tcfg.hub_repo, tcfg.out_dir)
    if not fresh and os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt["scaler"] and use_amp:  # a disabled scaler saves an empty dict
            scaler.load_state_dict(ckpt["scaler"])
        step, epoch, batch_in_epoch = ckpt["step"], ckpt["epoch"], ckpt["batch_in_epoch"]
        best_metric, wandb_id = ckpt["best_metric"], ckpt.get("wandb_id")
        torch.set_rng_state(ckpt["rng"]["torch"])
        if device.type == "cuda" and ckpt["rng"].get("cuda") is not None:
            try:
                torch.cuda.set_rng_state_all(ckpt["rng"]["cuda"])
            except Exception as exc:  # different number of GPUs than when saved
                print(f"[train] WARNING: CUDA RNG state not restored ({exc})")
        print(f"[train] resumed from {last_path}: step {step}, epoch {epoch}, batch {batch_in_epoch}")
    elif fresh:
        for stale in glob.glob(os.path.join(tcfg.out_dir, CKPT_PATTERN)):
            os.remove(stale)

    run = None
    if tcfg.wandb_project:
        try:
            import wandb

            run = wandb.init(
                project=tcfg.wandb_project,
                name=tcfg.wandb_run_name or None,
                id=wandb_id,
                resume="allow",
                config=cfg.to_dict(),
            )
            wandb_id = run.id
        except Exception as exc:
            print(f"[train] WARNING: wandb disabled ({type(exc).__name__}: {exc})")

    def full_state() -> Dict[str, object]:
        return {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
            "epoch": epoch,
            "batch_in_epoch": batch_in_epoch,
            "best_metric": best_metric,
            "wandb_id": wandb_id,
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            },
            "config": cfg.to_dict(),
        }

    def model_state() -> Dict[str, object]:
        return {"model": model.state_dict(), "config": cfg.to_dict(), "step": step}

    def log(record: Dict[str, object]) -> None:
        with open(os.path.join(tcfg.out_dir, "log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        if run is not None:
            run.log({k: v for k, v in record.items() if k != "step"}, step=int(record["step"]))

    # -------------------------------------------------------------------- loop
    model.train()
    wall_start = time.time()
    window = {"loss": 0.0, "nll": 0.0, "tokens": 0, "gnorm": 0.0, "updates": 0, "time": time.time()}
    stop = step >= tcfg.max_steps
    last_saved_step = step

    while not stop:
        batches = make_batches(
            data.src_lens, data.tgt_lens, tcfg.max_tokens, tcfg.max_sentences, tcfg.bucket_size, tcfg.seed, epoch
        )
        usable = (len(batches) // tcfg.accum) * tcfg.accum  # whole accumulation groups only
        if usable == 0:
            raise RuntimeError("not enough batches for one update: lower train.accum or train.max_tokens")
        if batch_in_epoch >= usable:
            epoch, batch_in_epoch = epoch + 1, 0
            continue
        loader = DataLoader(
            BatchDataset(data, batches[batch_in_epoch:usable]),
            batch_size=None,
            shuffle=False,
            num_workers=tcfg.num_workers,
            pin_memory=device.type == "cuda",
            generator=torch.Generator(),  # keep the global RNG (dropout) untouched
        )
        optimizer.zero_grad(set_to_none=True)
        epoch_finished = True
        for i, batch in enumerate(loader):
            src = batch["src"].to(device, non_blocking=True)
            tgt_in = batch["tgt_in"].to(device, non_blocking=True)
            tgt_out = batch["tgt_out"].to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(src, tgt_in)
            loss_sum, nll_sum, ntok = label_smoothed_nll(logits, tgt_out, tcfg.label_smoothing, model.pad_id)
            scaler.scale(loss_sum / ntok / tcfg.accum).backward()
            window["loss"] += float(loss_sum)
            window["nll"] += float(nll_sum)
            window["tokens"] += int(ntok)
            if (i + 1) % tcfg.accum != 0:
                continue

            scaler.unscale_(optimizer)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.clip_norm)
            lr = lr_at(step + 1, tcfg.lr, tcfg.warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            batch_in_epoch += tcfg.accum
            window["gnorm"] += float(gnorm) if math.isfinite(float(gnorm)) else 0.0
            window["updates"] += 1

            if step % tcfg.log_every == 0:
                elapsed = max(time.time() - window["time"], 1e-9)
                tokens = max(window["tokens"], 1)
                record = {
                    "step": step,
                    "epoch": epoch,
                    "loss": round(window["loss"] / tokens, 4),
                    "nll": round(window["nll"] / tokens, 4),
                    "ppl": round(math.exp(min(window["nll"] / tokens, 20.0)), 2),
                    "lr": lr,
                    "gnorm": round(window["gnorm"] / max(window["updates"], 1), 3),
                    "tok_per_s": round(window["tokens"] / elapsed),
                }
                print(
                    f"[train] step {step:>6} ep {epoch} loss {record['loss']:.3f} ppl {record['ppl']:.2f} "
                    f"lr {lr:.2e} gnorm {record['gnorm']:.2f} {record['tok_per_s']} tok/s",
                    flush=True,
                )
                log(record)
                window = {"loss": 0.0, "nll": 0.0, "tokens": 0, "gnorm": 0.0, "updates": 0, "time": time.time()}

            out_of_time = tcfg.max_minutes > 0 and (time.time() - wall_start) / 60.0 >= tcfg.max_minutes
            stop = step >= tcfg.max_steps or out_of_time

            if step % tcfg.eval_every == 0 or step >= tcfg.max_steps:
                metrics = evaluate_dev(model, tokenizer, dev_data, dev_text, cfg, device, use_amp)
                print("[train] dev " + " ".join(f"{k}={v:.3f}" for k, v in metrics.items()), flush=True)
                log({"step": step, **{f"dev/{k}": v for k, v in metrics.items()}})
                if metrics["bleu_avg"] > best_metric:
                    best_metric = metrics["bleu_avg"]
                    save_atomic(model_state(), os.path.join(tcfg.out_dir, "best.pt"))
                window["time"] = time.time()

            if step % tcfg.avg_every == 0:
                save_atomic(model_state(), os.path.join(tcfg.out_dir, f"ckpt_step{step:07d}.pt"))
                for old in list_step_checkpoints(tcfg.out_dir)[: -tcfg.keep_avg]:
                    os.remove(old)

            if step % tcfg.save_every == 0 or stop:
                save_atomic(full_state(), last_path)
                last_saved_step = step
                if tcfg.hub_repo and (step % tcfg.hub_every == 0 or stop):
                    hub_upload(tcfg.out_dir, tcfg.hub_repo)

            if stop:
                epoch_finished = False
                if out_of_time and step < tcfg.max_steps:
                    print(f"[train] time budget reached at step {step}; checkpoint saved, rerun to resume")
                break
        if epoch_finished:
            epoch, batch_in_epoch = epoch + 1, 0

    if run is not None:
        run.finish()
    print(f"[train] finished at step {step} (best dev BLEU avg {best_metric:.2f}, last save at step {last_saved_step})")
    return {"step": step, "epoch": epoch, "batch_in_epoch": batch_in_epoch, "best_metric": best_metric, "model": model}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the translator (resumes automatically).")
    ap.add_argument("--config", required=True)
    ap.add_argument("--fresh", action="store_true", help="ignore existing checkpoints and start from step 0")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.max_tokens=4000 train.accum=3")
    args = ap.parse_args()
    cfg = Config.from_yaml(args.config, args.set)
    train(cfg, fresh=args.fresh)


if __name__ == "__main__":
    main()
