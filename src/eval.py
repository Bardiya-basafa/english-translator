"""Evaluation: sacreBLEU / chrF for greedy vs beam, KV-cache speed-up,
a public baseline for reference, and example translations.

Scoring convention (applied identically to every system, baseline included):
hypotheses and references are passed through the same `normalize_text`
(Unicode NFKC, Persian character unification, ZWNJ clean-up) before sacreBLEU.
Without this, Arabic-vs-Persian code points for the same letter would be
counted as errors.

Usage:
    python -m src.eval --model_dir export --data_dir data --beams 1 4 --baseline
    python -m src.eval --checkpoint runs/base_small/avg.pt --spm data/spm/joint.model
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .tokenizer import normalize_text

DIRECTIONS = (("en", "fa"), ("fa", "en"))
BASELINES = {
    # There is no dedicated opus-mt en<->fa model; the Indo-Iranian
    # multilingual ones cover Persian (target tag `>>pes<<`).
    ("en", "fa"): ("Helsinki-NLP/opus-mt-en-iir", ">>pes<< "),
    ("fa", "en"): ("Helsinki-NLP/opus-mt-iir-en", ""),
}


def compute_metrics(hyps: Sequence[str], refs: Sequence[str], tgt_lang: str) -> Dict[str, object]:
    from sacrebleu.metrics import BLEU, CHRF

    hyps_n = [normalize_text(h, tgt_lang) for h in hyps]
    refs_n = [normalize_text(r, tgt_lang) for r in refs]
    bleu, chrf = BLEU(), CHRF()
    b = bleu.corpus_score(hyps_n, [refs_n])
    c = chrf.corpus_score(hyps_n, [refs_n])
    return {
        "bleu": round(b.score, 2),
        "chrf": round(c.score, 2),
        "bleu_signature": str(bleu.get_signature()),
        "chrf_signature": str(chrf.get_signature()),
    }


def sentence_chrf(hyp: str, ref: str, tgt_lang: str) -> float:
    import sacrebleu

    return sacrebleu.sentence_chrf(normalize_text(hyp, tgt_lang), [normalize_text(ref, tgt_lang)]).score


def load_test_set(data_dir: str, name: str = "auto") -> Tuple[str, Dict[str, List[str]]]:
    """Returns (set name, {"en": [...], "fa": [...]})."""
    from .data import read_lines

    clean = os.path.join(data_dir, "clean")
    candidates = ["flores_devtest", "test_opus"] if name == "auto" else [name]
    for cand in candidates:
        en_path = os.path.join(clean, f"{cand}.en")
        fa_path = os.path.join(clean, f"{cand}.fa")
        if os.path.exists(en_path) and os.path.exists(fa_path):
            en, fa = read_lines(en_path), read_lines(fa_path)
            if len(en) != len(fa):
                raise ValueError(f"{cand}: line count mismatch")
            return cand, {"en": en, "fa": fa}
    raise FileNotFoundError(f"no test set among {candidates} under {clean}")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def timed_translate(translator, texts, src, tgt, **kwargs) -> Tuple[List[str], float]:
    _sync(translator.device)
    start = time.perf_counter()
    hyps = translator.translate(texts, src, tgt, **kwargs)
    _sync(translator.device)
    return hyps, time.perf_counter() - start


def evaluate_system(translator, test: Dict[str, List[str]], beams: Sequence[int], alpha: float, batch_size: int):
    """BLEU/chrF and throughput for each direction and beam size."""
    rows, outputs = [], {}
    for src, tgt in DIRECTIONS:
        for beam in beams:
            hyps, seconds = timed_translate(
                translator, test[src], src, tgt, beam_size=beam, alpha=alpha, batch_size=batch_size
            )
            metrics = compute_metrics(hyps, test[tgt], tgt)
            n_tok = sum(len(translator.tokenizer.encode(h, tgt)) for h in hyps)
            row = {
                "direction": f"{src}-{tgt}",
                "decoding": "greedy" if beam <= 1 else f"beam {beam}",
                "beam": beam,
                "seconds": round(seconds, 2),
                "sent_per_s": round(len(hyps) / seconds, 2),
                "tok_per_s": round(n_tok / seconds, 1),
                **metrics,
            }
            rows.append(row)
            outputs[(src, tgt, beam)] = hyps
            print(
                f"[eval] {row['direction']} {row['decoding']:>7}: BLEU {row['bleu']:5.2f}  chrF {row['chrf']:5.2f}  "
                f"{row['sent_per_s']:.1f} sent/s"
            )
    return rows, outputs


def cache_benchmark(translator, test: Dict[str, List[str]], n: int, beam: int, alpha: float, batch_size: int):
    """Decoder KV cache on vs off: wall time and output agreement."""
    rows = []
    for src, tgt in DIRECTIONS:
        texts = test[src][:n]
        for b in sorted({1, beam}):
            results = {}
            for use_cache in (True, False):
                results[use_cache] = timed_translate(
                    translator, texts, src, tgt, beam_size=b, alpha=alpha, batch_size=batch_size, use_cache=use_cache
                )
            same = sum(a == c for a, c in zip(results[True][0], results[False][0]))
            rows.append(
                {
                    "direction": f"{src}-{tgt}",
                    "decoding": "greedy" if b <= 1 else f"beam {b}",
                    "sentences": len(texts),
                    "seconds_cache": round(results[True][1], 2),
                    "seconds_no_cache": round(results[False][1], 2),
                    "speedup": round(results[False][1] / max(results[True][1], 1e-9), 2),
                    "identical_outputs": f"{same}/{len(texts)}",
                }
            )
            print(f"[eval] KV cache {rows[-1]}")
    return rows


def run_baseline(test: Dict[str, List[str]], device: str, batch_size: int = 16, num_beams: int = 4):
    """Public reference system, run through `transformers` (reference only)."""
    from transformers import MarianMTModel, MarianTokenizer

    rows, outputs = [], {}
    for (src, tgt), (name, prefix) in BASELINES.items():
        tok = MarianTokenizer.from_pretrained(name)
        model = MarianMTModel.from_pretrained(name).to(device).eval()
        n_params = sum(p.numel() for p in model.parameters())
        texts = test[src]
        hyps: List[str] = []
        start = time.perf_counter()
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                chunk = [prefix + t for t in texts[i : i + batch_size]]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
                out = model.generate(**enc, num_beams=num_beams, max_new_tokens=256)
                hyps.extend(tok.batch_decode(out, skip_special_tokens=True))
        seconds = time.perf_counter() - start
        row = {
            "system": name,
            "params_m": round(n_params / 1e6, 1),
            "direction": f"{src}-{tgt}",
            "decoding": f"beam {num_beams}",
            "seconds": round(seconds, 2),
            "sent_per_s": round(len(hyps) / seconds, 2),
            **compute_metrics(hyps, test[tgt], tgt),
        }
        rows.append(row)
        outputs[(src, tgt)] = hyps
        print(f"[eval] baseline {name} {row['direction']}: BLEU {row['bleu']:.2f} chrF {row['chrf']:.2f}")
        del model
    return rows, outputs


def pick_examples(src_texts, refs, hyps, tgt_lang: str, n: int) -> List[Dict[str, object]]:
    """n examples per direction: the worst, some typical, and the best by sentence chrF."""
    scored = sorted(
        ((sentence_chrf(h, r, tgt_lang), i) for i, (h, r) in enumerate(zip(hyps, refs))), key=lambda x: x[0]
    )
    n = min(n, len(scored))
    n_bad = (n * 4 + 9) // 10
    n_good = (n * 3) // 10
    n_mid = n - n_bad - n_good
    mid_start = max(n_bad, len(scored) // 2 - n_mid // 2)
    picks = (
        [("failure", s) for s in scored[:n_bad]]
        + [("typical", s) for s in scored[mid_start : mid_start + n_mid]]
        + [("good", s) for s in scored[len(scored) - n_good :]]
    )
    seen, out = set(), []
    for label, (score, i) in picks:
        if i in seen:
            continue
        seen.add(i)
        out.append(
            {"kind": label, "chrf": round(score, 1), "source": src_texts[i], "reference": refs[i], "hypothesis": hyps[i]}
        )
    return out


def _md_table(rows: List[Dict[str, object]], columns: Sequence[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(c, "")) for c in columns) + " |")
    return "\n".join(lines)


def write_reports(out_dir: str, results: Dict[str, object], examples: Dict[str, List[Dict[str, object]]]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({**results, "examples": examples}, f, indent=2, ensure_ascii=False)

    md = [f"# Results on `{results['test_set']}` ({results['n_sentences']} sentences, {results['device']})", ""]
    md += ["## This model: greedy vs beam", ""]
    md += [_md_table(results["systems"], ["direction", "decoding", "bleu", "chrf", "sent_per_s", "tok_per_s"]), ""]
    if results.get("kv_cache"):
        md += ["## Decoder KV cache", ""]
        md += [
            _md_table(
                results["kv_cache"],
                ["direction", "decoding", "sentences", "seconds_cache", "seconds_no_cache", "speedup", "identical_outputs"],
            ),
            "",
        ]
    if results.get("baseline"):
        md += ["## Public baseline (reference only)", ""]
        md += [_md_table(results["baseline"], ["system", "params_m", "direction", "decoding", "bleu", "chrf", "sent_per_s"]), ""]
    sig = results["systems"][0] if results["systems"] else {}
    md += [f"sacreBLEU: `{sig.get('bleu_signature', '')}`  ", f"chrF: `{sig.get('chrf_signature', '')}`", ""]
    with open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    ex = ["# Example translations", "", "Selected by sentence-level chrF: worst (failures), median (typical), best (good).", ""]
    for direction, items in examples.items():
        ex += [f"## {direction}", ""]
        for k, item in enumerate(items, 1):
            ex += [
                f"**{k}. {item['kind']}** (chrF {item['chrf']})",
                "",
                f"- source: {item['source']}",
                f"- reference: {item['reference']}",
                f"- model: {item['hypothesis']}",
            ]
            if item.get("baseline"):
                ex.append(f"- baseline: {item['baseline']}")
            ex.append("")
    with open(os.path.join(out_dir, "examples.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(ex))


def main() -> None:
    from .translator import Translator

    ap = argparse.ArgumentParser(description="Evaluate the translator.")
    ap.add_argument("--model_dir", default="", help="exported model directory")
    ap.add_argument("--checkpoint", default="", help="training checkpoint (alternative to --model_dir)")
    ap.add_argument("--spm", default="data/spm/joint.model")
    ap.add_argument("--quantized", action="store_true", help="evaluate model_int8.pt (CPU)")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--test_set", default="auto", help="auto | flores_devtest | flores_dev | test_opus | dev")
    ap.add_argument("--max_sentences", type=int, default=0)
    ap.add_argument("--beams", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--alpha", type=float, default=1.0, help="length penalty exponent")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--cache_bench", type=int, default=100, help="sentences for the KV-cache comparison (0 = skip)")
    ap.add_argument("--baseline", action="store_true", help="also run the opus-mt reference models")
    ap.add_argument("--examples", type=int, default=20, help="total number of examples (split over directions)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    if args.model_dir:
        translator = Translator.from_dir(args.model_dir, args.device, args.quantized)
    elif args.checkpoint:
        translator = Translator.from_checkpoint(args.checkpoint, args.spm, args.device)
    else:
        ap.error("give --model_dir or --checkpoint")

    name, test = load_test_set(args.data_dir, args.test_set)
    if args.max_sentences:
        test = {k: v[: args.max_sentences] for k, v in test.items()}
    print(f"[eval] test set {name}: {len(test['en'])} sentences, device {args.device}")
    if args.quantized:
        from .quantize import quant_format

        print(f"[eval] quantisation format: {quant_format(translator.model)}")

    systems, outputs = evaluate_system(translator, test, args.beams, args.alpha, args.batch_size)
    best_beam = max(args.beams)
    results: Dict[str, object] = {
        "test_set": name,
        "n_sentences": len(test["en"]),
        "device": args.device,
        "quantized": args.quantized,
        "alpha": args.alpha,
        "systems": systems,
    }
    if args.cache_bench:
        results["kv_cache"] = cache_benchmark(translator, test, args.cache_bench, best_beam, args.alpha, args.batch_size)

    baseline_out: Dict[Tuple[str, str], List[str]] = {}
    if args.baseline:
        try:
            results["baseline"], baseline_out = run_baseline(test, args.device)
        except Exception as exc:
            print(f"[eval] WARNING: baseline failed ({type(exc).__name__}: {exc})")

    examples: Dict[str, List[Dict[str, object]]] = {}
    per_direction = max(1, args.examples // len(DIRECTIONS))
    for src, tgt in DIRECTIONS:
        hyps = outputs[(src, tgt, best_beam)]
        items = pick_examples(test[src], test[tgt], hyps, tgt, per_direction)
        if (src, tgt) in baseline_out:
            index = {s: i for i, s in enumerate(test[src])}
            for item in items:
                item["baseline"] = baseline_out[(src, tgt)][index[item["source"]]]
        examples[f"{src}-{tgt}"] = items

    write_reports(args.out_dir, results, examples)
    print(f"[eval] wrote {args.out_dir}/results.json, results.md, examples.md")
    with open(os.path.join(args.out_dir, "results.md"), "r", encoding="utf-8") as f:
        print(f.read())


if __name__ == "__main__":
    main()
