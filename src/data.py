"""Data pipeline: download, clean, write text files, binarise.

Stages
    clean   OPUS-100 en-fa -> normalised, filtered, de-duplicated train text;
            raw dev/test text; FLORES+ dev/devtest text (if accessible)
    encode  text -> uint16 subword arrays (needs the trained tokenizer)

Usage:
    python -m src.data --config configs/base_small.yaml --stage clean
    python -m src.tokenizer --config configs/base_small.yaml
    python -m src.data --config configs/base_small.yaml --stage encode
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .config import Config, DataConfig
from .tokenizer import normalize_text

Pair = Tuple[str, str]  # (english, persian)

_ARABIC_SCRIPT_RE = re.compile("[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
_LATIN_RE = re.compile("[A-Za-zÀ-ɏ]")
_PERSIAN_ONLY_RE = re.compile("[پچژگ]")  # pe, che, zhe, gaf
_TEH_MARBUTA = "ة"
_ARABIC_ARTICLE = "ال"  # "al-"


# --------------------------------------------------------------- language ID
def script_counts(text: str) -> Tuple[int, int]:
    """(number of Arabic-script letters, number of Latin letters)."""
    return len(_ARABIC_SCRIPT_RE.findall(text)), len(_LATIN_RE.findall(text))


def looks_arabic(text: str) -> bool:
    """Heuristic Arabic-vs-Persian check for Arabic-script text.

    Arabic sentences are dense in words carrying the definite article and in
    teh marbuta, and never contain the four Persian-only letters.
    """
    if _PERSIAN_ONLY_RE.search(text):
        return False
    words = text.split()
    if len(words) < 4:
        return False
    with_article = sum(1 for w in words if len(w) > 3 and w.startswith(_ARABIC_ARTICLE))
    return with_article / len(words) >= 0.3 or text.count(_TEH_MARBUTA) >= 2


def is_persian(text: str, min_frac: float = 0.5) -> bool:
    arabic, latin = script_counts(text)
    if arabic == 0 or arabic / (arabic + latin) < min_frac:
        return False
    return not looks_arabic(text)


def is_english(text: str, min_frac: float = 0.9) -> bool:
    arabic, latin = script_counts(text)
    return latin > 0 and latin / (arabic + latin) >= min_frac


# ------------------------------------------------------------------ cleaning
def clean_pairs(
    pairs: Iterable[Pair],
    cfg: DataConfig,
    held_out: Optional[Sequence[Pair]] = None,
) -> Tuple[List[Pair], Dict[str, int]]:
    """Normalise and filter (en, fa) pairs. Returns (kept pairs, drop counts).

    Filters, in order: empty, length (words and characters), length ratio,
    language ID, source == target, overlap with held-out data, duplicates.
    `held_out` pairs must already be normalised.
    """
    stats: Counter = Counter()
    held_pairs = set(held_out or [])
    held_en = {en for en, _ in held_pairs if len(en.split()) >= 5}
    held_fa = {fa for _, fa in held_pairs if len(fa.split()) >= 5}
    seen = set()
    kept: List[Pair] = []

    for en_raw, fa_raw in pairs:
        stats["total"] += 1
        en = normalize_text(en_raw or "", "en")
        fa = normalize_text(fa_raw or "", "fa")
        if not en or not fa:
            stats["drop_empty"] += 1
            continue
        n_en, n_fa = len(en.split()), len(fa.split())
        if (
            min(n_en, n_fa) < cfg.min_words
            or max(n_en, n_fa) > cfg.max_words
            or max(len(en), len(fa)) > cfg.max_chars
        ):
            stats["drop_length"] += 1
            continue
        # Short pairs get slack: "OK." vs a three-word rendering is legitimate.
        if max(n_en, n_fa) > 6 and max(n_en, n_fa) / min(n_en, n_fa) > cfg.max_ratio:
            stats["drop_ratio"] += 1
            continue
        if not is_english(en, cfg.min_script_frac_en) or not is_persian(fa, cfg.min_script_frac_fa):
            stats["drop_lang_id"] += 1
            continue
        if en == fa:
            stats["drop_identical"] += 1
            continue
        if (en, fa) in held_pairs or en in held_en or fa in held_fa:
            stats["drop_held_out_overlap"] += 1
            continue
        key = hash((en, fa))
        if key in seen:
            stats["drop_duplicate"] += 1
            continue
        seen.add(key)
        kept.append((en, fa))

    stats["kept"] = len(kept)
    return kept, dict(stats)


def _one_line(text: str) -> str:
    return " ".join((text or "").split())


def write_lines(path: str, lines: Iterable[str]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def write_pairs(clean_dir: str, name: str, pairs: Sequence[Pair], cfg: DataConfig) -> None:
    write_lines(os.path.join(clean_dir, f"{name}.{cfg.src_lang}"), (en for en, _ in pairs))
    write_lines(os.path.join(clean_dir, f"{name}.{cfg.tgt_lang}"), (fa for _, fa in pairs))


# ------------------------------------------------------------------- loading
def load_opus(cfg: DataConfig) -> Dict[str, List[Pair]]:
    from datasets import load_dataset

    ds = load_dataset(cfg.dataset, cfg.dataset_config)
    out: Dict[str, List[Pair]] = {}
    for split in ds:
        rows = ds[split]["translation"]
        out[split] = [(row[cfg.src_lang], row[cfg.tgt_lang]) for row in rows]
        print(f"[data] {cfg.dataset}/{cfg.dataset_config} {split}: {len(out[split])} pairs")
    return out


def load_flores(cfg: DataConfig, split: str) -> Optional[List[Pair]]:
    """FLORES+ `dev` or `devtest` as aligned (en, fa) pairs, or None.

    The dataset is gated: accept its terms on the Hub and authenticate
    (`huggingface-cli login` or the HF_TOKEN environment variable).
    """
    try:
        from huggingface_hub import hf_hub_download

        sides = []
        for code in (cfg.flores_src, cfg.flores_tgt):
            path = hf_hub_download(cfg.flores_repo, f"{split}/{code}.jsonl", repo_type="dataset")
            rows = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rows.append(json.loads(line))
            # Align on the sentence id; fall back to file order if absent.
            sides.append({int(r.get("id", i)): r["text"] for i, r in enumerate(rows)})
        ids = sorted(set(sides[0]) & set(sides[1]))
        if not ids:
            raise RuntimeError("no aligned sentence ids")
        pairs = [(_one_line(sides[0][i]), _one_line(sides[1][i])) for i in ids]
        print(f"[data] FLORES+ {split}: {len(pairs)} pairs ({cfg.flores_src} / {cfg.flores_tgt})")
        return pairs
    except Exception as exc:  # gated, offline, renamed files...
        print(f"[data] WARNING: could not load FLORES+ {split} ({type(exc).__name__}: {exc}).")
        print("[data]          Accept the dataset terms at "
              f"https://huggingface.co/datasets/{cfg.flores_repo} and log in; "
              "evaluation falls back to the OPUS-100 test split until then.")
        return None


# -------------------------------------------------------------------- stages
def stage_clean(cfg: Config) -> None:
    dcfg = cfg.data
    clean_dir = os.path.join(dcfg.data_dir, "clean")
    opus = load_opus(dcfg)

    held_out_raw: List[Pair] = []
    stats: Dict[str, object] = {}
    for split, name in (("validation", "dev"), ("test", "test_opus")):
        pairs = [(_one_line(en), _one_line(fa)) for en, fa in opus.get(split, [])]
        pairs = [(en, fa) for en, fa in pairs if en and fa]
        write_pairs(clean_dir, name, pairs, dcfg)
        held_out_raw.extend(pairs)
        stats[name] = len(pairs)
    for split in ("dev", "devtest"):
        pairs = load_flores(dcfg, split)
        if pairs:
            write_pairs(clean_dir, f"flores_{split}", pairs, dcfg)
            held_out_raw.extend(pairs)
            stats[f"flores_{split}"] = len(pairs)

    held_out = [(normalize_text(en, "en"), normalize_text(fa, "fa")) for en, fa in held_out_raw]
    train = opus["train"]
    if dcfg.max_train_pairs and len(train) > dcfg.max_train_pairs:
        train = train[: dcfg.max_train_pairs]
    kept, clean_stats = clean_pairs(train, dcfg, held_out)
    write_pairs(clean_dir, "train", kept, dcfg)
    stats["train"] = clean_stats
    with open(os.path.join(clean_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("[data] cleaning statistics:")
    print(json.dumps(stats, indent=2))


def stage_encode(cfg: Config) -> None:
    from .batching import save_binarized
    from .tokenizer import Tokenizer

    dcfg = cfg.data
    clean_dir = os.path.join(dcfg.data_dir, "clean")
    bin_dir = os.path.join(dcfg.data_dir, "bin")
    tok = Tokenizer(cfg.spm_path)
    if tok.vocab_size != cfg.model.vocab_size:
        raise ValueError(f"tokenizer vocab {tok.vocab_size} != model.vocab_size {cfg.model.vocab_size}")
    if tok.vocab_size > 65535:
        raise ValueError("binarised data uses uint16 ids; vocabulary too large")

    for name, already_normalised in (("train", True), ("dev", False)):
        en = read_lines(os.path.join(clean_dir, f"{name}.{dcfg.src_lang}"))
        fa = read_lines(os.path.join(clean_dir, f"{name}.{dcfg.tgt_lang}"))
        if len(en) != len(fa):
            raise ValueError(f"{name}: line count mismatch")
        en_ids = tok.encode_batch(en, "en", normalize=not already_normalised)
        fa_ids = tok.encode_batch(fa, "fa", normalize=not already_normalised)
        keep = [
            i
            for i in range(len(en))
            if 1 <= len(en_ids[i]) <= dcfg.max_subwords and 1 <= len(fa_ids[i]) <= dcfg.max_subwords
        ]
        save_binarized(os.path.join(bin_dir, f"{name}.{dcfg.src_lang}"), [en_ids[i] for i in keep])
        save_binarized(os.path.join(bin_dir, f"{name}.{dcfg.tgt_lang}"), [fa_ids[i] for i in keep])
        n_tok = sum(len(en_ids[i]) + len(fa_ids[i]) for i in keep)
        unk = sum(en_ids[i].count(tok.unk_id) + fa_ids[i].count(tok.unk_id) for i in keep)
        print(
            f"[data] {name}: kept {len(keep)}/{len(en)} pairs, {n_tok} subwords "
            f"({n_tok / max(1, 2 * len(keep)):.1f} per sentence), unk rate {unk / max(1, n_tok):.5f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare training and evaluation data.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=["clean", "encode"], required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. data.max_train_pairs=100000")
    args = ap.parse_args()
    cfg = Config.from_yaml(args.config, args.set)
    if args.stage == "clean":
        stage_clean(cfg)
    else:
        stage_encode(cfg)


if __name__ == "__main__":
    main()
