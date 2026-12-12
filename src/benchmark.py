"""CPU latency benchmark: float32 vs INT8, greedy vs beam, one sentence at a time
(the interactive use case), plus BLEU/chrF on the same sentences so the
quality cost of quantisation is visible next to the speed-up.

Usage:
    python -m src.benchmark --model_dir export --data_dir data --sentences 200 --threads 4
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from typing import Dict, List

import torch

from .eval import DIRECTIONS, _md_table, compute_metrics, load_test_set
from .quantize import file_size_mb, quant_format
from .translator import Translator


def percentile(values: List[float], q: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def bench_one(translator: Translator, test: Dict[str, List[str]], beam: int, alpha: float, warmup: int = 3) -> List[Dict[str, object]]:
    rows = []
    for src, tgt in DIRECTIONS:
        texts = test[src]
        for text in texts[:warmup]:
            translator.translate([text], src, tgt, beam_size=beam, alpha=alpha)
        latencies, hyps = [], []
        for text in texts:
            start = time.perf_counter()
            hyps.append(translator.translate([text], src, tgt, beam_size=beam, alpha=alpha)[0])
            latencies.append((time.perf_counter() - start) * 1000.0)
        n_tok = sum(len(translator.tokenizer.encode(h, tgt)) for h in hyps)
        metrics = compute_metrics(hyps, test[tgt], tgt)
        rows.append(
            {
                "direction": f"{src}-{tgt}",
                "decoding": "greedy" if beam <= 1 else f"beam {beam}",
                "mean_ms": round(statistics.mean(latencies), 1),
                "p50_ms": round(percentile(latencies, 0.50), 1),
                "p95_ms": round(percentile(latencies, 0.95), 1),
                "tok_per_s": round(n_tok / (sum(latencies) / 1000.0), 1),
                "bleu": metrics["bleu"],
                "chrf": metrics["chrf"],
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="CPU latency benchmark (batch size 1).")
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--test_set", default="auto")
    ap.add_argument("--sentences", type=int, default=200)
    ap.add_argument("--beams", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=0, help="0 = PyTorch default")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    name, test = load_test_set(args.data_dir, args.test_set)
    test = {k: v[: args.sentences] for k, v in test.items()}

    variants = [("float32", False, "model.pt")]
    if os.path.exists(os.path.join(args.model_dir, "model_int8.pt")):
        variants.append(("int8", True, "model_int8.pt"))
    else:
        print("[bench] model_int8.pt not found: run `python -m src.quantize` first to include INT8")

    rows: List[Dict[str, object]] = []
    for label, quantized, filename in variants:
        translator = Translator.from_dir(args.model_dir, "cpu", quantized=quantized)
        if quantized:
            label = f"int8 ({quant_format(translator.model)})"
        size = round(file_size_mb(os.path.join(args.model_dir, filename)), 1)
        for beam in args.beams:
            for row in bench_one(translator, test, beam, args.alpha):
                rows.append({"model": label, "size_mb": size, **row})
                print(f"[bench] {rows[-1]}")

    info = {
        "test_set": name,
        "sentences": len(test["en"]),
        "threads": torch.get_num_threads(),
        "cpu": platform.processor() or platform.machine(),
        "torch": torch.__version__,
        "rows": rows,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "cpu_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    columns = ["model", "size_mb", "direction", "decoding", "mean_ms", "p50_ms", "p95_ms", "tok_per_s", "bleu", "chrf"]
    md = (
        f"# CPU latency, batch size 1 ({info['sentences']} sentences of `{name}`, "
        f"{info['threads']} threads, {info['cpu']})\n\n" + _md_table(rows, columns) + "\n"
    )
    with open(os.path.join(args.out_dir, "cpu_benchmark.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
