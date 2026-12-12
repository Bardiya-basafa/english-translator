"""Checkpoint averaging: mean of the parameters of the last N checkpoints.

Usage:
    python -m src.average --run_dir runs/base_small --last 8
    python -m src.average --inputs a.pt b.pt c.pt --output avg.pt
"""
from __future__ import annotations

import argparse
import glob
import os
from typing import Dict, List, Sequence

import torch

CKPT_PATTERN = "ckpt_step*.pt"


def list_step_checkpoints(run_dir: str) -> List[str]:
    """Model-only checkpoints of a run, oldest first."""
    return sorted(glob.glob(os.path.join(run_dir, CKPT_PATTERN)))


def average_checkpoints(paths: Sequence[str]) -> Dict[str, object]:
    if not paths:
        raise ValueError("no checkpoints to average")
    total: Dict[str, torch.Tensor] = {}
    config, steps = None, []
    for path in paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        config = config or ckpt.get("config")
        steps.append(ckpt.get("step"))
        state = ckpt["model"]
        if total and set(state) != set(total):
            raise ValueError(f"{path} has different parameters from the previous checkpoints")
        for name, tensor in state.items():
            if name not in total:
                total[name] = tensor.clone().to(torch.float64) if tensor.is_floating_point() else tensor.clone()
            elif tensor.is_floating_point():
                total[name] += tensor.to(torch.float64)
    averaged = {
        name: (tensor / len(paths)).to(torch.float32) if tensor.is_floating_point() else tensor
        for name, tensor in total.items()
    }
    if "embed.weight" in averaged and "out_proj.weight" in averaged:
        averaged["out_proj.weight"] = averaged["embed.weight"]  # keep the tie (and store once)
    return {"model": averaged, "config": config, "step": steps[-1], "averaged_steps": steps}


def main() -> None:
    ap = argparse.ArgumentParser(description="Average model checkpoints.")
    ap.add_argument("--run_dir", default="")
    ap.add_argument("--last", type=int, default=8)
    ap.add_argument("--inputs", nargs="*", default=[])
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    paths = args.inputs or list_step_checkpoints(args.run_dir)[-args.last :]
    output = args.output or os.path.join(args.run_dir, "avg.pt")
    result = average_checkpoints(paths)
    torch.save(result, output)
    print(f"averaged {len(paths)} checkpoints (steps {result['averaged_steps']}) -> {output}")


if __name__ == "__main__":
    main()
