"""Export a trained checkpoint to a model directory and push it to the HF Hub.

Usage:
    python -m src.hub export --checkpoint runs/base_small/avg.pt --spm data/spm/joint.model --out export
    python -m src.quantize --model_dir export
    python -m src.hub push --model_dir export --repo_name en-fa-compact-mt

Authentication: `huggingface-cli login` or the HF_TOKEN environment variable.
The repository is created under the account that owns the token unless
--repo_id (user/name) is given.
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from .config import model_config_from_dict
from .translator import save_model_dir

MODEL_CARD = """---
language:
- en
- fa
license: apache-2.0
library_name: pytorch
pipeline_tag: translation
tags:
- translation
- machine-translation
- persian
- offline
datasets:
- Helsinki-NLP/opus-100
metrics:
- sacrebleu
- chrf
---

# Compact English <-> Persian translator ({params_m}M parameters)

One bidirectional encoder-decoder Transformer trained from scratch in plain
PyTorch on OPUS-100 (en-fa), built to run offline on a laptop CPU.
A target-language tag (`<2fa>` or `<2en>`) at the start of the source selects
the direction.

| file | content |
|---|---|
| `model.pt` | float32 weights |
| `model_int8.pt` | dynamically quantised INT8 weights (CPU) |
| `spm.model` | joint SentencePiece BPE vocabulary ({vocab} pieces) |
| `config.json` | model hyper-parameters |

## Usage

The model uses custom code, not a `transformers` class. Clone the project
repository, then:

```python
from src.translator import Translator

translator = Translator.from_hub("{repo_id}", quantized=True)   # INT8, CPU
print(translator.translate(["Where is the train station?"], "en", "fa", beam_size=4))
print(translator.translate(["ایستگاه قطار کجاست؟"], "fa", "en", beam_size=4))
```

## Results

{results}

## Limitations

Trained on about one million sentence pairs dominated by film subtitles, so
it is strongest on short conversational sentences and weak on long, formal or
technical text. It can omit or invent content, mistranslate names and numbers,
and must not be relied on for medical, legal or safety-critical communication.
"""


def export(checkpoint: str, spm_path: str, out_dir: str) -> None:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = model_config_from_dict(ckpt["config"]["model"])
    meta = {"step": ckpt.get("step"), "averaged_steps": ckpt.get("averaged_steps")}
    save_model_dir(out_dir, ckpt["model"], cfg, spm_path, meta)
    size = os.path.getsize(os.path.join(out_dir, "model.pt")) / 1e6
    print(f"exported {checkpoint} -> {out_dir} (model.pt {size:.1f} MB)")


def push(model_dir: str, repo_id: str, repo_name: str, private: bool, results_md: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    if not repo_id:
        repo_id = f"{api.whoami()['name']}/{repo_name}"
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    mcfg = model_config_from_dict(meta["model"])
    from .model import build_model, count_parameters

    results = "Not evaluated yet."
    if results_md and os.path.exists(results_md):
        with open(results_md, "r", encoding="utf-8") as f:
            results = f.read().split("\n", 1)[-1].strip()
    card = MODEL_CARD.format(
        params_m=round(count_parameters(build_model(mcfg)) / 1e6),
        vocab=mcfg.vocab_size,
        repo_id=repo_id,
        results=results,
    )
    with open(os.path.join(model_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(card)

    api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_folder(
        folder_path=model_dir,
        repo_id=repo_id,
        allow_patterns=["config.json", "model.pt", "model_int8.pt", "spm.model", "README.md"],
        commit_message="Upload translator",
    )
    print(f"pushed {model_dir} -> https://huggingface.co/{repo_id}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export and publish the model.")
    sub = ap.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("--checkpoint", required=True)
    ex.add_argument("--spm", required=True)
    ex.add_argument("--out", default="export")
    pu = sub.add_parser("push")
    pu.add_argument("--model_dir", default="export")
    pu.add_argument("--repo_id", default="", help="user/name; default: <token owner>/<repo_name>")
    pu.add_argument("--repo_name", default="en-fa-compact-mt")
    pu.add_argument("--private", action="store_true")
    pu.add_argument("--results_md", default="results/results.md")
    args = ap.parse_args()
    if args.command == "export":
        export(args.checkpoint, args.spm, args.out)
    else:
        push(args.model_dir, args.repo_id, args.repo_name, args.private, args.results_md)


if __name__ == "__main__":
    main()
