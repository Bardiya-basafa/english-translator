# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A from-scratch (plain PyTorch, no `transformers` model classes) ~52M-parameter encoder-decoder Transformer that translates English ↔ Persian in **one bidirectional model**, trained on a Colab/Kaggle T4 and shipped as an INT8 CPU model behind FastAPI and Gradio. `transformers` is used only for the opus-mt reference baseline in `src/eval.py`. README results tables are `TBD` placeholders, filled from `results/*.md` after training.

## Commands

```bash
pip install -r requirements.txt        # on Colab/Kaggle do NOT reinstall/pin torch
pytest                                 # CPU-only, no network (pytest.ini sets pythonpath=. tests, -q)
pytest tests/test_decode.py::test_beam_size_one_equals_greedy   # single test
bash scripts/run_pipeline.sh configs/tiny_debug.yaml   # end-to-end smoke test, few minutes on a laptop
```

Every stage is a module run with `python -m src.<module>` from the repo root (relative imports; running files directly breaks). Pipeline order: `src.data --stage clean` → `src.tokenizer` → `src.data --stage encode` → `src.train` → `src.average` → `src.hub export` → `src.quantize` → `src.eval` → `src.benchmark` → `src.hub push`. See README "Reproduce" for the full argument lists.

Serving: `MODEL_DIR=export QUANTIZED=1 uvicorn service.main:app --port 8000` (or `HF_REPO=...`); demo: `python -m app.app --model_dir export`.

## Config system

`src/config.py`: four dataclass sections (`data`, `tokenizer`, `model`, `train`) loaded from YAML. Stages that take `--config` also take `--set section.key=value ...` overrides (YAML-parsed; unknown keys raise). `finalize()` derives `tokenizer.model_prefix` (default `<data_dir>/spm/joint`) and enforces `train.hub_every % train.save_every == 0`. `model.vocab_size` must equal the trained SentencePiece vocab size (checked at train start). Adding a config key means adding it to the dataclass.

## Architecture: cross-cutting invariants

- **Direction via language tag.** The source sequence is `[<2fa>|<2en>] tokens </s>`; the target is `<s> tokens` → `tokens </s>`. `BidirectionalData` (`src/batching.py`) exposes each parallel pair as two directed examples (index `e < N` is a→b, `e ≥ N` is b→a). Tags `<2en>`/`<2fa>` are user-defined pieces in the SentencePiece model; `Tokenizer` fails if they are missing.
- **Normalisation lives in Python, not SentencePiece.** `normalize_text` in `src/tokenizer.py` does all Persian normalisation (Arabic→Persian letters/digits, diacritics, bidi marks, ZWNJ rules). SentencePiece is trained with `normalization_rule_name="identity"` because `nmt_nfkc` strips ZWNJ, a real Persian character. Never switch to the stock rule. Eval also applies the same normalisation to hypotheses and references of every system.
- **Masks are boolean, True = "may attend"** throughout `src/model.py`.
- **Shared embedding** across encoder input, decoder input and output projection (logits = x·Eᵀ).
- **KV cache.** `Transformer.decode` supports an incremental path (`init_cache`, `reorder_cache` for beam search). Cross-attention K/V are computed once and cached. Tests require cached and uncached decoding, and greedy vs beam=1, to produce identical outputs. Keep that equivalence when touching `model.py` or `decode.py`.
- **Exact resume.** `src/train.py` writes `last.pt` atomically with model, optimizer, scaler, RNG states and data position (`epoch`, `batch_in_epoch`); a test checks 6 straight steps == 3 + resume + 3. Anything that adds randomness or state to the loop must be saved in `full_state()`. On Kaggle, `train.hub_repo` mirrors checkpoints to the Hub and pulls them back when `last.pt` is absent. `--fresh` deletes existing step checkpoints.
- **Model directory format** (`src/translator.py`, produced by `src.hub export` + `src.quantize`): `config.json`, `model.pt` (fp32 state dict), `model_int8.pt` (optional), `spm.model`. `Translator.from_dir` / `from_hub` / `from_checkpoint` is the single inference entry point used by eval, benchmark, service and app.
- **Quantisation** (`src/quantize.py`): primary `dynamic_int8` (`torch.ao.quantization.quantize_dynamic` on all Linears; embedding stays fp32). Fallback `weight_only_int8` only when that API is missing. The format is stored in the file and reported, and must never be reported as dynamic INT8. INT8 models are CPU-only.
- **Test set selection.** Eval prefers FLORES+ devtest (gated on the Hub) and falls back to OPUS-100 test automatically. `src.data` removes any training pair that overlaps dev/test.

## Tests

`tests/conftest.py` trains a tiny SentencePiece model (vocab 200) on a synthetic en/fa corpus and builds a tiny random model (`tiny_config()`, with the final decoder LayerNorm scaled ×4 so decoding has no near-ties). Use these fixtures instead of real data or network access.

## Artefacts

`data/`, `data_tiny/`, `runs/`, `export/`, `results/`, `wandb/` and `*.pt` are gitignored outputs of the pipeline.
