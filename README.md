# Compact Offline English ↔ Persian Translator

A ~52M-parameter encoder-decoder Transformer for English ↔ Persian (Farsi), written from scratch in plain PyTorch, trained on a free Colab/Kaggle T4, and shipped as a ~2.5× smaller INT8 model (every Linear layer in int8; the embedding table stays float32) that runs on a laptop CPU with no network connection.

> Status: results tables below are placeholders (`TBD`) until the training run finishes; they are filled from `results/results.md`, `results/examples.md` and `results/cpu_benchmark.md`.

## Use case

Travellers, field workers (NGOs, healthcare, journalism) and privacy-sensitive users often need translation where there is no connectivity, or where sending text to a cloud API is not acceptable. This project builds a single bidirectional model that:

- runs fully offline on CPU (INT8, `TBD` MB on disk, `TBD` ms per sentence),
- handles Persian script properly (Arabic vs Persian code points, zero-width non-joiners, Persian digits),
- is exposed as a local REST endpoint (`/translate`) and a Gradio demo.

## Architecture

```
            "<2fa> Where is the station? </s>"           "<s> ایستگاه کجاست ؟"
                         │                                        │
              shared embedding × √d + sinusoidal         shared embedding × √d + sinusoidal
                         │                                        │
   ┌─────────── Encoder × 6 ───────────┐          ┌──────────── Decoder × 6 ────────────┐
   │ x + SelfAttn(LN(x))  [pad mask]   │          │ x + CausalSelfAttn(LN(x)) [KV cache]│
   │ x + FFN(LN(x))                    │ ───────► │ x + CrossAttn(LN(x), memory)        │
   └───────────── LN ──────────────────┘  memory  │ x + FFN(LN(x))                      │
                                                  └──────────────── LN ─────────────────┘
                                                                   │
                                                 logits = x · Eᵀ (tied with the embedding)
```

| component | choice |
|---|---|
| size | d_model 512, 8 heads, FFN 2048, 6 + 6 layers, **~52M parameters** |
| normalisation | pre-LayerNorm blocks plus a final LayerNorm in each stack |
| positions | sinusoidal |
| embeddings | one 16k × 512 matrix shared by encoder input, decoder input and output projection |
| direction | a target-language tag (`<2fa>` / `<2en>`) prepended to the source: one model, both directions |
| tokenizer | joint SentencePiece BPE, 16k, trained on normalised text with the `identity` rule so ZWNJ survives |
| loss | label-smoothed cross-entropy (ε = 0.1) |
| optimiser | Adam (0.9, 0.98, 1e-9), linear warm-up 4k steps then inverse-sqrt decay, clip 1.0 |
| batching | token-based dynamic batches (~6k padded tokens) from length-sorted buckets of 100k examples, ×2 gradient accumulation |
| precision | fp16 autocast + GradScaler (T4 has no bf16) |
| checkpoints | exact-resume `last.pt` (model, optimiser, scaler, RNG, data position), atomic writes, Drive/Hub mirroring; average of the last 8 |
| decoding | batched greedy and beam search (GNMT length penalty), incremental decoder with a KV cache |
| shipping | dynamic INT8 quantisation of every Linear layer, FastAPI, Gradio, Hugging Face Hub |

Everything model-related is our own `nn.Module`s and our own training loop. Third-party libraries are used only for tokenizer training (`sentencepiece`), data loading (`datasets`), metrics (`sacrebleu`), logging (`wandb`, optional) and the public baseline (`transformers`, reference only).

## Data

| split | source | size |
|---|---|---|
| train | `Helsinki-NLP/opus-100`, `en-fa`, cleaned | 1M raw pairs → `TBD` after cleaning (`data/clean/stats.json`) |
| dev | OPUS-100 validation | 2,000 |
| test | **FLORES-200 devtest** (`openlanguagedata/flores_plus`, `eng_Latn`/`pes_Arab`) | 1,012 |

FLORES+ is gated: accept its terms on the Hub and log in. Without access, evaluation falls back to the OPUS-100 test split automatically.

Cleaning (`src/data.py`): Unicode NFKC; Persian normalisation (Arabic ي/ك → Persian ی/ک, Arabic-Indic → Persian digits, harakat and tatweel removed, bidi marks removed, ZWNJ collapsed and kept only between joining letters); length filters (1–100 words, ≤600 characters); length-ratio filter (≤2.5 for sentences over 6 words); script-based language ID with an Arabic-vs-Persian heuristic; exact de-duplication; removal of any training pair overlapping the dev/test sets.

## Results

All scores use sacreBLEU (13a tokenisation) and chrF on FLORES-200 devtest. Hypotheses and references of **every** system go through the same Persian normalisation, so that Arabic vs Persian code points for the same letter are not counted as errors.

### Greedy vs beam search (averaged checkpoint, T4, fp32)

| direction | decoding | BLEU | chrF | sentences/s |
|---|---|---|---|---|
| en → fa | greedy | TBD | TBD | TBD |
| en → fa | beam 4 | TBD | TBD | TBD |
| fa → en | greedy | TBD | TBD | TBD |
| fa → en | beam 4 | TBD | TBD | TBD |

### Public baseline (reference only)

No dedicated `opus-mt-en-fa` model exists, so the closest public Helsinki-NLP models are the multilingual Indo-Iranian ones, run through `transformers` with beam 4: `opus-mt-en-iir` (target tag `>>pes<<`) and `opus-mt-iir-en`. They share capacity across ~30 languages and report low Persian scores on their own model cards, so treat them as a sanity reference rather than a strong competitor.

| system | params | en → fa BLEU / chrF | fa → en BLEU / chrF |
|---|---|---|---|
| this model, beam 4 | 52M | TBD / TBD | TBD / TBD |
| Helsinki-NLP/opus-mt-en-iir, opus-mt-iir-en | TBD | TBD / TBD | TBD / TBD |

### Checkpoint averaging (dev, greedy)

| checkpoint | en → fa BLEU | fa → en BLEU |
|---|---|---|
| best single checkpoint | TBD | TBD |
| average of last 8 | TBD | TBD |

### Decoder KV cache

| decoding | with cache (s) | without cache (s) | speed-up | identical outputs |
|---|---|---|---|---|
| greedy | TBD | TBD | TBD× | TBD |
| beam 4 | TBD | TBD | TBD× | TBD |

### CPU, batch size 1 (laptop, `TBD` CPU, `TBD` threads)

| model | size | decoding | mean ms | p95 ms | BLEU en→fa | BLEU fa→en |
|---|---|---|---|---|---|---|
| float32 | ~210 MB | greedy | TBD | TBD | TBD | TBD |
| float32 | ~210 MB | beam 4 | TBD | TBD | TBD | TBD |
| INT8 | TBD MB | greedy | TBD | TBD | TBD | TBD |
| INT8 | TBD MB | beam 4 | TBD | TBD | TBD | TBD |

## Examples

Twenty test-set examples (10 per direction) chosen by sentence-level chrF are listed in `results/examples.md`: 4 failures, 3 typical, 3 good per direction. Representative ones are copied here after training:

| | source | reference | model |
|---|---|---|---|
| good | TBD | TBD | TBD |
| typical | TBD | TBD | TBD |
| failure | TBD | TBD | TBD |

## Quick start

### Use the published model (CPU, offline after the first download)

```bash
pip install torch sentencepiece huggingface_hub
git clone <this repository> && cd translator
python -c "
from src.translator import Translator
t = Translator.from_hub('<hf-username>/en-fa-compact-mt', quantized=True)
print(t.translate(['Where is the nearest pharmacy?'], 'en', 'fa', beam_size=4))
print(t.translate(['نزدیک‌ترین داروخانه کجاست؟'], 'fa', 'en', beam_size=4))
"
```

### REST API

```bash
pip install -r requirements.txt
MODEL_DIR=export QUANTIZED=1 uvicorn service.main:app --port 8000
# or: HF_REPO=<hf-username>/en-fa-compact-mt QUANTIZED=1 uvicorn service.main:app --port 8000

curl -s localhost:8000/translate -H 'content-type: application/json' \
     -d '{"text": "Where is the train station?", "source_lang": "auto", "target_lang": "fa", "beam_size": 4}'
# {"translation": "...", "source_lang": "en", "target_lang": "fa", "beam_size": 4, "latency_ms": ...}
```

### Gradio demo

```bash
python -m app.app --model_dir export          # or --hub <hf-username>/en-fa-compact-mt
```

## Reproduce

Colab: `notebooks/01_colab_train_eval_ship.ipynb` (Drive checkpoints, resumes after disconnects).
Kaggle: `notebooks/02_kaggle_train.ipynb` (Hub-mirrored checkpoints).
Locally or step by step:

```bash
pip install -r requirements.txt
pytest                                                              # CPU unit tests
huggingface-cli login                                               # FLORES+ access and pushing

python -m src.data --config configs/base_small.yaml --stage clean   # download, normalise, filter
python -m src.tokenizer --config configs/base_small.yaml            # joint 16k BPE
python -m src.data --config configs/base_small.yaml --stage encode  # binarise
python -m src.train --config configs/base_small.yaml                # resumable; add --set key=value overrides
python -m src.average --run_dir runs/base_small --last 8
python -m src.hub export --checkpoint runs/base_small/avg.pt --spm data/spm/joint.model --out export
python -m src.quantize --model_dir export
python -m src.eval --model_dir export --beams 1 4 --baseline        # results/results.md, examples.md
python -m src.benchmark --model_dir export --sentences 200          # results/cpu_benchmark.md
python -m src.hub push --model_dir export --repo_name en-fa-compact-mt
```

`bash scripts/run_pipeline.sh configs/tiny_debug.yaml` runs the whole chain with a tiny model in a few minutes on a laptop, as a smoke test.

Training budget: 50k updates of ~12k tokens ≈ `TBD` hours on one T4 (`TBD` tokens/s), i.e. 3–4 Colab sessions or one or two Kaggle commits.

## Repository layout

```
configs/        base_small.yaml (52M model), tiny_debug.yaml (smoke test)
src/
  config.py     typed YAML config with `section.key=value` overrides
  data.py       OPUS-100 + FLORES+ loading, cleaning, language ID, de-dup, binarisation
  tokenizer.py  Persian/English normalisation, SentencePiece training and wrapper
  model.py      attention, encoder/decoder layers, Transformer, KV cache, label-smoothed loss
  batching.py   memory-mapped data, bidirectional examples, token-based bucketed batching
  train.py      fp16 + GradScaler, accumulation, inverse-sqrt LR, clipping, dev BLEU/chrF, exact resume
  average.py    checkpoint averaging
  decode.py     batched greedy and beam search, with and without the KV cache
  translator.py inference wrapper (loading, batching, sentence splitting)
  eval.py       sacreBLEU/chrF, greedy vs beam, KV-cache benchmark, opus-mt baseline, examples
  quantize.py   dynamic INT8 quantisation
  benchmark.py  CPU latency benchmark (float32 vs INT8)
  hub.py        export and push to the Hugging Face Hub (with a model card)
service/        FastAPI app (POST /translate, GET /health)
app/            Gradio demo
notebooks/      Colab and Kaggle pipelines
tests/          CPU-only pytest suite
scripts/        run_pipeline.sh
```

## Tests

`pytest` runs on CPU without network access (a tiny SentencePiece model is trained on a synthetic corpus inside the tests):

- attention masks: padded keys get zero weight; padding does not change encoder/decoder outputs; causal masking (future tokens never leak); fused vs explicit attention agree
- beam search with beam = 1 returns exactly the greedy output (with and without cache)
- KV cache: incremental decoding matches full decoding (token by token and in chunks); greedy and beam-4 outputs are identical with and without the cache
- tokenizer: Persian normalisation cases, idempotence, lossless encode/decode round-trip, ZWNJ preservation
- token-based batching budgets and determinism, cleaning filters, LR schedule, checkpoint averaging
- exact resume: 6 uninterrupted steps equal 3 steps + stop + resume + 3 steps
- INT8 save/load round-trip; FastAPI contract

## Limitations

- **Domain.** OPUS-100 en-fa is dominated by film subtitles and software localisation strings. Expect good short conversational sentences and noticeably weaker long, formal, news or technical text (FLORES is Wikipedia-style, so the test scores are a pessimistic estimate for chat-like use).
- **Hallucinations and omissions.** Like any NMT system, the model can drop clauses, repeat phrases or produce fluent text unrelated to the source, especially for long or out-of-domain inputs. It must not be relied on for medical, legal or safety-critical communication.
- **Names, numbers, rare words.** Transliteration of names between scripts is inconsistent. Numbers can be dropped or converted between digit systems. A 16k vocabulary splits rare words into many pieces.
- **Register and dialect.** Trained on Iranian Persian (Farsi). Dari and Tajik are not targeted. Formal/colloquial register is not controllable, and subtitle data skews colloquial.
- **Sentence-level.** Each sentence is translated independently, with no document context (pronouns, consistency).
- **Gender and bias.** Persian pronouns are gender-neutral, so fa → en must guess "he/she" and inherits the biases of the training data.
- **Script heuristics.** Automatic language detection is a script check (Arabic vs Latin letters). The Arabic-vs-Persian filter is a heuristic and lets some Arabic or Dari through.
- **Quantisation.** INT8 trades a small drop in BLEU (see the CPU table) for size and speed. On PyTorch builds without `torch.ao.quantization`, `src/quantize.py` falls back to weight-only INT8, which shrinks the file but does not speed up inference. The output says which format was used.
- **Metrics.** BLEU on Persian is sensitive to tokenisation and orthographic variation even after normalisation; chrF is the more reliable of the two here.

## License

Code: MIT. Model weights inherit the terms of OPUS-100 (research use; see the dataset card). FLORES+ is used for evaluation only (CC BY-SA 4.0).
