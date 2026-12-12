#!/usr/bin/env bash
# End-to-end pipeline. Usage:
#   bash scripts/run_pipeline.sh configs/base_small.yaml
#   bash scripts/run_pipeline.sh configs/tiny_debug.yaml    # smoke test on a laptop
# Extra `section.key=value` overrides go after the config path and are passed
# to every stage, e.g. data.data_dir=/content/data train.out_dir=/content/drive/MyDrive/runs/base_small
set -euo pipefail

CONFIG="${1:?usage: run_pipeline.sh CONFIG [overrides...]}"
shift || true
OVERRIDES=("$@")

value() {  # read a resolved config value: value train.out_dir
  python - "$CONFIG" "$1" "${OVERRIDES[@]}" <<'PY'
import sys
from src.config import Config
cfg = Config.from_yaml(sys.argv[1], sys.argv[3:])
section, key = sys.argv[2].split(".")
print(getattr(getattr(cfg, section), key))
PY
}

DATA_DIR="$(value data.data_dir)"
OUT_DIR="$(value train.out_dir)"
SPM="$(value tokenizer.model_prefix).model"
KEEP="$(value train.keep_avg)"

if [ ! -f "$DATA_DIR/clean/train.en" ]; then
  python -m src.data --config "$CONFIG" --stage clean --set "${OVERRIDES[@]}"
fi
if [ ! -f "$SPM" ]; then
  python -m src.tokenizer --config "$CONFIG" --set "${OVERRIDES[@]}"
fi
if [ ! -f "$DATA_DIR/bin/train.en.ids.npy" ]; then
  python -m src.data --config "$CONFIG" --stage encode --set "${OVERRIDES[@]}"
fi

python -m src.train --config "$CONFIG" --set "${OVERRIDES[@]}"
python -m src.average --run_dir "$OUT_DIR" --last "$KEEP"
python -m src.hub export --checkpoint "$OUT_DIR/avg.pt" --spm "$SPM" --out export
python -m src.quantize --model_dir export
python -m src.eval --model_dir export --data_dir "$DATA_DIR" --beams 1 4 --out_dir results
python -m src.benchmark --model_dir export --data_dir "$DATA_DIR" --sentences 200 --out_dir results
echo "done: see results/results.md, results/examples.md, results/cpu_benchmark.md"
