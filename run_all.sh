#!/bin/bash
# Confidence levers in Qwen: does pushing the model toward "more confident" make it better at math?
# Run from anywhere:   bash ~/Code/ai-safety/qwen-confidence/run_all.sh
# Other models:        MODEL=Qwen/Qwen3.5-9B bash run_all.sh
# On a rented GPU use run_gpu.sh, which calls this once per model.
# Safe to re-run after an interruption: every stage resumes where it stopped.
set -euo pipefail
cd "$(dirname "$0")"
MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
BATCH="${BATCH:-16}"
TAG="$(echo "$MODEL" | tr '/' '_')"
OUT="runs/$TAG"

if [ ! -f .venv/.ready ]; then
  rm -rf .venv
  PYBIN=""
  for c in python3.12 python3.13 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
      PYBIN="$c"; break
    fi
  done
  [ -n "$PYBIN" ] || { echo "need Python 3.10 or newer"; exit 1; }
  echo "creating .venv with $PYBIN and installing packages (a few minutes, once)"
  if ! "$PYBIN" -m venv .venv 2>/dev/null || ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
    echo "python -m venv is not usable here; creating the environment with uv"
    rm -rf .venv
    "$PYBIN" -m pip install -q --user uv 2>/dev/null || "$PYBIN" -m pip install -q --break-system-packages uv \
      || "$PYBIN" -m pip install -q uv
    "$PYBIN" -m uv venv -q --seed -p "$PYBIN" .venv
  fi
  .venv/bin/python -m pip install -q --upgrade pip
  .venv/bin/python -m pip install -q torch transformers accelerate datasets math-verify scikit-learn scipy numpy
  touch .venv/.ready
fi
[ "${SETUP_ONLY:-0}" = 1 ] && exit 0

PY=.venv/bin/python
KEEP=""
command -v caffeinate >/dev/null && KEEP="caffeinate -dimsu"   # keep the Mac awake while running
mkdir -p "$OUT"
echo "model $MODEL -> $OUT (log: $OUT/log.txt)"

$KEEP $PY -m qconf.smoke       --model "$MODEL" --out "$OUT" --batch "$BATCH"
$KEEP $PY -m qconf.capture     --model "$MODEL" --out "$OUT" --n-problems 300 --attempts 2 --batch "$BATCH"
$KEEP $PY -m qconf.find_levers --model "$MODEL" --out "$OUT"
$KEEP $PY -m qconf.steer_eval  --model "$MODEL" --out "$OUT" --task math --offset 300 --n 200 --batch "$BATCH"
$PY -m qconf.summarize --out "$OUT"
$KEEP $PY -m qconf.steer_eval  --model "$MODEL" --out "$OUT" --task mmlu_pro --n 150 --batch "$BATCH" --top 6
$PY -m qconf.summarize --out "$OUT"
echo "done: $OUT/summary.json"
