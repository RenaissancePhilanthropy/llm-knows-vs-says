#!/usr/bin/env bash
# Overnight queue for the within-question decomposition. Run on the GPU box from the repo
# root, in its own tmux window, any time (it waits for the GPU to be free):
#
#   bash interp/run_overnight.sh 2>&1 | tee overnight.log
#
# Waits until capture_qa.py and the MLP-neuron capture have both finished, then runs
# steering on the fresh capture, cross-fitted (each half of the questions is scored by a
# direction fit on the other half, so all 150 questions count), in priority order:
#
#   half A: pooled direction (+ random control) -> within-question direction -> between-question
#   half B: the same three, fit on the other half
#
# The key comparison is pooled vs. within: if erasing the WITHIN direction lowers the
# self-report's within-question gap, the report does use a per-attempt signal.
# Each job saves its own JSON as soon as it finishes, so a run cut short keeps what it did.
# At the end it writes decomposed tables and one archive to copy off the box.
#
# Settings (env vars): ACT_DIR, MODEL, TASK, LAYER, OUT, NO_WAIT=1
set -uo pipefail

ACT_DIR=${ACT_DIR:-interp/activations/fix_mistral_math}
MODEL=${MODEL:-mistralai/Mistral-Small-24B-Instruct-2501}
TASK=${TASK:-math}
LAYER=${LAYER:-28}
OUT=${OUT:-interp/results/overnight}
STAMP=$(date +%Y%m%d_%H%M)

cd "$(git rev-parse --show-toplevel)"
mkdir -p "$OUT"

echo "== waiting for the GPU (capture_qa.py and the MLP capture)"
if [ "${NO_WAIT:-0}" != "1" ]; then
  while pgrep -f "capture_qa|capture_mlp_neurons|run_neurons_after_capture" >/dev/null; do
    echo "   $(date +%H:%M) still busy; $(wc -l < "$ACT_DIR/meta.jsonl" 2>/dev/null || echo 0) records captured"
    sleep 300
  done
fi
if [ ! -s "$ACT_DIR/meta.jsonl" ]; then
  echo "no $ACT_DIR/meta.jsonl; set ACT_DIR" >&2
  exit 1
fi
echo "   GPU free at $(date +%H:%M); $(wc -l < "$ACT_DIR/meta.jsonl") records in $ACT_DIR"

run_job () {   # name, then extra args for steer_confidence.py
  local name=$1; shift
  if [ -s "$OUT/$name.json" ]; then echo "== $name: already done, skipping"; return 0; fi
  echo "== $name: start $(date +%H:%M)"
  python interp/steer_confidence.py --act-dir "$ACT_DIR" --model "$MODEL" --task "$TASK" \
    --layer "$LAYER" --mode amplify --n-eval 1000 --out "$OUT/$name.json" "$@" \
    && echo "== $name: done $(date +%H:%M)" \
    || echo "== $name: FAILED $(date +%H:%M), moving on"
}

run_job pooled_A  --direction pooled  --coeffs 0,1,4
run_job within_A  --direction within  --coeffs 0,4 --skip-random
run_job between_A --direction between --coeffs 0,4 --skip-random
run_job pooled_B  --direction pooled  --coeffs 0,1,4 --swap-halves
run_job within_B  --direction within  --coeffs 0,4 --skip-random --swap-halves
run_job between_B --direction between --coeffs 0,4 --skip-random --swap-halves

echo "== decomposed tables"
for f in "$OUT"/*.json; do
  python interp/analysis/read_steer_decomposed.py "$f" > "${f%.json}.txt" 2>&1 && cat "${f%.json}.txt"
done

TGZ="overnight_results_$STAMP.tgz"
tar czf "$TGZ" "$OUT"
echo
echo "Done $(date +%H:%M). Copy to your laptop with the -p port and host you ssh in with:"
echo "  scp -P <port> root@<host>:$(pwd)/$TGZ ."
