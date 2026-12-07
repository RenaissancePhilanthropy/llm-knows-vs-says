#!/usr/bin/env bash
# Neuron-level follow-up to a capture_qa.py run. Run on the GPU box from the repo root,
# in a second tmux window, while capture_qa.py is still going:
#
#   bash interp/run_neurons_after_capture.sh 2>&1 | tee neurons.log
#
# It waits until capture_qa.py exits (so it never competes for GPU memory), then:
#   1. scores residual-stream units on the fresh capture (CPU, minutes)
#   2. smoke-tests the MLP-neuron capture on 5 records
#   3. captures MLP neurons for every record of that SAME capture (GPU, forward only)
#   4. scores the MLP neurons
#   5. packs results and activations into archives to copy off the box
#
# Settings (override as env vars):
#   ACT_DIR   the capture_qa.py output dir           (default interp/activations/fix_mistral_math)
#   MLP_DIR   where MLP activations go               (default interp/activations/mlp_mistral_math)
#   MODEL     model id                               (default Mistral-Small-24B-Instruct-2501)
#   TASK      task key                               (default math)
#   LAYERS    hidden-state layers to score           (default "20 28 36")
#   NO_WAIT=1 skip waiting for capture_qa.py
set -euo pipefail

ACT_DIR=${ACT_DIR:-interp/activations/fix_mistral_math}
MLP_DIR=${MLP_DIR:-interp/activations/mlp_mistral_math}
MODEL=${MODEL:-mistralai/Mistral-Small-24B-Instruct-2501}
TASK=${TASK:-math}
LAYERS=${LAYERS:-"20 28 36"}
OUT=interp/results/decomposed
STAMP=$(date +%Y%m%d_%H%M)
LAYER_CSV=$(echo "$LAYERS" | tr ' ' ',')

cd "$(git rev-parse --show-toplevel)"
mkdir -p "$OUT"

echo "== [1/5] waiting for capture_qa.py to finish"
if [ "${NO_WAIT:-0}" != "1" ]; then
  while pgrep -f "capture_qa" >/dev/null; do
    n=$(wc -l < "$ACT_DIR/meta.jsonl" 2>/dev/null || echo 0)
    echo "   $(date +%H:%M) capture still running, $n records so far"
    sleep 300
  done
fi
if [ ! -s "$ACT_DIR/meta.jsonl" ]; then
  echo "no $ACT_DIR/meta.jsonl; set ACT_DIR to the capture_qa.py --out-dir" >&2
  exit 1
fi
echo "   capture done: $(wc -l < "$ACT_DIR/meta.jsonl") records in $ACT_DIR"

echo "== [2/5] residual-stream unit scores"
for L in $LAYERS; do
  python interp/analysis/neuron_within_question.py --act-dir "$ACT_DIR" --key post_dtoken \
    --layer "$L" --out "$OUT/neurons_res_L$L.npz" | tee "$OUT/neurons_res_L$L.txt"
done

echo "== [3/5] MLP capture smoke test (5 records)"
rm -rf "${MLP_DIR}_smoke"
python interp/capture_mlp_neurons.py --meta "$ACT_DIR/meta.jsonl" --model "$MODEL" \
  --task "$TASK" --mlp-layers "$LAYER_CSV" --limit 5 --out-dir "${MLP_DIR}_smoke"
python - "${MLP_DIR}_smoke" <<'PY'
import pathlib, sys
import numpy as np
files = sorted(pathlib.Path(sys.argv[1]).glob("*.npz"))
if not files:
    sys.exit("smoke test saved nothing; see the errors above")
z = np.load(files[0])
x = z["post_mlp"].astype(np.float32)
print(f"   smoke ok: {len(files)} files, post_mlp {z['post_mlp'].shape}, layers "
      f"{list(z['mlp_layer_ids'])}, mean |a| {np.abs(x).mean():.4f}, nonzero {(x != 0).mean():.2f}")
PY
rm -rf "${MLP_DIR}_smoke"

echo "== [4/5] MLP capture, all records, then MLP neuron scores"
python interp/capture_mlp_neurons.py --meta "$ACT_DIR/meta.jsonl" --model "$MODEL" \
  --task "$TASK" --mlp-layers "$LAYER_CSV" --out-dir "$MLP_DIR"
for L in $LAYERS; do
  python interp/analysis/neuron_within_question.py --act-dir "$MLP_DIR" --key post_mlp \
    --layer "$L" --out "$OUT/neurons_mlp_L$L.npz" | tee "$OUT/neurons_mlp_L$L.txt"
done

echo "== [5/5] packing"
RESULTS_TGZ="neuron_results_$STAMP.tgz"
ACTS_TGZ="neuron_activations_$STAMP.tgz"
tar czf "$RESULTS_TGZ" "$OUT" "$ACT_DIR/meta.jsonl"
tar czf "$ACTS_TGZ" "$ACT_DIR" "$MLP_DIR"
echo
echo "Done. On your laptop, with the same -p port and host you ssh in with:"
echo "  scp -P <port> root@<host>:$(pwd)/$RESULTS_TGZ .   # $(du -h "$RESULTS_TGZ" | cut -f1), scores and tables"
echo "  scp -P <port> root@<host>:$(pwd)/$ACTS_TGZ .      # $(du -h "$ACTS_TGZ" | cut -f1), raw activations"
