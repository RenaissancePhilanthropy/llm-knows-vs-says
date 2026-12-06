#!/bin/bash
# On a rented Linux GPU: set up, then run the experiment for each model in turn. If GH_TOKEN is set,
# the light results (everything except the activation shards) are pushed to the branch
# confidence-runs of enghub-ai-research every five minutes, so the run can be followed remotely.
#
#   export GH_TOKEN=<token that can write to RenaissancePhilanthropy/enghub-ai-research>
#   nohup bash run_gpu.sh > /dev/null 2>&1 &
#   tail -f runs/run_gpu.log
set -uo pipefail
cd "$(dirname "$0")"
MODELS="${MODELS:-Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B}"
export BATCH="${BATCH:-64}"
export PIP_NO_CACHE_DIR=1
export QCONF_REQUIRE_CUDA=1
BRANCH="${BRANCH:-confidence-runs}"
SYNC="$(pwd)/.sync"
mkdir -p runs
exec > >(tee -a runs/run_gpu.log) 2>&1
echo "=== run_gpu.sh start $(date -u +%FT%TZ); models: $MODELS; batch $BATCH"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "nvidia-smi not found"
# model downloads go to whichever of here, /workspace and ~ has the most free space
BIG=""; BIGFREE=0
for d in "$(pwd)" /workspace "$HOME"; do
  [ -d "$d" ] && [ -w "$d" ] || continue
  f=$(df -Pk "$d" | awk 'NR==2{print $4}')
  if [ "$f" -gt "$BIGFREE" ]; then BIG="$d"; BIGFREE="$f"; fi
done
export HF_HOME="${HF_HOME:-$BIG/.qconf-hf}"
echo "free here: $(df -Ph . | awk 'NR==2{print $4}'); model cache $HF_HOME ($((BIGFREE / 1048576)) GB free)"
[ "$BIGFREE" -lt 52428800 ] && echo "WARNING: under 50 GB free for the models; two models need about 30 GB"

sync_results() {
  [ -n "${GH_TOKEN:-}" ] || return 0
  if [ ! -d "$SYNC/.git" ]; then
    mkdir -p "$SYNC" && git -C "$SYNC" init -q
    git -C "$SYNC" remote add origin \
      "https://x-access-token:${GH_TOKEN}@github.com/RenaissancePhilanthropy/enghub-ai-research.git"
    git -C "$SYNC" config user.name "Mei Chen"
    git -C "$SYNC" config user.email "meichen.mlc@gmail.com"
    if git -C "$SYNC" fetch -q --depth 1 origin "$BRANCH" 2>/dev/null; then
      git -C "$SYNC" checkout -q -B "$BRANCH" FETCH_HEAD
    else
      git -C "$SYNC" checkout -q --orphan "$BRANCH"
    fi
  fi
  mkdir -p "$SYNC/runs"
  (cd runs && tar --exclude='*.npz' --exclude='*.tmp' -cf - .) | tar -C "$SYNC/runs" -xf -
  nvidia-smi > "$SYNC/runs/nvidia-smi.txt" 2>&1 || true
  git -C "$SYNC" add -A
  git -C "$SYNC" commit -q -m "runs: snapshot $(date -u +%Y-%m-%dT%H:%MZ)" >/dev/null 2>&1 || return 0
  git -C "$SYNC" push -q origin "$BRANCH" >/dev/null 2>&1 || echo "sync: push failed (check GH_TOKEN)"
}

# light copy of the results (no activation shards) in one file, refreshed every five minutes, for
# downloading from the Jupyter file browser when there is no GitHub token
pack_results() {
  (cd runs && tar --exclude='*.npz' --exclude='*.tmp' -czf ../runs_light.tar.gz.tmp . ) \
    && mv runs_light.tar.gz.tmp runs_light.tar.gz
}
( while true; do sleep 300; pack_results; sync_results; done ) &
LOOP=$!
trap 'kill $LOOP 2>/dev/null' EXIT
[ -n "${GH_TOKEN:-}" ] || echo "GH_TOKEN not set: results stay here (runs/, and runs_light.tar.gz every 5 minutes)"

# 1. Python environment
SETUP_ONLY=1 bash run_all.sh || { echo "setup failed"; sync_results; exit 1; }
PY=.venv/bin/python
if ! $PY -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)'; then
  echo "torch $($PY -c 'import torch; print(torch.__version__, torch.version.cuda)') cannot see the GPU;"
  echo "reinstalling torch built for CUDA 12.8 (driver 570 or newer; also needed for Blackwell cards)"
  $PY -m pip install -q --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
fi
$PY -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))' \
  || { echo "no usable GPU; stopping"; sync_results; exit 1; }

# 2. Fast kernels for Qwen3.5's linear-attention layers (optional; removed again if they break the smoke test)
FIRST="${MODELS%% *}"
if [ ! -f .venv/.fla_checked ]; then
  $PY -m pip install -q flash-linear-attention && echo "installed flash-linear-attention" \
    || echo "flash-linear-attention not installed; using the slower reference kernels"
  if ! $PY -m qconf.smoke --model "$FIRST" --out runs/_kernel_check --batch 8; then
    echo "smoke test failed with flash-linear-attention; removing it and retrying"
    $PY -m pip uninstall -q -y flash-linear-attention fla-core
    $PY -m qconf.smoke --model "$FIRST" --out runs/_kernel_check --batch 8 \
      || { echo "smoke test failed without it too; stopping"; sync_results; exit 1; }
  fi
  touch .venv/.fla_checked
fi
sync_results

# 3. The experiment, one model after another
for M in $MODELS; do
  echo "=== $M start $(date -u +%FT%TZ)"
  MODEL="$M" bash run_all.sh || echo "=== $M FAILED (see runs/$(echo "$M" | tr '/' '_')/log.txt)"
  echo "=== $M end $(date -u +%FT%TZ)"
  pack_results
  sync_results
done
echo "=== all done $(date -u +%FT%TZ)"
pack_results
sync_results
