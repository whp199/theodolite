#!/usr/bin/env bash
set -euo pipefail
REPO="/home/eric/bin/ai/theodolite2"
P="$REPO/experiments/results/in_use_4c_trial/prereg"
PY="$REPO/.venv/bin/python -I"

export TRITON_CACHE_DIR=/tmp/triton_cache
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

(cd "$P" && sha256sum -c --quiet SHA256SUMS)
(cd "$REPO" && sha256sum -c --quiet "$P/CODE_SHA256SUMS")

free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
[ "${free:-0}" -ge 23500 ] || { echo "Need >=23,500 MiB free GPU VRAM; got ${free:-0}"; exit 5; }

$PY "$REPO/scripts/in_use_4c_trial.py" \
  --prereg-dir "$P" \
  --layers "2,10,14,20,26,29" \
  --out-dir "$REPO/atlas_data/census/trials/in_use_4c" \
  --results-dir "$REPO/experiments/results/in_use_4c_trial" \
  --gen-batch 8 \
  --prefill-batch 12
