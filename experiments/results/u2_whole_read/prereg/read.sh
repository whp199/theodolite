#!/usr/bin/env bash
# Registered on 29 November 2026 (RULES.md).
# Reads a whole layer once: the layer's accepted run (its neurons and 2,048 isotropic controls) beside its columns
# controls written alone (write_cols.sh, or the same command on the card that wrote the layer). On the CPU at nice 15,
# but for a minute or two on the card, where the controls' own ten words are read through the weights: stop the :8765
# server first. From a clean checkout holding this folder; a layer with a verdict here is not read again.
#
#     LAYERS="59" bash read.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
R="$REPO/experiments/results/u2_whole_read"
PY="${PY:-/home/eric/bin/ai/theodolite2/.venv/bin/python}"
export THEODOLITE_ATLAS_DIR="${THEODOLITE_ATLAS_DIR:-/home/eric/bin/ai/theodolite2/atlas_data}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
LAYERS=${LAYERS:?give LAYERS}

(cd "$HERE" && sha256sum -c --quiet SHA256SUMS)
(cd "$REPO" && sha256sum -c --quiet "$HERE/CODE_SHA256SUMS")

for L in $LAYERS; do
  [ -e "$R/L${L}_verdict.json" ] && { echo "L$L: already read"; continue; }
  # the hash seed fixed, so the verdict can be made again exactly (python -I would ignore it: -P -s and a bare
  # environment stand in for it)
  env -u PYTHONPATH -u PYTHONHOME -u PYTHONSTARTUP PYTHONHASHSEED=0 nice -n 15 "$PY" -P -s \
    "$REPO/scripts/u2_whole_read.py" --layer "$L" --prereg-dir "$HERE" --out-dir "$R" 2>&1 | tee "$R/L${L}_read.log"
done
