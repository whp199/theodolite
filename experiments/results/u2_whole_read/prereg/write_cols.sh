#!/usr/bin/env bash
# Registered on 29 November 2026 (RULES.md).
# A layer's columns controls, written alone on the home card, for a layer the home card's bits wrote (RULES.md, "Which
# card writes the controls"). 2,048 controls from a seed no run has used (23), with the kit's own command and code: a
# clean worktree at census-kit-8, the commit every kit 8 layer was written at. About 2 h 45 min a layer on the 5090
# with nothing else on it (the trials' 1,024 controls alone took 79 to 87 minutes).
#
#     KIT=<a clean worktree at census-kit-8> LAYERS="59" bash write_cols.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIT="${KIT:?a clean worktree at census-kit-8 (git worktree add <dir> census-kit-8)}"
ATLAS="${THEODOLITE_ATLAS_DIR:-/home/eric/bin/ai/theodolite2/atlas_data}"
D="$ATLAS/census/trials/u2_whole"
PY="${PY:-/home/eric/bin/ai/theodolite2/.venv/bin/python} -I"
export THEODOLITE_ATLAS_DIR="$ATLAS" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
LAYERS=${LAYERS:?give LAYERS}

(cd "$HERE" && sha256sum -c --quiet SHA256SUMS)
[ "$(git -C "$KIT" rev-parse HEAD)" = "$(git -C "$KIT" rev-parse 'census-kit-8^{commit}')" ] || { echo "$KIT is not at census-kit-8"; exit 3; }
[ -z "$(git -C "$KIT" status --porcelain --untracked-files=no)" ] || { echo "$KIT is not a clean checkout"; exit 3; }
mkdir -p "$D"

done_run() {
  $PY -c 'import json, sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; from backend import census as cz
p = Path(sys.argv[2]); n = sum(1 for _ in cz.read_rows(p, tolerate_tail=True))
sys.exit(0 if n == json.loads(cz.meta_path_of(p).read_text())["jobs"]["n"] else 1)' "$KIT" "$D/$1.jsonl" 2>/dev/null
}

for L in $LAYERS; do
  case " 55 56 57 58 59 " in *" $L "*) ;; *) echo "layer $L is not one of 55 to 59"; exit 2 ;; esac
  RUN_M="$ATLAS/census/runs/L$L-match_things"
  [ -f "$RUN_M.jsonl" ] || { echo "no accepted run of layer $L at $RUN_M.jsonl"; exit 2; }
  # the card that wrote the layer: a volunteer's run says so in its provenance; the home card's own run has none
  bits=home
  [ -f "$RUN_M.provenance.json" ] && bits=$($PY -c 'import json, sys; print(json.load(open(sys.argv[1])).get("bits"))' "$RUN_M.provenance.json")
  [ "$bits" = home ] || { echo "layer $L was written on another card class (bits=$bits): its columns controls are written on that card, not here (RULES.md)"; exit 4; }
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
  [ "${free:-0}" -ge 23900 ] || { echo "only ${free:-0} MiB free; need >= 23,900 MiB"; exit 5; }
  RUN_C="L${L}-match_things-whole-cols"
  if ! done_run "$RUN_C"; then
    [ -e "$D/$RUN_C.jsonl" ] || date -u +%s > "$D/$RUN_C.t0"
    $PY "$KIT/scripts/census_run.py" --layer "$L" --design match_things \
      --neurons none --random-controls 2048 \
      --control-kind columns --seed 23 --batch 64 --max-new 48 \
      --unpacker compiled --out-dir "$D" --run "$RUN_C" --no-rank 2>&1 | tee -i -a "$D/$RUN_C.log"
    done_run "$RUN_C" || exit 6
    date -u +%s > "$D/$RUN_C.t1"
  fi
done
