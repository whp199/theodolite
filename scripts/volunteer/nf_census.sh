#!/usr/bin/env bash
# Volunteer CLI for the Lower-Layer Input-Side Natural-Firing Census (`natural_firing_4c`, L0–L29).
# Cleanly separated from `scripts/volunteer/census.sh` (which owns the L30–L59 Output-Side Push census).
# Reuses the same `~/theodolite-census` venv and pinned Gemma-4-31B-it-qat-w4a16-ct checkpoint if already set up!
#
#     scripts/volunteer/nf_census.sh check             # check GPU, free VRAM (>=24 GB), CUDA 13+, disk, tools
#     scripts/volunteer/nf_census.sh reserve 20        # reserve open lower layer L20, prints CENSUS-NF RESERVE line
#     scripts/volunteer/nf_census.sh setup             # reuse/build venv & checkpoint + verify corpus index files
#     scripts/volunteer/nf_census.sh canary 20         # run plan + scan + shard 0 canary (first 64 faces)
#     scripts/volunteer/nf_census.sh run 20            # run/resume full layer (plan, scan, shards, nulls, audit)
#     scripts/volunteer/nf_census.sh status 20         # progress across shards/nulls/audit + CENSUS-NF PROGRESS line
#     scripts/volunteer/nf_census.sh pack 20           # privacy-check & pack (<5 MB bundle) + CENSUS-NF DONE line
#     scripts/volunteer/nf_census.sh release 20        # give layer back (prints CENSUS-NF RELEASE line)
set -euo pipefail
PROG=nf_census.sh
# shellcheck source=scripts/pod/common.sh
. "$(dirname "${BASH_SOURCE[0]}")/../pod/common.sh"

usage() {
    help_text "${BASH_SOURCE[0]}"
    cat <<'EOF'

Options (before or after the command):
  --root DIR          root folder (default $THEODOLITE_POD_ROOT, else ~/theodolite-census)
  --name NAME         reserve: display name on board (letters, digits, . _ -; default anon)
  --shard-start N     run: optional starting shard index (default 0)
  --shard-end N       run: optional exclusive ending shard index (default -1 = all)
  -h, --help          show this help
EOF
}

ROOT="" NAME=anon CMD="" LAYER="" SHARD_START=0 SHARD_END=-1
while [ $# -gt 0 ]; do
    case "$1" in
        --root) [ $# -ge 2 ] || die "--root needs a folder"; ROOT=$2; shift 2 ;;
        --name) [ $# -ge 2 ] || die "--name needs a name"; NAME=$2; shift 2 ;;
        --shard-start) [ $# -ge 2 ] || die "--shard-start needs an integer"; SHARD_START=$2; shift 2 ;;
        --shard-end) [ $# -ge 2 ] || die "--shard-end needs an integer"; SHARD_END=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        -*) die "unknown option $1 (see --help)" ;;
        *)
            if [ -z "$CMD" ]; then CMD=$1
            elif [ -z "$LAYER" ]; then LAYER=$1
            else die "unexpected argument $1 (see --help)"
            fi
            shift ;;
    esac
done
[ -n "$CMD" ] || { usage; exit 2; }
case "$NAME" in *[!A-Za-z0-9._-]*|"") die "--name is letters, digits, '.', '_' and '-' only" ;; esac
[ ${#NAME} -le 24 ] || die "--name is 24 characters at most"

# shellcheck source=volunteers/nf_kit.env
. "${THEODOLITE_NF_KIT_FILE:-$REPO/volunteers/nf_kit.env}"

if [ -z "$ROOT" ]; then
    ROOT=${THEODOLITE_POD_ROOT:-$HOME/theodolite-census}
fi
DRY=0
resolve_root
CLAIMS=$ROOT/nf_claims
mkdir -p "$CLAIMS" "$ROOT/outbox"

need_layer() {
    [ -n "$LAYER" ] || die "$CMD needs a layer 0..29: nf_census.sh $CMD <layer>"
    LAYER=${LAYER#L}
    case " $NF_LAYERS " in
        *" $LAYER "*) ;;
        *) die "kit $NF_KIT accepts layers $NF_LAYERS (0..29), not $LAYER" ;;
    esac
    CLAIM=$CLAIMS/L$LAYER.claim
    RUN_DIR=${THEODOLITE_ATLAS_DIR:-$ROOT/atlas_data}/census/natural_firing/L$LAYER
}

claim_field() {
    [ -f "$CLAIM" ] || { printf ''; return; }
    sed -n "s/^$1=//p" "$CLAIM" | head -1
}

card_name() {
    local i=${CUDA_VISIBLE_DEVICES:-0}
    i=${i%%,*}
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits -i "$i" 2>/dev/null \
        | head -1 | awk -F', *' '{ gsub(/"/, "", $1); printf "%s %d GB", $1, ($2 + 512) / 1024 }'
}

nf_board_state() {
    [ -n "${NF_BOARD_JSON_URL:-}" ] || return 0
    command -v python3 >/dev/null || return 0
    local json
    json=$(curl -fsL --max-time 15 "${THEODOLITE_NF_BOARD_JSON:-$NF_BOARD_JSON_URL}" 2>/dev/null) || return 0
    printf '%s' "$json" | python3 -c '
import json, sys
try:
    b = json.load(sys.stdin)
    layer = int(sys.argv[1])
    st = (b.get("layers") or {}).get(str(layer), {}).get("state") or "not on board"
    live = [c for c in b.get("claims") or [] if c.get("layer") == layer and c.get("state") in ("reserved", "running", "submitted", "checking")]
    if str(b.get("kit")) != sys.argv[2]:
        print("another kit")
    elif st == "open" and live:
        print("held " + str(live[0].get("code") or "")[:8])
    else:
        print(st)
except Exception:
    pass' "$LAYER" "$NF_KIT" 2>/dev/null || true
}

cmd_check() {
    local bad=0
    no() { say "no: $*"; bad=1; }
    ok() { say "ok: $*"; }
    if ! command -v nvidia-smi >/dev/null; then
        no "no nvidia-smi found"
    else
        local i=${CUDA_VISIBLE_DEVICES:-0} name mem free cuda
        i=${i%%,*}
        name=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$i" 2>/dev/null | head -1)
        mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$i" 2>/dev/null | head -1 | tr -d ' ')
        free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$i" 2>/dev/null | head -1 | tr -d ' ')
        cuda=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)
        [ -n "$mem" ] && [ "$mem" -ge "$NF_MIN_VRAM_MIB" ] && ok "card $i: $name ($mem MiB)" || no "card $i needs >= $NF_MIN_VRAM_MIB MiB"
        [ -n "$free" ] && [ "$free" -ge "$NF_MIN_FREE_VRAM_MIB" ] && ok "card $i: $free MiB free" || no "card $i needs >= $NF_MIN_FREE_VRAM_MIB MiB free (peak ~23.1 GiB)"
        if [ -n "$cuda" ] && [ "$(printf '%s\n%s\n' "$NF_MIN_CUDA" "$cuda" | sort -V | head -1)" = "$NF_MIN_CUDA" ]; then
            ok "CUDA $cuda"
        else
            no "CUDA ${cuda:-?} < $NF_MIN_CUDA"
        fi
    fi
    local have
    have=$(df -Pk "$ROOT" 2>/dev/null | awk 'NR == 2 { printf "%d", $4 / 1048576 }')
    [ -n "$have" ] && [ "$have" -ge "$NF_MIN_DISK_GB" ] && ok "$have GB free under $ROOT" || no "$have GB free < $NF_MIN_DISK_GB GB"
    local t miss=()
    for t in git curl flock sha256sum tar zstd; do command -v "$t" >/dev/null || miss+=("$t"); done
    [ ${#miss[@]} -eq 0 ] && ok "tools present" || no "missing tools: ${miss[*]}"
    [ "$bad" = 0 ] && say "ready for lower-layer natural-firing census ($NF_KIT): nf_census.sh reserve <layer>" || return 1
}

cmd_reserve() {
    need_layer
    chmod 700 "$CLAIMS"
    local st
    st=$(nf_board_state)
    case "$st" in
        open) ;;
        "") say "warning: could not read lower-layer board; verify L$LAYER is OPEN before running" ;;
        "another kit") die "board is not on kit $NF_KIT; git fetch --tags and checkout $NF_KIT_TAG" ;;
        "held "*) [ -f "$CLAIM" ] && [ "$(claim_field code)" = "${st#held }" ] \
            || die "layer $LAYER is held by ${st#held }; pick an OPEN layer" ;;
        *) die "layer $LAYER is not open on the lower-layer board ($st)" ;;
    esac
    if [ ! -f "$CLAIM" ] || [ -n "$(claim_field released)" ]; then
        local secret code
        secret=$(od -An -tx1 -N16 /dev/urandom | tr -d ' \n')
        code=$(printf '%s' "$secret" | sha256sum | cut -c1-8)
        ( umask 077
          printf 'secret=%s\ncode=%s\nlayer=%s\nname=%s\ncard=%s\nkit=%s\nat=%s\n' \
            "$secret" "$code" "$LAYER" "$NAME" "$(card_name)" "$NF_KIT" "$(stamp)" >"$CLAIM.tmp"
          mv "$CLAIM.tmp" "$CLAIM" )
        say "claim saved to $CLAIM (keep the secret private until packing)"
    fi
    printf '\nCENSUS-NF RESERVE L%s claim=%s card="%s" name=%s kit=%s\n\n' \
        "$LAYER" "$(claim_field code)" "$(claim_field card)" "$(claim_field name)" "$NF_KIT"
}

cmd_setup() {
    say "reusing/building shared Theodolite venv & pinned Gemma-4-31B-it-qat-w4a16-ct checkpoint under $ROOT"
    "$REPO/scripts/volunteer/census.sh" --root "$ROOT" setup
    local idx=$ROOT/atlas_data/index
    if [ -f "$idx/passages.d/windows.npy" ] && [ -f "$idx/vocab.json" ]; then
        if [ -n "${NF_WINDOWS_SHA256:-}" ] && [ "$(sha256sum "$idx/passages.d/windows.npy" | cut -d' ' -f1)" != "$NF_WINDOWS_SHA256" ]; then
            die "windows.npy sha256 mismatch (expected $NF_WINDOWS_SHA256)"
        fi
        if [ -n "${NF_VOCAB_SHA256:-}" ] && [ "$(sha256sum "$idx/vocab.json" | cut -d' ' -f1)" != "$NF_VOCAB_SHA256" ]; then
            die "vocab.json sha256 mismatch (expected $NF_VOCAB_SHA256)"
        fi
        say "ok: corpus index present and SHA-256 verified ($idx/passages.d and vocab.json)"
    else
        say "note: place passages.d/ (659 MB) and vocab.json (3 MB) under $idx (see VOLUNTEERS_LOWER.md)"
    fi
}

cmd_canary() {
    need_layer
    load_env
    pod_python
    hold_card
    cd "$REPO"
    say "running plan + vectorized scan + shard 0 canary for L$LAYER"
    scrubbed "$PY" -I scripts/lower_census_run.py --layer "$LAYER" --phase plan --out-dir "$RUN_DIR"
    scrubbed "$PY" -I scripts/lower_census_run.py --layer "$LAYER" --phase scan --out-dir "$RUN_DIR"
    scrubbed "$PY" -I scripts/lower_census_run.py --layer "$LAYER" --phase shards --shard-start 0 --shard-end 1 --out-dir "$RUN_DIR"
    say "canary complete -> $RUN_DIR/shards/shard_000.meta.json"
}

cmd_run() {
    need_layer
    load_env
    pod_python
    hold_card
    cd "$REPO"
    say "running/resuming natural_firing_4c on L$LAYER (out=$RUN_DIR)"
    if [ "$SHARD_END" -ge 0 ] || [ "$SHARD_START" -gt 0 ]; then
        scrubbed "$PY" -I scripts/lower_census_run.py --layer "$LAYER" --phase shards \
            --shard-start "$SHARD_START" --shard-end "$SHARD_END" --out-dir "$RUN_DIR"
    else
        scrubbed "$PY" -I scripts/lower_census_run.py --layer "$LAYER" --phase all --out-dir "$RUN_DIR"
    fi
    printf '\nCENSUS-NF START L%s claim=%s card="%s"\n\n' "$LAYER" "$(claim_field code)" "$(card_name)"
}

cmd_status() {
    need_layer
    load_env
    pod_python
    "$PY" - "$RUN_DIR" "$LAYER" "$(claim_field code)" <<'PYEOF'
import json, sys
from pathlib import Path

d, layer, code = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
plan_p = d / "plan.json"
if not plan_p.is_file():
    print(f"L{layer}: not started ({d})")
    raise SystemExit(0)
plan = json.loads(plan_p.read_text(encoding="utf-8"))
n_sh = int(plan["n_shards"])
done_sh = sum(1 for s in range(n_sh) if (d / "shards" / f"shard_{s:03d}.jsonl").is_file())
scan_ok = (d / "quiets.json").is_file()
nulls_ok = (d / "nulls.jsonl").is_file()
audit_ok = (d / "audit.json").is_file()
pct = int(round(100.0 * (done_sh + int(nulls_ok) + int(audit_ok)) / max(n_sh + 2, 1)))
print(f"L{layer}: scan={'ok' if scan_ok else 'pending'} shards={done_sh}/{n_sh} nulls={'ok' if nulls_ok else 'pending'} audit={'ok' if audit_ok else 'pending'} ({pct}%)")
if done_sh == n_sh and nulls_ok and audit_ok:
    print(f"complete! next: nf_census.sh pack {layer}")
print(f"\nCENSUS-NF PROGRESS L{layer} claim={code or '?'} done={pct}%\n")
PYEOF
}

cmd_pack() {
    need_layer
    load_env
    pod_python
    [ -f "$CLAIM" ] || die "no claim file at $CLAIM (run nf_census.sh reserve $LAYER first)"
    cd "$REPO"
    scrubbed "$PY" -I scripts/nf_intake.py pack --layer "$LAYER" --run-dir "$RUN_DIR" --claim "$CLAIM" --out "$ROOT/outbox"
}

cmd_release() {
    need_layer
    [ -f "$CLAIM" ] || die "no claim file at $CLAIM"
    [ -n "$(claim_field released)" ] || printf 'released=%s\n' "$(stamp)" >>"$CLAIM"
    printf '\nCENSUS-NF RELEASE L%s claim=%s secret=%s\n\n' "$LAYER" "$(claim_field code)" "$(claim_field secret)"
}

case "$CMD" in
    check) cmd_check ;;
    reserve) cmd_reserve ;;
    setup) cmd_setup ;;
    canary) cmd_canary ;;
    run) cmd_run ;;
    status) cmd_status ;;
    pack) cmd_pack ;;
    release) cmd_release ;;
    *) die "unknown command $CMD (check, reserve, setup, canary, run, status, pack, release)" ;;
esac
