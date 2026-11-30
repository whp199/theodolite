#!/usr/bin/env python3
"""Draw fresh disjoint faces per layer for `in_use_4c_trial`: 64 each at L2, L10 (r=0.3), L14, L20, L26, L29.

Strictly excludes every (layer, neuron) pair previously sampled in:
  - experiments/results/pattern_tests_pilot/patterns.json
  - experiments/results/in_use_kill_pilots/probe1_in_use_causal.json
  - experiments/results/in_use_kill_pilots/probe3_local_pattern.json
  - experiments/results/in_use_pattern_trial/prereg/faces_L{2,14,20}.txt
  - experiments/results/lower_layer_pattern_pilot/L{2,14,20,26,29}_pilot.json
  - experiments/results/lower_layer_polish_pilot/L{10,20,26,29}_polish.json

Verifies every drawn face satisfies `select_doc_events_multi(n_fit=8, n_test=12, n_behind=3)` cleanly.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend import atlas_index as ai  # noqa: E402
from scripts.in_use_4c_trial import layer_config  # noqa: E402
from scripts.in_use_common import (  # noqa: E402
    collect_face_events,
    layer_face_counts_vectorized,
    load_passages_and_doc_halves,
)
from scripts.lower_layer_pattern_pilot import select_doc_events_multi  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent


def load_all_prior_exclusions() -> Set[Tuple[int, int]]:
    excl: Set[Tuple[int, int]] = set()
    p_pat = REPO_ROOT / "experiments/results/pattern_tests_pilot/patterns.json"
    if p_pat.is_file():
        for v in json.loads(p_pat.read_text(encoding="utf-8")).get("faces", {}).values():
            excl.add((int(v["layer"]), int(v["n"])))
    p1 = REPO_ROOT / "experiments/results/in_use_kill_pilots/probe1_in_use_causal.json"
    if p1.is_file():
        for lk, vals in (json.loads(p1.read_text(encoding="utf-8")).get("neuron_ids") or {}).items():
            for tag in vals:
                m = re.match(r"^n(\d+)[pm]$", str(tag))
                if m:
                    excl.add((int(lk), int(m.group(1))))
    p3 = REPO_ROOT / "experiments/results/in_use_kill_pilots/probe3_local_pattern.json"
    if p3.is_file():
        for grp in ("group_a", "group_b"):
            for tag in (json.loads(p3.read_text(encoding="utf-8")).get("neuron_ids") or {}).get(grp, []):
                m = re.match(r"^L(\d+)-n(\d+)[pm]$", str(tag))
                if m:
                    excl.add((int(m.group(1)), int(m.group(2))))
    for l_prev in (2, 14, 20):
        fp = REPO_ROOT / f"experiments/results/in_use_pattern_trial/prereg/faces_L{l_prev}.txt"
        if fp.is_file():
            for line in fp.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    excl.add((l_prev, int(line.split(",")[0])))
    for l_p in (2, 14, 20, 26, 29):
        fp = REPO_ROOT / f"experiments/results/lower_layer_pattern_pilot/L{l_p}_pilot.json"
        if fp.is_file():
            for fk in json.loads(fp.read_text(encoding="utf-8")).get("face_keys", []):
                m = re.match(r"^L(\d+)-n(\d+)[pm]$", str(fk))
                if m:
                    excl.add((int(m.group(1)), int(m.group(2))))
    for l_p in (10, 20, 26, 29):
        fp = REPO_ROOT / f"experiments/results/lower_layer_polish_pilot/L{l_p}_polish.json"
        if fp.is_file():
            for fk in json.loads(fp.read_text(encoding="utf-8")).get("face_keys", []):
                m = re.match(r"^L(\d+)-n(\d+)[pm]$", str(fk))
                if m:
                    excl.add((int(m.group(1)), int(m.group(2))))
    return excl


def main() -> None:
    loaded = load_passages_and_doc_halves(ai.atlas_dir())
    P, act_scale = loaded["P"], loaded["act_scale"]
    windows, doc_id, half_id = loaded["windows"], loaded["doc_id"], loaded["half_id"]
    pure_h0, pure_h1 = loaded["pure_h0_mask"], loaded["pure_h1_mask"]
    bos_id, eos_id = loaded["bos_id"], loaded["eos_id"]
    excl = load_all_prior_exclusions()
    print(f"Excluding {len(excl)} previously sampled (layer, neuron) pairs.", flush=True)

    targets = [(2, 64), (10, 64), (14, 64), (20, 64), (26, 64), (29, 64)]
    for l, n_want in targets:
        cfg = layer_config(l)
        min_rel, drop_k = cfg["min_rel"], cfg["drop_k"]
        cnt = layer_face_counts_vectorized(
            P, windows, act_scale, half_id, pure_h0, pure_h1, l,
            eos_id=eos_id, bos_id=bos_id, min_rel=min_rel,
        )
        N_ff = int(cnt["pos_doc0"].shape[0])
        cands = []
        for n in range(N_ff):
            if (l, n) in excl:
                continue
            opts = []
            for fc in ("pos", "neg"):
                if int(cnt[f"{fc}_doc0"][n]) >= 4 and int(cnt[f"{fc}_doc1"][n]) >= 8:
                    tot = int(cnt[f"{fc}_pure0"][n]) + int(cnt[f"{fc}_pure1"][n])
                    ext = float(abs(act_scale[fc][l, n]))
                    opts.append((tot, int(cnt[f"{fc}_doc1"][n]), ext, 1 if fc == "pos" else 0, fc))
            if opts:
                opts.sort(reverse=True)
                cands.append((n, opts[0][4]))

        seed = 202611300400 + l
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(cands))
        drawn = []
        for idx in perm:
            n, fc = cands[int(idx)]
            ev = collect_face_events(
                P, windows, act_scale, pure_h0, pure_h1, doc_id, half_id, l, n, fc,
                eos_id=eos_id, bos_id=bos_id, min_rel=min_rel,
            )
            sel = select_doc_events_multi(
                ev, n_fit=8, n_test=12, n_behind=3, min_behind_at=max(24, drop_k + 16)
            )
            if sel is None:
                continue
            drawn.append((n, fc))
            if len(drawn) >= n_want:
                break
        drawn.sort()
        assert len(drawn) == n_want, f"L{l}: got only {len(drawn)}/{n_want}"
        # Double-check zero overlap with exclusions
        overlap = {(l, n) for n, _ in drawn} & excl
        assert not overlap, f"L{l}: overlap detected: {overlap}"
        out_p = OUT_DIR / f"faces_L{l}.txt"
        out_p.write_text("\n".join(f"{n},{fc}" for n, fc in drawn) + "\n", encoding="utf-8")
        print(f"L{l:02d} (min_rel={min_rel}): pool={len(cands):5d} drew={n_want} seed={seed} -> {out_p.name}", flush=True)


if __name__ == "__main__":
    main()
