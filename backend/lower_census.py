"""Lower-Layer Input-Side Natural-Firing Census Engine (`natural_firing_4c`, L0–L29).

Cleanly separated from `backend/census.py` and `backend/census_volunteer.py` (which own
the L30–L59 Output-Side Push census). Stores all state under `atlas_data/census/natural_firing/`
and never persists raw corpus text (`assert_no_forbidden_keys` enforced before every write).

Five resumable phases:
  0. `plan`:   CPU. Enumerates all `doc_4_8` eligible neurons of layer `l`, splits into
               fixed-size volunteer-compatible shards (default 512 faces/shard), and draws
               deterministic `2,048`-face deranged-null and `128`-face causality-audit subsets.
  1. `scan`:   GPU (~2-5 min for ALL 21,504 neurons). Vectorized window-grouped single-pass
               `_StopAfterLayer(l)` scan over `doc_h0` and `doc_h1` windows, verifying up to 3
               distinct-window `<0.25x` quiet near-misses per slot and writing integer coords.
  2. `shards`: GPU (resumable per shard, ~15-20 min/shard on RTX 5090). Authors locked
               `A1_clean@ctx` patterns (`thinking=False`) and scores 4-choice `a/b/c/d` blind
               near-miss judging on unseen `doc_h1` items. Emits `canary_sha256` on shard 0.
  3. `nulls`:  GPU (~30-45 min). Scores `2,048` deranged same-layer calibration nulls across
               the whole layer's authored patterns to estimate `p0_emp`, `othQ05`, and 2,048-
               control empirical FDP (`accFDP` & `margin_fdp`).
  4. `audit`:  GPU (~10-45 min). Runs locked regime-matched counterfactual causality
               (`behind_3ctx` on L0-L22, `written_long` 3+3 on L23-L29, K=3 other-face nulls)
               on the `128`-face audit sample.
  5. `read`:   CPU (~3 s). Aggregates all shards, nulls, and causality audit into
               `L<L>_whole_summary.json` (including cross-check against `in_use_4c_trial` faces)
               and `L<L>_named.jsonl`.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from backend import atlas as at_mod
from backend import atlas_index as ai
from backend import atlas_ops as ao
from backend import gap_provenance as gp
from backend import input_census as ic
from backend import pattern_tests as pt
from backend import w4a16_fast
from backend.causal_check import language_model, model_device, pad_right
from backend.gap_stats import mannwhitney_greater, wilcoxon_greater
from backend.runtime_factory import make_runtime, weights_card
from scripts.in_use_4c_trial import (
    WRITTEN_LONG_3X3_SYSTEM,
    _written_long_3x3_prompt,
    assert_no_forbidden_keys,
    check_git_provenance,
    layer_config,
    load_face_list,
    sha256_file,
)
from scripts.in_use_common import layer_face_counts_vectorized, load_passages_and_doc_halves
from scripts.in_use_context_cpu_probe import _special_token_ids
from scripts.in_use_pattern_pilot import (
    _StopAfterLayer,
    _read_multi_neurons_to_layer,
    _snippet_span_text,
    _snippet_text,
    _window_ids,
)
from scripts.in_use_pattern_trial import _bh_pvals, k3_derangement_offsets
from scripts.lower_layer_pattern_pilot import (
    BEHIND_ONE_CTX_SYSTEM,
    FOUR_CHOICE_STRICT_SYSTEM,
    _behind_one_prompt,
    _four_choice_strict_prompt,
    _parse_tagged_items,
    binom_tail_p,
    build_half_token_index,
    generate_batch_clean,
    margin_for_truth,
    score_choice_prefills,
    select_doc_events_multi,
    summarize_counterfactuals,
)
from scripts.lower_layer_polish_pilot import (
    AUTHOR_CLEAN_CONTRASTIVE_SYSTEM,
    _clean_contrastive_prompt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACK_NAME = "natural_firing_4c"
KIT_VERSION = "nf-2"
DEFAULT_JUDGE_PREFIX = "Answer:"
MATCH_NAMES = ("phrase", "before", "after", "token", pt.ANYWHERE)


def _encode_four_choice(rt: Any, pmt: str, judge_prefix: str = "") -> List[int]:
    """Encode a 4-choice blind judging prompt, optionally appending a fixed assistant prefix (e.g. 'Answer:')."""
    base = rt.compose_prompt(pmt, system=FOUR_CHOICE_STRICT_SYSTEM, chat=True, thinking=False)
    ids = list(rt.tokenize_prompt(base))
    if judge_prefix:
        ids.extend(int(x) for x in rt.tokenizer.encode(judge_prefix, add_special_tokens=False))
    return ids


# --------------------------------------------------------------------------- fast RAM-cached face event collection

def _preload_layer_passages(P: Dict[str, Any], act_scale: Any, layer: int) -> Dict[str, Any]:
    """Copy layer `l` passage tables from memmap into RAM once (~2 MB) for sub-second planning."""
    buf: Dict[str, Any] = {}
    for fc in ("pos", "neg"):
        buf[f"{fc}_ext"] = np.abs(np.asarray(act_scale[fc][layer], dtype=np.float32))
        buf[f"{fc}_win"] = np.asarray(P[f"{fc}_win"][layer], dtype=np.int32)
        buf[f"{fc}_at"] = np.asarray(P[f"{fc}_at"][layer], dtype=np.int32)
        buf[f"{fc}_act"] = np.asarray(P[f"{fc}_act"][layer], dtype=np.float32)
        if f"{fc}_smp_win" in P:
            buf[f"{fc}_smp_win"] = np.asarray(P[f"{fc}_smp_win"][layer], dtype=np.int32)
            buf[f"{fc}_smp_at"] = np.asarray(P[f"{fc}_smp_at"][layer], dtype=np.int32)
            buf[f"{fc}_smp_act"] = np.asarray(P[f"{fc}_smp_act"][layer], dtype=np.float32)
    return buf


def _collect_face_events_fast(
    lbuf: Dict[str, Any],
    windows: np.ndarray,
    pure_h0_mask: np.ndarray,
    pure_h1_mask: np.ndarray,
    doc_id: np.ndarray,
    half_id: np.ndarray,
    n: int,
    face: str,
    *,
    eos_id: int = 1,
    bos_id: int = 2,
    min_rel: float = 0.5,
    min_extreme: float = 0.1,
) -> Dict[str, Any]:
    sgn = 1.0 if face == "pos" else -1.0
    ext = float(lbuf[f"{face}_ext"][n])
    if ext < float(min_extreme):
        return {"extreme": ext, "pure_h0": [], "pure_h1": [], "doc_h0": [], "doc_h1": [], "own_windows": set()}
    W_tot, seq_len = windows.shape
    raw = list(zip(lbuf[f"{face}_win"][n].tolist(), lbuf[f"{face}_at"][n].tolist(), lbuf[f"{face}_act"][n].tolist()))
    if f"{face}_smp_win" in lbuf:
        smp = list(zip(lbuf[f"{face}_smp_win"][n].tolist(), lbuf[f"{face}_smp_at"][n].tolist(), lbuf[f"{face}_smp_act"][n].tolist()))
        smp.sort(key=lambda x: -(sgn * x[2]))
        raw.extend(smp)

    seen_win: Set[int] = set()
    own_windows: Set[int] = set()
    pure_h0: List[Dict[str, Any]] = []
    pure_h1: List[Dict[str, Any]] = []
    doc_h0: List[Dict[str, Any]] = []
    doc_h1: List[Dict[str, Any]] = []
    for wi, ai_, ac in raw:
        if 0 <= wi < W_tot:
            own_windows.add(wi)
        if wi in seen_win or not (0 <= wi < W_tot) or not (1 <= ai_ < seq_len):
            continue
        tok = int(windows[wi, ai_])
        if tok < 0 or tok in (int(eos_id), int(bos_id)):
            continue
        rel = (sgn * float(ac)) / max(ext, 1e-6)
        if rel < float(min_rel):
            continue
        seen_win.add(wi)
        did = int(doc_id[wi, ai_])
        ev = {"win": wi, "at": ai_, "rel": round(rel, 4), "doc_id": did}
        if bool(pure_h0_mask[wi]):
            pure_h0.append(ev)
        elif bool(pure_h1_mask[wi]):
            pure_h1.append(ev)
        if int(half_id[wi, ai_]) == 0:
            doc_h0.append(ev)
        else:
            doc_h1.append(ev)
    return {
        "extreme": round(ext, 5),
        "pure_h0": pure_h0,
        "pure_h1": pure_h1,
        "doc_h0": doc_h0,
        "doc_h1": doc_h1,
        "own_windows": own_windows,
    }


# --------------------------------------------------------------------------- Phase 0: Plan

def build_layer_plan(
    layer: int,
    out_dir: Path,
    *,
    shard_size: int = 512,
    n_null_faces: int = 2048,
    n_audit_faces: int = 128,
    max_faces: Optional[int] = None,
    loaded: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Phase 0 (CPU): Deterministically enumerate all eligible neurons & shard/calibration plan."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = out_dir / "plan.json"
    if plan_path.is_file():
        return json.loads(plan_path.read_text(encoding="utf-8"))

    t0 = time.time()
    cfg = layer_config(layer)
    min_rel, drop_k = cfg["min_rel"], cfg["drop_k"]
    if loaded is None:
        loaded = load_passages_and_doc_halves(ai.atlas_dir())
    P, act_scale, windows = loaded["P"], loaded["act_scale"], loaded["windows"]
    doc_id, half_id = loaded["doc_id"], loaded["half_id"]
    pure_h0_mask, pure_h1_mask = loaded["pure_h0_mask"], loaded["pure_h1_mask"]
    bos_id, eos_id = loaded["bos_id"], loaded["eos_id"]

    cnt = layer_face_counts_vectorized(
        P, windows, act_scale, half_id, pure_h0_mask, pure_h1_mask, layer,
        eos_id=eos_id, bos_id=bos_id, min_rel=min_rel,
    )
    N_ff = int(cnt["pos_doc0"].shape[0])
    lbuf = _preload_layer_passages(P, act_scale, layer)

    faces: List[Dict[str, Any]] = []
    min_behind_at = max(24, drop_k + 16)
    for n in range(N_ff):
        opts = []
        for fc in ("pos", "neg"):
            if int(cnt[f"{fc}_doc0"][n]) >= 4 and int(cnt[f"{fc}_doc1"][n]) >= 8:
                tot = int(cnt[f"{fc}_pure0"][n]) + int(cnt[f"{fc}_pure1"][n])
                ext = float(lbuf[f"{fc}_ext"][n])
                opts.append((tot, int(cnt[f"{fc}_doc1"][n]), ext, 1 if fc == "pos" else 0, fc))
        if not opts:
            continue
        opts.sort(reverse=True)
        fc = opts[0][4]
        ev = _collect_face_events_fast(
            lbuf, windows, pure_h0_mask, pure_h1_mask, doc_id, half_id, n, fc,
            eos_id=eos_id, bos_id=bos_id, min_rel=min_rel,
        )
        sel = select_doc_events_multi(ev, n_fit=8, n_test=12, n_behind=3, min_behind_at=min_behind_at)
        if sel is None:
            continue
        fit_evs, test_evs, behind_evs = sel
        own_docs = sorted({int(e["doc_id"]) for e in fit_evs + test_evs + behind_evs})
        faces.append({
            "idx": len(faces),
            "key": f"L{layer}-n{n}{'p' if fc == 'pos' else 'm'}",
            "n": int(n),
            "face": fc,
            "extreme": float(ev["extreme"]),
            "own_windows": sorted(int(w) for w in ev["own_windows"]),
            "own_docs": own_docs,
            "fit": [[int(e["win"]), int(e["at"]), float(e["rel"])] for e in fit_evs],
            "test": [[int(e["win"]), int(e["at"]), float(e["rel"])] for e in test_evs],
            "behind": [[int(e["win"]), int(e["at"]), float(e["rel"])] for e in behind_evs],
        })
        if max_faces is not None and len(faces) >= int(max_faces):
            break

    n_elig = len(faces)
    n_shards = int(math.ceil(n_elig / float(shard_size))) if n_elig else 0
    shards = [
        {"shard": s, "start": s * shard_size, "end": min(n_elig, (s + 1) * shard_size)}
        for s in range(n_shards)
    ]

    rng = np.random.default_rng(2026113090 + int(layer))
    perm = rng.permutation(n_elig).tolist()
    null_cnt = min(int(n_null_faces), n_elig)
    audit_cnt = min(int(n_audit_faces), n_elig)
    null_indices = sorted(perm[:null_cnt])
    audit_indices = sorted(perm[:audit_cnt])
    # Deterministic derangement offset coprime-ish & non-zero for null calibration
    null_offset = max(1, (n_elig // 3) + 17) % max(n_elig, 2)
    if null_offset == 0 and n_elig > 1:
        null_offset = 1

    plan = {
        "track": TRACK_NAME,
        "kit_version": KIT_VERSION,
        "judge_prefix": DEFAULT_JUDGE_PREFIX,
        "created_at": gp.utc_iso(time.time()),
        "elapsed_s": round(time.time() - t0, 2),
        "layer": int(layer),
        "total_neurons": N_ff,
        "eligible_faces": n_elig,
        "config": cfg,
        "shard_size": int(shard_size),
        "n_shards": n_shards,
        "shards": shards,
        "null_indices": null_indices,
        "null_offset": int(null_offset),
        "audit_indices": audit_indices,
        "git": check_git_provenance(REPO_ROOT),
        "faces": faces,
    }
    assert_no_forbidden_keys(plan)
    raw_bytes = (json.dumps(plan, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
    plan_path.write_bytes(raw_bytes)
    plan_sha = hashlib.sha256(raw_bytes).hexdigest()
    (out_dir / "plan.sha256").write_text(f"{plan_sha}  plan.json\n", encoding="utf-8")
    print(
        f"PLAN L{layer}: {n_elig}/{N_ff} eligible ({100*n_elig/max(N_ff,1):.1f}%), "
        f"{n_shards} shards x {shard_size}, nulls={null_cnt}, audit={audit_cnt} in {plan['elapsed_s']}s "
        f"(sha256={plan_sha[:12]})",
        flush=True,
    )
    return plan


# --------------------------------------------------------------------------- Phase 1: Fast vectorized corpus scan

def _precompute_window_meta(windows: np.ndarray, marks: Dict[int, Tuple[str, str]], vocab: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute valid length per window, mark-token boolean array, and token char-length array."""
    W_tot, seq_len = windows.shape
    win_lens = np.sum(windows >= 0, axis=1).astype(np.int32)
    max_tid = max(int(windows.max()) + 1, len(vocab) + 1, max(marks.keys(), default=0) + 1)
    tok_char_len = np.ones(max_tid, dtype=np.int32)
    for tid, s in enumerate(vocab):
        tok_char_len[tid] = max(1, len(s))
    is_mark = np.zeros(max_tid, dtype=bool)
    for mid in marks.keys():
        if 0 <= int(mid) < max_tid:
            is_mark[int(mid)] = True
    return win_lens, tok_char_len, is_mark


def _fast_cut_span(row: np.ndarray, row_len: int, at: int, before: int, after: int, is_mark: np.ndarray) -> Tuple[int, int]:
    """Fast integer equivalent of `at_mod.cut_passage` stopping at special mark tokens."""
    lo_lim = max(0, at - before)
    s = at
    while s > lo_lim and not is_mark[int(row[s - 1])]:
        s -= 1
    hi_lim = min(row_len, at + after + 1)
    e = at + 1
    while e < hi_lim and not is_mark[int(row[e])]:
        e += 1
    return s, e


def gather_quiet_candidates_coords(
    *,
    windows: np.ndarray,
    win_lens: np.ndarray,
    tok_char_len: np.ndarray,
    is_mark: np.ndarray,
    half_id: np.ndarray,
    doc_id: np.ndarray,
    h_idx: Dict[str, Any],
    target_half: int,
    own_docs: Set[int],
    own_windows: Set[int],
    ev_win: int,
    ev_at: int,
    before: int,
    after: int,
    rng_np: np.random.Generator,
    max_per_level: int = 4,
    allow_anywhere: bool = True,
) -> List[Tuple[int, int, int, int, int]]:
    """Ultra-fast integer-only candidate gatherer (zero `tok.decode`).

    Returns list of `(wq, aq, lv_code, sq, eq)` sorted by level priority then length symmetry.
    """
    frow = windows[ev_win]
    flen = int(win_lens[ev_win])
    s_f, e_f = _fast_cut_span(frow, flen, ev_at, before, after, is_mark)
    before_f, after_f = ev_at - s_f, e_f - ev_at - 1
    fire_chars = max(1, int(tok_char_len[frow[s_f:e_f]].sum()))
    tok0 = int(frow[ev_at])
    prev = int(frow[ev_at - 1]) if ev_at >= 1 else None
    nxt = int(frow[ev_at + 1]) if ev_at + 1 < flen else None

    cands: List[Tuple[int, int, int, int, int]] = []
    seen_q: Set[Tuple[int, int]] = set()
    bounds = h_idx["bounds"]
    if tok0 in bounds:
        lo, hi = bounds[tok0]
        ws_all = h_idx["w"][lo:hi]
        ats_all = h_idx["a"][lo:hi]
        docs_all = h_idx["d"][lo:hi]
        if len(ws_all) > 2048:
            sub_i = rng_np.choice(len(ws_all), size=2048, replace=False)
            ws_all, ats_all, docs_all = ws_all[sub_i], ats_all[sub_i], docs_all[sub_i]
        keep = ~np.isin(docs_all, list(own_docs))
        if own_windows:
            keep &= ~np.isin(ws_all, list(own_windows))
        ws_all, ats_all = ws_all[keep], ats_all[keep]
        if len(ws_all) > 0:
            p_prev = windows[ws_all, ats_all - 1]
            p_nxt = windows[ws_all, ats_all + 1]
            for lv_i, lv in enumerate(pt.NEAR_LEVELS):
                if lv == "phrase":
                    if prev is None or nxt is None:
                        continue
                    m = (p_prev == prev) & (p_nxt == nxt)
                elif lv == "before":
                    if prev is None:
                        continue
                    m = p_prev == prev
                elif lv == "after":
                    if nxt is None:
                        continue
                    m = p_nxt == nxt
                else:
                    m = np.ones(len(ws_all), dtype=bool)
                hits = np.flatnonzero(m)
                if len(hits) == 0:
                    continue
                if len(hits) > 24:
                    hits = rng_np.choice(hits, size=24, replace=False)
                else:
                    rng_np.shuffle(hits)
                near_hits: List[Tuple[float, int, int, int, int]] = []
                for h_j in hits:
                    wq, aq = int(ws_all[h_j]), int(ats_all[h_j])
                    if (wq, aq) in seen_q:
                        continue
                    qrow = windows[wq]
                    sq, eq = _fast_cut_span(qrow, int(win_lens[wq]), aq, before_f, after_f, is_mark)
                    if abs((aq - sq) - before_f) > 2 or abs((eq - aq - 1) - after_f) > 2:
                        continue
                    q_chars = int(tok_char_len[qrow[sq:eq]].sum())
                    diff = abs((q_chars / fire_chars) - 1.0)
                    seen_q.add((wq, aq))
                    near_hits.append((diff, wq, aq, sq, eq))
                near_hits.sort(key=lambda x: x[0])
                lv_cap = max_per_level * 2 if lv == "token" else max_per_level
                for _, wq, aq, sq, eq in near_hits[:lv_cap]:
                    cands.append((wq, aq, lv_i, sq, eq))

    if allow_anywhere:
        pool_wins = h_idx["wins"]
        n_pw = len(pool_wins)
        for _ in range(12):
            wq = int(pool_wins[int(rng_np.integers(0, n_pw))])
            if wq in own_windows:
                continue
            qlen = int(win_lens[wq])
            if qlen <= max(before_f + 4, 16) + after_f:
                continue
            aq = int(rng_np.integers(max(8, before_f + 1), qlen - max(1, after_f)))
            if int(half_id[wq, aq]) != int(target_half) or int(doc_id[wq, aq]) in own_docs or is_mark[int(windows[wq, aq])] or (wq, aq) in seen_q:
                continue
            qrow = windows[wq]
            sq, eq = _fast_cut_span(qrow, qlen, aq, before_f, after_f, is_mark)
            if abs((aq - sq) - before_f) > 2 or abs((eq - aq - 1) - after_f) > 2:
                continue
            seen_q.add((wq, aq))
            cands.append((wq, aq, 4, sq, eq))

    return cands


@torch.no_grad()
def _verify_slots_vectorized_gpu(
    lm: Any,
    layer: int,
    windows: np.ndarray,
    slot_cands: List[List[Tuple[int, int, int, int, int]]],
    slot_meta: List[Tuple[int, float, float]],  # (neuron_n, sgn, extreme)
    *,
    need_per_slot: int,
    batch_size: int = 8,
    first_pass_cands: int = 10,
) -> Tuple[List[List[List[Any]]], Dict[str, int]]:
    """Vectorized window-grouped GPU quiet verifier: ONE GPU gather & ONE CPU transfer per window."""
    dev = model_device(lm)
    n_slots = len(slot_cands)
    quiets_out: List[List[List[Any]]] = [[] for _ in range(n_slots)]
    used_wins: List[Set[int]] = [set() for _ in range(n_slots)]
    checked_hi = [0] * n_slots

    def _run_pass(cand_cap_fn: Any) -> Tuple[int, int]:
        win_jobs: Dict[int, List[Tuple[int, int, int, int, int, float, float]]] = {}
        win_max_eq: Dict[int, int] = {}
        n_checks = 0
        for s_i in range(n_slots):
            if len(quiets_out[s_i]) >= need_per_slot:
                continue
            c_list = slot_cands[s_i]
            lo = checked_hi[s_i]
            hi = min(len(c_list), int(cand_cap_fn(len(c_list))))
            if lo >= hi:
                continue
            n_i, sgn, ext = slot_meta[s_i]
            for c_i in range(lo, hi):
                wq, aq, lv_i, sq, eq = c_list[c_i]
                win_jobs.setdefault(wq, []).append((s_i, c_i, sq, eq, n_i, sgn, ext))
                if eq > win_max_eq.get(wq, 0):
                    win_max_eq[wq] = eq
                n_checks += 1
            checked_hi[s_i] = hi

        if not win_jobs:
            return 0, 0

        ordered_wins = sorted(win_jobs.keys(), key=lambda w: win_max_eq[w])
        # Store passing candidate results per slot: slot_i -> {c_i: rel}
        pass_rels: Dict[int, Dict[int, float]] = {}

        for start in range(0, len(ordered_wins), int(batch_size)):
            bwins = ordered_wins[start : start + int(batch_size)]
            seqs = [_window_ids(windows, w)[: win_max_eq[w]] for w in bwins]
            inp, att, _, _ = pad_right(seqs, dev)
            cap: Dict[int, torch.Tensor] = {}

            def _cap_hk(_m: Any, f_args: Tuple[torch.Tensor, ...]) -> None:
                cap[layer] = f_args[0].detach()

            def _stop_hk(_m: Any, _a: Any, _o: Any) -> None:
                raise _StopAfterLayer()

            h1 = lm.layers[layer].mlp.down_proj.register_forward_pre_hook(_cap_hk)
            h2 = lm.layers[layer].register_forward_hook(_stop_hk)
            try:
                try:
                    lm(input_ids=inp, attention_mask=att, use_cache=False)
                except _StopAfterLayer:
                    pass
            finally:
                h1.remove()
                h2.remove()

            act_b = cap[layer]  # [B, T, N_ff]
            for b_i, wq in enumerate(bwins):
                jobs = win_jobs[wq]
                M = len(jobs)
                sq_arr = np.fromiter((j[2] for j in jobs), dtype=np.int64, count=M)
                eq_arr = np.fromiter((j[3] for j in jobs), dtype=np.int64, count=M)
                ni_arr = np.fromiter((j[4] for j in jobs), dtype=np.int64, count=M)
                sg_arr = np.fromiter((j[5] for j in jobs), dtype=np.float32, count=M)
                ex_arr = np.maximum(np.fromiter((j[6] for j in jobs), dtype=np.float32, count=M), 1e-6)
                max_span = int(np.max(eq_arr - sq_arr))
                # Vectorized GPU gather over [M, max_span]
                sq_t = torch.from_numpy(sq_arr).to(dev)
                eq_t = torch.from_numpy(eq_arr - 1).to(dev)
                ni_t = torch.from_numpy(ni_arr).to(dev)
                sg_t = torch.from_numpy(sg_arr).to(dev)
                ex_t = torch.from_numpy(ex_arr).to(dev)
                offs = torch.arange(max_span, device=dev, dtype=torch.long)
                pos_g = torch.minimum(sq_t[:, None] + offs[None, :], eq_t[:, None])
                vals = act_b[b_i][pos_g, ni_t[:, None]].float() * sg_t[:, None]
                rels = (vals.max(dim=1).values / ex_t).cpu().numpy()
                for idx_j, rel_v in enumerate(rels):
                    if float(rel_v) < pt.QUIET_BELOW:
                        s_i, c_i = jobs[idx_j][0], jobs[idx_j][1]
                        pass_rels.setdefault(s_i, {})[c_i] = float(rel_v)

            del act_b, cap, inp, att
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        # Commit strictly in original candidate priority order
        for s_i, rel_map in pass_rels.items():
            if len(quiets_out[s_i]) >= need_per_slot:
                continue
            c_list = slot_cands[s_i]
            for c_i in sorted(rel_map.keys()):
                if len(quiets_out[s_i]) >= need_per_slot:
                    break
                wq, aq, lv_i, sq, eq = c_list[c_i]
                if wq in used_wins[s_i]:
                    continue
                quiets_out[s_i].append([wq, aq, lv_i, sq, eq, round(rel_map[c_i], 3)])
                used_wins[s_i].add(wq)

        return len(ordered_wins), n_checks

    w1, c1 = _run_pass(lambda L: first_pass_cands)
    w2, c2 = _run_pass(lambda L: L)
    return quiets_out, {"pass1_wins": w1, "pass1_checks": c1, "pass2_wins": w2, "pass2_checks": c2}


def scan_layer_quiets_gpu(
    rt: Any,
    lm: Any,
    plan: Dict[str, Any],
    loaded: Dict[str, Any],
    out_dir: Path,
    *,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Phase 1 (GPU): Single-pass vectorized quiet scan for ALL eligible neurons of layer `l`."""
    quiets_path = out_dir / "quiets.json"
    if quiets_path.is_file():
        return json.loads(quiets_path.read_text(encoding="utf-8"))

    t0 = time.time()
    layer = int(plan["layer"])
    ctx_before = int(plan["config"]["ctx_before"])
    windows, vocab = loaded["windows"], loaded["vocab"]
    doc_id, half_id = loaded["doc_id"], loaded["half_id"]
    bos_id, eos_id = loaded["bos_id"], loaded["eos_id"]
    tok = rt.tokenizer
    marks = at_mod.passage_marks(tok)
    special_ids = _special_token_ids(bos_id, eos_id)
    h0_idx = build_half_token_index(windows, half_id, doc_id, special_ids, target_half=0, min_at=8, min_after=8)
    h1_idx = build_half_token_index(windows, half_id, doc_id, special_ids, target_half=1, min_at=8, min_after=8)
    win_lens, tok_char_len, is_mark = _precompute_window_meta(windows, marks, vocab)

    faces = plan["faces"]
    rng_np = np.random.default_rng(2026113100 + layer)

    # Gather fit (doc_h0) quiet candidates
    ts_cpu = time.time()
    h0_cands: List[List[Tuple[int, int, int, int, int]]] = []
    h0_meta: List[Tuple[int, float, float]] = []
    h0_owner: List[int] = []
    for f_i, fd in enumerate(faces):
        own_docs = set(fd["own_docs"])
        own_wins = set(fd["own_windows"])
        sgn = 1.0 if fd["face"] == "pos" else -1.0
        for ev_w, ev_a, _ in fd["fit"][:4]:
            cs = gather_quiet_candidates_coords(
                windows=windows, win_lens=win_lens, tok_char_len=tok_char_len, is_mark=is_mark,
                half_id=half_id, doc_id=doc_id, h_idx=h0_idx, target_half=0,
                own_docs=own_docs, own_windows=own_wins, ev_win=ev_w, ev_at=ev_a,
                before=ctx_before, after=8, rng_np=rng_np, max_per_level=3, allow_anywhere=False,
            )
            h0_cands.append(cs)
            h0_meta.append((int(fd["n"]), sgn, float(fd["extreme"])))
            h0_owner.append(f_i)
    h0_cpu_s = round(time.time() - ts_cpu, 2)

    ts_gpu = time.time()
    h0_verified, h0_scan = _verify_slots_vectorized_gpu(
        lm, layer, windows, h0_cands, h0_meta, need_per_slot=1, batch_size=batch_size, first_pass_cands=6,
    )
    h0_gpu_s = round(time.time() - ts_gpu, 2)
    fit_negs: List[List[List[Any]]] = [[] for _ in range(len(faces))]
    for f_i, qs in zip(h0_owner, h0_verified):
        if qs and len(fit_negs[f_i]) < 3:
            fit_negs[f_i].append(qs[0])
    del h0_cands, h0_meta, h0_verified

    # Gather test (doc_h1) quiet candidates
    ts_cpu = time.time()
    h1_cands: List[List[Tuple[int, int, int, int, int]]] = []
    h1_meta: List[Tuple[int, float, float]] = []
    h1_owner: List[Tuple[int, int]] = []
    for f_i, fd in enumerate(faces):
        own_docs = set(fd["own_docs"])
        own_wins = set(fd["own_windows"])
        sgn = 1.0 if fd["face"] == "pos" else -1.0
        for t_i, (ev_w, ev_a, _) in enumerate(fd["test"]):
            cs = gather_quiet_candidates_coords(
                windows=windows, win_lens=win_lens, tok_char_len=tok_char_len, is_mark=is_mark,
                half_id=half_id, doc_id=doc_id, h_idx=h1_idx, target_half=1,
                own_docs=own_docs, own_windows=own_wins, ev_win=ev_w, ev_at=ev_a,
                before=ctx_before, after=8, rng_np=rng_np, max_per_level=6, allow_anywhere=True,
            )
            h1_cands.append(cs)
            h1_meta.append((int(fd["n"]), sgn, float(fd["extreme"])))
            h1_owner.append((f_i, t_i))
    h1_cpu_s = round(time.time() - ts_cpu, 2)

    ts_gpu = time.time()
    h1_verified, h1_scan = _verify_slots_vectorized_gpu(
        lm, layer, windows, h1_cands, h1_meta, need_per_slot=3, batch_size=batch_size, first_pass_cands=10,
    )
    h1_gpu_s = round(time.time() - ts_gpu, 2)

    test_quiets: List[List[List[List[Any]]]] = [[[] for _ in fd["test"]] for fd in faces]
    n_slots_q3 = 0
    for (f_i, t_i), qs in zip(h1_owner, h1_verified):
        test_quiets[f_i][t_i] = qs
        if len(qs) >= 3:
            n_slots_q3 += 1

    # Assign deterministic truth letter (0..3) per valid slot so shards & nulls match 100%!
    slot_truths: List[List[int]] = [
        [int(rng_np.integers(0, 4)) for _ in fd["test"]] for fd in faces
    ]

    quiets_obj = {
        "track": TRACK_NAME,
        "layer": layer,
        "n_faces": len(faces),
        "n_test_slots": len(h1_owner),
        "n_slots_q3": n_slots_q3,
        "timings": {
            "h0_cpu_s": h0_cpu_s, "h0_gpu_s": h0_gpu_s,
            "h1_cpu_s": h1_cpu_s, "h1_gpu_s": h1_gpu_s,
            "total_s": round(time.time() - t0, 2),
        },
        "scan_meta": {"h0": h0_scan, "h1": h1_scan},
        "fit_negs": fit_negs,
        "test_quiets": test_quiets,
        "slot_truths": slot_truths,
    }
    assert_no_forbidden_keys(quiets_obj)
    quiets_path.write_text(json.dumps(quiets_obj, separators=(",", ":")) + "\n", encoding="utf-8")
    print(
        f"SCAN L{layer}: h0={h0_cpu_s}+{h0_gpu_s}s, h1={h1_cpu_s}+{h1_gpu_s}s "
        f"(>=3 quiets: {n_slots_q3}/{len(h1_owner)} slots) total={quiets_obj['timings']['total_s']}s",
        flush=True,
    )
    return quiets_obj


# --------------------------------------------------------------------------- Helper: prompt reconstruction in RAM

def _render_four_choice_opts(
    tok: Any,
    marks: Dict[int, Tuple[str, str]],
    windows: np.ndarray,
    ev_win: int,
    ev_at: int,
    q_entries: Sequence[Sequence[Any]],
    truth_pos: int,
    ctx_before: int,
) -> Tuple[Dict[str, str], str, bool]:
    """Reconstruct exact 4-choice snippet dict in RAM from integer coords (never saved)."""
    f_ids = _window_ids(windows, ev_win)
    fire_txt, s_f, e_f = _snippet_text(tok, marks, f_ids, ev_at, before=ctx_before, after=8)
    before_f, after_f = ev_at - s_f, e_f - ev_at - 1
    q_txts: List[str] = []
    same_tok_all = True
    for qe in q_entries[:3]:
        wq, aq, lv_i = int(qe[0]), int(qe[1]), int(qe[2])
        if lv_i == 4:
            same_tok_all = False
        qids = _window_ids(windows, wq)
        sq, eq, _, _ = at_mod.cut_passage(qids, aq, before_f, after_f, marks)
        sq, eq = at_mod.whole_characters(tok, qids, sq, eq, marks)
        q_txts.append(_snippet_span_text(tok, qids[:eq], sq, eq, aq))
    letters = ("a", "b", "c", "d")
    opts: Dict[str, str] = {}
    qi = 0
    for j, lt in enumerate(letters):
        if j == truth_pos:
            opts[lt] = fire_txt
        else:
            opts[lt] = q_txts[qi]
            qi += 1
    return opts, letters[truth_pos], same_tok_all


# --------------------------------------------------------------------------- Phase 2: Shard authoring + own 4-choice judging

def run_shard_gpu(
    rt: Any,
    lm: Any,
    plan: Dict[str, Any],
    quiets_obj: Dict[str, Any],
    loaded: Dict[str, Any],
    out_dir: Path,
    shard_id: int,
    *,
    gen_batch: int = 16,
    prefill_batch: int = 16,
    max_gen_tokens: int = 5120,
    max_prefill_tokens: int = 6144,
) -> Dict[str, Any]:
    """Phase 2 (GPU): Author + score own 4-choice for one shard, atomically writing shard JSONL."""
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shards_dir / f"shard_{shard_id:03d}.jsonl"
    meta_path = shards_dir / f"shard_{shard_id:03d}.meta.json"
    if shard_path.is_file() and meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    sh = plan["shards"][shard_id]
    s_lo, s_hi = int(sh["start"]), int(sh["end"])
    faces = plan["faces"][s_lo:s_hi]
    ctx_before = int(plan["config"]["ctx_before"])
    windows, vocab = loaded["windows"], loaded["vocab"]
    tok = rt.tokenizer
    marks = at_mod.passage_marks(tok)
    abcd_ids = {
        k: [int(tok.encode(s, add_special_tokens=False)[0]) for s in (k, f" {k}", k.upper(), f" {k.upper()}")]
        for k in ("a", "b", "c", "d")
    }

    # 1. Build A1_clean@ctx authoring prompts in RAM
    auth_prompts: List[List[int]] = []
    for loc_i, fd in enumerate(faces):
        f_idx = s_lo + loc_i
        snips_ctx, reads, follows = [], [], []
        for ev_w, ev_a, ev_rel in fd["fit"]:
            ids = _window_ids(windows, ev_w)
            tctx, _, _ = _snippet_text(tok, marks, ids, ev_a, before=ctx_before, after=8)
            snips_ctx.append((float(ev_rel), tctx))
            reads.append(vocab[ids[ev_a]])
            if ev_a + 1 < len(ids):
                follows.append(vocab[ids[ev_a + 1]])
        fit_negs: List[Tuple[float, str]] = []
        for qe in quiets_obj["fit_negs"][f_idx]:
            wq, aq, rel_q = int(qe[0]), int(qe[1]), float(qe[5])
            qids = _window_ids(windows, wq)
            qtxt, _, _ = _snippet_text(tok, marks, qids, aq, before=ctx_before, after=8)
            fit_negs.append((rel_q, qtxt))
        pmt = _clean_contrastive_prompt(snips_ctx, fit_negs, reads, follows)
        auth_prompts.append(rt.tokenize_prompt(rt.compose_prompt(pmt, system=AUTHOR_CLEAN_CONTRASTIVE_SYSTEM, chat=True, thinking=False)))

    ts_a = time.time()
    # Dynamic token-budget batching using generate_batch_clean -> direct _generate_raw_ids budget
    from scripts.lower_layer_pattern_pilot import _generate_raw_ids
    raw_ids = _generate_raw_ids(rt, lm, auth_prompts, batch_size=gen_batch, max_new=88, max_batch_tokens=max_gen_tokens)
    pats = [tok.decode(ids, skip_special_tokens=True).strip() for ids in raw_ids]
    auth_s = round(time.time() - ts_a, 2)
    mean_gen_t = round(float(np.mean([len(x) for x in raw_ids])) if raw_ids else 0.0, 1)

    # 2. Build & score own 4-choice prefills in RAM
    ts_j = time.time()
    judge_prefix = str(plan.get("judge_prefix") or "")
    j_prompts: List[List[int]] = []
    j_meta: List[Tuple[int, int, str, bool]] = []  # (loc_i, slot_i, truth, same_tok_all)
    for loc_i, fd in enumerate(faces):
        f_idx = s_lo + loc_i
        pat = pats[loc_i]
        t_quiets = quiets_obj["test_quiets"][f_idx]
        t_truths = quiets_obj["slot_truths"][f_idx]
        for slot_i, (ev_w, ev_a, _) in enumerate(fd["test"]):
            if len(t_quiets[slot_i]) < 3:
                continue
            opts, tr_lt, same_tok = _render_four_choice_opts(
                tok, marks, windows, ev_w, ev_a, t_quiets[slot_i], int(t_truths[slot_i]), ctx_before,
            )
            pmt = _four_choice_strict_prompt(pat, opts)
            j_prompts.append(_encode_four_choice(rt, pmt, judge_prefix))
            j_meta.append((loc_i, slot_i, tr_lt, same_tok))

    scores = score_choice_prefills(rt, lm, j_prompts, abcd_ids, batch_size=prefill_batch, max_batch_tokens=max_prefill_tokens)
    judge_s = round(time.time() - ts_j, 2)

    # Assemble per-face records
    by_loc: List[List[Tuple[int, str, bool, Dict[str, Any]]]] = [[] for _ in faces]
    for (loc_i, slot_i, tr_lt, same_tok), sc in zip(j_meta, scores):
        by_loc[loc_i].append((slot_i, tr_lt, same_tok, sc))

    rows: List[Dict[str, Any]] = []
    for loc_i, fd in enumerate(faces):
        items = by_loc[loc_i]
        n_it = len(items)
        r_own = sum(1 for _, tr, _, sc in items if sc["pick"] == tr)
        ms = [margin_for_truth(sc["logp"], tr) for _, tr, _, sc in items]
        masses = [float(sc["p_mass"]) for _, _, _, sc in items]
        s_items = [(tr, sc) for _, tr, st, sc in items if st]
        n_s = len(s_items)
        r_s = sum(1 for tr, sc in s_items if sc["pick"] == tr)
        ms_s = [margin_for_truth(sc["logp"], tr) for tr, sc in s_items]
        row = {
            "idx": int(fd["idx"]),
            "key": fd["key"],
            "n": int(fd["n"]),
            "face": fd["face"],
            "extreme": float(fd["extreme"]),
            "pattern": pats[loc_i],
            "n_items": n_it,
            "own_right": r_own,
            "own_p_nom": round(binom_tail_p(r_own, n_it, p0=0.25), 6),
            "own_margin": round(float(np.mean(ms)) if ms else 0.0, 4),
            "own_median_mass": round(float(np.median(masses)) if masses else 0.0, 4),
            "n_strict": n_s,
            "strict_right": r_s,
            "strict_p_nom": round(binom_tail_p(r_s, n_s, p0=0.25), 6) if n_s else 1.0,
            "strict_margin": round(float(np.mean(ms_s)) if ms_s else 0.0, 4),
            "item_masses": [round(m, 4) for m in masses],
        }
        assert_no_forbidden_keys(row)
        rows.append(row)

    tmp_path = shards_dir / f".shard_{shard_id:03d}.jsonl.tmp"
    with tmp_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_path, shard_path)

    # Canary fingerprint on shard 0's first 64 faces (mirrors volunteers/home_canaries)
    canary_sha = None
    if shard_id == 0:
        can_bytes = "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows[:64]).encode("utf-8")
        canary_sha = hashlib.sha256(can_bytes).hexdigest()

    own_share = sum(r["own_right"] for r in rows) / max(sum(r["n_items"] for r in rows), 1)
    med_mass = float(np.median([m for r in rows for m in r["item_masses"]])) if rows else 0.0
    meta = {
        "shard": shard_id,
        "start": s_lo,
        "end": s_hi,
        "n_faces": len(rows),
        "n_items": sum(r["n_items"] for r in rows),
        "own_share": round(own_share, 4),
        "own_median_mass": round(med_mass, 4),
        "auth_s": auth_s,
        "mean_gen_toks": mean_gen_t,
        "judge_s": judge_s,
        "total_s": round(time.time() - t0, 2),
        "canary_sha256": canary_sha,
        "shard_sha256": sha256_file(shard_path),
    }
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(
        f"SHARD {shard_id:03d}/{plan['n_shards']:03d} ({len(rows)}f, {meta['n_items']} items): "
        f"auth={auth_s}s ({mean_gen_t}t) judge={judge_s}s tot={meta['total_s']}s | "
        f"own={own_share:.3f} mass={med_mass:.3f}",
        flush=True,
    )
    return meta


# --------------------------------------------------------------------------- Phase 3: 2,048 deranged calibration nulls

def load_all_shard_rows(plan: Dict[str, Any], out_dir: Path) -> List[Dict[str, Any]]:
    shards_dir = out_dir / "shards"
    rows: List[Dict[str, Any]] = []
    for sh in plan["shards"]:
        sp = shards_dir / f"shard_{int(sh['shard']):03d}.jsonl"
        if not sp.is_file():
            raise FileNotFoundError(f"Missing completed shard {sp}")
        for ln in sp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rows.append(json.loads(ln))
    rows.sort(key=lambda r: int(r["idx"]))
    assert len(rows) == int(plan["eligible_faces"]), f"Row count mismatch: {len(rows)} vs {plan['eligible_faces']}"
    return rows


def run_nulls_gpu(
    rt: Any,
    lm: Any,
    plan: Dict[str, Any],
    quiets_obj: Dict[str, Any],
    loaded: Dict[str, Any],
    out_dir: Path,
    *,
    prefill_batch: int = 16,
    max_prefill_tokens: int = 6144,
    chunk_size: int = 512,
    null_start: int = 0,
    null_end: int = -1,
) -> Dict[str, Any]:
    """Phase 3 (GPU): Score `2,048` deranged same-layer calibration nulls (resumable & slice-parallelizable)."""
    nulls_path = out_dir / "nulls.jsonl"
    nulls_meta_path = out_dir / "nulls.meta.json"
    is_slice = (int(null_start) > 0) or (int(null_end) >= 0)
    if (not is_slice) and nulls_path.is_file() and nulls_meta_path.is_file():
        return json.loads(nulls_meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    all_rows = load_all_shard_rows(plan, out_dir)
    n_elig = len(all_rows)
    null_indices = [int(i) for i in plan["null_indices"]]
    n_end_eff = len(null_indices) if int(null_end) < 0 else min(int(null_end), len(null_indices))
    target_indices = null_indices[int(null_start) : n_end_eff]
    null_offset = int(plan["null_offset"])
    ctx_before = int(plan["config"]["ctx_before"])
    windows = loaded["windows"]
    tok = rt.tokenizer
    marks = at_mod.passage_marks(tok)
    abcd_ids = {
        k: [int(tok.encode(s, add_special_tokens=False)[0]) for s in (k, f" {k}", k.upper(), f" {k.upper()}")]
        for k in ("a", "b", "c", "d")
    }

    parts_dir = out_dir / "nulls_parts"
    if is_slice:
        parts_dir.mkdir(parents=True, exist_ok=True)
        write_path = parts_dir / f"nulls_{int(null_start):04d}_{n_end_eff:04d}.jsonl"
    else:
        write_path = nulls_path

    # Resume partial chunks (and ingest any completed parallel nulls_parts when finalizing!)
    done_map: Dict[int, Dict[str, Any]] = {}
    scan_files: List[Path] = [write_path]
    if not is_slice and parts_dir.is_dir():
        scan_files.extend(sorted(parts_dir.glob("nulls_*.jsonl")))
    for sp in scan_files:
        if sp.is_file():
            for ln in sp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    done_map[int(rec["idx"])] = rec

    todo_indices = [i for i in target_indices if i not in done_map]
    judge_prefix = str(plan.get("judge_prefix") or "")
    print(f"NULLS L{plan['layer']} [{null_start}:{n_end_eff}]: {len(todo_indices)}/{len(target_indices)} deranged faces to score (offset={null_offset})", flush=True)

    for c_start in range(0, len(todo_indices), int(chunk_size)):
        c_idxs = todo_indices[c_start : c_start + int(chunk_size)]
        prompts: List[List[int]] = []
        p_meta: List[Tuple[int, int, str, bool]] = []
        for f_idx in c_idxs:
            fd = plan["faces"][f_idx]
            oth_idx = (f_idx + null_offset) % n_elig
            assert oth_idx != f_idx or n_elig == 1
            oth_pat = all_rows[oth_idx]["pattern"]
            t_quiets = quiets_obj["test_quiets"][f_idx]
            t_truths = quiets_obj["slot_truths"][f_idx]
            for slot_i, (ev_w, ev_a, _) in enumerate(fd["test"]):
                if len(t_quiets[slot_i]) < 3:
                    continue
                opts, tr_lt, same_tok = _render_four_choice_opts(
                    tok, marks, windows, ev_w, ev_a, t_quiets[slot_i], int(t_truths[slot_i]), ctx_before,
                )
                pmt = _four_choice_strict_prompt(oth_pat, opts)
                prompts.append(_encode_four_choice(rt, pmt, judge_prefix))
                p_meta.append((f_idx, slot_i, tr_lt, same_tok))

        scores = score_choice_prefills(rt, lm, prompts, abcd_ids, batch_size=prefill_batch, max_batch_tokens=max_prefill_tokens)
        by_f: Dict[int, List[Tuple[str, bool, Dict[str, Any]]]] = {i: [] for i in c_idxs}
        for (f_idx, _, tr_lt, same_tok), sc in zip(p_meta, scores):
            by_f[f_idx].append((tr_lt, same_tok, sc))

        with write_path.open("a", encoding="utf-8") as f:
            for f_idx in c_idxs:
                items = by_f[f_idx]
                n_it = len(items)
                r_oth = sum(1 for tr, _, sc in items if sc["pick"] == tr)
                ms = [margin_for_truth(sc["logp"], tr) for tr, _, sc in items]
                masses = [float(sc["p_mass"]) for _, _, sc in items]
                s_items = [(tr, sc) for tr, st, sc in items if st]
                n_s = len(s_items)
                r_s = sum(1 for tr, sc in s_items if sc["pick"] == tr)
                rec = {
                    "idx": f_idx,
                    "key": plan["faces"][f_idx]["key"],
                    "other_idx": (f_idx + null_offset) % n_elig,
                    "n_items": n_it,
                    "oth_right": r_oth,
                    "oth_p_nom": round(binom_tail_p(r_oth, n_it, p0=0.25), 6),
                    "oth_margin": round(float(np.mean(ms)) if ms else 0.0, 4),
                    "oth_median_mass": round(float(np.median(masses)) if masses else 0.0, 4),
                    "n_strict": n_s,
                    "strict_right": r_s,
                    "item_masses": [round(m, 4) for m in masses],
                }
                assert_no_forbidden_keys(rec)
                done_map[f_idx] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  nulls chunk {c_start + len(c_idxs)}/{len(todo_indices)} done ({round(time.time() - t0, 1)}s)", flush=True)

    if is_slice:
        el = round(time.time() - t0, 2)
        print(f"NULLS SLICE [{null_start}:{n_end_eff}] DONE ({len(target_indices)}f in {el}s) -> {write_path}", flush=True)
        return {"slice": [int(null_start), n_end_eff], "n_faces": len(target_indices), "elapsed_s": el}

    null_rows = [done_map[i] for i in null_indices]
    # Write clean canonical ordered nulls.jsonl atomically when merged from parts
    tmp_nulls = out_dir / ".nulls.jsonl.tmp"
    with tmp_nulls.open("w", encoding="utf-8") as f:
        for r in null_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_nulls, nulls_path)
    n_tot = sum(r["n_items"] for r in null_rows)
    oth_share = sum(r["oth_right"] for r in null_rows) / max(n_tot, 1)
    s_tot = sum(r["n_strict"] for r in null_rows)
    s_share = sum(r["strict_right"] for r in null_rows) / max(s_tot, 1)
    med_mass = float(np.median([m for r in null_rows for m in r["item_masses"]])) if null_rows else 0.0
    meta = {
        "n_null_faces": len(null_rows),
        "n_items": n_tot,
        "other_share": round(oth_share, 4),
        "strict_other_share": round(s_share, 4),
        "null_median_mass": round(med_mass, 4),
        "elapsed_s": round(time.time() - t0, 2),
    }
    nulls_meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"NULLS L{plan['layer']} DONE: {len(null_rows)}f, oth={oth_share:.4f} (strict={s_share:.4f}), mass={med_mass:.4f} in {meta['elapsed_s']}s", flush=True)
    return meta


# --------------------------------------------------------------------------- Phase 4: 128-face causality audit

def run_causality_audit_gpu(
    rt: Any,
    lm: Any,
    plan: Dict[str, Any],
    loaded: Dict[str, Any],
    out_dir: Path,
    *,
    gen_batch: int = 12,
    max_gen_tokens: int = 5120,
    audit_gen_start: int = 0,
    audit_gen_end: int = -1,
) -> Dict[str, Any]:
    """Phase 4 (GPU): 128-face regime-matched counterfactual causality audit with K=3 other-face nulls.

    Supports optional parallel `written_long` generation slicing via `audit_gen_start`/`audit_gen_end`.
    """
    audit_path = out_dir / "audit.json"
    is_gen_slice = (int(audit_gen_start) > 0) or (int(audit_gen_end) >= 0)
    if (not is_gen_slice) and audit_path.is_file():
        return json.loads(audit_path.read_text(encoding="utf-8"))

    t0 = time.time()
    all_rows = load_all_shard_rows(plan, out_dir)
    layer = int(plan["layer"])
    cfg = plan["config"]
    ctx_before, drop_k, min_rel = int(cfg["ctx_before"]), int(cfg["drop_k"]), float(cfg["min_rel"])
    audit_indices = [int(i) for i in plan["audit_indices"]]
    n_aud = len(audit_indices)
    faces = [plan["faces"][i] for i in audit_indices]
    pats = [all_rows[i]["pattern"] for i in audit_indices]
    windows = loaded["windows"]
    bos_id = loaded["bos_id"]
    tok = rt.tokenizer
    o1, o2, o3 = k3_derangement_offsets(n_aud)
    offsets_k3 = (o1, o2, o3)

    from scripts.lower_layer_pattern_pilot import _generate_raw_ids
    gen_parts_dir = out_dir / "audit_gen_parts"
    if is_gen_slice:
        assert cfg["causal_mode"] == "written_long", "audit_gen slicing is for written_long mode"
        a_end_eff = n_aud if int(audit_gen_end) < 0 else min(int(audit_gen_end), n_aud)
        gen_parts_dir.mkdir(parents=True, exist_ok=True)
        part_p = gen_parts_dir / f"part_{int(audit_gen_start):03d}_{a_end_eff:03d}.json"
        if not part_p.is_file():
            sl_pats = pats[int(audit_gen_start) : a_end_eff]
            wl_prompts = [
                rt.tokenize_prompt(rt.compose_prompt(_written_long_3x3_prompt(pat), system=WRITTEN_LONG_3X3_SYSTEM, chat=True, thinking=False))
                for pat in sl_pats
            ]
            raw_c = _generate_raw_ids(rt, lm, wl_prompts, batch_size=max(4, gen_batch // 2), max_new=620, max_batch_tokens=max_gen_tokens)
            c_outs = [tok.decode(ids, skip_special_tokens=True).strip() for ids in raw_c]
            part_obj = {"start": int(audit_gen_start), "end": a_end_eff, "c_outs": c_outs, "elapsed_s": round(time.time() - t0, 2)}
            assert_no_forbidden_keys(part_obj)
            part_p.write_text(json.dumps(part_obj, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"AUDIT GEN SLICE [{audit_gen_start}:{a_end_eff}] DONE -> {part_p} ({round(time.time() - t0, 1)}s)", flush=True)
        return {"slice": [int(audit_gen_start), a_end_eff]}

    # Check own_holds at ctx_before
    oh_seqs, oh_tgts, oh_fidx = [], [], []
    for loc_i, fd in enumerate(faces):
        for ev_w, ev_a, _ in fd["test"][:3]:
            ids_e = _window_ids(windows, ev_w)
            s_e = max(0, int(ev_a) - ctx_before)
            seg = [bos_id] + [int(t) for t in ids_e[s_e : int(ev_a) + 1]] if (ids_e[s_e] != bos_id) else [int(t) for t in ids_e[s_e : int(ev_a) + 1]]
            oh_seqs.append(seg)
            oh_tgts.append((layer, int(fd["n"])))
            oh_fidx.append(loc_i)
    acts_oh = _read_multi_neurons_to_layer(lm, oh_seqs, oh_tgts, batch_size=8)
    own_holds_by_f: List[List[float]] = [[] for _ in range(n_aud)]
    for loc_i, act_v in zip(oh_fidx, acts_oh):
        fd = faces[loc_i]
        sgn = 1.0 if fd["face"] == "pos" else -1.0
        own_holds_by_f[loc_i].append(round(float((sgn * act_v[-1]) / max(float(fd["extreme"]), 1e-6)), 3))
    own_holds_ge_minrel = round(float(np.mean([sum(1 for v in hs if v >= min_rel) >= 2 for hs in own_holds_by_f])), 4)
    own_holds_mean = round(float(np.mean([v for hs in own_holds_by_f for v in hs])), 4)

    if cfg["causal_mode"] == "behind_3ctx":
        beh_items, beh_prompts = [], []
        for loc_i, (fd, pat) in enumerate(zip(faces, pats)):
            for ci, (bw, ba, _) in enumerate(fd["behind"][:3]):
                ids_b = _window_ids(windows, bw)
                at0 = int(ba)
                kept = ids_b[: at0 + 1 - drop_k]
                dropped = ids_b[at0 + 1 - drop_k : at0 + 1]
                kept_tail_str = "".join(t for t, _ in ao.token_units(tok, kept[-ctx_before:]))
                first_drop = tok.decode([int(dropped[0])])
                hint = "Notice the original continuation begins with a newline character." if first_drop.startswith("\n") else (
                    "Notice the original continuation begins with a leading space." if first_drop.startswith(" ") else
                    "Notice the original continuation begins directly with no leading space."
                )
                pmt = _behind_one_prompt(pat, kept_tail_str, hint)
                beh_prompts.append(rt.tokenize_prompt(rt.compose_prompt(pmt, system=BEHIND_ONE_CTX_SYSTEM, chat=True, thinking=False)))
                beh_items.append({"loc_i": loc_i, "ci": ci, "fd": fd, "kept": kept})
        raw_c = _generate_raw_ids(rt, lm, beh_prompts, batch_size=gen_batch, max_new=104, max_batch_tokens=max_gen_tokens)
        c_outs = [tok.decode(ids, skip_special_tokens=True).strip() for ids in raw_c]
        c_parsed = [_parse_tagged_items(txt, limit=1) for txt in c_outs]
        c_seqs, c_tgts, c_meta = [], [], []
        for bi, (f_strs, q_strs) in zip(beh_items, c_parsed):
            fd, kept = bi["fd"], bi["kept"]
            for kind, lst in (("fire", f_strs), ("quiet", q_strs)):
                for es in lst:
                    e_ids = [int(t) for t in tok.encode(es, add_special_tokens=False)]
                    if e_ids and len(kept) + len(e_ids) <= 1024:
                        c_seqs.append(list(kept) + e_ids)
                        c_tgts.append((layer, int(fd["n"])))
                        c_meta.append((bi["loc_i"], kind, -1, len(kept), es[:160]))
            for ki, off in enumerate(offsets_k3):
                oth_idx = ((bi["loc_i"] + off) % n_aud) * 3 + bi["ci"]
                for es in (c_parsed[oth_idx][0] if oth_idx < len(c_parsed) else []):
                    e_ids = [int(t) for t in tok.encode(es, add_special_tokens=False)]
                    if e_ids and len(kept) + len(e_ids) <= 1024:
                        c_seqs.append(list(kept) + e_ids)
                        c_tgts.append((layer, int(fd["n"])))
                        c_meta.append((bi["loc_i"], "other_fire", ki, len(kept), es[:160]))
        acts_c = _read_multi_neurons_to_layer(lm, c_seqs, c_tgts, batch_size=8) if c_seqs else []
        c_recs = [{"idx": int(fd["idx"]), "key": fd["key"], "fire": [], "quiet": [], "other_fire": [], "other_fire_groups": [[], [], []]} for fd in faces]
        for (loc_i, kind, ki, k_len, es), act_v in zip(c_meta, acts_c):
            fd = faces[loc_i]
            sgn = 1.0 if fd["face"] == "pos" else -1.0
            rel_v = round(float(np.max((sgn * act_v[k_len:]) / max(float(fd["extreme"]), 1e-6))) if len(act_v) > k_len else 0.0, 3)
            if kind == "other_fire":
                c_recs[loc_i]["other_fire_groups"][ki].append({"rel": rel_v})
                if ki == 0:
                    c_recs[loc_i]["other_fire"].append({"text": es, "rel": rel_v})
            else:
                c_recs[loc_i][kind].append({"text": es, "rel": rel_v})
    else:
        cached_outs: List[Optional[str]] = [None] * n_aud
        if gen_parts_dir.is_dir():
            for pp in sorted(gen_parts_dir.glob("part_*.json")):
                po = json.loads(pp.read_text(encoding="utf-8"))
                for off_i, txt in enumerate(po.get("c_outs") or []):
                    pos = int(po["start"]) + off_i
                    if 0 <= pos < n_aud:
                        cached_outs[pos] = txt
        if all(x is not None for x in cached_outs):
            c_outs = [str(x) for x in cached_outs]
            print(f"AUDIT L{layer}: loaded all {n_aud} pre-generated written_long parts from {gen_parts_dir}", flush=True)
        else:
            wl_prompts = [
                rt.tokenize_prompt(rt.compose_prompt(_written_long_3x3_prompt(pat), system=WRITTEN_LONG_3X3_SYSTEM, chat=True, thinking=False))
                for pat in pats
            ]
            raw_c = _generate_raw_ids(rt, lm, wl_prompts, batch_size=max(4, gen_batch // 2), max_new=620, max_batch_tokens=max_gen_tokens)
            c_outs = [tok.decode(ids, skip_special_tokens=True).strip() for ids in raw_c]
        c_parsed = [_parse_tagged_items(txt, limit=3) for txt in c_outs]
        c_seqs, c_tgts, c_meta = [], [], []
        for loc_i, (fd, (f_strs, q_strs)) in enumerate(zip(faces, c_parsed)):
            for kind, lst in (("fire", f_strs), ("quiet", q_strs)):
                for s_txt in lst:
                    e_ids = [bos_id] + [int(t) for t in tok.encode(s_txt, add_special_tokens=False)]
                    if len(e_ids) > 4:
                        c_seqs.append(e_ids[:320])
                        c_tgts.append((layer, int(fd["n"])))
                        c_meta.append((loc_i, kind, -1, 1, s_txt[:220]))
            for ki, off in enumerate(offsets_k3):
                for s_txt in c_parsed[(loc_i + off) % n_aud][0]:
                    e_ids = [bos_id] + [int(t) for t in tok.encode(s_txt, add_special_tokens=False)]
                    if len(e_ids) > 4:
                        c_seqs.append(e_ids[:320])
                        c_tgts.append((layer, int(fd["n"])))
                        c_meta.append((loc_i, "other_fire", ki, 1, s_txt[:220]))
        acts_c = _read_multi_neurons_to_layer(lm, c_seqs, c_tgts, batch_size=8) if c_seqs else []
        c_recs = [{"idx": int(fd["idx"]), "key": fd["key"], "fire": [], "quiet": [], "other_fire": [], "other_fire_groups": [[], [], []]} for fd in faces]
        for (loc_i, kind, ki, start_pos, s_txt), act_v in zip(c_meta, acts_c):
            fd = faces[loc_i]
            sgn = 1.0 if fd["face"] == "pos" else -1.0
            vals = sgn * act_v[start_pos:]
            rel_v = round(float(np.max(vals) / max(float(fd["extreme"]), 1e-6)) if len(vals) else 0.0, 3)
            if kind == "other_fire":
                c_recs[loc_i]["other_fire_groups"][ki].append({"rel": rel_v})
                if ki == 0:
                    c_recs[loc_i]["other_fire"].append({"text": s_txt, "rel": rel_v})
            else:
                c_recs[loc_i][kind].append({"text": s_txt, "rel": rel_v})

    res_c = summarize_counterfactuals(c_recs)
    res_c["mode"] = cfg["causal_mode"]
    res_c["own_holds_ge_minrel"] = own_holds_ge_minrel
    res_c["own_holds_mean"] = own_holds_mean
    res_c["elapsed_s"] = round(time.time() - t0, 2)
    audit_obj = {
        "layer": layer,
        "n_audit_faces": n_aud,
        "summary": res_c,
        "per_face": [{k: v for k, v in r.items() if k != "other_fire_groups"} for r in c_recs],
    }
    assert_no_forbidden_keys(audit_obj)
    audit_path.write_text(json.dumps(audit_obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"AUDIT L{layer} ({cfg['causal_mode']}, {res_c['elapsed_s']}s): fire={res_c['fire_rate']:.3f} "
        f"q={res_c['quiet_fire_rate']:.3f} oth={res_c['other_fire_rate']:.3f} pairW={res_c['paired_fire_gt_quiet_rate']:.3f} "
        f"wilP={res_c['wilcoxon_fire_gt_quiet_p']:.2e} liftFDP05={res_c['lift_fdp05_vs_other_rate']:.1%} oh={own_holds_ge_minrel:.1%}",
        flush=True,
    )
    return audit_obj


# --------------------------------------------------------------------------- Phase 5: Whole-layer read & naming

def read_whole_layer(
    plan: Dict[str, Any],
    out_dir: Path,
    results_dir: Path,
    *,
    trial_faces_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Phase 5 (CPU): Aggregate shards + 2,048 deranged nulls + 128-face causality into summary & named JSONL."""
    results_dir.mkdir(parents=True, exist_ok=True)
    layer = int(plan["layer"])
    all_rows = load_all_shard_rows(plan, out_dir)
    null_rows = [json.loads(ln) for ln in (out_dir / "nulls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    audit_obj = json.loads((out_dir / "audit.json").read_text(encoding="utf-8")) if (out_dir / "audit.json").is_file() else None
    quiets_meta = json.loads((out_dir / "quiets.json").read_text(encoding="utf-8")).get("timings", {}) if (out_dir / "quiets.json").is_file() else {}

    # Pooled accuracy & mass
    own_items = sum(r["n_items"] for r in all_rows)
    own_right = sum(r["own_right"] for r in all_rows)
    own_share = own_right / max(own_items, 1)
    null_items = sum(r["n_items"] for r in null_rows)
    null_right = sum(r["oth_right"] for r in null_rows)
    null_share = null_right / max(null_items, 1)
    p0_emp = max(0.25, null_share)

    s_own_items = sum(r["n_strict"] for r in all_rows)
    s_own_share = sum(r["strict_right"] for r in all_rows) / max(s_own_items, 1)
    s_null_items = sum(r["n_strict"] for r in null_rows)
    s_null_share = sum(r["strict_right"] for r in null_rows) / max(s_null_items, 1)

    own_masses = [m for r in all_rows for m in r["item_masses"]]
    null_masses = [m for r in null_rows for m in r["item_masses"]]
    own_med_mass = float(np.median(own_masses)) if own_masses else 0.0
    null_med_mass = float(np.median(null_masses)) if null_masses else 0.0
    # Weight 50/50 or pooled over scored items (report both own, null, and unweighted 1:1 pooled)
    pooled_med_mass = float(np.median(own_masses + null_masses)) if (own_masses or null_masses) else 0.0

    # Per-face BH against empirical p0_emp & nominal 0.25
    ge8_rows = [r for r in all_rows if int(r["n_items"]) >= 8]
    ge8_nulls = [r for r in null_rows if int(r["n_items"]) >= 8]
    ps_nom = [binom_tail_p(int(r["own_right"]), int(r["n_items"]), p0=0.25) for r in ge8_rows]
    ps_emp = [binom_tail_p(int(r["own_right"]), int(r["n_items"]), p0=p0_emp) for r in ge8_rows]
    qs_nom = _bh_pvals(ps_nom)
    qs_emp = _bh_pvals(ps_emp)

    null_ps_nom = [binom_tail_p(int(r["oth_right"]), int(r["n_items"]), p0=0.25) for r in ge8_nulls]
    null_qs_nom = _bh_pvals(null_ps_nom)
    null_q05_rate = sum(q <= 0.05 for q in null_qs_nom) / max(len(ge8_nulls), 1)
    null_q10_rate = sum(q <= 0.10 for q in null_qs_nom) / max(len(ge8_nulls), 1)

    # Non-parametric empirical FDP against the 2,048 deranged controls!
    own_margins = np.asarray([float(r["own_margin"]) for r in ge8_rows], dtype=np.float64)
    null_margins = np.asarray([float(r["oth_margin"]) for r in ge8_nulls], dtype=np.float64)
    own_accs = np.asarray([int(r["own_right"]) / int(r["n_items"]) for r in ge8_rows], dtype=np.float64)
    null_accs = np.asarray([int(r["oth_right"]) / int(r["n_items"]) for r in ge8_nulls], dtype=np.float64)

    m_fdp05 = ic.empirical_fdp_1d(own_margins, null_margins, alpha=0.05)
    m_fdp10 = ic.empirical_fdp_1d(own_margins, null_margins, alpha=0.10)
    a_fdp05 = ic.empirical_fdp_1d(own_accs - 0.25, null_accs - 0.25, alpha=0.05)
    a_fdp10 = ic.empirical_fdp_1d(own_accs - 0.25, null_accs - 0.25, alpha=0.10)
    m_auc, m_mw_p = mannwhitney_greater(own_margins, null_margins) if len(own_margins) and len(null_margins) else (0.5, 1.0)
    a_auc, a_mw_p = mannwhitney_greater(own_accs, null_accs) if len(own_accs) and len(null_accs) else (0.5, 1.0)

    # Paired Wilcoxon on the 2,048 calibration faces (own vs their matched deranged null)
    own_by_idx = {int(r["idx"]): r for r in all_rows}
    pair_own_a, pair_oth_a = [], []
    for nr in ge8_nulls:
        ow = own_by_idx.get(int(nr["idx"]))
        if ow and int(ow["n_items"]) >= 8:
            pair_own_a.append(int(ow["own_right"]) / int(ow["n_items"]))
            pair_oth_a.append(int(nr["oth_right"]) / int(nr["n_items"]))
    wil_acc_p = float(wilcoxon_greater(np.asarray(pair_own_a), np.asarray(pair_oth_a))) if pair_own_a else 1.0

    # Attach q-values and FDP flags, write L{l}_named.jsonl
    m_sel05 = m_fdp05["selected_mask"]
    a_sel05 = a_fdp05["selected_mask"]
    named_emp_q05: List[Dict[str, Any]] = []
    named_union: List[Dict[str, Any]] = []
    q_emp_by_idx: Dict[int, float] = {}
    for i, r in enumerate(ge8_rows):
        qe = float(qs_emp[i])
        qn = float(qs_nom[i])
        q_emp_by_idx[int(r["idx"])] = qe
        pass_emp_q05 = qe <= 0.05
        pass_emp_q10 = qe <= 0.10
        pass_mfdp05 = bool(m_sel05[i])
        pass_afdp05 = bool(a_sel05[i])
        if pass_emp_q05 or pass_mfdp05:
            rec = {
                "layer": layer,
                "neuron": int(r["n"]),
                "face": r["face"],
                "key": r["key"],
                "track": TRACK_NAME,
                "pattern": r["pattern"],
                "n_items": int(r["n_items"]),
                "own_right": int(r["own_right"]),
                "own_margin": float(r["own_margin"]),
                "n_strict": int(r["n_strict"]),
                "strict_right": int(r["strict_right"]),
                "q_emp": round(qe, 6),
                "q_nom": round(qn, 6),
                "pass_emp_q05": pass_emp_q05,
                "pass_emp_q10": pass_emp_q10,
                "pass_margin_fdp05": pass_mfdp05,
                "pass_acc_fdp05": pass_afdp05,
            }
            assert_no_forbidden_keys(rec)
            named_union.append(rec)
            if pass_emp_q05:
                named_emp_q05.append(rec)

    named_path = results_dir / f"L{layer}_named.jsonl"
    with named_path.open("w", encoding="utf-8") as f:
        for rec in named_union:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Conditional causality breakdown on audit faces using whole-layer q_emp <= 0.05
    audit_cond: Dict[str, Any] = {}
    if audit_obj is not None:
        for tag, pred in (("pass_emp_q05", lambda q: q <= 0.05), ("fail_emp_q05", lambda q: q > 0.05)):
            grp = [r for r in audit_obj["per_face"] if int(r["idx"]) in q_emp_by_idx and pred(q_emp_by_idx[int(r["idx"])])]
            if not grp:
                continue
            fs = [float(x["rel"]) for r in grp for x in r["fire"]]
            qs = [float(x["rel"]) for r in grp for x in r["quiet"]]
            pws = [a > b for r in grp for a, b in zip([float(x["rel"]) for x in r["fire"]], [float(x["rel"]) for x in r["quiet"]])]
            audit_cond[tag] = {
                "n": len(grp),
                "fire_rate": round(float(np.mean([v >= 0.5 for v in fs])) if fs else 0.0, 4),
                "quiet_rate": round(float(np.mean([v >= 0.5 for v in qs])) if qs else 0.0, 4),
                "mean_fire": round(float(np.mean(fs)) if fs else 0.0, 4),
                "mean_quiet": round(float(np.mean(qs)) if qs else 0.0, 4),
                "pair_win": round(float(np.mean(pws)) if pws else 0.0, 4),
            }

    # Cross-check against in_use_4c_trial's 64 faces (if present)
    trial_xcheck: Optional[Dict[str, Any]] = None
    tfp = trial_faces_path or (REPO_ROOT / f"experiments/results/in_use_4c_trial/prereg/faces_L{layer}.txt")
    if tfp.is_file():
        t_ns = {n for n, _ in load_face_list(tfp, layer)}
        in_t = [r for r in ge8_rows if int(r["n"]) in t_ns]
        out_t = [r for r in ge8_rows if int(r["n"]) not in t_ns]
        trial_xcheck = {
            "trial_faces_found": len(in_t),
            "trial_emp_q05_rate": round(sum(q_emp_by_idx[int(r["idx"])] <= 0.05 for r in in_t) / max(len(in_t), 1), 4),
            "rest_faces": len(out_t),
            "rest_emp_q05_rate": round(sum(q_emp_by_idx[int(r["idx"])] <= 0.05 for r in out_t) / max(len(out_t), 1), 4),
        }

    # Sum shard timings
    shard_metas = [
        json.loads((out_dir / "shards" / f"shard_{int(sh['shard']):03d}.meta.json").read_text(encoding="utf-8"))
        for sh in plan["shards"]
    ]
    null_meta = json.loads((out_dir / "nulls.meta.json").read_text(encoding="utf-8")) if (out_dir / "nulls.meta.json").is_file() else {}
    total_gpu_s = (
        float(quiets_meta.get("total_s", 0.0))
        + sum(float(m.get("total_s", 0.0)) for m in shard_metas)
        + float(null_meta.get("elapsed_s", 0.0))
        + float((audit_obj or {}).get("summary", {}).get("elapsed_s", 0.0))
    )

    N_tot = int(plan["total_neurons"])
    n_ge8 = len(ge8_rows)
    summary = {
        "track": TRACK_NAME,
        "kit_version": str(plan.get("kit_version") or KIT_VERSION),
        "judge_prefix": str(plan.get("judge_prefix") or ""),
        "layer": layer,
        "read_at": gp.utc_iso(time.time()),
        "total_neurons": N_tot,
        "eligible_faces": int(plan["eligible_faces"]),
        "faces_ge8": n_ge8,
        "n_shards": int(plan["n_shards"]),
        "canary_sha256": shard_metas[0].get("canary_sha256") if shard_metas else None,
        "config": plan["config"],
        "judge_whole": {
            "own_items": own_items,
            "own_share": round(own_share, 4),
            "null_faces": len(null_rows),
            "null_items": null_items,
            "null_share": round(null_share, 4),
            "own_minus_null": round(own_share - null_share, 4),
            "strict_own_share": round(s_own_share, 4),
            "strict_null_share": round(s_null_share, 4),
            "strict_lead": round(s_own_share - s_null_share, 4),
            "same_token_item_frac": round(s_own_items / max(own_items, 1), 4),
            "own_median_mass": round(own_med_mass, 4),
            "null_median_mass": round(null_med_mass, 4),
            "pooled_median_mass": round(pooled_med_mass, 4),
            "paired_wilcoxon_acc_p": float(f"{wil_acc_p:.3e}"),
            "margin_auc": round(float(m_auc), 4),
            "margin_mw_p": float(f"{m_mw_p:.3e}"),
            "acc_auc": round(float(a_auc), 4),
            "acc_mw_p": float(f"{a_mw_p:.3e}"),
        },
        "yield_whole": {
            "p0_emp": round(p0_emp, 4),
            "emp_q05_count": len(named_emp_q05),
            "emp_q05_of_ge8": round(len(named_emp_q05) / max(n_ge8, 1), 4),
            "emp_q05_of_layer": round(len(named_emp_q05) / max(N_tot, 1), 4),
            "emp_q10_count": sum(q <= 0.10 for q in qs_emp),
            "emp_q10_of_ge8": round(sum(q <= 0.10 for q in qs_emp) / max(n_ge8, 1), 4),
            "emp_q10_of_layer": round(sum(q <= 0.10 for q in qs_emp) / max(N_tot, 1), 4),
            "margin_fdp05_count": int(m_fdp05["count"]),
            "margin_fdp05_of_ge8": round(int(m_fdp05["count"]) / max(n_ge8, 1), 4),
            "margin_fdp05_of_layer": round(int(m_fdp05["count"]) / max(N_tot, 1), 4),
            "margin_fdp10_count": int(m_fdp10["count"]),
            "acc_fdp05_count": int(a_fdp05["count"]),
            "acc_fdp05_of_layer": round(int(a_fdp05["count"]) / max(N_tot, 1), 4),
            "named_union_count": len(named_union),
            "named_union_of_layer": round(len(named_union) / max(N_tot, 1), 4),
            "null_q05_rate": round(null_q05_rate, 4),
            "null_q10_rate": round(null_q10_rate, 4),
        },
        "causality_audit": (audit_obj["summary"] if audit_obj else None),
        "causality_cond_whole_q05": audit_cond,
        "trial_crosscheck": trial_xcheck,
        "timings": {
            "scan_s": round(float(quiets_meta.get("total_s", 0.0)), 1),
            "shards_auth_s": round(sum(float(m.get("auth_s", 0.0)) for m in shard_metas), 1),
            "shards_judge_s": round(sum(float(m.get("judge_s", 0.0)) for m in shard_metas), 1),
            "nulls_s": round(float(null_meta.get("elapsed_s", 0.0)), 1),
            "audit_s": round(float((audit_obj or {}).get("summary", {}).get("elapsed_s", 0.0)), 1),
            "total_gpu_s": round(total_gpu_s, 1),
            "total_gpu_h": round(total_gpu_s / 3600.0, 2),
        },
    }
    assert_no_forbidden_keys(summary)
    sum_path = results_dir / f"L{layer}_whole_summary.json"
    sum_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"READ WHOLE L{layer}: empQ05={summary['yield_whole']['emp_q05_count']} ({summary['yield_whole']['emp_q05_of_layer']:.1%} of layer), "
        f"mFDP05={summary['yield_whole']['margin_fdp05_count']} ({summary['yield_whole']['margin_fdp05_of_layer']:.1%}), "
        f"nullQ05={null_q05_rate:.2%}, GPU={summary['timings']['total_gpu_h']}h -> {sum_path.name}",
        flush=True,
    )
    return summary
