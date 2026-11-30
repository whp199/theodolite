#!/usr/bin/env python3
"""Confirmatory 4-Choice Lower-Layer Natural-Firing Trial (`in_use_4c_trial`).

100% local `google/gemma-4-31B-it-qat-w4a16-ct` (compiled W4A16 unpacker), zero external APIs,
and zero raw corpus text written to disk.

Locked pipeline (fixed before running confirmatory GPU forward passes):
  - Layer schedule:
      * L <= 15      : ctx_before = 60,  drop_k = 8,  causal_mode = "behind_3ctx"
      * 16 <= L <= 22: ctx_before = 112, drop_k = 12, causal_mode = "behind_3ctx"
      * 23 <= L <= 29: ctx_before = 160, drop_k = 12, causal_mode = "written_long"
      * min_rel = 0.3 for outlier-extreme layers {6, 10, 11, 18}, else 0.5
  - Authoring (`doc_h0` fit fold ONLY):
      * Locked direct contrastive author `A1_clean@ctx` (`thinking=False`, `max_new=88`,
        up to 8 `doc_h0` positives + up to 3 GPU-verified `<0.25x` same-token `doc_h0` near-misses).
  - Blind 4-choice near-miss judging (`doc_h1` unseen documents ONLY):
      * Up to `n_test = 12` unseen `doc_h1` events/face (requiring >=8 valid items).
      * Fast window-grouped single-pass `_StopAfterLayer(l)` quiet verification (`<0.25x` across
        span, 3 distinct windows/item, strictly same-token prioritized; `same_token_all` logged).
      * Single-prefill `log P(a/b/c/d)` scoring (`FOUR_CHOICE_STRICT_SYSTEM`, `thinking=False`)
        with `K = 3` deranged same-layer pattern nulls (`3 * N` null faces).
      * Empirical-null calibrated BH (`p0_emp = max(0.25, mean_other_share)`), deranged-null
        BH counts, non-parametric empirical FDP (`accFDP` and `margin_fdp`), and `4c_strict`
        same-token subset audit.
  - Counterfactual causality (`K = 3` other-face nulls):
      * `behind_3ctx` (L <= 22): 3 distinct unseen `doc_h1` contexts x (1 FIRE + 1 QUIET + 3 other FIRE).
      * `written_long` (L >= 23): 3 FIRE + 3 QUIET standalone 60-90 word minimal-pair paragraphs
        + 3x3 other-face FIRE paragraphs, plus conditional lift breakdown on `4c_PASS` vs `4c_FAIL`.
  - Independent per-layer gates `G1–G4` evaluated deterministically from locked `prereg/RULES.md`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_ALLOC_CONF_NAMES = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF")
if not any(os.environ.get(k) for k in _ALLOC_CONF_NAMES):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend import atlas as at_mod  # noqa: E402
from backend import atlas_index as ai  # noqa: E402
from backend import atlas_ops as ao  # noqa: E402
from backend import gap_provenance as gp  # noqa: E402
from backend import input_census as ic  # noqa: E402
from backend import pattern_tests as pt  # noqa: E402
from backend import w4a16_fast  # noqa: E402
from backend.causal_check import language_model, model_device, pad_right  # noqa: E402
from backend.runtime_factory import make_runtime, weights_card  # noqa: E402
from scripts.in_use_common import collect_face_events, load_passages_and_doc_halves  # noqa: E402
from scripts.in_use_context_cpu_probe import _special_token_ids  # noqa: E402
from scripts.in_use_pattern_pilot import (  # noqa: E402
    _StopAfterLayer,
    _read_multi_neurons_to_layer,
    _snippet_text,
    _window_ids,
)
from scripts.in_use_pattern_trial import _bh_pvals, k3_derangement_offsets  # noqa: E402
from scripts.lower_layer_pattern_pilot import (  # noqa: E402
    BEHIND_ONE_CTX_SYSTEM,
    FOUR_CHOICE_STRICT_SYSTEM,
    _behind_one_prompt,
    _four_choice_strict_prompt,
    _parse_tagged_items,
    binom_tail_p,
    build_half_token_index,
    gather_quiet_candidates,
    generate_batch_clean,
    score_choice_prefills,
    select_doc_events_multi,
    summarize_choice_scores,
    summarize_counterfactuals,
)
from scripts.lower_layer_polish_pilot import (  # noqa: E402
    AUTHOR_CLEAN_CONTRASTIVE_SYSTEM,
    _clean_contrastive_prompt,
    _empirical_null_audit,
)

# --------------------------------------------------------------------------- locked layer regime & prompts

OUTLIER_MIN_REL_LAYERS: Set[int] = {6, 10, 11, 18}

WRITTEN_LONG_3X3_SYSTEM = (
    "You are writing realistic long-context minimal-pair passages to test a neuron's firing condition. "
    "Many mid-layer neurons respond to document genre, topic, formatting, or discourse state that builds "
    "up over a full paragraph (60 to 90 words). "
    "Given a neuron's firing pattern, write:\n"
    "- FIRE 1, FIRE 2, FIRE 3: three natural, rich standalone paragraphs (60 to 90 words each) that "
    "thoroughly establish the exact topic, genre, formatting, syntax, or lexical trigger in the pattern.\n"
    "- QUIET 1, QUIET 2, QUIET 3: three matched-length standalone paragraphs (60 to 90 words each) "
    "deliberately written in a DIFFERENT topic/genre/structure with the pattern's specific trigger "
    "COMPLETELY ABSENT, so the neuron stays quiet throughout.\n"
    "CRITICAL: Every QUIET paragraph must completely avoid the triggering topic, format, words, and syntax! "
    "Output ONLY the 6 tagged blocks with NO preamble or commentary:\n"
    "FIRE 1: <<<...>>>\nFIRE 2: <<<...>>>\nFIRE 3: <<<...>>>\n"
    "QUIET 1: <<<...>>>\nQUIET 2: <<<...>>>\nQUIET 3: <<<...>>>"
)


def _written_long_3x3_prompt(pattern: str) -> str:
    return (
        f"Neuron firing pattern:\n{pattern.strip()}\n\n"
        "Write 3 rich standalone FIRE paragraphs (60-90 words each) and 3 completely off-pattern "
        "matched-length QUIET paragraphs (60-90 words each) in this exact format:\n"
        "FIRE 1: <<<...>>>\nFIRE 2: <<<...>>>\nFIRE 3: <<<...>>>\n"
        "QUIET 1: <<<...>>>\nQUIET 2: <<<...>>>\nQUIET 3: <<<...>>>"
    )


def layer_config(layer: int) -> Dict[str, Any]:
    """Locked depth-regime schedule across L0-L29."""
    l = int(layer)
    if l <= 15:
        ctx, drop_k, causal_mode, regime = 60, 8, "behind_3ctx", "early_mid"
    elif l <= 22:
        ctx, drop_k, causal_mode, regime = 112, 12, "behind_3ctx", "early_mid"
    else:
        ctx, drop_k, causal_mode, regime = 160, 12, "written_long", "long_ctx"
    min_rel = 0.3 if l in OUTLIER_MIN_REL_LAYERS else 0.5
    return {
        "layer": l,
        "ctx_before": ctx,
        "drop_k": drop_k,
        "min_rel": min_rel,
        "causal_mode": causal_mode,
        "regime": regime,
    }


# --------------------------------------------------------------------------- window-grouped GPU quiet verifier

@torch.no_grad()
def verify_n_quiets_window_grouped(
    lm: Any,
    layer: int,
    windows: np.ndarray,
    slots: List[Dict[str, Any]],
    *,
    need_per_slot: int = 3,
    batch_size: int = 8,
    first_pass_cands: int = 12,
) -> Dict[str, Any]:
    """Fast window-grouped `_StopAfterLayer(layer)` quiet verification (`< pt.QUIET_BELOW`).

    Groups all `(slot, cand)` checks sharing the same corpus window `wq` into a single causal
    forward pass of `windows[wq, :max_eq]` and reads all target neurons from `cap_l[layer]`
    simultaneously on GPU. Exact causal-attention equivalence to per-candidate forward passes,
    scaling O(#unique windows) rather than O(#faces * #candidates).
    """
    dev = model_device(lm)
    for sl in slots:
        sl["quiets"] = []
        sl["_used_wins"] = set()
        sl["_checked_idx"] = 0

    def _run_slice(cand_hi_fn: Any) -> Tuple[int, int]:
        # Map unique window wq -> (max_eq, list of (slot_idx, cand_idx))
        win_jobs: Dict[int, List[Tuple[int, int, int, int]]] = {}
        win_max_eq: Dict[int, int] = {}
        n_checks = 0
        for s_i, sl in enumerate(slots):
            if len(sl["quiets"]) >= need_per_slot:
                continue
            lo = int(sl["_checked_idx"])
            hi = min(len(sl["cands"]), int(cand_hi_fn(sl)))
            if lo >= hi:
                continue
            for c_i in range(lo, hi):
                wq, aq, lv, sq, eq, _, _, _ = sl["cands"][c_i]
                win_jobs.setdefault(wq, []).append((s_i, c_i, sq, eq))
                if eq > win_max_eq.get(wq, 0):
                    win_max_eq[wq] = eq
                n_checks += 1
            sl["_checked_idx"] = hi

        if not win_jobs:
            return 0, 0

        # Sort unique windows by max_eq for tight batch padding
        ordered_wins = sorted(win_jobs.keys(), key=lambda w: win_max_eq[w])
        cand_rels: Dict[Tuple[int, int], float] = {}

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
                for s_i, c_i, sq, eq in win_jobs[wq]:
                    fd = slots[s_i]["fd"]
                    sgn = 1.0 if fd["face"] == "pos" else -1.0
                    # Slice on GPU and take scalar max
                    seg = act_b[b_i, sq:eq, int(fd["n"])]
                    rel_span = float((sgn * seg).max().item() / max(float(fd["extreme"]), 1e-6))
                    cand_rels[(s_i, c_i)] = rel_span

            del act_b, cap, inp, att
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        # Commit verified quiets strictly in original candidate priority order (same-token before anywhere!)
        for s_i, sl in enumerate(slots):
            if len(sl["quiets"]) >= need_per_slot:
                continue
            for c_i in range(len(sl["cands"])):
                if (s_i, c_i) not in cand_rels:
                    continue
                if len(sl["quiets"]) >= need_per_slot:
                    break
                wq, aq, lv, sq, eq, _, q_txt, ratio = sl["cands"][c_i]
                if wq in sl["_used_wins"]:
                    continue
                rel_span = cand_rels[(s_i, c_i)]
                if rel_span < pt.QUIET_BELOW:
                    sl["quiets"].append({
                        "win": wq, "at": aq, "match": lv,
                        "rel": round(rel_span, 3), "txt": q_txt, "len_ratio": ratio,
                    })
                    sl["_used_wins"].add(wq)

        return len(ordered_wins), n_checks

    w1, c1 = _run_slice(lambda sl: first_pass_cands)
    w2, c2 = _run_slice(lambda sl: len(sl["cands"]))
    return {"pass1_wins": w1, "pass1_checks": c1, "pass2_wins": w2, "pass2_checks": c2}


# --------------------------------------------------------------------------- provenance & privacy guards

FORBIDDEN_CORPUS_KEYS: Set[str] = {
    "fit_snippets", "kept_tail", "a_txt", "b_txt", "fire_txt", "q_txt", "opts", "kept", "dropped",
}


def assert_no_forbidden_keys(obj: Any) -> None:
    found: Set[str] = set()

    def _walk(x: Any) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                if k in FORBIDDEN_CORPUS_KEYS:
                    found.add(str(k))
                _walk(v)
        elif isinstance(x, list):
            for it in x:
                _walk(it)

    _walk(obj)
    if found:
        raise RuntimeError(f"Privacy guard tripped: forbidden raw-corpus keys found: {sorted(found)}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_sumfile(sumfile: Path, base_dir: Path) -> Tuple[bool, List[str]]:
    if not sumfile.is_file():
        return False, [f"missing {sumfile}"]
    errs: List[str] = []
    for line in sumfile.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            errs.append(f"malformed line: {line}")
            continue
        want, rel = parts[0].strip(), parts[1].strip()
        fp = base_dir / rel
        if not fp.is_file():
            errs.append(f"missing file {rel}")
            continue
        got = sha256_file(fp)
        if got != want:
            errs.append(f"hash mismatch for {rel}: want {want[:12]} got {got[:12]}")
    return len(errs) == 0, errs


def check_git_provenance(repo_root: Path) -> Dict[str, Any]:
    def _run(cmd: List[str]) -> str:
        try:
            r = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
            return r.stdout.strip()
        except Exception:
            return ""

    head = _run(["git", "rev-parse", "HEAD"])
    status = _run(["git", "status", "--porcelain"])
    # Tracked modifications only (ignore pre-existing untracked directories outside our tracked files)
    dirty_tracked = [ln for ln in status.splitlines() if ln and not ln.startswith("??")]
    return {
        "head": head,
        "clean_tracked": len(dirty_tracked) == 0,
        "dirty_tracked": dirty_tracked[:20],
    }


def load_face_list(path: Path, layer: int) -> List[Tuple[int, str]]:
    out: List[Tuple[int, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        n_s, fc = [x.strip() for x in line.split(",", 1)]
        assert fc in ("pos", "neg"), f"Invalid face {fc} in {path}"
        out.append((int(n_s), fc))
    return out


# --------------------------------------------------------------------------- locked gate evaluator

def evaluate_gates(
    *,
    cfg: Dict[str, Any],
    n_faces: int,
    res_4c: Dict[str, Any],
    res_4c_strict: Dict[str, Any],
    audit_4c: Dict[str, Any],
    res_causal: Dict[str, Any],
    own_holds_ge_minrel: float,
    g4_provenance_ok: bool,
) -> Dict[str, Any]:
    """Deterministic evaluation of pre-registered gates G1, G2, G3, G4."""
    regime = cfg["regime"]  # "early_mid" (L<=22) or "long_ctx" (L>=23)
    ge8_frac = float(res_4c["faces_ge8"]) / max(n_faces, 1)
    g1_checks = {
        "ge8_frac_ge_090": ge8_frac >= 0.90,
        "pooled_median_mass_ge_090": float(res_4c["pooled_median_mass"]) >= 0.90,
    }
    g1_pass = all(g1_checks.values())

    mean_oth_q05_rate = float(np.mean(audit_4c["other_q05_counts"])) / max(int(res_4c["faces_ge8"]), 1)
    strict_lead = float(res_4c_strict["own_share"]) - float(res_4c_strict["mean_other_share"])
    g2_common = {
        "own_minus_other_ge_010": float(res_4c["own_minus_other"]) >= 0.10,
        "wilcoxon_acc_p_le_1e3": float(res_4c["wilcoxon_acc_p"]) <= 1e-3,
        "margin_mw_p_le_1e3": float(res_4c["margin_mw_p"]) <= 1e-3,
        "strict_lead_ge_008": strict_lead >= 0.08,
        "strict_wilcoxon_p_le_001": float(res_4c_strict["wilcoxon_acc_p"]) <= 0.01,
        "mean_other_q05_rate_le_003": mean_oth_q05_rate <= 0.03,
    }
    if regime == "early_mid":
        g2_yield = {
            "emp_q05_rate_ge_020": float(audit_4c["emp_q05_rate"]) >= 0.20,
        }
    else:
        g2_yield = {
            "emp_q10_rate_ge_015": float(audit_4c["emp_q10_rate"]) >= 0.15,
            "emp_q05_or_mfdp05_ge_010": (
                float(audit_4c["emp_q05_rate"]) >= 0.10
                or float(res_4c["margin_fdp05_rate"]) >= 0.10
                or float(audit_4c["acc_fdp05_rate"]) >= 0.10
            ),
        }
    g2_checks = {**g2_common, **g2_yield}
    g2_pass = all(g2_checks.values())

    if regime == "early_mid":
        g3_checks = {
            "own_holds_ge_minrel_ge_085": float(own_holds_ge_minrel) >= 0.85,
            "mean_fire_gt_quiet_gt_other": (
                float(res_causal["mean_fire_rel"]) > float(res_causal["mean_quiet_rel"])
                and float(res_causal["mean_fire_rel"]) > float(res_causal["mean_other_rel"])
            ),
            "wilcoxon_fire_gt_quiet_p_le_1e3": float(res_causal["wilcoxon_fire_gt_quiet_p"]) <= 1e-3,
            "quiet_fire_rate_le_010": float(res_causal["quiet_fire_rate"]) <= 0.10,
            "other_fire_rate_le_005": float(res_causal["other_fire_rate"]) <= 0.05,
            "lift_fdp05_ge_020": float(res_causal["lift_fdp05_vs_other_rate"]) >= 0.20,
        }
    else:
        cond = res_causal.get("cond_4c_q10") or {}
        p_c = cond.get("pass") or {}
        f_c = cond.get("fail") or {}
        pass_lift = float(p_c.get("mean_fire", 0.0)) - float(p_c.get("mean_quiet", 0.0))
        fail_lift = float(f_c.get("mean_fire", 0.0)) - float(f_c.get("mean_quiet", 0.0))
        g3_checks = {
            "own_holds_ge_minrel_ge_070": float(own_holds_ge_minrel) >= 0.70,
            "mean_fire_gt_quiet_and_other": (
                float(res_causal["mean_fire_rel"]) > float(res_causal["mean_quiet_rel"])
                and float(res_causal["mean_fire_rel"]) > float(res_causal["mean_other_rel"])
            ),
            "paired_fire_gt_quiet_ge_060": float(res_causal["paired_fire_gt_quiet_rate"]) >= 0.60,
            "wilcoxon_fire_gt_quiet_p_le_1e3": float(res_causal["wilcoxon_fire_gt_quiet_p"]) <= 1e-3,
            "quiet_fire_rate_le_005": float(res_causal["quiet_fire_rate"]) <= 0.05,
            "other_fire_rate_le_005": float(res_causal["other_fire_rate"]) <= 0.05,
            "pass_4c_lift_gt_fail_4c_lift": (pass_lift > fail_lift) if (p_c and f_c) else True,
        }
    g3_pass = all(g3_checks.values())

    g4_checks = {"provenance_and_hashes_ok": bool(g4_provenance_ok)}
    g4_pass = bool(g4_provenance_ok)

    return {
        "G1": {"pass": g1_pass, "checks": g1_checks},
        "G2": {"pass": g2_pass, "checks": g2_checks, "mean_other_q05_rate": round(mean_oth_q05_rate, 4)},
        "G3": {"pass": g3_pass, "checks": g3_checks},
        "G4": {"pass": g4_pass, "checks": g4_checks},
        "passed": bool(g1_pass and g2_pass and g3_pass and g4_pass),
    }


# --------------------------------------------------------------------------- main

def main() -> None:
    torch.set_grad_enabled(False)
    ap = argparse.ArgumentParser(description="Confirmatory 4-choice lower-layer natural-firing trial")
    ap.add_argument("--prereg-dir", default="experiments/results/in_use_4c_trial/prereg")
    ap.add_argument("--layers", default="2,10,14,20,26,29")
    ap.add_argument("--out-dir", default="atlas_data/census/trials/in_use_4c")
    ap.add_argument("--results-dir", default="experiments/results/in_use_4c_trial")
    ap.add_argument("--gen-batch", type=int, default=8)
    ap.add_argument("--prefill-batch", type=int, default=12)
    ap.add_argument("--allow-dirty", action="store_true", help="Do not fail G4 on uncommitted files (for dry-runs only)")
    ap.add_argument("--dry-run-unit", action="store_true", help="Run fast CPU unit checks on gates/helpers and exit")
    args = ap.parse_args()

    if args.dry_run_unit:
        # Self-contained unit checks for gates, privacy guard, and layer schedule
        for l_t in (2, 10, 14, 20, 26, 29):
            c = layer_config(l_t)
            assert c["min_rel"] == (0.3 if l_t == 10 else 0.5)
        fake_4c = {"faces_ge8": 64, "pooled_median_mass": 0.99, "own_minus_other": 0.25, "wilcoxon_acc_p": 1e-6, "margin_mw_p": 1e-6, "margin_fdp05_rate": 0.25}
        fake_s = {"own_share": 0.50, "mean_other_share": 0.26, "wilcoxon_acc_p": 1e-4}
        fake_aud = {"emp_q10_rate": 0.35, "emp_q05_rate": 0.30, "other_q05_counts": [0, 1, 0], "acc_fdp05_rate": 0.20}
        fake_c_em = {"mean_fire_rel": 0.30, "mean_quiet_rel": 0.08, "mean_other_rel": 0.03, "wilcoxon_fire_gt_quiet_p": 1e-5, "quiet_fire_rate": 0.03, "other_fire_rate": 0.01, "lift_fdp05_vs_other_rate": 0.35}
        g_em = evaluate_gates(cfg=layer_config(20), n_faces=64, res_4c=fake_4c, res_4c_strict=fake_s, audit_4c=fake_aud, res_causal=fake_c_em, own_holds_ge_minrel=0.92, g4_provenance_ok=True)
        assert g_em["passed"], g_em
        fake_c_lc = {"mean_fire_rel": 0.22, "mean_quiet_rel": 0.08, "mean_other_rel": 0.09, "paired_fire_gt_quiet_rate": 0.72, "wilcoxon_fire_gt_quiet_p": 5e-4, "quiet_fire_rate": 0.0, "other_fire_rate": 0.0, "cond_4c_q10": {"pass": {"mean_fire": 0.30, "mean_quiet": 0.07}, "fail": {"mean_fire": 0.16, "mean_quiet": 0.10}}}
        g_lc = evaluate_gates(cfg=layer_config(29), n_faces=64, res_4c=fake_4c, res_4c_strict=fake_s, audit_4c=fake_aud, res_causal=fake_c_lc, own_holds_ge_minrel=0.80, g4_provenance_ok=True)
        assert g_lc["passed"], g_lc
        assert_no_forbidden_keys({"ok": [{"text": "synthetic"}]})
        try:
            assert_no_forbidden_keys({"opts": {"a": "leak"}})
            raise AssertionError("Privacy guard did not fire")
        except RuntimeError:
            pass
        print("in_use_4c_trial unit checks: ALL OK")
        return

    t0 = time.time()
    t0_iso = gp.utc_iso(t0)
    prereg_dir = Path(args.prereg_dir) if Path(args.prereg_dir).is_absolute() else REPO_ROOT / args.prereg_dir
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else REPO_ROOT / args.out_dir
    results_dir = Path(args.results_dir) if Path(args.results_dir).is_absolute() else REPO_ROOT / args.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Verify preregistration hashes & git cleanliness
    ok_prereg, errs_prereg = check_sumfile(prereg_dir / "SHA256SUMS", prereg_dir)
    ok_code, errs_code = check_sumfile(prereg_dir / "CODE_SHA256SUMS", REPO_ROOT)
    git_prov = check_git_provenance(REPO_ROOT)
    g4_ok = bool(ok_prereg and ok_code and (git_prov["clean_tracked"] or args.allow_dirty))
    if not (ok_prereg and ok_code):
        raise RuntimeError(f"Prereg hash verification failed! prereg={errs_prereg} code={errs_code}")
    if not git_prov["clean_tracked"] and not args.allow_dirty:
        raise RuntimeError(f"Dirty tracked git files: {git_prov['dirty_tracked']}. Commit or pass --allow-dirty for dry runs.")

    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    loaded = load_passages_and_doc_halves(ai.atlas_dir())
    P, act_scale, vocab, windows = loaded["P"], loaded["act_scale"], loaded["vocab"], loaded["windows"]
    doc_id, half_id = loaded["doc_id"], loaded["half_id"]
    pure_h0_mask, pure_h1_mask = loaded["pure_h0_mask"], loaded["pure_h1_mask"]
    bos_id, eos_id = loaded["bos_id"], loaded["eos_id"]

    rt = make_runtime(load_jlens=False).load()
    if getattr(rt, "jpp_lenses", None):
        rt.jpp_lenses.clear()
    if getattr(rt, "eager_model", None) is not None and hasattr(rt.eager_model, "_lens_jacobians"):
        rt.eager_model._lens_jacobians.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    w4a16_fast.install(rt, "compiled", log=print)
    lm = language_model(rt.hf_model)
    tok = rt.tokenizer
    marks = at_mod.passage_marks(tok)
    special_ids = _special_token_ids(bos_id, eos_id)
    h0_idx = build_half_token_index(windows, half_id, doc_id, special_ids, target_half=0, min_at=8, min_after=8)
    h1_idx = build_half_token_index(windows, half_id, doc_id, special_ids, target_half=1, min_at=8, min_after=8)

    abcd_ids = {
        k: [int(tok.encode(s, add_special_tokens=False)[0]) for s in (k, f" {k}", k.upper(), f" {k.upper()}")]
        for k in ("a", "b", "c", "d")
    }

    verdicts: Dict[int, Dict[str, Any]] = {}

    for l in layers:
        verdict_path = results_dir / f"L{l}_verdict.json"
        details_path = out_dir / f"L{l}_details.json"
        if verdict_path.is_file():
            print(f"L{l}: loading completed verdict {verdict_path.name}", flush=True)
            verdicts[l] = json.loads(verdict_path.read_text(encoding="utf-8"))
            continue

        tl0 = time.time()
        timings: Dict[str, float] = {}
        cfg = layer_config(l)
        ctx_before, min_rel, drop_k = cfg["ctx_before"], cfg["min_rel"], cfg["drop_k"]
        rng_np = np.random.default_rng(2026113000 + l)

        face_file = prereg_dir / f"faces_L{l}.txt"
        raw_faces = load_face_list(face_file, l)
        n_want = len(raw_faces)
        faces_data: List[Dict[str, Any]] = []
        for n, fc in raw_faces:
            ev = collect_face_events(P, windows, act_scale, pure_h0_mask, pure_h1_mask, doc_id, half_id, l, n, fc, eos_id=eos_id, bos_id=bos_id, min_rel=min_rel)
            sel = select_doc_events_multi(ev, n_fit=8, n_test=12, n_behind=3, min_behind_at=max(24, drop_k + 16))
            assert sel is not None, f"Locked face L{l}-n{n}{fc} failed select_doc_events_multi"
            fit_evs, test_evs, behind_evs = sel
            own_docs = {int(e["doc_id"]) for e in fit_evs + test_evs + behind_evs}
            faces_data.append({
                "key": f"L{l}-n{n}{'p' if fc == 'pos' else 'm'}",
                "layer": l, "n": int(n), "face": fc,
                "extreme": float(ev["extreme"]),
                "own_windows": ev["own_windows"], "own_docs": own_docs,
                "fit_evs": fit_evs, "test_evs": test_evs, "behind_evs": behind_evs,
            })
        face_keys = [fd["key"] for fd in faces_data]
        print(f"\n=== CONFIRMATORY L{l} (n={n_want}, ctx={ctx_before}, min_rel={min_rel}, causal={cfg['causal_mode']}) ===", flush=True)

        # 1. Verify doc_h0 contrastive near misses (fast window-grouped GPU scan!)
        ts = time.time()
        fit_neg_slots: List[Dict[str, Any]] = []
        for f_idx, fd in enumerate(faces_data):
            for ev in fd["fit_evs"][:4]:
                _, cands_h0 = gather_quiet_candidates(
                    windows=windows, half_id=half_id, doc_id=doc_id, tok=tok, marks=marks,
                    h_idx=h0_idx, target_half=0, fd=fd, ev=ev, before=ctx_before, after=8,
                    rng_np=rng_np, max_per_level=4, allow_anywhere=False,
                )
                fit_neg_slots.append({"f_idx": f_idx, "fd": fd, "cands": cands_h0})
        fit_scan_meta = verify_n_quiets_window_grouped(lm, l, windows, fit_neg_slots, need_per_slot=1, batch_size=8, first_pass_cands=6)
        fit_negs_by_face: Dict[int, List[Tuple[float, str]]] = {i: [] for i in range(n_want)}
        for sl in fit_neg_slots:
            if sl["quiets"]:
                q0 = sl["quiets"][0]
                fit_negs_by_face[sl["f_idx"]].append((float(q0["rel"]), q0["txt"]))
        timings["fit_neg_gpu_s"] = round(time.time() - ts, 2)
        print(f"L{l}: verified {sum(len(v) for v in fit_negs_by_face.values())} doc_h0 quiets in {timings['fit_neg_gpu_s']}s ({fit_scan_meta})", flush=True)

        # 2. Locked single author A1_clean@ctx (doc_h0 ONLY)
        auth_prompts: List[List[int]] = []
        for f_idx, fd in enumerate(faces_data):
            snips_ctx, reads, follows = [], [], []
            for ev in fd["fit_evs"]:
                ids = _window_ids(windows, ev["win"])
                tctx, _, _ = _snippet_text(tok, marks, ids, ev["at"], before=ctx_before, after=8)
                snips_ctx.append((ev["rel"], tctx))
                reads.append(vocab[ids[ev["at"]]])
                if ev["at"] + 1 < len(ids):
                    follows.append(vocab[ids[ev["at"] + 1]])
            pmt = _clean_contrastive_prompt(snips_ctx, fit_negs_by_face[f_idx], reads, follows)
            auth_prompts.append(rt.tokenize_prompt(rt.compose_prompt(pmt, system=AUTHOR_CLEAN_CONTRASTIVE_SYSTEM, chat=True, thinking=False)))
        pats_l, m_auth = generate_batch_clean(rt, lm, auth_prompts, thinking=False, batch_size=int(args.gen_batch), max_new=88)
        pats = {k: p for k, p in zip(face_keys, pats_l)}
        timings["author_s"] = m_auth["elapsed_s"]
        print(f"L{l}: authored {n_want} patterns in {timings['author_s']}s (mean {m_auth['mean_gen_toks']}t)", flush=True)

        # 3. Verify 3 unseen doc_h1 quiets per test slot (fast window-grouped GPU scan!)
        ts = time.time()
        test_slots: List[Dict[str, Any]] = []
        for f_idx, fd in enumerate(faces_data):
            for ev in fd["test_evs"]:
                fire_txt, cands_h1 = gather_quiet_candidates(
                    windows=windows, half_id=half_id, doc_id=doc_id, tok=tok, marks=marks,
                    h_idx=h1_idx, target_half=1, fd=fd, ev=ev, before=ctx_before, after=8,
                    rng_np=rng_np, max_per_level=8, allow_anywhere=True,
                )
                test_slots.append({"f_idx": f_idx, "fd": fd, "ev": ev, "fire_txt": fire_txt, "cands": cands_h1})
        test_scan_meta = verify_n_quiets_window_grouped(lm, l, windows, test_slots, need_per_slot=3, batch_size=8, first_pass_cands=12)
        timings["test_quiet_gpu_s"] = round(time.time() - ts, 2)
        n_q3 = sum(1 for sl in test_slots if len(sl["quiets"]) >= 3)
        print(f"L{l}: verified >=3 doc_h1 quiets on {n_q3}/{len(test_slots)} slots in {timings['test_quiet_gpu_s']}s ({test_scan_meta})", flush=True)

        # 4. Blind 4-choice judging (own + K=3 deranged nulls)
        ts = time.time()
        o1, o2, o3 = k3_derangement_offsets(n_want)
        offsets_k3 = (o1, o2, o3)
        items_4c: List[Dict[str, Any]] = []
        for sl in test_slots:
            if len(sl["quiets"]) < 3:
                continue
            fi = sl["f_idx"]
            other_ks = [face_keys[(fi + off) % n_want] for off in offsets_k3]
            letters = ["a", "b", "c", "d"]
            pos_true = int(rng_np.integers(0, 4))
            tr4 = letters[pos_true]
            q_txts = [sl["quiets"][0]["txt"], sl["quiets"][1]["txt"], sl["quiets"][2]["txt"]]
            same_tok_all = all(sl["quiets"][qi]["match"] != pt.ANYWHERE for qi in range(3))
            opts: Dict[str, str] = {}
            qi = 0
            for j, lt in enumerate(letters):
                opts[lt] = sl["fire_txt"] if j == pos_true else q_txts[qi]
                if j != pos_true:
                    qi += 1
            items_4c.append({"face_key": face_keys[fi], "other_keys": other_ks, "truth": tr4, "opts": opts, "same_token_all": same_tok_all})

        def _enc_4c(key_fn: Any) -> List[List[int]]:
            return [
                rt.tokenize_prompt(rt.compose_prompt(_four_choice_strict_prompt(pats[key_fn(it)], it["opts"]),
                                                     system=FOUR_CHOICE_STRICT_SYSTEM, chat=True, thinking=False))
                for it in items_4c
            ]

        p_bs4 = max(4, int(args.prefill_batch) // 2)
        own_s = score_choice_prefills(rt, lm, _enc_4c(lambda it: it["face_key"]), abcd_ids, batch_size=p_bs4)
        oth_s = [score_choice_prefills(rt, lm, _enc_4c(lambda it, ki_=ki: it["other_keys"][ki_]), abcd_ids, batch_size=p_bs4) for ki in range(3)]
        res_4c = summarize_choice_scores(face_keys=face_keys, items=items_4c, own_scores=own_s, other_scores_k=oth_s, n_choices=4)
        s_idx = [i for i, it in enumerate(items_4c) if it["same_token_all"]]
        res_4c_strict = summarize_choice_scores(
            face_keys=face_keys, items=[items_4c[i] for i in s_idx],
            own_scores=[own_s[i] for i in s_idx], other_scores_k=[[oth_s[ki][i] for i in s_idx] for ki in range(3)], n_choices=4,
        )
        res_4c["same_token_item_frac"] = round(len(s_idx) / max(len(items_4c), 1), 4)
        audit_4c = _empirical_null_audit(res_4c, n_choices=4)
        timings["judge_4c_s"] = round(time.time() - ts, 2)
        print(
            f"L{l} JUDGE 4C ({timings['judge_4c_s']}s): own={res_4c['own_share']:.3f} vs {res_4c['mean_other_share']:.3f} "
            f"(strict={res_4c_strict['own_share']:.3f} vs {res_4c_strict['mean_other_share']:.3f}, sameTok={res_4c['same_token_item_frac']:.1%}) "
            f"empQ10={audit_4c['emp_q10_rate']:.1%} empQ05={audit_4c['emp_q05_rate']:.1%} othQ05={audit_4c['other_q05_counts']} "
            f"accFDP05={audit_4c['acc_fdp05_rate']:.1%} mFDP05={res_4c['margin_fdp05_rate']:.1%} mAUC={res_4c['margin_auc']:.3f} mass={res_4c['pooled_median_mass']:.3f}",
            flush=True,
        )

        # 5. Counterfactual causality + own_holds check at ctx_before
        ts = time.time()
        oh_seqs, oh_tgts, oh_fidx = [], [], []
        for idx_f, fd in enumerate(faces_data):
            for ev in fd["test_evs"][:3]:
                ids_e = _window_ids(windows, ev["win"])
                at_e = int(ev["at"])
                s_e = max(0, at_e - ctx_before)
                seg = [bos_id] + [int(t) for t in ids_e[s_e : at_e + 1]] if (ids_e[s_e] != bos_id) else [int(t) for t in ids_e[s_e : at_e + 1]]
                oh_seqs.append(seg)
                oh_tgts.append((l, fd["n"]))
                oh_fidx.append(idx_f)
        acts_oh = _read_multi_neurons_to_layer(lm, oh_seqs, oh_tgts, batch_size=8)
        own_holds_by_f: List[List[float]] = [[] for _ in range(n_want)]
        for idx_f, act_v in zip(oh_fidx, acts_oh):
            fd = faces_data[idx_f]
            sgn = 1.0 if fd["face"] == "pos" else -1.0
            own_holds_by_f[idx_f].append(round(float((sgn * act_v[-1]) / max(fd["extreme"], 1e-6)), 3))
        own_holds_ge_minrel = round(float(np.mean([sum(1 for v in hs if v >= min_rel) >= 2 for hs in own_holds_by_f])), 4)
        own_holds_mean = round(float(np.mean([v for hs in own_holds_by_f for v in hs])), 4)

        if cfg["causal_mode"] == "behind_3ctx":
            beh_items, beh_prompts = [], []
            for idx_f, fd in enumerate(faces_data):
                for ci, be in enumerate(fd["behind_evs"][:3]):
                    ids_b = _window_ids(windows, be["win"])
                    at0 = int(be["at"])
                    kept = ids_b[: at0 + 1 - drop_k]
                    dropped = ids_b[at0 + 1 - drop_k : at0 + 1]
                    kept_tail_str = "".join(t for t, _ in ao.token_units(tok, kept[-ctx_before:]))
                    first_drop = tok.decode([int(dropped[0])])
                    hint = "Notice the original continuation begins with a newline character." if first_drop.startswith("\n") else (
                        "Notice the original continuation begins with a leading space." if first_drop.startswith(" ") else
                        "Notice the original continuation begins directly with no leading space."
                    )
                    pmt = _behind_one_prompt(pats[fd["key"]], kept_tail_str, hint)
                    beh_prompts.append(rt.tokenize_prompt(rt.compose_prompt(pmt, system=BEHIND_ONE_CTX_SYSTEM, chat=True, thinking=False)))
                    beh_items.append({"idx_f": idx_f, "ci": ci, "fd": fd, "kept": kept, "dropped": dropped})
            c_outs, m_c = generate_batch_clean(rt, lm, beh_prompts, thinking=False, batch_size=int(args.gen_batch), max_new=104)
            c_parsed = [_parse_tagged_items(txt, limit=1) for txt in c_outs]
            c_seqs, c_tgts, c_meta = [], [], []
            for bi, (f_strs, q_strs) in zip(beh_items, c_parsed):
                fd, kept = bi["fd"], bi["kept"]
                for kind, lst in (("fire", f_strs), ("quiet", q_strs)):
                    for es in lst:
                        e_ids = [int(t) for t in tok.encode(es, add_special_tokens=False)]
                        if e_ids and len(kept) + len(e_ids) <= 1024:
                            c_seqs.append(list(kept) + e_ids)
                            c_tgts.append((l, fd["n"]))
                            c_meta.append((bi["idx_f"], kind, -1, len(kept), es[:160]))
                for ki, off in enumerate(offsets_k3):
                    oth_idx = ((bi["idx_f"] + off) % n_want) * 3 + bi["ci"]
                    for es in (c_parsed[oth_idx][0] if oth_idx < len(c_parsed) else []):
                        e_ids = [int(t) for t in tok.encode(es, add_special_tokens=False)]
                        if e_ids and len(kept) + len(e_ids) <= 1024:
                            c_seqs.append(list(kept) + e_ids)
                            c_tgts.append((l, fd["n"]))
                            c_meta.append((bi["idx_f"], "other_fire", ki, len(kept), es[:160]))
            acts_c = _read_multi_neurons_to_layer(lm, c_seqs, c_tgts, batch_size=8) if c_seqs else []
            c_recs = [{"key": fd["key"], "fire": [], "quiet": [], "other_fire": [], "other_fire_groups": [[], [], []]} for fd in faces_data]
            for (idx_f, kind, ki, k_len, es), act_v in zip(c_meta, acts_c):
                fd = faces_data[idx_f]
                sgn = 1.0 if fd["face"] == "pos" else -1.0
                rel_v = round(float(np.max((sgn * act_v[k_len:]) / max(fd["extreme"], 1e-6))) if len(act_v) > k_len else 0.0, 3)
                if kind == "other_fire":
                    c_recs[idx_f]["other_fire_groups"][ki].append({"rel": rel_v})
                    if ki == 0:
                        c_recs[idx_f]["other_fire"].append({"text": es, "rel": rel_v})
                else:
                    c_recs[idx_f][kind].append({"text": es, "rel": rel_v})
        else:
            wl_prompts = [
                rt.tokenize_prompt(rt.compose_prompt(_written_long_3x3_prompt(pats[fd["key"]]),
                                                     system=WRITTEN_LONG_3X3_SYSTEM, chat=True, thinking=False))
                for fd in faces_data
            ]
            c_outs, m_c = generate_batch_clean(rt, lm, wl_prompts, thinking=False, batch_size=max(4, int(args.gen_batch) // 2), max_new=620)
            c_parsed = [_parse_tagged_items(txt, limit=3) for txt in c_outs]
            c_seqs, c_tgts, c_meta = [], [], []
            for idx_f, (fd, (f_strs, q_strs)) in enumerate(zip(faces_data, c_parsed)):
                for kind, lst in (("fire", f_strs), ("quiet", q_strs)):
                    for s_txt in lst:
                        e_ids = [bos_id] + [int(t) for t in tok.encode(s_txt, add_special_tokens=False)]
                        if len(e_ids) > 4:
                            c_seqs.append(e_ids[:320])
                            c_tgts.append((l, fd["n"]))
                            c_meta.append((idx_f, kind, -1, 1, s_txt[:220]))
                for ki, off in enumerate(offsets_k3):
                    for s_txt in c_parsed[(idx_f + off) % n_want][0]:
                        e_ids = [bos_id] + [int(t) for t in tok.encode(s_txt, add_special_tokens=False)]
                        if len(e_ids) > 4:
                            c_seqs.append(e_ids[:320])
                            c_tgts.append((l, fd["n"]))
                            c_meta.append((idx_f, "other_fire", ki, 1, s_txt[:220]))
            acts_c = _read_multi_neurons_to_layer(lm, c_seqs, c_tgts, batch_size=8) if c_seqs else []
            c_recs = [{"key": fd["key"], "fire": [], "quiet": [], "other_fire": [], "other_fire_groups": [[], [], []]} for fd in faces_data]
            for (idx_f, kind, ki, start_pos, s_txt), act_v in zip(c_meta, acts_c):
                fd = faces_data[idx_f]
                sgn = 1.0 if fd["face"] == "pos" else -1.0
                vals = sgn * act_v[start_pos:]
                rel_v = round(float(np.max(vals) / max(fd["extreme"], 1e-6)) if len(vals) else 0.0, 3)
                if kind == "other_fire":
                    c_recs[idx_f]["other_fire_groups"][ki].append({"rel": rel_v})
                    if ki == 0:
                        c_recs[idx_f]["other_fire"].append({"text": s_txt, "rel": rel_v})
                else:
                    c_recs[idx_f][kind].append({"text": s_txt, "rel": rel_v})

        res_causal = summarize_counterfactuals(c_recs)
        res_causal["mode"] = cfg["causal_mode"]
        res_causal["own_holds_ge_minrel"] = own_holds_ge_minrel
        res_causal["own_holds_mean"] = own_holds_mean
        res_causal["gen_meta"] = m_c

        # Conditional causality breakdown on 4c passing (emp_q<=0.10) vs failing faces
        p0_emp = float(audit_4c["p0_emp"])
        ps4 = [binom_tail_p(res_4c["per_face"][fk]["own_right"], res_4c["per_face"][fk]["n"], p0=p0_emp) for fk in face_keys if fk in res_4c["per_face"]]
        qs4_map = dict(zip([fk for fk in face_keys if fk in res_4c["per_face"]], _bh_pvals(ps4)))
        cond: Dict[str, Any] = {}
        for tag, pred in (("pass", lambda q: q <= 0.10), ("fail", lambda q: q > 0.10)):
            idxs = [i for i, fk in enumerate(face_keys) if fk in qs4_map and pred(qs4_map[fk])]
            if not idxs:
                continue
            fs = [x["rel"] for i in idxs for x in c_recs[i]["fire"]]
            qs = [x["rel"] for i in idxs for x in c_recs[i]["quiet"]]
            pws = [a > b for i in idxs for a, b in zip([x["rel"] for x in c_recs[i]["fire"]], [x["rel"] for x in c_recs[i]["quiet"]])]
            cond[tag] = {
                "n": len(idxs),
                "fire_rate": round(float(np.mean([v >= 0.5 for v in fs])) if fs else 0.0, 4),
                "quiet_rate": round(float(np.mean([v >= 0.5 for v in qs])) if qs else 0.0, 4),
                "mean_fire": round(float(np.mean(fs)) if fs else 0.0, 4),
                "mean_quiet": round(float(np.mean(qs)) if qs else 0.0, 4),
                "pair_win": round(float(np.mean(pws)) if pws else 0.0, 4),
            }
        res_causal["cond_4c_q10"] = cond
        timings["causal_s"] = round(time.time() - ts, 2)
        timings["layer_total_s"] = round(time.time() - tl0, 2)

        gates = evaluate_gates(
            cfg=cfg, n_faces=n_want, res_4c=res_4c, res_4c_strict=res_4c_strict,
            audit_4c=audit_4c, res_causal=res_causal, own_holds_ge_minrel=own_holds_ge_minrel, g4_provenance_ok=g4_ok,
        )

        print(
            f"L{l} CAUSAL ({cfg['causal_mode']}, {timings['causal_s']}s): fire={res_causal['fire_rate']:.3f} q={res_causal['quiet_fire_rate']:.3f} "
            f"oth={res_causal['other_fire_rate']:.3f} mF={res_causal['mean_fire_rel']:.3f} mQ={res_causal['mean_quiet_rel']:.3f} "
            f"pairW={res_causal['paired_fire_gt_quiet_rate']:.3f} wilP={res_causal['wilcoxon_fire_gt_quiet_p']:.2e} "
            f"liftFDP05={res_causal['lift_fdp05_vs_other_rate']:.1%} own_holds={own_holds_ge_minrel:.1%} | "
            f"VERDICT: {'PASS' if gates['passed'] else 'FAIL'} (G1={gates['G1']['pass']} G2={gates['G2']['pass']} G3={gates['G3']['pass']} G4={gates['G4']['pass']})",
            flush=True,
        )

        verdict = {
            "layer": l,
            "registered": True,
            "started_at": t0_iso,
            "finished_at": gp.utc_iso(time.time()),
            "model": rt.model_id,
            "weights": weights_card(rt),
            "config": cfg,
            "n_faces": n_want,
            "provenance": {
                "git": git_prov,
                "prereg_sha256_ok": ok_prereg,
                "code_sha256_ok": ok_code,
                "faces_file_sha256": sha256_file(face_file),
            },
            "timings": timings,
            "scan_meta": {"fit_h0": fit_scan_meta, "test_h1": test_scan_meta},
            "author_meta": m_auth,
            "judge_4c": {k: v for k, v in res_4c.items() if k != "per_face"},
            "judge_4c_strict": {k: v for k, v in res_4c_strict.items() if k != "per_face"},
            "audit_4c": audit_4c,
            "causality": res_causal,
            "gates": gates,
            "passed": gates["passed"],
        }
        details = {
            "layer": l,
            "config": cfg,
            "per_face": {
                fk: {
                    "pattern": pats[fk],
                    "bn_4c": res_4c["per_face"].get(fk),
                    "bn_4c_strict": res_4c_strict["per_face"].get(fk),
                    "own_holds": own_holds_by_f[i],
                    "causal": {k: v for k, v in c_recs[i].items() if k != "other_fire_groups"},
                }
                for i, fk in enumerate(face_keys)
            },
        }
        assert_no_forbidden_keys(verdict)
        assert_no_forbidden_keys(details)
        verdict_path.write_text(json.dumps(verdict, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        details_path.write_text(json.dumps(details, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        verdicts[l] = verdict

    peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    print(f"\nCONFIRMATORY RUN COMPLETE in {round(time.time() - t0, 1)}s | peak VRAM {peak_gib} GiB", flush=True)
    for l in layers:
        v = verdicts[l]
        g = v["gates"]
        print(f"  L{l:02d}: {'PASS' if v['passed'] else 'FAIL'} (G1={g['G1']['pass']} G2={g['G2']['pass']} G3={g['G3']['pass']} G4={g['G4']['pass']})")


if __name__ == "__main__":
    main()
