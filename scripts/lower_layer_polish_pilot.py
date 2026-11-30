#!/usr/bin/env python3
"""Exploratory Polish Pilot before locking `in_use_4c_trial` (L10@r03, L20@112, L26@160, L29@160).

Strictly exploratory (`exploratory: true`, `registered: false`, `gates_nothing: true`).
Never modifies protected census/volunteer files and never saves raw corpus text to disk.

Reuses the exact 24 exploratory faces from `L20_pilot.json`, `L26_pilot.json`, and `L29_pilot.json`
(burning ZERO fresh faces on those layers!) plus 24 fresh `min_rel=0.3` faces on outlier layer `L10`:
  1. Compares direct `A0@ctx` (8 positives, `thinking=False`) vs `A1_clean@ctx` (8 positives +
     3 GPU-verified `doc_h0` negatives without orthographic-quirk nudging, `thinking=False`)
     directly under 4-choice (`a/b/c/d`, K=3 deranged nulls, all-items + `4c_strict` same-token).
  2. Tests `ctx_before=160` at `L26` and `L29` (`own_holds` retention + 4-choice accuracy/yield).
  3. Tests `written_long` (2 FIRE + 2 QUIET standalone 60-100 word genre/context-rich minimal-pair
     paragraphs, K=3 other-face nulls) at `L20, L26, L29` + `behind_3ctx` at `L10@r03`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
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
from backend.causal_check import language_model  # noqa: E402
from backend.runtime_factory import make_runtime, weights_card  # noqa: E402
from scripts.in_use_common import (  # noqa: E402
    collect_face_events,
    layer_face_counts_vectorized,
    load_passages_and_doc_halves,
)
from scripts.in_use_context_cpu_probe import _special_token_ids  # noqa: E402
from scripts.in_use_pattern_pilot import (  # noqa: E402
    AUTHOR_SYSTEM,
    _author_prompt,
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
    _load_all_exclusions,
    _parse_tagged_items,
    binom_tail_p,
    build_half_token_index,
    gather_quiet_candidates,
    generate_batch_clean,
    score_choice_prefills,
    select_doc_events_multi,
    summarize_choice_scores,
    summarize_counterfactuals,
    verify_n_quiets_gpu,
)

# --------------------------------------------------------------------------- prompts

AUTHOR_CLEAN_CONTRASTIVE_SYSTEM = (
    "You are an interpretability researcher finding when a single feed-forward neuron in a language "
    "model fires. You are given: (A) passages where the neuron FIRES STRONGLY on the [[marked]] "
    "word-piece, and (B) a few matched near-miss passages containing the SAME [[marked]] word-piece "
    "where the neuron STAYS QUIET (<0.25x). "
    "Write ONE crisp, concrete plain-English firing description (1 to 2 sentences, at most 60 words) "
    "covering what unites the firing passages in (A) and separates them from (B). "
    "Focus on the true semantic topic, document genre/format, syntactic role, phrase, or word-structure "
    "shared across (A). Do NOT invent brittle orthographic rules (like 'followed by a lowercase letter' "
    "or 'followed by a consonant') unless every firing example genuinely shares an exact token/punctuation trigger. "
    "If (A) splits into 2 distinct senses, name BOTH succinctly. "
    "Output ONLY the 1-2 sentence description with no preamble, labels, or bullet points."
)

WRITTEN_LONG_SYSTEM = (
    "You are writing realistic long-context minimal-pair passages to test a neuron's firing condition. "
    "Many mid-layer neurons respond to document genre, topic, formatting, or discourse state that only "
    "builds up over a full paragraph (60 to 100 words). "
    "Given a neuron's firing pattern, write:\n"
    "- FIRE 1 and FIRE 2: two natural, rich standalone paragraphs (60 to 100 words each) that thoroughly "
    "establish the exact topic, genre, formatting, syntax, or lexical trigger described in the pattern.\n"
    "- QUIET 1 and QUIET 2: two matched-length standalone paragraphs (60 to 100 words each) deliberately "
    "written in a DIFFERENT topic/genre/structure with the pattern's specific trigger COMPLETELY ABSENT, "
    "so the neuron should stay quiet throughout.\n"
    "CRITICAL: Every QUIET paragraph must completely avoid the triggering topic, format, words, and syntax! "
    "Output ONLY the 4 tagged blocks with NO preamble or commentary:\n"
    "FIRE 1: <<<...>>>\nFIRE 2: <<<...>>>\nQUIET 1: <<<...>>>\nQUIET 2: <<<...>>>"
)


def _clean_contrastive_prompt(
    fit_pos: Sequence[Tuple[float, str]],
    fit_neg: Sequence[Tuple[float, str]],
    reads: Sequence[str],
    follows: Sequence[str],
) -> str:
    lines = [
        f"Summary of strongest firings: peak tokens include {', '.join(reads[:6]) or 'varied'}; "
        f"next tokens include {', '.join(follows[:6]) or 'varied'}.",
        "",
        "A) Passages where the neuron FIRES STRONGLY on the [[marked]] word-piece:",
    ]
    for i, (rel, txt) in enumerate(fit_pos[:8], 1):
        lines.append(f"{i}. ({rel:.2f}x): {txt.replace(chr(10), '⏎')}")
    lines += [
        "",
        "B) Near-miss passages with the SAME [[marked]] word-piece where it STAYS QUIET (<0.25x):",
    ]
    if fit_neg:
        for i, (rel, txt) in enumerate(fit_neg[:3], 1):
            lines.append(f"{i}. ({rel:.2f}x): {txt.replace(chr(10), '⏎')}")
    else:
        lines.append("(No same-token quiet near misses found in fit fold.)")
    lines += [
        "",
        "Example 1 output style: The comma closing a long introductory clause before the main subject, or 'such' directly after an introductory phrase.",
        "Example 2 output style: Tokens appearing within an indented block of source code or a structured recipe ingredient list.",
        "",
        "Write ONLY the concise 1-2 sentence firing description:",
    ]
    return "\n".join(lines)


def _written_long_prompt(pattern: str) -> str:
    return (
        f"Neuron firing pattern:\n{pattern.strip()}\n\n"
        "Write 2 rich standalone FIRE paragraphs (60-100 words each) and 2 completely off-pattern "
        "matched-length QUIET paragraphs (60-100 words each) in this exact format:\n"
        "FIRE 1: <<<...>>>\nFIRE 2: <<<...>>>\nQUIET 1: <<<...>>>\nQUIET 2: <<<...>>>"
    )


def _ctx_cfg(layer: int) -> Tuple[int, float, int]:
    """Return (ctx_before, min_rel, drop_k) for polish layer."""
    if layer == 10:
        return 60, 0.3, 8
    if layer == 20:
        return 112, 0.5, 12
    return 160, 0.5, 12  # L26, L29


def _empirical_null_audit(res_4c: Dict[str, Any], n_choices: int = 4) -> Dict[str, Any]:
    """Compute empirical-p0 BH q10/q05, deranged-null BH q10/q05 counts, and non-parametric accFDP."""
    p0_nom = 1.0 / float(n_choices)
    p0_emp = max(p0_nom, float(res_4c["mean_other_share"]))
    pf = res_4c["per_face"]
    own_ps_emp = []
    own_accs, null_accs = [], []
    oth_ps_k: List[List[float]] = [[], [], []]
    for fv in pf.values():
        n = int(fv["n"])
        if n < 8:
            continue
        own_ps_emp.append(binom_tail_p(int(fv["own_right"]), n, p0=p0_emp))
        own_accs.append(float(fv["own_right"]) / n)
        for ki, o_r in enumerate(fv["oth_rights"]):
            oth_ps_k[ki].append(binom_tail_p(int(o_r), n, p0=p0_nom))
            null_accs.append(float(o_r) / n)
    q_emp = _bh_pvals(own_ps_emp)
    oq10 = [sum(q <= 0.10 for q in _bh_pvals(ps)) for ps in oth_ps_k]
    oq05 = [sum(q <= 0.05 for q in _bh_pvals(ps)) for ps in oth_ps_k]
    af05 = ic.empirical_fdp_1d(np.asarray(own_accs) - p0_nom, np.asarray(null_accs) - p0_nom, alpha=0.05)
    af10 = ic.empirical_fdp_1d(np.asarray(own_accs) - p0_nom, np.asarray(null_accs) - p0_nom, alpha=0.10)
    m = max(len(q_emp), 1)
    return {
        "p0_emp": round(p0_emp, 4),
        "emp_q10_rate": round(sum(q <= 0.10 for q in q_emp) / m, 4),
        "emp_q05_rate": round(sum(q <= 0.05 for q in q_emp) / m, 4),
        "other_q10_counts": oq10,
        "other_q05_counts": oq05,
        "acc_fdp05_rate": round(int(af05["count"]) / m, 4),
        "acc_fdp10_rate": round(int(af10["count"]) / m, 4),
    }


def main() -> None:
    torch.set_grad_enabled(False)
    ap = argparse.ArgumentParser(description="Exploratory polish pilot for lower-layer 4-choice census")
    ap.add_argument("--layers", default="10,20,26,29")
    ap.add_argument("--n-faces", type=int, default=24)
    ap.add_argument("--gen-batch", type=int, default=8)
    ap.add_argument("--prefill-batch", type=int, default=12)
    ap.add_argument("--out-dir", default="experiments/results/lower_layer_polish_pilot")
    ap.add_argument("--reuse-dir", default="experiments/results/lower_layer_pattern_pilot")
    args = ap.parse_args()

    t0 = time.time()
    t0_iso = gp.utc_iso(t0)
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else REPO_ROOT / args.out_dir
    reuse_dir = Path(args.reuse_dir) if Path(args.reuse_dir).is_absolute() else REPO_ROOT / args.reuse_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    n_want = int(args.n_faces)

    loaded = load_passages_and_doc_halves(ai.atlas_dir())
    P, act_scale, vocab, windows = loaded["P"], loaded["act_scale"], loaded["vocab"], loaded["windows"]
    doc_id, half_id = loaded["doc_id"], loaded["half_id"]
    pure_h0_mask, pure_h1_mask = loaded["pure_h0_mask"], loaded["pure_h1_mask"]
    bos_id, eos_id = loaded["bos_id"], loaded["eos_id"]

    excl = _load_all_exclusions()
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

    all_layers_out: Dict[str, Any] = {}

    for l in layers:
        ckpt_path = out_dir / f"L{l}_polish.json"
        if ckpt_path.is_file():
            print(f"L{l}: loading existing checkpoint {ckpt_path.name}", flush=True)
            all_layers_out[str(l)] = json.loads(ckpt_path.read_text(encoding="utf-8"))
            continue

        tl0 = time.time()
        timings: Dict[str, float] = {}
        ctx_before, min_rel, drop_k = _ctx_cfg(l)
        rng_np = np.random.default_rng(2026112950 + l)

        # Reuse exact exploratory pilot faces for L20/L26/L29 (zero fresh faces burned!), draw fresh for L10@r03
        reuse_p = reuse_dir / f"L{l}_pilot.json"
        faces_data: List[Dict[str, Any]] = []
        if reuse_p.is_file():
            prev = json.loads(reuse_p.read_text(encoding="utf-8"))
            reused = True
            for fk in prev["face_keys"][:n_want]:
                m = re.match(r"^L(\d+)-n(\d+)([pm])$", fk)
                assert m
                n = int(m.group(2))
                fc = "pos" if m.group(3) == "p" else "neg"
                ev = collect_face_events(P, windows, act_scale, pure_h0_mask, pure_h1_mask, doc_id, half_id, l, n, fc, eos_id=eos_id, bos_id=bos_id, min_rel=min_rel)
                sel = select_doc_events_multi(ev, n_fit=8, n_test=10, n_behind=3, min_behind_at=max(24, drop_k + 16))
                assert sel is not None, f"Reused face {fk} failed select_doc_events_multi"
                fit_evs, test_evs, behind_evs = sel
                own_docs = {int(e["doc_id"]) for e in fit_evs + test_evs + behind_evs}
                faces_data.append({
                    "key": fk, "layer": l, "n": n, "face": fc, "extreme": float(ev["extreme"]),
                    "own_windows": ev["own_windows"], "own_docs": own_docs,
                    "fit_evs": fit_evs, "test_evs": test_evs, "behind_evs": behind_evs,
                })
        else:
            reused = False
            cnt = layer_face_counts_vectorized(P, windows, act_scale, half_id, pure_h0_mask, pure_h1_mask, l, eos_id=eos_id, bos_id=bos_id, min_rel=min_rel)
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
            for idx in rng_np.permutation(len(cands)):
                n, fc = cands[int(idx)]
                ev = collect_face_events(P, windows, act_scale, pure_h0_mask, pure_h1_mask, doc_id, half_id, l, n, fc, eos_id=eos_id, bos_id=bos_id, min_rel=min_rel)
                sel = select_doc_events_multi(ev, n_fit=8, n_test=10, n_behind=3, min_behind_at=max(24, drop_k + 16))
                if sel is None:
                    continue
                fit_evs, test_evs, behind_evs = sel
                own_docs = {int(e["doc_id"]) for e in fit_evs + test_evs + behind_evs}
                faces_data.append({
                    "key": f"L{l}-n{n}{'p' if fc == 'pos' else 'm'}", "layer": l, "n": int(n), "face": fc,
                    "extreme": float(ev["extreme"]), "own_windows": ev["own_windows"], "own_docs": own_docs,
                    "fit_evs": fit_evs, "test_evs": test_evs, "behind_evs": behind_evs,
                })
                if len(faces_data) >= n_want:
                    break
            faces_data.sort(key=lambda x: (x["n"], x["face"]))

        assert len(faces_data) == n_want
        face_keys = [fd["key"] for fd in faces_data]
        print(f"\n=== POLISH L{l} (n={n_want}, ctx={ctx_before}, min_rel={min_rel}, reused={reused}) ===", flush=True)

        # 1. Verify doc_h0 contrastive near misses (3 per face)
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
        verify_n_quiets_gpu(lm, l, fit_neg_slots, need_per_slot=1, batch_size=8)
        fit_negs_by_face: Dict[int, List[Tuple[float, str]]] = {i: [] for i in range(n_want)}
        for sl in fit_neg_slots:
            if sl["quiets"]:
                q0 = sl["quiets"][0]
                fit_negs_by_face[sl["f_idx"]].append((float(q0["rel"]), q0["txt"]))
        timings["fit_neg_gpu_s"] = round(time.time() - ts, 2)

        # 2. Author A0@ctx (8 positives, direct) vs A1_clean@ctx (8 positives + 3 clean negatives, direct)
        a0_prompts: List[List[int]] = []
        a1_prompts: List[List[int]] = []
        for f_idx, fd in enumerate(faces_data):
            snips_ctx, reads, follows = [], [], []
            for ev in fd["fit_evs"]:
                ids = _window_ids(windows, ev["win"])
                tctx, _, _ = _snippet_text(tok, marks, ids, ev["at"], before=ctx_before, after=8)
                snips_ctx.append((ev["rel"], tctx))
                reads.append(vocab[ids[ev["at"]]])
                if ev["at"] + 1 < len(ids):
                    follows.append(vocab[ids[ev["at"] + 1]])
            p0 = _author_prompt(fd["key"], snips_ctx, reads, follows)
            p1 = _clean_contrastive_prompt(snips_ctx, fit_negs_by_face[f_idx], reads, follows)
            a0_prompts.append(rt.tokenize_prompt(rt.compose_prompt(p0, system=AUTHOR_SYSTEM, chat=True, thinking=False)))
            a1_prompts.append(rt.tokenize_prompt(rt.compose_prompt(p1, system=AUTHOR_CLEAN_CONTRASTIVE_SYSTEM, chat=True, thinking=False)))

        pats_a0_l, m_a0 = generate_batch_clean(rt, lm, a0_prompts, thinking=False, batch_size=int(args.gen_batch), max_new=88)
        print(f"L{l}: A0@{ctx_before} done in {m_a0['elapsed_s']}s (mean {m_a0['mean_gen_toks']}t)", flush=True)
        pats_a1_l, m_a1 = generate_batch_clean(rt, lm, a1_prompts, thinking=False, batch_size=int(args.gen_batch), max_new=88)
        print(f"L{l}: A1_clean@{ctx_before} done in {m_a1['elapsed_s']}s (mean {m_a1['mean_gen_toks']}t)", flush=True)
        pats_a0 = {k: p for k, p in zip(face_keys, pats_a0_l)}
        pats_a1 = {k: p for k, p in zip(face_keys, pats_a1_l)}
        timings["auth_a0_s"] = m_a0["elapsed_s"]
        timings["auth_a1_s"] = m_a1["elapsed_s"]

        # 3. Verify 3 unseen doc_h1 quiets per test slot at ctx_before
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
        verify_n_quiets_gpu(lm, l, test_slots, need_per_slot=3, batch_size=8)
        timings["test_quiet_gpu_s"] = round(time.time() - ts, 2)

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

        def _enc_4c(pats: Dict[str, str], key_fn: Any) -> List[List[int]]:
            return [
                rt.tokenize_prompt(rt.compose_prompt(_four_choice_strict_prompt(pats[key_fn(it)], it["opts"]),
                                                     system=FOUR_CHOICE_STRICT_SYSTEM, chat=True, thinking=False))
                for it in items_4c
            ]

        p_bs4 = max(4, int(args.prefill_batch) // 2)
        s_idx = [i for i, it in enumerate(items_4c) if it["same_token_all"]]

        def _score_4c_arm(pats: Dict[str, str]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
            own_s = score_choice_prefills(rt, lm, _enc_4c(pats, lambda it: it["face_key"]), abcd_ids, batch_size=p_bs4)
            oth_s = [score_choice_prefills(rt, lm, _enc_4c(pats, lambda it, ki_=ki: it["other_keys"][ki_]), abcd_ids, batch_size=p_bs4) for ki in range(3)]
            r_all = summarize_choice_scores(face_keys=face_keys, items=items_4c, own_scores=own_s, other_scores_k=oth_s, n_choices=4)
            r_strict = summarize_choice_scores(
                face_keys=face_keys, items=[items_4c[i] for i in s_idx],
                own_scores=[own_s[i] for i in s_idx], other_scores_k=[[oth_s[ki][i] for i in s_idx] for ki in range(3)], n_choices=4,
            )
            r_all["same_token_item_frac"] = round(len(s_idx) / max(len(items_4c), 1), 4)
            audit = _empirical_null_audit(r_all, n_choices=4)
            return r_all, r_strict, audit

        ts = time.time()
        res_a0_4c, res_a0_4c_s, aud_a0 = _score_4c_arm(pats_a0)
        timings["judge_a0_4c_s"] = round(time.time() - ts, 2)

        ts = time.time()
        res_a1_4c, res_a1_4c_s, aud_a1 = _score_4c_arm(pats_a1)
        timings["judge_a1_4c_s"] = round(time.time() - ts, 2)

        print(
            f"L{l} 4C A0@{ctx_before}: own={res_a0_4c['own_share']:.3f} vs {res_a0_4c['mean_other_share']:.3f} "
            f"(strict={res_a0_4c_s['own_share']:.3f} vs {res_a0_4c_s['mean_other_share']:.3f}) "
            f"q10={res_a0_4c['q10_rate']:.1%} q05={res_a0_4c['q05_rate']:.1%} empQ05={aud_a0['emp_q05_rate']:.1%} "
            f"accFDP05={aud_a0['acc_fdp05_rate']:.1%} othQ05={aud_a0['other_q05_counts']} mAUC={res_a0_4c['margin_auc']:.3f} mass={res_a0_4c['pooled_median_mass']:.3f}",
            flush=True,
        )
        print(
            f"L{l} 4C A1@{ctx_before}: own={res_a1_4c['own_share']:.3f} vs {res_a1_4c['mean_other_share']:.3f} "
            f"(strict={res_a1_4c_s['own_share']:.3f} vs {res_a1_4c_s['mean_other_share']:.3f}) "
            f"q10={res_a1_4c['q10_rate']:.1%} q05={res_a1_4c['q05_rate']:.1%} empQ05={aud_a1['emp_q05_rate']:.1%} "
            f"accFDP05={aud_a1['acc_fdp05_rate']:.1%} othQ05={aud_a1['other_q05_counts']} mAUC={res_a1_4c['margin_auc']:.3f} mass={res_a1_4c['pooled_median_mass']:.3f}",
            flush=True,
        )

        # Pick better-performing author patterns for causality test on this layer
        best_arm = "A1_clean" if res_a1_4c["own_share"] >= res_a0_4c["own_share"] else "A0"
        pats_best = pats_a1 if best_arm == "A1_clean" else pats_a0
        res_best_4c = res_a1_4c if best_arm == "A1_clean" else res_a0_4c

        # 4. Causality: written_long (60-100w paragraphs) on L20/L26/L29; behind_3ctx on L10@r03; plus own_holds at ctx_before
        causal_out: Dict[str, Any] = {"author_used": best_arm}
        ts = time.time()
        # First check own_holds at ctx_before on 3 unseen doc_h1 events per face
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
        causal_out["own_holds_ge_05_frac"] = round(float(np.mean([sum(1 for v in hs if v >= 0.5) >= 2 for hs in own_holds_by_f])), 4)
        causal_out["own_holds_ge_minrel_frac"] = round(float(np.mean([sum(1 for v in hs if v >= min_rel) >= 2 for hs in own_holds_by_f])), 4)
        causal_out["own_holds_mean"] = round(float(np.mean([v for hs in own_holds_by_f for v in hs])), 4)

        if l == 10:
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
                    pmt = _behind_one_prompt(pats_best[fd["key"]], kept_tail_str, hint)
                    beh_prompts.append(rt.tokenize_prompt(rt.compose_prompt(pmt, system=BEHIND_ONE_CTX_SYSTEM, chat=True, thinking=False)))
                    beh_items.append({"idx_f": idx_f, "ci": ci, "fd": fd, "kept": kept, "dropped": dropped})
            beh_outs, m_beh = generate_batch_clean(rt, lm, beh_prompts, thinking=False, batch_size=int(args.gen_batch), max_new=104)
            beh_parsed = [_parse_tagged_items(txt, limit=1) for txt in beh_outs]
            b_seqs, b_tgts, b_meta = [], [], []
            for bi, (f_strs, q_strs) in zip(beh_items, beh_parsed):
                fd, kept = bi["fd"], bi["kept"]
                for kind, lst in (("fire", f_strs), ("quiet", q_strs)):
                    for es in lst:
                        e_ids = [int(t) for t in tok.encode(es, add_special_tokens=False)]
                        if e_ids and len(kept) + len(e_ids) <= 1024:
                            b_seqs.append(list(kept) + e_ids)
                            b_tgts.append((l, fd["n"]))
                            b_meta.append((bi["idx_f"], kind, -1, len(kept), es[:160]))
                for ki, off in enumerate(offsets_k3):
                    oth_bi_idx = ((bi["idx_f"] + off) % n_want) * 3 + bi["ci"]
                    for es in (beh_parsed[oth_bi_idx][0] if oth_bi_idx < len(beh_parsed) else []):
                        e_ids = [int(t) for t in tok.encode(es, add_special_tokens=False)]
                        if e_ids and len(kept) + len(e_ids) <= 1024:
                            b_seqs.append(list(kept) + e_ids)
                            b_tgts.append((l, fd["n"]))
                            b_meta.append((bi["idx_f"], "other_fire", ki, len(kept), es[:160]))
            acts_b = _read_multi_neurons_to_layer(lm, b_seqs, b_tgts, batch_size=8) if b_seqs else []
            recs = [{"key": fd["key"], "fire": [], "quiet": [], "other_fire": [], "other_fire_groups": [[], [], []]} for fd in faces_data]
            for (idx_f, kind, ki, k_len, es), act_v in zip(b_meta, acts_b):
                fd = faces_data[idx_f]
                sgn = 1.0 if fd["face"] == "pos" else -1.0
                rel_v = round(float(np.max((sgn * act_v[k_len:]) / max(fd["extreme"], 1e-6))) if len(act_v) > k_len else 0.0, 3)
                if kind == "other_fire":
                    recs[idx_f]["other_fire_groups"][ki].append({"rel": rel_v})
                    if ki == 0:
                        recs[idx_f]["other_fire"].append({"text": es, "rel": rel_v})
                else:
                    recs[idx_f][kind].append({"text": es, "rel": rel_v})
            res_c = summarize_counterfactuals(recs)
            res_c["gen_meta"] = m_beh
            causal_out["behind_3ctx"] = res_c
            timings["causal_s"] = round(time.time() - ts, 2)
            print(
                f"L10 BEHIND3 ({best_arm}): fire={res_c['fire_rate']:.3f} q={res_c['quiet_fire_rate']:.3f} oth={res_c['other_fire_rate']:.3f} "
                f"pairW={res_c['paired_fire_gt_quiet_rate']:.3f} wilP={res_c['wilcoxon_fire_gt_quiet_p']:.2e} "
                f"liftFDP05={res_c['lift_fdp05_vs_other_rate']:.1%} own_holds(>=0.3)={causal_out['own_holds_ge_minrel_frac']:.1%}",
                flush=True,
            )
        else:
            wl_prompts = [
                rt.tokenize_prompt(rt.compose_prompt(_written_long_prompt(pats_best[fd["key"]]),
                                                     system=WRITTEN_LONG_SYSTEM, chat=True, thinking=False))
                for fd in faces_data
            ]
            wl_outs, m_wl = generate_batch_clean(rt, lm, wl_prompts, thinking=False, batch_size=max(4, int(args.gen_batch) // 2), max_new=460)
            wl_parsed = [_parse_tagged_items(txt, limit=2) for txt in wl_outs]
            w_seqs, w_tgts, w_meta = [], [], []
            for idx_f, (fd, (f_strs, q_strs)) in enumerate(zip(faces_data, wl_parsed)):
                for kind, lst in (("fire", f_strs), ("quiet", q_strs)):
                    for s_txt in lst:
                        e_ids = [bos_id] + [int(t) for t in tok.encode(s_txt, add_special_tokens=False)]
                        if len(e_ids) > 4:
                            w_seqs.append(e_ids[:320])
                            w_tgts.append((l, fd["n"]))
                            w_meta.append((idx_f, kind, -1, s_txt[:220]))
                for ki, off in enumerate(offsets_k3):
                    for s_txt in wl_parsed[(idx_f + off) % n_want][0]:
                        e_ids = [bos_id] + [int(t) for t in tok.encode(s_txt, add_special_tokens=False)]
                        if len(e_ids) > 4:
                            w_seqs.append(e_ids[:320])
                            w_tgts.append((l, fd["n"]))
                            w_meta.append((idx_f, "other_fire", ki, s_txt[:220]))
            acts_w = _read_multi_neurons_to_layer(lm, w_seqs, w_tgts, batch_size=8) if w_seqs else []
            recs = [{"key": fd["key"], "fire": [], "quiet": [], "other_fire": [], "other_fire_groups": [[], [], []]} for fd in faces_data]
            for (idx_f, kind, ki, s_txt), act_v in zip(w_meta, acts_w):
                fd = faces_data[idx_f]
                sgn = 1.0 if fd["face"] == "pos" else -1.0
                vals = sgn * act_v[1:]
                rel_v = round(float(np.max(vals) / max(fd["extreme"], 1e-6)) if len(vals) else 0.0, 3)
                if kind == "other_fire":
                    recs[idx_f]["other_fire_groups"][ki].append({"rel": rel_v})
                    if ki == 0:
                        recs[idx_f]["other_fire"].append({"text": s_txt, "rel": rel_v})
                else:
                    recs[idx_f][kind].append({"text": s_txt, "rel": rel_v})
            res_c = summarize_counterfactuals(recs)
            res_c["gen_meta"] = m_wl
            # Also report conditional written_long on 4c passing vs failing faces
            ps4 = [binom_tail_p(res_best_4c["per_face"][fk]["own_right"], res_best_4c["per_face"][fk]["n"], p0=0.25) for fk in face_keys]
            qs4 = _bh_pvals(ps4)
            p_idx = [i for i, q in enumerate(qs4) if q <= 0.10]
            f_idx_l = [i for i, q in enumerate(qs4) if q > 0.10]
            cond = {}
            for tag, idxs in (("pass", p_idx), ("fail", f_idx_l)):
                if not idxs:
                    continue
                fs = [x["rel"] for i in idxs for x in recs[i]["fire"]]
                qs = [x["rel"] for i in idxs for x in recs[i]["quiet"]]
                pws = [a > b for i in idxs for a, b in zip([x["rel"] for x in recs[i]["fire"]], [x["rel"] for x in recs[i]["quiet"]])]
                cond[tag] = {
                    "n": len(idxs),
                    "fire_rate": round(float(np.mean([v >= 0.5 for v in fs])) if fs else 0.0, 4),
                    "quiet_rate": round(float(np.mean([v >= 0.5 for v in qs])) if qs else 0.0, 4),
                    "mean_fire": round(float(np.mean(fs)) if fs else 0.0, 4),
                    "mean_quiet": round(float(np.mean(qs)) if qs else 0.0, 4),
                    "pair_win": round(float(np.mean(pws)) if pws else 0.0, 4),
                }
            res_c["cond_4c_q10"] = cond
            causal_out["written_long"] = res_c
            timings["causal_s"] = round(time.time() - ts, 2)
            print(
                f"L{l} WRITTEN_LONG ({best_arm}): fire={res_c['fire_rate']:.3f} q={res_c['quiet_fire_rate']:.3f} oth={res_c['other_fire_rate']:.3f} "
                f"mF={res_c['mean_fire_rel']:.3f} mQ={res_c['mean_quiet_rel']:.3f} mO={res_c['mean_other_rel']:.3f} "
                f"pairW={res_c['paired_fire_gt_quiet_rate']:.3f} wilP={res_c['wilcoxon_fire_gt_quiet_p']:.2e} "
                f"liftFDP05={res_c['lift_fdp05_vs_other_rate']:.1%} own_holds(>=0.5)={causal_out['own_holds_ge_05_frac']:.1%} (mean={causal_out['own_holds_mean']:.3f})",
                flush=True,
            )

        timings["layer_total_s"] = round(time.time() - tl0, 2)
        layer_out = {
            "layer": l,
            "exploratory": True,
            "registered": False,
            "gates_nothing": True,
            "n_faces": n_want,
            "ctx_before": ctx_before,
            "min_rel": min_rel,
            "reused_pilot_faces": reused,
            "face_keys": face_keys,
            "timings": timings,
            "judge": {
                "A0_ctx_4c": {k: v for k, v in res_a0_4c.items() if k != "per_face"},
                "A0_ctx_4c_strict": {k: v for k, v in res_a0_4c_s.items() if k != "per_face"},
                "A0_ctx_4c_audit": aud_a0,
                "A1_clean_4c": {k: v for k, v in res_a1_4c.items() if k != "per_face"},
                "A1_clean_4c_strict": {k: v for k, v in res_a1_4c_s.items() if k != "per_face"},
                "A1_clean_4c_audit": aud_a1,
            },
            "causality": causal_out,
            "per_face": {
                fk: {
                    "pattern_a0": pats_a0[fk],
                    "pattern_a1_clean": pats_a1[fk],
                    "bn_a0_4c": res_a0_4c["per_face"].get(fk),
                    "bn_a1_4c": res_a1_4c["per_face"].get(fk),
                    "own_holds": own_holds_by_f[i],
                    "causal": {k: v for k, v in recs[i].items() if k != "other_fire_groups"},
                }
                for i, fk in enumerate(face_keys)
            },
        }
        ckpt_path.write_text(json.dumps(layer_out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        all_layers_out[str(l)] = layer_out

    peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    summary = {
        "exploratory": True,
        "registered": False,
        "gates_nothing": True,
        "started_at": t0_iso,
        "finished_at": gp.utc_iso(time.time()),
        "elapsed_total_s": round(time.time() - t0, 2),
        "peak_vram_gib": peak_gib,
        "model": rt.model_id,
        "weights": weights_card(rt),
        "layers": {lk: {k: v for k, v in lv.items() if k != "per_face"} for lk, lv in all_layers_out.items()},
    }
    (out_dir / "polish_results.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nPOLISH DONE in {summary['elapsed_total_s']}s | peak VRAM {peak_gib} GiB -> {out_dir / 'polish_results.json'}", flush=True)


if __name__ == "__main__":
    main()
