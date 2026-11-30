#!/usr/bin/env python3
"""Exploratory 5-Layer Lower-Layer Input-Census Pilot (L2, L14, L20, L26, L29).

Strictly exploratory (`exploratory: true`, `registered: false`, `gates_nothing: true`).
Never modifies protected census/volunteer files and never saves raw corpus text to disk.

Evaluates 24 fresh `doc_4_8` faces per layer (120 faces total, disjoint from all prior
pilots/trials) across three authoring ablations, three judge power modes, and two
fixed counterfactual causality tests, 100% locally on Gemma-4-31B-it:

  Authoring (strictly on `doc_h0` fit fold):
    - A0: P3 baseline (positive-only `doc_h0`, before=60, direct)
    - A1: Contrastive + adaptive context (`doc_h0` positives + GPU-verified `<0.25x`
          `doc_h0` quiet near-misses + P3 style examples; before=60 at L2/L14,
          before=112 at L20/L26/L29; direct)
    - A2: Contrastive + adaptive context + concise explicit CoT (`COMPARE:` then
          `PATTERN: <<<...>>>`, `thinking=False` to avoid native `<channel|>` cutoffs)

  Blind near-miss judging (strictly on unseen `doc_h1` with `C4_strict` prompt):
    - A0@60 (own + K=3 deranged nulls)
    - A0@ctx (on L20/L26/L29, own + K=1 null, isolates judge context-window effect)
    - A1@ctx (own + K=1 null)
    - A2@ctx 2-choice (`a/b`, own + K=3 deranged nulls): binary binomial + continuous
      log-odds margin empirical FDP
    - A2@ctx 4-choice (`a/b/c/d`, 1 firing + 3 GPU-verified quiet near-misses, own +
      K=3 deranged nulls): exact 25%-chance binomial + continuous margin empirical FDP,
      reported both overall and on strictly same-token decoys (`4c_strict`)

  Counterfactual causality on A2 (concise explicit minimal pairs, unseen `doc_h1`, K=3 nulls):
    - Standalone `written`: 3 FIRE + 3 QUIET + 3x3 other-face FIRE, plus `own_holds`
    - Multi-context `behind_3ctx`: 3 distinct unseen `doc_h1` contexts x (1 FIRE + 1 QUIET
      + 3 other-face FIRE), avoiding single-prefix traps
"""
from __future__ import annotations

import argparse
import gc
import json
import math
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
import torch.nn.functional as F  # noqa: E402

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
from backend.causal_check import language_model, logits_fp32, model_device  # noqa: E402
from backend.gap_stats import mannwhitney_greater, wilcoxon_greater  # noqa: E402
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
    _snippet_span_text,
    _snippet_text,
    _window_ids,
)
from scripts.in_use_pattern_trial import _bh_pvals, k3_derangement_offsets  # noqa: E402


# --------------------------------------------------------------------------- prompts

AUTHOR_CONTRASTIVE_SYSTEM = (
    "You are an interpretability researcher finding the exact firing condition of a single feed-forward "
    "neuron in a language model. You are given: (A) passages where the neuron FIRES STRONGLY on the "
    "[[marked]] word-piece, and (B) matched near-miss passages containing the SAME [[marked]] word-piece "
    "where the neuron STAYS QUIET (<0.25x). "
    "Write ONE crisp, concrete plain-English firing rule (1 to 2 sentences, at most 60 words) that "
    "captures what separates FIRES from STAYS QUIET. Name exact shared prefixes, suffixes, words, syntax, "
    "or semantic contexts — avoid vague filler like 'instructional or informative text'. "
    "If the firing passages split into 2 distinct senses/contexts, name BOTH succinctly. "
    "Output ONLY the 1-2 sentence pattern with no preamble, labels, or bullet points."
)

AUTHOR_CONTRASTIVE_COT_SYSTEM = (
    "You are an interpretability researcher finding the exact firing condition of a single feed-forward "
    "neuron in a language model. You are given: (A) passages where the neuron FIRES STRONGLY on the "
    "[[marked]] word-piece, and (B) matched near-miss passages containing the SAME [[marked]] word-piece "
    "where the neuron STAYS QUIET (<0.25x). "
    "First write 2 short sentences comparing (A) vs (B) — explicitly check whether (A) shares a word prefix, "
    "preceding word, syntactic role, or specific topic/sense absent in (B) — then write ONE crisp, concrete "
    "1-2 sentence firing rule inside <<<...>>> (at most 60 words; if there are 2 distinct senses, name both). "
    "Use this EXACT two-line format:\n"
    "COMPARE: <2 short sentences>\n"
    "PATTERN: <<<your 1-2 sentence plain-English firing rule>>>"
)

SINGLE_PAIR_STRICT_SYSTEM = (
    "You are testing a description of when a single neuron of a language model fires. "
    "You are given the description and ONE pair of snippets (a and b), each with one word-piece marked [[like this]]. "
    "In exactly one snippet the neuron fires strongly on the marked word-piece; in the other it stays quiet. "
    "Using ONLY the description, pick the better-matching snippet. "
    "Reply with ONLY the single lowercase letter a or b (no other words, never say Neither)."
)

FOUR_CHOICE_STRICT_SYSTEM = (
    "You are testing a description of when a single neuron of a language model fires. "
    "You are given the description and FOUR text snippets (a, b, c, d), each with one word-piece marked [[like this]]. "
    "In exactly ONE snippet the neuron fires strongly on the marked word-piece; in the other THREE it stays quiet. "
    "Using ONLY the description, pick the single snippet that best matches the firing condition. "
    "Reply with ONLY the single lowercase letter a, b, c, or d (no other words, never say Neither)."
)

WRITTEN_STANDALONE_SYSTEM = (
    "You are writing minimal-pair standalone passages to test a neuron's firing rule. "
    "Given a neuron's firing pattern, write 3 short natural passages (FIRE 1..3, 10 to 25 words each) "
    "that strongly satisfy the pattern, and 3 tightly matched minimal-pair passages (QUIET 1..3, similar "
    "length, style, and topic) that deliberately REMOVE or FLIP the specific triggering word, prefix, syntax, "
    "or sense so the neuron stays quiet. "
    "CRITICAL: Every QUIET passage must NOT accidentally contain the triggering word, prefix, or construction! "
    "Output ONLY the 6 tagged lines with NO preamble or commentary:\n"
    "FIRE 1: <<<...>>>\nFIRE 2: <<<...>>>\nFIRE 3: <<<...>>>\n"
    "QUIET 1: <<<...>>>\nQUIET 2: <<<...>>>\nQUIET 3: <<<...>>>"
)

BEHIND_ONE_CTX_SYSTEM = (
    "You are writing ONE minimal pair of short continuations behind a fixed context to test a neuron's firing rule. "
    "Given the neuron pattern and CONTEXT ending right at the cut point, write:\n"
    "- FIRE 1: a natural continuation (6 to 18 words) directly continuing CONTEXT that triggers the pattern near the start.\n"
    "- QUIET 1: a matched minimal-pair continuation (6 to 18 words, similar topic/style) directly continuing CONTEXT "
    "that deliberately REMOVES or BREAKS the triggering word, prefix, or construction so the neuron stays quiet.\n"
    "CRITICAL: Do NOT leave any trigger word or pattern inside QUIET 1, and respect the leading-space/newline formatting note. "
    "Output ONLY the 2 tagged lines with NO preamble or commentary:\n"
    "FIRE 1: <<<...>>>\nQUIET 1: <<<...>>>"
)


def before_for_layer(layer: int) -> int:
    return 60 if int(layer) <= 15 else 112


def drop_for_layer(layer: int) -> int:
    return 8 if int(layer) <= 15 else 12


def _contrastive_author_prompt(
    fit_pos: Sequence[Tuple[float, str]],
    fit_neg: Sequence[Tuple[float, str]],
    reads: Sequence[str],
    follows: Sequence[str],
    *,
    cot: bool = False,
) -> str:
    lines = [
        f"Summary of strongest firings: peak tokens include {', '.join(reads[:6]) or 'varied'}; "
        f"next tokens include {', '.join(follows[:6]) or 'varied'}.",
        "",
        "A) FIRES STRONGLY on the [[marked]] word-piece:",
    ]
    for i, (rel, txt) in enumerate(fit_pos[:6], 1):
        lines.append(f"{i}. ({rel:.2f}x): {txt.replace(chr(10), '⏎')}")
    lines += [
        "",
        "B) STAYS QUIET (<0.25x) on the SAME [[marked]] word-piece (near misses to exclude):",
    ]
    if fit_neg:
        for i, (rel, txt) in enumerate(fit_neg[:3], 1):
            lines.append(f"{i}. ({rel:.2f}x): {txt.replace(chr(10), '⏎')}")
    else:
        lines.append("(No same-token quiet near misses found in fit fold.)")
    lines += [
        "",
        "Example 1 output style: The comma closing a long introductory clause before the main subject, or 'such' directly after an introductory phrase.",
        "Example 2 output style: The final word-piece of an un- or in- negated adjective after its prefix, or the preposition immediately following it.",
        "",
    ]
    if cot:
        lines.append("First write COMPARE (2 short sentences), then PATTERN inside <<<...>>>:")
    else:
        lines.append("Write ONLY the concise 1-2 sentence firing pattern that separates (A) from (B):")
    return "\n".join(lines)


def _parse_cot_pattern(text: str) -> Tuple[str, bool]:
    """Extract PATTERN: <<<...>>> from explicit CoT output; returns (pattern, parsed_cleanly)."""
    s = (text or "").strip()
    m = re.search(r"(?ms)PATTERN\s*:\s*<<<(.*?)>>>", s)
    if m and m.group(1).strip():
        return m.group(1).strip(), True
    m2 = re.search(r"(?ms)<<<(.*?)>>>", s)
    if m2 and m2.group(1).strip():
        return m2.group(1).strip(), True
    m3 = re.search(r"(?im)^\s*PATTERN\s*:\s*(.+)$", s)
    if m3 and m3.group(1).strip():
        val = m3.group(1).strip().strip("<>\"` ")
        if val:
            return val, True
    # Fallback: strip COMPARE line if present and take remaining non-empty text
    rem = re.sub(r"(?im)^\s*COMPARE\s*:.*$", "", s).strip()
    return (rem or s), False


def _single_pair_strict_prompt(pattern: str, a_txt: str, b_txt: str) -> str:
    return (
        "The description of when the neuron fires:\n\n"
        f"{pattern.strip()}\n\n"
        f"a) {a_txt}\n"
        f"b) {b_txt}\n\n"
        "Which snippet fires the neuron? Reply with ONLY the single letter a or b."
    )


def _four_choice_strict_prompt(pattern: str, opts: Dict[str, str]) -> str:
    return (
        "The description of when the neuron fires:\n\n"
        f"{pattern.strip()}\n\n"
        f"a) {opts['a']}\n"
        f"b) {opts['b']}\n"
        f"c) {opts['c']}\n"
        f"d) {opts['d']}\n\n"
        "Which single snippet fires the neuron? Reply with ONLY the single letter a, b, c, or d."
    )


def _written_standalone_prompt(pattern: str) -> str:
    return (
        f"Neuron firing pattern:\n{pattern.strip()}\n\n"
        "Write 3 standalone FIRE passages and 3 closely matched minimal-pair QUIET passages in this exact format:\n"
        "FIRE 1: <<<...>>>\nFIRE 2: <<<...>>>\nFIRE 3: <<<...>>>\n"
        "QUIET 1: <<<...>>>\nQUIET 2: <<<...>>>\nQUIET 3: <<<...>>>"
    )


def _behind_one_prompt(pattern: str, kept_tail_str: str, lead_hint: str) -> str:
    return (
        f"Neuron firing pattern:\n{pattern.strip()}\n\n"
        f"CONTEXT (ending right at the cut point):\n<<<{kept_tail_str}>>>\n\n"
        f"Formatting note: {lead_hint}\n\n"
        "Write 1 firing continuation and 1 minimal-pair quiet continuation directly continuing CONTEXT:\n"
        "FIRE 1: <<<...>>>\nQUIET 1: <<<...>>>"
    )


def _parse_tagged_items(text: str, limit: int = 3) -> Tuple[List[str], List[str]]:
    fire: List[str] = []
    quiet: List[str] = []
    for kind, lst in (("FIRE", fire), ("QUIET", quiet)):
        for m in re.finditer(rf"(?ms){kind}\s*\d*\s*:\s*<<<(.*?)>>>", text or ""):
            val = m.group(1)
            if val:
                lst.append(val)
        if not lst:
            for m in re.finditer(rf"(?im)^\s*{kind}\s*\d*\s*:(.*)$", text or ""):
                val = m.group(1).strip()
                if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "`" and val[-1] == "`")):
                    val = val[1:-1]
                if val:
                    lst.append(val)
    return fire[:limit], quiet[:limit]


# --------------------------------------------------------------------------- math / stats

def binom_tail_p(right: int, n: int, p0: float = 0.5) -> float:
    """Exact upper-tail binomial p-value P(Bin(n, p0) >= right)."""
    if n <= 0:
        return 1.0
    r = max(0, int(right))
    if r == 0:
        return 1.0
    if r > n:
        return 0.0
    if p0 == 0.5:
        return pt.binom_tail(r, n)
    log_p = math.log(p0)
    log_q = math.log(1.0 - p0)
    log_terms = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * log_p + (n - k) * log_q for k in range(r, n + 1)]
    m = max(log_terms)
    return float(min(1.0, math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)))


def _load_all_exclusions() -> Set[Tuple[int, int]]:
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
    return excl


def build_half_token_index(
    windows: np.ndarray,
    half_id: np.ndarray,
    doc_id: np.ndarray,
    special_ids: Set[int],
    target_half: int,
    *,
    min_at: int = 8,
    min_after: int = 8,
) -> Dict[str, Any]:
    """Index all valid non-special tokens in half_id == target_half."""
    W_tot, seq_len = windows.shape
    mask = np.zeros_like(windows, dtype=bool)
    mask[:, min_at : seq_len - min_after] = True
    mask &= (half_id == int(target_half)) & (windows >= 0)
    if special_ids:
        mask &= ~np.isin(windows, list(special_ids))
    ws, ats = np.nonzero(mask)
    toks = windows[ws, ats].astype(np.int64)
    docs = doc_id[ws, ats].astype(np.int32)
    order = np.argsort(toks, kind="mergesort")
    toks_s = toks[order]
    ws_s = ws[order].astype(np.int32)
    ats_s = ats[order].astype(np.int32)
    docs_s = docs[order]
    uniq, starts, counts = np.unique(toks_s, return_index=True, return_counts=True)
    bounds = {int(t): (int(s), int(s + c)) for t, s, c in zip(uniq, starts, counts)}
    pool_wins = np.unique(ws)
    return {"bounds": bounds, "w": ws_s, "a": ats_s, "d": docs_s, "wins": pool_wins}


def select_doc_events_multi(
    ev: Dict[str, Any],
    *,
    n_fit: int = 8,
    n_test: int = 10,
    n_behind: int = 3,
    min_behind_at: int = 24,
) -> Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]]:
    """Select strictly document-disjoint fit (doc_h0), test (doc_h1), and 3 distinct unseen doc_h1 behind events."""
    def _merge(primary: Sequence[Dict[str, Any]], secondary: Sequence[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
        seen_w = {int(e["win"]) for e in primary}
        res = list(primary)
        for e in secondary:
            if int(e["win"]) not in seen_w:
                seen_w.add(int(e["win"]))
                res.append(e)
            if len(res) >= limit:
                break
        return res[:limit]

    fit_evs = _merge(ev["pure_h0"], ev["doc_h0"], n_fit)
    test_pool = _merge(ev["pure_h1"], ev["doc_h1"], max(n_test + n_behind + 4, len(ev["doc_h1"])))
    test_evs = test_pool[:n_test]
    if len(fit_evs) < 4 or len(test_evs) < 8:
        return None
    fit_docs = {int(e["doc_id"]) for e in fit_evs}
    test_docs = {int(e["doc_id"]) for e in test_evs}
    if fit_docs & test_docs:
        return None

    behind_evs: List[Dict[str, Any]] = []
    seen_bw: Set[int] = set()
    # Prefer unseen doc_h1 events beyond test_evs first, then distinct windows from test_evs
    for pool in (test_pool[n_test:], test_evs):
        for e in pool:
            if int(e["at"]) >= min_behind_at and int(e["win"]) not in seen_bw and int(e["doc_id"]) not in fit_docs:
                behind_evs.append(e)
                seen_bw.add(int(e["win"]))
            if len(behind_evs) >= n_behind:
                break
        if len(behind_evs) >= n_behind:
            break
    if len(behind_evs) < n_behind:
        return None
    return fit_evs, test_evs, behind_evs


# --------------------------------------------------------------------------- GPU generation & scoring

@torch.no_grad()
def _generate_raw_ids(
    rt: Any,
    lm: Any,
    prompts_ids: Sequence[Sequence[int]],
    *,
    batch_size: int = 8,
    max_new: int = 96,
    max_batch_tokens: int = 3072,
) -> List[List[int]]:
    """Greedy decode returning raw generated token IDs per prompt (length-sorted token-budget batching)."""
    if not prompts_ids:
        return []
    stop_ids = rt.end_of_turn_ids()
    bos_id = rt.tokenizer.bos_token_id
    softcap = ao.softcap_of(rt.hf_model)
    out_ids: List[List[int]] = [[] for _ in prompts_ids]
    order = sorted(range(len(prompts_ids)), key=lambda i: len(prompts_ids[i]))
    pos = 0
    while pos < len(order):
        batch_idx: List[int] = []
        max_len = 0
        while pos < len(order) and len(batch_idx) < int(batch_size):
            cand = order[pos]
            clen = len(prompts_ids[cand]) + int(max_new)
            new_max = max(max_len, clen)
            if batch_idx and new_max * (len(batch_idx) + 1) > int(max_batch_tokens):
                break
            batch_idx.append(cand)
            max_len = new_max
            pos += 1
        chunk = [prompts_ids[i] for i in batch_idx]
        gen = ao.write_rows(
            lm,
            rt.lm_head_weight,
            chunk,
            None,
            max_new=int(max_new),
            stop_ids=stop_ids,
            bos_id=bos_id,
            spare_bos=True,
            softcap=softcap,
            top_k=0,
        )
        try:
            for st in gen:
                if not st.end:
                    out_ids[batch_idx[st.row]].append(int(st.token_id))
        finally:
            gen.close()
        del gen, chunk
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    return out_ids


@torch.no_grad()
def generate_batch_clean(
    rt: Any,
    lm: Any,
    prompts_ids: Sequence[Sequence[int]],
    *,
    thinking: bool = False,
    batch_size: int = 8,
    max_new: int = 96,
    fallback_ans_tokens: int = 112,
) -> Tuple[List[str], Dict[str, Any]]:
    """Decode prompts cleanly; when thinking=True, split on `<channel|>` and finish truncated thoughts."""
    tok = rt.tokenizer
    t0 = time.time()
    raw_ids = _generate_raw_ids(rt, lm, prompts_ids, batch_size=batch_size, max_new=max_new)
    if not thinking:
        texts = [tok.decode(ids, skip_special_tokens=True).strip() for ids in raw_ids]
        return texts, {
            "n": len(texts),
            "elapsed_s": round(time.time() - t0, 2),
            "mean_gen_toks": round(float(np.mean([len(x) for x in raw_ids])) if raw_ids else 0.0, 1),
            "fallback_n": 0,
        }

    end_ch = int(tok.convert_tokens_to_ids("<channel|>"))
    answers: List[Optional[str]] = [None] * len(prompts_ids)
    think_lens: List[int] = []
    ans_lens: List[int] = []
    fb_indices: List[int] = []
    fb_prompts: List[List[int]] = []

    for i, gids in enumerate(raw_ids):
        if end_ch in gids:
            pos = len(gids) - 1 - gids[::-1].index(end_ch)
            t_part = gids[:pos]
            a_part = gids[pos + 1 :]
            think_lens.append(len(t_part))
            ans_lens.append(len(a_part))
            answers[i] = tok.decode(a_part, skip_special_tokens=True).strip()
        else:
            think_lens.append(len(gids))
            fb_indices.append(i)
            fb_prompts.append(list(prompts_ids[i]) + list(gids) + [end_ch])

    if fb_prompts:
        fb_ids = _generate_raw_ids(rt, lm, fb_prompts, batch_size=batch_size, max_new=fallback_ans_tokens)
        for idx_orig, a_part in zip(fb_indices, fb_ids):
            ans_lens.append(len(a_part))
            answers[idx_orig] = tok.decode(a_part, skip_special_tokens=True).strip()

    texts = [a or "" for a in answers]
    return texts, {
        "n": len(texts),
        "elapsed_s": round(time.time() - t0, 2),
        "mean_think_toks": round(float(np.mean(think_lens)) if think_lens else 0.0, 1),
        "mean_ans_toks": round(float(np.mean(ans_lens)) if ans_lens else 0.0, 1),
        "fallback_n": len(fb_indices),
    }


@torch.no_grad()
def score_choice_prefills(
    rt: Any,
    lm: Any,
    prompts_ids: Sequence[Sequence[int]],
    choice_ids: Dict[str, List[int]],
    *,
    batch_size: int = 12,
    max_batch_tokens: int = 4608,
) -> List[Dict[str, Any]]:
    """Length-sorted token-budget single-prefill log-prob scoring over choices (e.g. a/b or a/b/c/d)."""
    if not prompts_ids:
        return []
    dev = model_device(lm)
    W_U = rt.lm_head_weight
    keys = list(choice_ids.keys())
    t_map = {k: torch.tensor(choice_ids[k], dtype=torch.long, device=dev) for k in keys}
    order = sorted(range(len(prompts_ids)), key=lambda i: len(prompts_ids[i]))
    out: List[Optional[Dict[str, Any]]] = [None] * len(prompts_ids)

    p_i = 0
    while p_i < len(order):
        b_idx: List[int] = []
        max_len = 0
        while p_i < len(order) and len(b_idx) < int(batch_size):
            cand = order[p_i]
            new_max = max(max_len, len(prompts_ids[cand]))
            if b_idx and new_max * (len(b_idx) + 1) > int(max_batch_tokens):
                break
            b_idx.append(cand)
            max_len = new_max
            p_i += 1
        chunk = [prompts_ids[i] for i in b_idx]
        T = max(len(x) for x in chunk)
        inp = torch.tensor([[0] * (T - len(x)) + [int(t) for t in x] for x in chunk], dtype=torch.long, device=dev)
        att = torch.tensor([[0] * (T - len(x)) + [1] * len(x) for x in chunk], dtype=torch.long, device=dev)
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        res = lm(input_ids=inp, attention_mask=att, position_ids=pos, use_cache=False)
        h = res.last_hidden_state[:, -1, :]
        lsm = F.log_softmax(logits_fp32(h, W_U), dim=-1)

        probs_k = {k: lsm[:, t_map[k]].exp().sum(dim=-1).cpu().numpy() for k in keys}
        logp_k = {k: torch.logsumexp(lsm[:, t_map[k]], dim=-1).cpu().numpy() for k in keys}
        for i, orig_i in enumerate(b_idx):
            lps = {k: float(logp_k[k][i]) for k in keys}
            best_k = max(keys, key=lambda k: lps[k])
            mass = float(sum(probs_k[k][i] for k in keys))
            out[orig_i] = {"pick": best_k, "logp": lps, "p_mass": round(mass, 4)}
        del res, h, lsm, inp, att
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    return [x for x in out if x is not None]


# --------------------------------------------------------------------------- quiet near-miss gathering

def gather_quiet_candidates(
    *,
    windows: np.ndarray,
    half_id: np.ndarray,
    doc_id: np.ndarray,
    tok: Any,
    marks: Dict[int, Tuple[str, str]],
    h_idx: Dict[str, Any],
    target_half: int,
    fd: Dict[str, Any],
    ev: Dict[str, Any],
    before: int,
    after: int,
    rng_np: np.random.Generator,
    max_per_level: int = 8,
    allow_anywhere: bool = True,
) -> Tuple[str, List[Tuple[int, int, str, int, int, List[int], str, float]]]:
    """Gather length-symmetric candidate quiet near misses in `target_half` outside own_docs & own_windows."""
    ids = _window_ids(windows, ev["win"])
    at = int(ev["at"])
    fire_txt, s_f, e_f = _snippet_text(tok, marks, ids, at, before=before, after=after)
    before_f, after_f = at - s_f, e_f - at - 1
    tok0 = int(ids[at])
    prev = int(ids[at - 1]) if at >= 1 else None
    nxt = int(ids[at + 1]) if at + 1 < len(ids) else None

    cand_q: List[Tuple[int, int, str, int, int, List[int], str, float]] = []
    seen_q: Set[Tuple[int, int]] = set()
    bounds = h_idx["bounds"]
    if tok0 in bounds:
        lo, hi = bounds[tok0]
        ws_all = h_idx["w"][lo:hi]
        ats_all = h_idx["a"][lo:hi]
        docs_all = h_idx["d"][lo:hi]
        keep = ~np.isin(docs_all, list(fd["own_docs"]))
        if fd["own_windows"]:
            keep &= ~np.isin(ws_all, list(fd["own_windows"]))
        ws_all, ats_all = ws_all[keep], ats_all[keep]
        if len(ws_all) > 4096:
            sub_i = rng_np.choice(len(ws_all), size=4096, replace=False)
            ws_all, ats_all = ws_all[sub_i], ats_all[sub_i]
        if len(ws_all) > 0:
            p_prev = windows[ws_all, ats_all - 1]
            p_nxt = windows[ws_all, ats_all + 1]
            for lv in pt.NEAR_LEVELS:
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
                rng_np.shuffle(hits)
                near_hits: List[Tuple[float, int, int, int, int, List[int], str]] = []
                for h_j in hits[:64]:
                    wq, aq = int(ws_all[h_j]), int(ats_all[h_j])
                    if (wq, aq) in seen_q:
                        continue
                    qids = _window_ids(windows, wq)
                    sq, eq, _, _ = at_mod.cut_passage(qids, aq, before_f, after_f, marks)
                    sq, eq = at_mod.whole_characters(tok, qids, sq, eq, marks)
                    if abs((aq - sq) - before_f) > 2 or abs((eq - aq - 1) - after_f) > 2:
                        continue
                    q_txt = _snippet_span_text(tok, qids[:eq], sq, eq, aq)
                    ratio = len(q_txt) / max(len(fire_txt), 1)
                    seen_q.add((wq, aq))
                    near_hits.append((abs(ratio - 1.0), wq, aq, sq, eq, qids[:eq], q_txt))
                near_hits.sort(key=lambda x: x[0])
                lv_cap = max_per_level * 2 if lv == "token" else max_per_level
                for _, wq, aq, sq, eq, qseq, q_txt in near_hits[:lv_cap]:
                    ratio = len(q_txt) / max(len(fire_txt), 1)
                    cand_q.append((wq, aq, lv, sq, eq, qseq, q_txt, ratio))

    if allow_anywhere:
        pool_wins = h_idx["wins"].tolist()
        for _ in range(18):
            wq = int(pool_wins[int(rng_np.integers(0, len(pool_wins)))])
            if wq in fd["own_windows"]:
                continue
            qids = _window_ids(windows, wq)
            if len(qids) <= max(before_f + 4, 16) + after_f:
                continue
            aq = int(rng_np.integers(max(8, before_f + 1), len(qids) - max(1, after_f)))
            if int(half_id[wq, aq]) != int(target_half) or int(doc_id[wq, aq]) in fd["own_docs"] or int(qids[aq]) in marks or (wq, aq) in seen_q:
                continue
            sq, eq, _, _ = at_mod.cut_passage(qids, aq, before_f, after_f, marks)
            sq, eq = at_mod.whole_characters(tok, qids, sq, eq, marks)
            if abs((aq - sq) - before_f) > 2 or abs((eq - aq - 1) - after_f) > 2:
                continue
            seen_q.add((wq, aq))
            q_txt = _snippet_span_text(tok, qids[:eq], sq, eq, aq)
            ratio = len(q_txt) / max(len(fire_txt), 1)
            cand_q.append((wq, aq, pt.ANYWHERE, sq, eq, qids[:eq], q_txt, ratio))

    return fire_txt, cand_q


def verify_n_quiets_gpu(
    lm: Any,
    layer: int,
    slots: List[Dict[str, Any]],
    *,
    need_per_slot: int = 1,
    batch_size: int = 16,
) -> None:
    """Populate `slot['quiets']` with up to `need_per_slot` GPU-verified (<0.25x) distinct-window quiets."""
    for sl in slots:
        sl["quiets"] = []
        sl["_used_wins"] = set()
    max_rounds = max((len(sl["cands"]) for sl in slots), default=0)
    for rnd in range(max_rounds):
        todo = [sl for sl in slots if len(sl["quiets"]) < need_per_slot and rnd < len(sl["cands"])]
        if not todo:
            break
        # Skip candidates from an already-used window for that slot
        filtered = []
        for sl in todo:
            wq = sl["cands"][rnd][0]
            if wq not in sl["_used_wins"]:
                filtered.append(sl)
        if not filtered:
            continue
        seqs = [sl["cands"][rnd][5] for sl in filtered]
        tgts = [(layer, sl["fd"]["n"]) for sl in filtered]
        acts = _read_multi_neurons_to_layer(lm, seqs, tgts, batch_size=batch_size)
        for sl, act_v in zip(filtered, acts):
            wq, aq, lv, sq, eq, _, q_txt, ratio = sl["cands"][rnd]
            fd = sl["fd"]
            sgn = 1.0 if fd["face"] == "pos" else -1.0
            rel_span = float(np.max((sgn * act_v[sq:eq]) / max(fd["extreme"], 1e-6)))
            if rel_span < pt.QUIET_BELOW:
                sl["quiets"].append({"win": wq, "at": aq, "match": lv, "rel": round(rel_span, 3), "txt": q_txt, "len_ratio": ratio})
                sl["_used_wins"].add(wq)


# --------------------------------------------------------------------------- metrics

def margin_for_truth(logp: Dict[str, float], truth: str) -> float:
    """Continuous log-odds margin: log P(true) - logmeanexp(log P(decoys))."""
    others = [v for k, v in logp.items() if k != truth]
    m = max(others)
    lme = m + math.log(sum(math.exp(v - m) for v in others) / len(others))
    return float(logp[truth] - lme)


def summarize_choice_scores(
    *,
    face_keys: Sequence[str],
    items: Sequence[Dict[str, Any]],
    own_scores: Sequence[Dict[str, Any]],
    other_scores_k: Sequence[Sequence[Dict[str, Any]]],
    n_choices: int,
) -> Dict[str, Any]:
    """Summarize binary accuracy, exact binomial p/BH-q, and continuous margin empirical FDP."""
    p0 = 1.0 / float(n_choices)
    K = len(other_scores_k)
    by_face: Dict[str, Dict[str, Any]] = {
        k: {"truth": [], "own_pick": [], "own_m": [], "oth_picks": [[] for _ in range(K)], "oth_ms": [[] for _ in range(K)]}
        for k in face_keys
    }
    own_masses: List[float] = []
    all_masses: List[float] = []
    own_tot = 0
    oth_tots = [0] * K
    tot = len(items)

    for idx_i, it in enumerate(items):
        fk = it["face_key"]
        tr = it["truth"]
        so = own_scores[idx_i]
        own_masses.append(float(so["p_mass"]))
        all_masses.append(float(so["p_mass"]))
        by_face[fk]["truth"].append(tr)
        by_face[fk]["own_pick"].append(so["pick"])
        by_face[fk]["own_m"].append(margin_for_truth(so["logp"], tr))
        own_tot += int(so["pick"] == tr)
        for ki in range(K):
            sx = other_scores_k[ki][idx_i]
            all_masses.append(float(sx["p_mass"]))
            by_face[fk]["oth_picks"][ki].append(sx["pick"])
            by_face[fk]["oth_ms"][ki].append(margin_for_truth(sx["logp"], tr))
            oth_tots[ki] += int(sx["pick"] == tr)

    own_accs, oth_mean_accs = [], []
    own_margins, null_margins = [], []
    own_pvals_ge8 = []
    n_ge8 = 0
    n_p05_own = 0
    n_p05_oth_k = [0] * K
    per_face: Dict[str, Any] = {}

    for fk in face_keys:
        fr = by_face[fk]
        npairs = len(fr["truth"])
        if npairs == 0:
            continue
        r_own = sum(1 for p, t in zip(fr["own_pick"], fr["truth"]) if p == t)
        p_own = binom_tail_p(r_own, npairs, p0=p0)
        o_rs = [sum(1 for p, t in zip(fr["oth_picks"][ki], fr["truth"]) if p == t) for ki in range(K)]
        o_ps = [binom_tail_p(r, npairs, p0=p0) for r in o_rs]
        own_accs.append(r_own / npairs)
        oth_mean_accs.append(float(np.mean(o_rs)) / npairs)
        om = float(np.mean(fr["own_m"]))
        own_margins.append(om)
        for ki in range(K):
            null_margins.append(float(np.mean(fr["oth_ms"][ki])))
            if npairs >= 8 and o_ps[ki] < 0.05:
                n_p05_oth_k[ki] += 1
        if npairs >= 8:
            n_ge8 += 1
            own_pvals_ge8.append(p_own)
            if p_own < 0.05:
                n_p05_own += 1
        per_face[fk] = {
            "n": npairs,
            "own_right": r_own,
            "own_p": round(p_own, 5),
            "own_margin": round(om, 3),
            "oth_rights": o_rs,
        }

    qvals = _bh_pvals(own_pvals_ge8)
    n_q10 = sum(1 for q in qvals if q <= 0.10)
    n_q05 = sum(1 for q in qvals if q <= 0.05)

    own_arr = np.asarray(own_margins, dtype=np.float64)
    null_arr = np.asarray(null_margins, dtype=np.float64)
    fdp05 = ic.empirical_fdp_1d(own_arr, null_arr, alpha=0.05)
    fdp10 = ic.empirical_fdp_1d(own_arr, null_arr, alpha=0.10)
    auc_m, mw_p_m = mannwhitney_greater(own_arr, null_arr) if len(own_arr) and len(null_arr) else (0.5, 1.0)
    wil_acc = float(wilcoxon_greater(np.asarray(own_accs), np.asarray(oth_mean_accs))) if own_accs else 1.0

    own_share = own_tot / max(tot, 1)
    oth_shares = [c / max(tot, 1) for c in oth_tots]
    mean_oth = float(np.mean(oth_shares)) if oth_shares else 0.0

    return {
        "n_choices": n_choices,
        "items": tot,
        "own_share": round(own_share, 4),
        "other_shares": [round(x, 4) for x in oth_shares],
        "mean_other_share": round(mean_oth, 4),
        "own_minus_other": round(own_share - mean_oth, 4),
        "own_binom_p": float(f"{binom_tail_p(own_tot, tot, p0=p0):.3e}"),
        "wilcoxon_acc_p": float(f"{wil_acc:.3e}"),
        "own_median_mass": round(float(np.median(own_masses)) if own_masses else 0.0, 4),
        "pooled_median_mass": round(float(np.median(all_masses)) if all_masses else 0.0, 4),
        "faces_ge8": n_ge8,
        "p05_count": n_p05_own,
        "p05_rate": round(n_p05_own / max(n_ge8, 1), 4),
        "q10_count": n_q10,
        "q10_rate": round(n_q10 / max(n_ge8, 1), 4),
        "q05_count": n_q05,
        "q05_rate": round(n_q05 / max(n_ge8, 1), 4),
        "other_p05_counts": n_p05_oth_k,
        "other_p05_rate": round(float(np.mean([c / max(n_ge8, 1) for c in n_p05_oth_k])), 4),
        "margin_auc": round(float(auc_m), 4),
        "margin_mw_p": float(f"{mw_p_m:.3e}"),
        "margin_fdp05_count": int(fdp05["count"]),
        "margin_fdp05_rate": round(int(fdp05["count"]) / max(len(own_arr), 1), 4),
        "margin_fdp10_count": int(fdp10["count"]),
        "margin_fdp10_rate": round(int(fdp10["count"]) / max(len(own_arr), 1), 4),
        "per_face": per_face,
    }


def summarize_counterfactuals(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize FIRE / QUIET / OTHER activation results and paired separation."""
    n = len(records)
    f_tot = sum(len(r["fire"]) for r in records)
    f_hit = sum(sum(1 for x in r["fire"] if x["rel"] >= pt.FIRES_AT) for r in records)
    q_tot = sum(len(r["quiet"]) for r in records)
    q_hit = sum(sum(1 for x in r["quiet"] if x["rel"] >= pt.FIRES_AT) for r in records)
    o_tot = sum(len(r["other_fire"]) for r in records)
    o_hit = sum(sum(1 for x in r["other_fire"] if x["rel"] >= pt.FIRES_AT) for r in records)

    clean_2_0 = 0
    clean_1_0 = 0
    aparts: List[float] = []
    pair_wins = 0
    pair_tot = 0
    face_fire_means, face_quiet_means, face_other_means = [], [], []
    face_lifts, null_lifts = [], []

    for r in records:
        fs = [float(x["rel"]) for x in r["fire"]]
        qs = [float(x["rel"]) for x in r["quiet"]]
        os_ = [float(x["rel"]) for x in r["other_fire"]]
        f_h = sum(1 for v in fs if v >= pt.FIRES_AT)
        q_h = sum(1 for v in qs if v >= pt.FIRES_AT)
        if f_h >= 2 and q_h == 0:
            clean_2_0 += 1
        if f_h >= 1 and q_h == 0:
            clean_1_0 += 1
        wr = pt.written_result(r["fire"], r["quiet"])
        if wr["apart"] is not None:
            aparts.append(float(wr["apart"]))
        for a, b in zip(fs, qs):
            pair_tot += 1
            if a > b:
                pair_wins += 1
        if fs and qs:
            fm, qm = float(np.mean(fs)), float(np.mean(qs))
            face_fire_means.append(fm)
            face_quiet_means.append(qm)
            face_lifts.append(fm - qm)
        oth_groups = r.get("other_fire_groups")
        if oth_groups and qs:
            qm = float(np.mean(qs))
            for grp in oth_groups:
                gv = [float(x["rel"]) for x in grp]
                if gv:
                    om = float(np.mean(gv))
                    face_other_means.append(om)
                    null_lifts.append(om - qm)
        elif os_ and qs:
            om, qm = float(np.mean(os_)), float(np.mean(qs))
            face_other_means.append(om)
            null_lifts.append(om - qm)

    wil_fq = float(wilcoxon_greater(np.asarray(face_fire_means), np.asarray(face_quiet_means))) if face_fire_means else 1.0
    fdp05_lift = ic.empirical_fdp_1d(np.asarray(face_lifts, dtype=np.float64), np.asarray(null_lifts, dtype=np.float64), alpha=0.05) if face_lifts and null_lifts else {"count": 0}
    return {
        "faces": n,
        "fire_texts": f_tot,
        "fire_rate": round(f_hit / max(f_tot, 1), 4),
        "quiet_texts": q_tot,
        "quiet_fire_rate": round(q_hit / max(q_tot, 1), 4),
        "other_texts": o_tot,
        "other_fire_rate": round(o_hit / max(o_tot, 1), 4),
        "clean_2of3_0quiet": clean_2_0,
        "clean_2of3_0quiet_rate": round(clean_2_0 / max(n, 1), 4),
        "clean_1of3_0quiet": clean_1_0,
        "clean_1of3_0quiet_rate": round(clean_1_0 / max(n, 1), 4),
        "mean_apart": round(float(np.mean(aparts)) if aparts else 0.0, 4),
        "paired_fire_gt_quiet_rate": round(pair_wins / max(pair_tot, 1), 4),
        "mean_fire_rel": round(float(np.mean(face_fire_means)) if face_fire_means else 0.0, 4),
        "mean_quiet_rel": round(float(np.mean(face_quiet_means)) if face_quiet_means else 0.0, 4),
        "mean_other_rel": round(float(np.mean(face_other_means)) if face_other_means else 0.0, 4),
        "wilcoxon_fire_gt_quiet_p": float(f"{wil_fq:.3e}"),
        "lift_fdp05_vs_other_count": int(fdp05_lift["count"]),
        "lift_fdp05_vs_other_rate": round(int(fdp05_lift["count"]) / max(len(face_lifts), 1), 4),
    }


# --------------------------------------------------------------------------- main

def main() -> None:
    torch.set_grad_enabled(False)
    ap = argparse.ArgumentParser(description="Exploratory 5-layer lower-layer pattern pilot")
    ap.add_argument("--layers", default="2,14,20,26,29")
    ap.add_argument("--n-faces", type=int, default=24)
    ap.add_argument("--gen-batch", type=int, default=12)
    ap.add_argument("--prefill-batch", type=int, default=12)
    ap.add_argument("--out-dir", default="experiments/results/lower_layer_pattern_pilot")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()

    t0 = time.time()
    t0_iso = gp.utc_iso(t0)
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    n_want = int(args.n_faces)

    data_dir = Path(args.data_dir).expanduser() if args.data_dir else ai.atlas_dir()
    loaded = load_passages_and_doc_halves(data_dir)
    P, act_scale, vocab, windows = loaded["P"], loaded["act_scale"], loaded["vocab"], loaded["windows"]
    doc_id, half_id = loaded["doc_id"], loaded["half_id"]
    pure_h0_mask, pure_h1_mask = loaded["pure_h0_mask"], loaded["pure_h1_mask"]
    bos_id, eos_id = loaded["bos_id"], loaded["eos_id"]

    excl = _load_all_exclusions()
    print(f"Loaded passages.d; excluding {len(excl)} previously sampled (layer, neuron) pairs.", flush=True)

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

    ab_ids = {
        "a": [int(tok.encode(s, add_special_tokens=False)[0]) for s in ("a", " a", "A", " A")],
        "b": [int(tok.encode(s, add_special_tokens=False)[0]) for s in ("b", " b", "B", " B")],
    }
    abcd_ids = {
        **ab_ids,
        "c": [int(tok.encode(s, add_special_tokens=False)[0]) for s in ("c", " c", "C", " C")],
        "d": [int(tok.encode(s, add_special_tokens=False)[0]) for s in ("d", " d", "D", " D")],
    }

    all_layers_out: Dict[str, Any] = {}

    for l in layers:
        ckpt_path = out_dir / f"L{l}_pilot.json"
        if ckpt_path.is_file():
            print(f"L{l}: loading existing checkpoint {ckpt_path.name}", flush=True)
            all_layers_out[str(l)] = json.loads(ckpt_path.read_text(encoding="utf-8"))
            continue

        tl0 = time.time()
        timings: Dict[str, float] = {}
        ctx_before = before_for_layer(l)
        drop_k = drop_for_layer(l)
        rng_np = np.random.default_rng(2026112900 + l)

        # Draw fresh doc_4_8 faces strictly disjoint from prior pilots/trials
        cnt = layer_face_counts_vectorized(P, windows, act_scale, half_id, pure_h0_mask, pure_h1_mask, l, eos_id=eos_id, bos_id=bos_id)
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
        perm = rng_np.permutation(len(cands))
        faces_data: List[Dict[str, Any]] = []
        for idx in perm:
            n, fc = cands[int(idx)]
            ev = collect_face_events(P, windows, act_scale, pure_h0_mask, pure_h1_mask, doc_id, half_id, l, n, fc, eos_id=eos_id, bos_id=bos_id)
            sel = select_doc_events_multi(ev, n_fit=8, n_test=10, n_behind=3, min_behind_at=max(24, drop_k + 16))
            if sel is None:
                continue
            fit_evs, test_evs, behind_evs = sel
            own_docs = {int(e["doc_id"]) for e in fit_evs + test_evs + behind_evs}
            faces_data.append(
                {
                    "key": f"L{l}-n{n}{'p' if fc == 'pos' else 'm'}",
                    "layer": l,
                    "n": int(n),
                    "face": fc,
                    "extreme": float(ev["extreme"]),
                    "own_windows": ev["own_windows"],
                    "own_docs": own_docs,
                    "fit_evs": fit_evs,
                    "test_evs": test_evs,
                    "behind_evs": behind_evs,
                }
            )
            if len(faces_data) >= n_want:
                break
        assert len(faces_data) == n_want, f"L{l}: drew only {len(faces_data)}/{n_want}"
        faces_data.sort(key=lambda x: (x["n"], x["face"]))
        face_keys = [fd["key"] for fd in faces_data]
        print(f"\n=== L{l} (n={n_want}, ctx_before={ctx_before}, drop={drop_k}) ===", flush=True)

        # 1. Gather & GPU-verify contrastive doc_h0 quiet near misses (fit fold ONLY!)
        ts = time.time()
        fit_neg_slots: List[Dict[str, Any]] = []
        for f_idx, fd in enumerate(faces_data):
            for ev in fd["fit_evs"][:5]:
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
        n_fit_negs = sum(len(v) for v in fit_negs_by_face.values())
        print(f"L{l}: verified {n_fit_negs} doc_h0 contrastive near misses in {timings['fit_neg_gpu_s']}s", flush=True)

        # 2. Author patterns: A0 (baseline), A1 (contrastive direct), A2 (contrastive explicit CoT)
        a0_prompts: List[List[int]] = []
        a1_prompts: List[List[int]] = []
        a2_prompts: List[List[int]] = []
        for f_idx, fd in enumerate(faces_data):
            snips60, snips_ctx, reads, follows = [], [], [], []
            for ev in fd["fit_evs"]:
                ids = _window_ids(windows, ev["win"])
                t60, _, _ = _snippet_text(tok, marks, ids, ev["at"], before=60, after=8)
                tctx = t60 if ctx_before == 60 else _snippet_text(tok, marks, ids, ev["at"], before=ctx_before, after=8)[0]
                snips60.append((ev["rel"], t60))
                snips_ctx.append((ev["rel"], tctx))
                reads.append(vocab[ids[ev["at"]]])
                if ev["at"] + 1 < len(ids):
                    follows.append(vocab[ids[ev["at"] + 1]])
            p0 = _author_prompt(fd["key"], snips60, reads, follows)
            pc1 = _contrastive_author_prompt(snips_ctx, fit_negs_by_face[f_idx], reads, follows, cot=False)
            pc2 = _contrastive_author_prompt(snips_ctx, fit_negs_by_face[f_idx], reads, follows, cot=True)
            a0_prompts.append(rt.tokenize_prompt(rt.compose_prompt(p0, system=AUTHOR_SYSTEM, chat=True, thinking=False)))
            a1_prompts.append(rt.tokenize_prompt(rt.compose_prompt(pc1, system=AUTHOR_CONTRASTIVE_SYSTEM, chat=True, thinking=False)))
            a2_prompts.append(rt.tokenize_prompt(rt.compose_prompt(pc2, system=AUTHOR_CONTRASTIVE_COT_SYSTEM, chat=True, thinking=False)))

        pats_a0_l, m_a0 = generate_batch_clean(rt, lm, a0_prompts, thinking=False, batch_size=int(args.gen_batch), max_new=88)
        print(f"L{l}: A0 done in {m_a0['elapsed_s']}s (mean {m_a0['mean_gen_toks']}t)", flush=True)
        pats_a1_l, m_a1 = generate_batch_clean(rt, lm, a1_prompts, thinking=False, batch_size=int(args.gen_batch), max_new=88)
        print(f"L{l}: A1 done in {m_a1['elapsed_s']}s (mean {m_a1['mean_gen_toks']}t)", flush=True)
        raw_a2_l, m_a2 = generate_batch_clean(rt, lm, a2_prompts, thinking=False, batch_size=int(args.gen_batch), max_new=150)
        parsed_a2 = [_parse_cot_pattern(txt) for txt in raw_a2_l]
        pats_a2_l = [p for p, _ in parsed_a2]
        m_a2["clean_parse_n"] = sum(1 for _, ok in parsed_a2 if ok)
        pats_a0 = {k: p for k, p in zip(face_keys, pats_a0_l)}
        pats_a1 = {k: p for k, p in zip(face_keys, pats_a1_l)}
        pats_a2 = {k: p for k, p in zip(face_keys, pats_a2_l)}
        timings["auth_a0_s"] = m_a0["elapsed_s"]
        timings["auth_a1_s"] = m_a1["elapsed_s"]
        timings["auth_a2_s"] = m_a2["elapsed_s"]
        print(f"L{l}: A2 (CoT) done in {m_a2['elapsed_s']}s (mean {m_a2['mean_gen_toks']}t, parsed={m_a2['clean_parse_n']}/{n_want})", flush=True)

        # 3. Gather & GPU-verify 3 quiet near misses per doc_h1 test event (at ctx_before, plus before=60 for A0@60 if ctx_before>60)
        ts = time.time()
        test_slots: List[Dict[str, Any]] = []
        for f_idx, fd in enumerate(faces_data):
            for ev in fd["test_evs"]:
                fire_txt, cands_h1 = gather_quiet_candidates(
                    windows=windows, half_id=half_id, doc_id=doc_id, tok=tok, marks=marks,
                    h_idx=h1_idx, target_half=1, fd=fd, ev=ev, before=ctx_before, after=8,
                    rng_np=rng_np, max_per_level=8, allow_anywhere=True,
                )
                # Also prepare before=60 text for fire_ev if ctx_before > 60
                fire_txt60 = fire_txt
                if ctx_before > 60:
                    ids_e = _window_ids(windows, ev["win"])
                    fire_txt60 = _snippet_text(tok, marks, ids_e, ev["at"], before=60, after=8)[0]
                test_slots.append({"f_idx": f_idx, "fd": fd, "ev": ev, "fire_txt": fire_txt, "fire_txt60": fire_txt60, "cands": cands_h1})
        verify_n_quiets_gpu(lm, l, test_slots, need_per_slot=3, batch_size=8)
        timings["test_quiet_gpu_s"] = round(time.time() - ts, 2)
        n_q1 = sum(1 for sl in test_slots if len(sl["quiets"]) >= 1)
        n_q3 = sum(1 for sl in test_slots if len(sl["quiets"]) >= 3)
        print(f"L{l}: verified doc_h1 quiets: >=1: {n_q1}/{len(test_slots)}, >=3: {n_q3}/{len(test_slots)} in {timings['test_quiet_gpu_s']}s", flush=True)

        # Build 2-choice and 4-choice item lists on the exact same verified doc_h1 slots
        o1, o2, o3 = k3_derangement_offsets(n_want)
        offsets_k3 = (o1, o2, o3)
        items_2c: List[Dict[str, Any]] = []
        items_2c_60: List[Dict[str, Any]] = []
        items_4c: List[Dict[str, Any]] = []
        for sl in test_slots:
            if not sl["quiets"]:
                continue
            fi = sl["f_idx"]
            q0 = sl["quiets"][0]
            tr2 = "a" if bool(rng_np.random() < 0.5) else "b"
            a_t, b_t = (sl["fire_txt"], q0["txt"]) if tr2 == "a" else (q0["txt"], sl["fire_txt"])
            other_ks = [face_keys[(fi + off) % n_want] for off in offsets_k3]
            items_2c.append({"face_key": face_keys[fi], "other_keys": other_ks, "truth": tr2, "a": a_t, "b": b_t})
            if ctx_before > 60:
                qids0 = _window_ids(windows, q0["win"])
                q0_60 = _snippet_text(tok, marks, qids0, q0["at"], before=60, after=8)[0]
                a60, b60 = (sl["fire_txt60"], q0_60) if tr2 == "a" else (q0_60, sl["fire_txt60"])
                items_2c_60.append({"face_key": face_keys[fi], "other_keys": other_ks, "truth": tr2, "a": a60, "b": b60})
            if len(sl["quiets"]) >= 3:
                letters = ["a", "b", "c", "d"]
                pos_true = int(rng_np.integers(0, 4))
                tr4 = letters[pos_true]
                q_txts = [sl["quiets"][0]["txt"], sl["quiets"][1]["txt"], sl["quiets"][2]["txt"]]
                same_tok_all = all(sl["quiets"][qi]["match"] != pt.ANYWHERE for qi in range(3))
                opts: Dict[str, str] = {}
                qi = 0
                for j, lt in enumerate(letters):
                    if j == pos_true:
                        opts[lt] = sl["fire_txt"]
                    else:
                        opts[lt] = q_txts[qi]
                        qi += 1
                items_4c.append({"face_key": face_keys[fi], "other_keys": other_ks, "truth": tr4, "opts": opts, "same_token_all": same_tok_all})

        def _enc_2c(pats: Dict[str, str], items_list: Sequence[Dict[str, Any]], key_fn: Any) -> List[List[int]]:
            return [
                rt.tokenize_prompt(rt.compose_prompt(_single_pair_strict_prompt(pats[key_fn(it)], it["a"], it["b"]),
                                                     system=SINGLE_PAIR_STRICT_SYSTEM, chat=True, thinking=False))
                for it in items_list
            ]

        def _enc_4c(pats: Dict[str, str], items_list: Sequence[Dict[str, Any]], key_fn: Any) -> List[List[int]]:
            return [
                rt.tokenize_prompt(rt.compose_prompt(_four_choice_strict_prompt(pats[key_fn(it)], it["opts"]),
                                                     system=FOUR_CHOICE_STRICT_SYSTEM, chat=True, thinking=False))
                for it in items_list
            ]

        p_bs = int(args.prefill_batch)
        p_bs4 = max(4, p_bs // 2)

        # 4. Score judge ablations
        ts = time.time()
        # A0@60 (own + K=3 for apples-to-apples margin_fdp05 vs A2)
        items_a0_base = items_2c_60 if ctx_before > 60 else items_2c
        a0_60_own = score_choice_prefills(rt, lm, _enc_2c(pats_a0, items_a0_base, lambda it: it["face_key"]), ab_ids, batch_size=p_bs)
        a0_60_oth = [
            score_choice_prefills(rt, lm, _enc_2c(pats_a0, items_a0_base, lambda it, ki_=ki: it["other_keys"][ki_]), ab_ids, batch_size=p_bs)
            for ki in range(3)
        ]
        res_a0_60 = summarize_choice_scores(face_keys=face_keys, items=items_a0_base, own_scores=a0_60_own, other_scores_k=a0_60_oth, n_choices=2)
        timings["judge_a0_60_s"] = round(time.time() - ts, 2)

        res_a0_ctx = None
        if ctx_before > 60:
            ts = time.time()
            a0_c_own = score_choice_prefills(rt, lm, _enc_2c(pats_a0, items_2c, lambda it: it["face_key"]), ab_ids, batch_size=p_bs)
            a0_c_oth = [score_choice_prefills(rt, lm, _enc_2c(pats_a0, items_2c, lambda it: it["other_keys"][0]), ab_ids, batch_size=p_bs)]
            res_a0_ctx = summarize_choice_scores(face_keys=face_keys, items=items_2c, own_scores=a0_c_own, other_scores_k=a0_c_oth, n_choices=2)
            timings["judge_a0_ctx_s"] = round(time.time() - ts, 2)

        ts = time.time()
        a1_own = score_choice_prefills(rt, lm, _enc_2c(pats_a1, items_2c, lambda it: it["face_key"]), ab_ids, batch_size=p_bs)
        a1_oth = [score_choice_prefills(rt, lm, _enc_2c(pats_a1, items_2c, lambda it: it["other_keys"][0]), ab_ids, batch_size=p_bs)]
        res_a1 = summarize_choice_scores(face_keys=face_keys, items=items_2c, own_scores=a1_own, other_scores_k=a1_oth, n_choices=2)
        timings["judge_a1_s"] = round(time.time() - ts, 2)

        ts = time.time()
        a2_own = score_choice_prefills(rt, lm, _enc_2c(pats_a2, items_2c, lambda it: it["face_key"]), ab_ids, batch_size=p_bs)
        a2_oth = [
            score_choice_prefills(rt, lm, _enc_2c(pats_a2, items_2c, lambda it, ki_=ki: it["other_keys"][ki_]), ab_ids, batch_size=p_bs)
            for ki in range(3)
        ]
        res_a2_2c = summarize_choice_scores(face_keys=face_keys, items=items_2c, own_scores=a2_own, other_scores_k=a2_oth, n_choices=2)
        timings["judge_a2_2c_s"] = round(time.time() - ts, 2)

        ts = time.time()
        a2_4_own = score_choice_prefills(rt, lm, _enc_4c(pats_a2, items_4c, lambda it: it["face_key"]), abcd_ids, batch_size=p_bs4)
        a2_4_oth = [
            score_choice_prefills(rt, lm, _enc_4c(pats_a2, items_4c, lambda it, ki_=ki: it["other_keys"][ki_]), abcd_ids, batch_size=p_bs4)
            for ki in range(3)
        ]
        res_a2_4c = summarize_choice_scores(face_keys=face_keys, items=items_4c, own_scores=a2_4_own, other_scores_k=a2_4_oth, n_choices=4)
        # Also summarize strictly same-token 4-choice items (zero `anywhere` fallback decoys)
        s_idx = [i for i, it in enumerate(items_4c) if it.get("same_token_all")]
        res_a2_4c_strict = summarize_choice_scores(
            face_keys=face_keys,
            items=[items_4c[i] for i in s_idx],
            own_scores=[a2_4_own[i] for i in s_idx],
            other_scores_k=[[a2_4_oth[ki][i] for i in s_idx] for ki in range(3)],
            n_choices=4,
        )
        res_a2_4c["same_token_item_frac"] = round(len(s_idx) / max(len(items_4c), 1), 4)
        timings["judge_a2_4c_s"] = round(time.time() - ts, 2)

        print(f"L{l} JUDGE: A0@60={res_a0_60['own_share']:.3f} vs {res_a0_60['mean_other_share']:.3f} (p05={res_a0_60['p05_rate']:.1%}, q10={res_a0_60['q10_rate']:.1%}, mFDP05={res_a0_60['margin_fdp05_rate']:.1%}) | "
              + (f"A0@{ctx_before}={res_a0_ctx['own_share']:.3f} | " if res_a0_ctx else "")
              + f"A1={res_a1['own_share']:.3f} (p05={res_a1['p05_rate']:.1%}) | "
              + f"A2-2c={res_a2_2c['own_share']:.3f} vs {res_a2_2c['mean_other_share']:.3f} "
              + f"(p05={res_a2_2c['p05_rate']:.1%}, q10={res_a2_2c['q10_rate']:.1%}, mFDP05={res_a2_2c['margin_fdp05_rate']:.1%}, mass={res_a2_2c['pooled_median_mass']:.3f}) | "
              + f"A2-4c={res_a2_4c['own_share']:.3f} vs {res_a2_4c['mean_other_share']:.3f} "
              + f"(strict={res_a2_4c_strict['own_share']:.3f} vs {res_a2_4c_strict['mean_other_share']:.3f}, sameTok={res_a2_4c['same_token_item_frac']:.1%}, "
              + f"p05={res_a2_4c['p05_rate']:.1%}, q10={res_a2_4c['q10_rate']:.1%}, q05={res_a2_4c['q05_rate']:.1%}, mFDP05={res_a2_4c['margin_fdp05_rate']:.1%}, mass={res_a2_4c['pooled_median_mass']:.3f})",
              flush=True)

        # 5A. Standalone `written` causality on A2 (thinking=False, K=3 other-face nulls) + own_holds check at ctx_before
        ts = time.time()
        wr_prompts = [
            rt.tokenize_prompt(rt.compose_prompt(_written_standalone_prompt(pats_a2[fd["key"]]),
                                                 system=WRITTEN_STANDALONE_SYSTEM, chat=True, thinking=False))
            for fd in faces_data
        ]
        wr_outs, m_wr = generate_batch_clean(rt, lm, wr_prompts, thinking=False, batch_size=int(args.gen_batch), max_new=240)
        wr_parsed = [_parse_tagged_items(txt, limit=3) for txt in wr_outs]

        wr_seqs: List[List[int]] = []
        wr_tgts: List[Tuple[int, int]] = []
        wr_meta: List[Tuple[int, str, int, str]] = []
        for idx_f, (fd, (f_strs, q_strs)) in enumerate(zip(faces_data, wr_parsed)):
            # Check own_holds on 3 unseen doc_h1 passages truncated to ctx_before
            for ev in fd["test_evs"][:3]:
                ids_e = _window_ids(windows, ev["win"])
                at_e = int(ev["at"])
                s_e = max(0, at_e - ctx_before)
                seg = [bos_id] + [int(t) for t in ids_e[s_e : at_e + 1]] if (ids_e[s_e] != bos_id) else [int(t) for t in ids_e[s_e : at_e + 1]]
                wr_seqs.append(seg)
                wr_tgts.append((l, fd["n"]))
                wr_meta.append((idx_f, "own_hold", -1, ""))
            for kind, lst in (("fire", f_strs), ("quiet", q_strs)):
                for s_txt in lst:
                    e_ids = [bos_id] + [int(t) for t in tok.encode(s_txt, add_special_tokens=False)]
                    if len(e_ids) > 2:
                        wr_seqs.append(e_ids[:256])
                        wr_tgts.append((l, fd["n"]))
                        wr_meta.append((idx_f, kind, -1, s_txt[:180]))
            for ki, off in enumerate(offsets_k3):
                oth_f_strs = wr_parsed[(idx_f + off) % n_want][0]
                for s_txt in oth_f_strs:
                    e_ids = [bos_id] + [int(t) for t in tok.encode(s_txt, add_special_tokens=False)]
                    if len(e_ids) > 2:
                        wr_seqs.append(e_ids[:256])
                        wr_tgts.append((l, fd["n"]))
                        wr_meta.append((idx_f, "other_fire", ki, s_txt[:180]))

        acts_wr = _read_multi_neurons_to_layer(lm, wr_seqs, wr_tgts, batch_size=8) if wr_seqs else []
        wr_recs = [{"key": fd["key"], "own_holds": [], "fire": [], "quiet": [], "other_fire": [], "other_fire_groups": [[], [], []]} for fd in faces_data]
        for (idx_f, kind, ki, s_txt), act_v in zip(wr_meta, acts_wr):
            fd = faces_data[idx_f]
            sgn = 1.0 if fd["face"] == "pos" else -1.0
            if kind == "own_hold":
                rel_val = float((sgn * act_v[-1]) / max(fd["extreme"], 1e-6)) if len(act_v) else 0.0
                wr_recs[idx_f]["own_holds"].append(round(rel_val, 3))
            elif kind == "other_fire":
                vals = sgn * act_v[1:]
                rel_val = float(np.max(vals) / max(fd["extreme"], 1e-6)) if len(vals) else 0.0
                wr_recs[idx_f]["other_fire_groups"][ki].append({"rel": round(rel_val, 3)})
                if ki == 0:
                    wr_recs[idx_f]["other_fire"].append({"text": s_txt, "rel": round(rel_val, 3)})
            else:
                vals = sgn * act_v[1:]  # skip BOS
                rel_val = float(np.max(vals) / max(fd["extreme"], 1e-6)) if len(vals) else 0.0
                wr_recs[idx_f][kind].append({"text": s_txt, "rel": round(rel_val, 3)})
        res_written = summarize_counterfactuals(wr_recs)
        res_written["own_holds_ge_05_frac"] = round(float(np.mean([sum(1 for v in r["own_holds"] if v >= 0.5) >= 2 for r in wr_recs])), 4)
        res_written["gen_meta"] = m_wr
        timings["written_s"] = round(time.time() - ts, 2)

        # 5B. Multi-context `behind_3ctx` causality on A2 (thinking=False, K=3 other-face nulls)
        ts = time.time()
        beh_items: List[Dict[str, Any]] = []
        beh_prompts: List[List[int]] = []
        for idx_f, fd in enumerate(faces_data):
            for ci, be in enumerate(fd["behind_evs"][:3]):
                ids_b = _window_ids(windows, be["win"])
                at0 = int(be["at"])
                kept = ids_b[: at0 + 1 - drop_k]
                dropped = ids_b[at0 + 1 - drop_k : at0 + 1]
                kept_tail_str = "".join(t for t, _ in ao.token_units(tok, kept[-ctx_before:]))
                first_drop = tok.decode([int(dropped[0])])
                if first_drop.startswith("\n"):
                    hint = "Notice the original continuation begins with a newline character."
                elif first_drop.startswith(" "):
                    hint = "Notice the original continuation begins with a leading space."
                else:
                    hint = "Notice the original continuation begins directly with no leading space."
                pmt = _behind_one_prompt(pats_a2[fd["key"]], kept_tail_str, hint)
                beh_prompts.append(rt.tokenize_prompt(rt.compose_prompt(pmt, system=BEHIND_ONE_CTX_SYSTEM, chat=True, thinking=False)))
                beh_items.append({"idx_f": idx_f, "ci": ci, "fd": fd, "kept": kept, "dropped": dropped})

        beh_outs, m_beh = generate_batch_clean(rt, lm, beh_prompts, thinking=False, batch_size=int(args.gen_batch), max_new=104)
        beh_parsed = [_parse_tagged_items(txt, limit=1) for txt in beh_outs]

        b_seqs: List[List[int]] = []
        b_tgts: List[Tuple[int, int]] = []
        b_meta: List[Tuple[int, str, int, int, str]] = []
        for idx_b, (bi, (f_strs, q_strs)) in enumerate(zip(beh_items, beh_parsed)):
            fd = bi["fd"]
            kept = bi["kept"]
            b_seqs.append(list(kept) + list(bi["dropped"]))
            b_tgts.append((l, fd["n"]))
            b_meta.append((bi["idx_f"], "own_end", -1, len(kept), ""))
            for kind, lst in (("fire", f_strs), ("quiet", q_strs)):
                for es in lst:
                    e_ids = [int(t) for t in tok.encode(es, add_special_tokens=False)]
                    if e_ids and len(kept) + len(e_ids) <= 1024:
                        b_seqs.append(list(kept) + e_ids)
                        b_tgts.append((l, fd["n"]))
                        b_meta.append((bi["idx_f"], kind, -1, len(kept), es[:160]))
            for ki, off in enumerate(offsets_k3):
                oth_bi_idx = ((bi["idx_f"] + off) % n_want) * 3 + bi["ci"]
                oth_f = beh_parsed[oth_bi_idx][0] if oth_bi_idx < len(beh_parsed) else []
                for es in oth_f:
                    e_ids = [int(t) for t in tok.encode(es, add_special_tokens=False)]
                    if e_ids and len(kept) + len(e_ids) <= 1024:
                        b_seqs.append(list(kept) + e_ids)
                        b_tgts.append((l, fd["n"]))
                        b_meta.append((bi["idx_f"], "other_fire", ki, len(kept), es[:160]))

        acts_b = _read_multi_neurons_to_layer(lm, b_seqs, b_tgts, batch_size=8) if b_seqs else []
        beh_recs = [{"key": fd["key"], "own_ends": [], "fire": [], "quiet": [], "other_fire": [], "other_fire_groups": [[], [], []]} for fd in faces_data]
        for (idx_f, kind, ki, k_len, es), act_v in zip(b_meta, acts_b):
            fd = faces_data[idx_f]
            sgn = 1.0 if fd["face"] == "pos" else -1.0
            rel_end = float(np.max((sgn * act_v[k_len:]) / max(fd["extreme"], 1e-6))) if len(act_v) > k_len else 0.0
            if kind == "own_end":
                beh_recs[idx_f]["own_ends"].append(round(rel_end, 3))
            elif kind == "other_fire":
                beh_recs[idx_f]["other_fire_groups"][ki].append({"rel": round(rel_end, 3)})
                if ki == 0:
                    beh_recs[idx_f]["other_fire"].append({"text": es, "rel": round(rel_end, 3)})
            else:
                beh_recs[idx_f][kind].append({"text": es, "rel": round(rel_end, 3)})
        res_behind = summarize_counterfactuals(beh_recs)
        res_behind["own_end_ge_05_frac"] = round(float(np.mean([v >= 0.5 for r in beh_recs for v in r["own_ends"]])), 4)
        res_behind["gen_meta"] = m_beh
        timings["behind_3ctx_s"] = round(time.time() - ts, 2)
        timings["layer_total_s"] = round(time.time() - tl0, 2)

        print(f"L{l} CAUSAL: written fire={res_written['fire_rate']:.3f} q={res_written['quiet_fire_rate']:.3f} "
              f"oth={res_written['other_fire_rate']:.3f} clean2/0={res_written['clean_2of3_0quiet_rate']:.1%} "
              f"apart={res_written['mean_apart']:.3f} pair_win={res_written['paired_fire_gt_quiet_rate']:.3f} "
              f"liftFDP05={res_written['lift_fdp05_vs_other_rate']:.1%} (own_holds={res_written['own_holds_ge_05_frac']:.1%})", flush=True)
        print(f"L{l} BEHIND3: fire={res_behind['fire_rate']:.3f} q={res_behind['quiet_fire_rate']:.3f} "
              f"oth={res_behind['other_fire_rate']:.3f} clean2/0={res_behind['clean_2of3_0quiet_rate']:.1%} "
              f"apart={res_behind['mean_apart']:.3f} pair_win={res_behind['paired_fire_gt_quiet_rate']:.3f} "
              f"liftFDP05={res_behind['lift_fdp05_vs_other_rate']:.1%} (total {timings['layer_total_s']}s)", flush=True)

        # Save per-layer checkpoint (zero raw corpus text: only synthetic patterns/endings & numbers!)
        layer_out = {
            "layer": l,
            "exploratory": True,
            "registered": False,
            "gates_nothing": True,
            "n_faces": n_want,
            "ctx_before": ctx_before,
            "drop_k": drop_k,
            "face_keys": face_keys,
            "fit_negs_found": n_fit_negs,
            "timings": timings,
            "auth_meta": {"A0": m_a0, "A1": m_a1, "A2": m_a2},
            "judge": {
                "A0_60_2c": {k: v for k, v in res_a0_60.items() if k != "per_face"},
                "A0_ctx_2c": ({k: v for k, v in res_a0_ctx.items() if k != "per_face"} if res_a0_ctx else None),
                "A1_ctx_2c": {k: v for k, v in res_a1.items() if k != "per_face"},
                "A2_ctx_2c": {k: v for k, v in res_a2_2c.items() if k != "per_face"},
                "A2_ctx_4c": {k: v for k, v in res_a2_4c.items() if k != "per_face"},
                "A2_ctx_4c_strict": {k: v for k, v in res_a2_4c_strict.items() if k != "per_face"},
            },
            "causality": {
                "written_standalone": res_written,
                "behind_3ctx": res_behind,
            },
            "per_face_a2": {
                fk: {
                    "pattern_a0": pats_a0[fk],
                    "pattern_a1": pats_a1[fk],
                    "pattern_a2": pats_a2[fk],
                    "bn_2c": res_a2_2c["per_face"].get(fk),
                    "bn_4c": res_a2_4c["per_face"].get(fk),
                    "written": {k: v for k, v in wr_recs[i].items() if k != "other_fire_groups"},
                    "behind_3ctx": {k: v for k, v in beh_recs[i].items() if k != "other_fire_groups"},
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
        "layers": {
            lk: {
                "layer": lv["layer"],
                "n_faces": lv["n_faces"],
                "ctx_before": lv["ctx_before"],
                "fit_negs_found": lv["fit_negs_found"],
                "timings": lv["timings"],
                "judge": lv["judge"],
                "causality": lv["causality"],
            }
            for lk, lv in all_layers_out.items()
        },
    }
    (out_dir / "pilot_results.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nDONE in {summary['elapsed_total_s']}s | peak VRAM {peak_gib} GiB -> {out_dir / 'pilot_results.json'}", flush=True)


if __name__ == "__main__":
    main()
