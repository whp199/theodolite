#!/usr/bin/env python3
"""CPU-only verification suite for the Mind Pad backend (`backend/pad_routes.py`), Levelling briefs, and Scientist Levelling tools.

Tests every `/api/pad/*` endpoint, `GET /api/level/briefs`, and Scientist `level_*` tools on `scripts/atlas_stand_in.py`:
- `GET  /api/level/briefs` (4 starter briefs, zero kept-back leakage, zero kept-out words, tokenizer-absent fallback)
- `GET  /api/pad/status` (dynamic model dims, stand-in flag, trace/index tracking, lens card)
- `POST /api/pad/generate` (NDJSON + non-stream, fixed non-zero Shannon entropy > 0.1, template & thought flags,
  sampling seed replay, branching via `prefix_token_ids`, `thinking=True`, `logit_bias`, `pushes`, `unbounded=True` free run)
- `POST /api/pad/trace` (bfloat16 resid_post/pre/mid/mlp_act, target-token alignment `tokens[k].prob == P(k|0..k-1)`,
  `next_prediction` ghost token, `is_template` & `in_thought` detection, length guard > 512, `truncate_tail=True`)
- `GET  /api/pad/token/{token_idx}` (BOS idx=0, idx in 1..T, Concept Phases, on-the-fly `lens_words` & `eye_words`
  without Atlas index, `rank_by=write` & `rank_by=score`, layer filters, Atlas index & field-note enrichment)
- `GET  /api/pad/contrast/{token_idx}` (exact "Why A over B?" layer Attn/FFN DLA + per-neuron DLA, exact
  antisymmetry `logit_gap(A, B) == -logit_gap(B, A)` across layers & neurons)
- `GET  /api/pad/neuron_trace` (alignment to `decision_pos = idx - 1` + field note lookup)
- `GET  /api/pad/attention/{token_idx}` (alignment to `decision_pos = token_idx - 1`, sliding vs global layers)
- Scientist Levelling tools via `scientist_tools.call` (`level_status`, `level_briefs`, `level_estimate`, `level_compare`, `level_book`)
- Foreign-Origin & cross-site 403 refusals on every `/api/pad/*` and `/api/level/briefs` route.

Run:
    /home/eric/bin/ai/theodolite2/.venv/bin/python -I scripts/check_pad.py
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

TMP = Path(tempfile.mkdtemp(prefix="pad-api-"))
os.environ["THEODOLITE_ATLAS_DIR"] = str(TMP / "atlas")
os.environ["THEODOLITE_FIELD_NOTES"] = str(TMP / "notes" / "field_notes.json")
os.environ["THEODOLITE_CENSUS_DIR"] = str(TMP / "census")
os.environ["THEODOLITE_LEVEL_BOOK"] = str(TMP / "level_book.jsonl")

ROOT_DIR = Path(__file__).resolve().parent.parent
for p in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import asyncio
import json
import math
from typing import Any, Dict, List

import torch

torch.set_num_threads(1)

from fastapi.testclient import TestClient  # noqa: E402

from atlas_stand_in import FFN, HIDDEN, N_LAYERS, WINDOW, bind_server, stand_in  # noqa: E402
from backend import atlas_build as ab  # noqa: E402
from backend import field_notes as fn  # noqa: E402
from backend import level_briefs as lbr  # noqa: E402
from backend import level_routes  # noqa: E402
from backend import pad_routes  # noqa: E402
from backend import scientist_chat as sc  # noqa: E402
from backend import scientist_tools as st_tools  # noqa: E402
from backend.atlas_index import index_dir  # noqa: E402

KEPT_OUT_RE = re.compile(
    r"\b(proof\w*|held|seal\w*|errat(?:um|a)|sighting\w*|plate\w*|station\w*|field[\s-]+books?|chance[\s-]+edits?)\b",
    re.I,
)

PASSED = 0
FAILED = 0
FAILURES: List[str] = []


def check(cond: bool, what: str) -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
    else:
        FAILED += 1
        FAILURES.append(what)
        print(f"  [FAIL] {what}", flush=True)


def approx(a: float, b: float, tol: float = 1e-3) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol


def main() -> int:
    rt, vault = stand_in()
    app = bind_server(rt, vault)
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    V = len(rt.tokenizer)

    print("1. Levelling starter briefs: metadata, zero kept-back leakage, zero kept-out words")
    r_br = client.get("/api/level/briefs")
    check(r_br.status_code == 200, f"GET /api/level/briefs -> 200 (got {r_br.status_code})")
    bd_json = r_br.json()
    briefs = bd_json.get("briefs", [])
    check(bd_json.get("count") == 4 and len(briefs) == 4, f"returns 4 starter briefs (got {len(briefs)})")
    names = [b["name"] for b in briefs]
    check(
        set(names) == {"pronoun_pull", "spider_legs_bleed", "canary_null", "enumeration_loop"},
        f"all 4 canonical starter briefs present (got {names})",
    )
    req_brief_keys = (
        "name",
        "behavior",
        "metric",
        "least_effect",
        "allowed_projections",
        "budget_m",
        "n_practice_frames",
        "n_kept_back_frames",
        "prompt_arms_count",
    )
    for b in briefs:
        check(all(k in b for k in req_brief_keys), f"brief {b.get('name')} has all required public keys")
        check(b["n_practice_frames"] >= 2 and b["n_kept_back_frames"] >= 4, f"brief {b.get('name')} frame counts valid")
        check(b["budget_m"] >= 1 and b["least_effect"] > 0, f"brief {b.get('name')} budget/effect valid")
        check(isinstance(b["allowed_projections"], list) and len(b["allowed_projections"]) >= 1,
              f"brief {b.get('name')} allowed_projections non-empty")

    raw_briefs_text = json.dumps(bd_json)
    starter_objs = lbr.starter_briefs(tokenizer=rt.tokenizer)
    kb_guard = lbr.KeptBack(starter_objs.values())
    check(kb_guard.hit(raw_briefs_text) is None, "briefs response has zero KeptBack wording/near-wording hits")
    leaked_tpl = False
    for obj in starter_objs.values():
        for gen in (obj.generator, obj.near_miss_generator):
            for fr in gen.frames_for("kept_back"):
                if (
                    fr.id in raw_briefs_text
                    or fr.question_tpl in raw_briefs_text
                    or (len(fr.answer_tpl) >= 4 and fr.answer_tpl in raw_briefs_text)
                ):
                    leaked_tpl = True
    check(not leaked_tpl, "briefs response contains zero kept-back frame ids or templates")
    kept_out_match = KEPT_OUT_RE.search(raw_briefs_text)
    check(kept_out_match is None, f"briefs response has zero kept-out words (match={kept_out_match})")

    # Graceful fallback when tokenizer is absent
    orig_get_state = level_routes._get_state
    try:
        level_routes._get_state = lambda: (None, None)
        r_br_fb = client.get("/api/level/briefs")
        check(r_br_fb.status_code == 200 and r_br_fb.json()["count"] == 4,
              "GET /api/level/briefs falls back gracefully when runtime/tokenizer absent")
    finally:
        level_routes._get_state = orig_get_state

    print("2. Status & foreign-Origin / cross-site 403 refusals")
    st = client.get("/api/pad/status")
    check(st.status_code == 200, f"GET /api/pad/status -> 200 (got {st.status_code})")
    sd = st.json()
    check(sd["ready"] is True and sd["stand_in"] is True, "status ready & stand_in true")
    check(sd["n_layers"] == N_LAYERS and sd["d_ff"] == FFN, f"status dynamic dims L={N_LAYERS}, N={FFN}")
    check(sd["d_model"] == HIDDEN and sd["vocab_size"] == V, f"status dynamic dims D={HIDDEN}, V={V}")
    check(sd["has_atlas_index"] is False, "initially has_atlas_index False")
    check(sd["has_trace"] is False and sd["trace_id"] is None, "initially has_trace False")
    check(sd["active_vault_edits"] == 0, "active_vault_edits == 0")
    check(isinstance(sd["lens"], dict) and sd["lens"].get("name") == "J++", "lens card present")

    for method, path, body in (
        ("GET", "/api/level/briefs", None),
        ("GET", "/api/pad/status", None),
        ("POST", "/api/pad/generate", {"prompt": "hi", "stream": False}),
        ("POST", "/api/pad/trace", {"text": "hi"}),
        ("GET", "/api/pad/token/0", None),
        ("GET", "/api/pad/contrast/1", None),
        ("GET", "/api/pad/neuron_trace?layer=0&n=0", None),
        ("GET", "/api/pad/attention/1?layer=0", None),
    ):
        r_orig = client.request(method, path, json=body, headers={"Origin": "https://evil.example"})
        check(r_orig.status_code == 403, f"Foreign Origin refused 403 on {method} {path}")
        r_site = client.request(method, path, json=body, headers={"Sec-Fetch-Site": "cross-site"})
        check(r_site.status_code == 403, f"Cross-site Sec-Fetch-Site refused 403 on {method} {path}")

    print("3. Generate: non-stream, NDJSON stream, fixed entropy > 0.1, template flags, branching, thinking, bias, pushes")
    gen_req: Dict[str, Any] = {
        "prompt": "Who are you?",
        "chat": True,
        "thinking": False,
        "max_new_tokens": 6,
        "temperature": 0.0,
        "top_alts": 10,
        "stream": False,
    }
    r_gen = client.post("/api/pad/generate", json=gen_req)
    check(r_gen.status_code == 200, f"POST /api/pad/generate (stream=False) -> 200 (got {r_gen.status_code})")
    gd = r_gen.json()
    meta, g_toks, done = gd["meta"], gd["tokens"], gd["done"]
    check(meta["type"] == "meta" and meta["n_prompt"] == len(meta["prompt_token_ids"]), "generate meta counts match")
    check(len(g_toks) == done["n_generated"] and 1 <= len(g_toks) <= 6, "generated token count matches done")
    check(done["all_token_ids"] == meta["prompt_token_ids"] + [t["id"] for t in g_toks], "all_token_ids matches prompt+gen")

    # Verify template framing flags on chat prompt
    ptoks = meta["prompt_tokens"]
    tpl_toks = [pt for pt in ptoks if pt["is_template"]]
    content_toks = [pt for pt in ptoks if not pt["is_template"]]
    check(len(tpl_toks) >= 6 and all(pt["role"] == "template" for pt in tpl_toks),
          "chat template framing tokens flagged is_template=True, role='template'")
    content_joined = "".join(pt["str"] for pt in content_toks)
    check(content_joined == "Who are you?" and all(pt["role"] == "prompt" for pt in content_toks),
          f"non-template prompt tokens reconstruct user prompt cleanly (got {content_joined!r})")

    # Exact Shannon entropy unit check (uniform 4 outcomes == 2.0 bits)
    u4 = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float32)
    check(approx(float(pad_routes._entropy_bits(u4).item()), 2.0, 1e-5),
          "_entropy_bits(uniform_4) == 2.0 bits")

    # Verify FIXED Shannon entropy > 0.1 on every generated token!
    check(all(t["entropy"] > 0.1 for t in g_toks),
          f"all generated tokens have real Shannon entropy > 0.1 (got {[t['entropy'] for t in g_toks]})")
    t0 = g_toks[0]
    check(0.0 < t0["prob"] <= 1.0 and math.isfinite(t0["logit"]), "generated token prob & logit valid")
    check(len(t0["top_k"]) == 10, "top_k has top_alts=10 entries")
    check(all(t0["top_k"][i]["prob"] >= t0["top_k"][i + 1]["prob"] - 1e-7 for i in range(9)), "top_k sorted descending")
    check(t0["id"] == t0["top_k"][0]["id"], "greedy generation selects top_k[0]")

    # Streaming NDJSON matches non-streaming identically
    r_stream = client.post("/api/pad/generate", json={**gen_req, "stream": True})
    check(r_stream.status_code == 200, "POST /api/pad/generate (stream=True) -> 200")
    check("application/x-ndjson" in r_stream.headers.get("content-type", ""), "NDJSON content-type")
    lines = [json.loads(line) for line in r_stream.text.strip().splitlines() if line.strip()]
    check(len(lines) >= 2 and lines[0]["type"] == "meta" and lines[-1]["type"] == "done", "NDJSON bookended by meta & done")
    s_toks = [x for x in lines if x["type"] == "token"]
    check([t["id"] for t in s_toks] == [t["id"] for t in g_toks], "NDJSON streaming tokens match non-streaming")
    check(all(t["entropy"] > 0.1 for t in s_toks), "NDJSON streaming tokens have entropy > 0.1")

    # Sampled generation seed echo & replay
    r_s1 = client.post(
        "/api/pad/generate",
        json={
            "prompt": "Describe the color orange.",
            "chat": False,
            "max_new_tokens": 5,
            "temperature": 0.9,
            "top_k": 16,
            "top_p": 0.9,
            "presence_penalty": 0.25,
            "seed": None,
            "stream": False,
        },
    )
    check(r_s1.status_code == 200, "sampled generate succeeds")
    seed_val = r_s1.json()["meta"]["seed"]
    check(isinstance(seed_val, int), "server echoes drawn seed")
    r_s2 = client.post(
        "/api/pad/generate",
        json={
            "prompt": "Describe the color orange.",
            "chat": False,
            "max_new_tokens": 5,
            "temperature": 0.9,
            "top_k": 16,
            "top_p": 0.9,
            "presence_penalty": 0.25,
            "seed": seed_val,
            "stream": False,
        },
    )
    check([t["id"] for t in r_s2.json()["tokens"]] == [t["id"] for t in r_s1.json()["tokens"]],
          "sampled replay with same seed matches identically")

    # Branching via prefix_token_ids
    alt_branch_id = t0["top_k"][2]["id"]
    branch_prefix = meta["prompt_token_ids"] + [alt_branch_id]
    r_branch = client.post(
        "/api/pad/generate",
        json={"prefix_token_ids": branch_prefix, "max_new_tokens": 4, "temperature": 0.0, "stream": False},
    )
    check(r_branch.status_code == 200, "branching via prefix_token_ids succeeds")
    check(r_branch.json()["done"]["all_token_ids"][: len(branch_prefix)] == branch_prefix, "branch preserves prefix")
    check(all(t["entropy"] > 0.1 for t in r_branch.json()["tokens"]), "branched tokens have entropy > 0.1")

    # Thinking template
    r_th_gen = client.post(
        "/api/pad/generate",
        json={"prompt": "Who are you?", "system": "Be brief.", "chat": True, "thinking": True, "max_new_tokens": 4, "stream": False},
    )
    think_tid = rt.tokenizer.convert_tokens_to_ids("<|think|>")
    chan_tid = rt.tokenizer.convert_tokens_to_ids("<|channel>")
    check(
        r_th_gen.status_code == 200
        and think_tid in r_th_gen.json()["meta"]["prompt_token_ids"]
        and chan_tid not in r_th_gen.json()["meta"]["prompt_token_ids"],
        "thinking=True includes <|think|> and omits empty <|channel> stub",
    )

    # Logit bias & pushes
    bias_target = t0["top_k"][4]["id"]
    r_bias = client.post(
        "/api/pad/generate",
        json={**gen_req, "max_new_tokens": 2, "logit_bias": {str(bias_target): 20.0}},
    )
    check(r_bias.status_code == 200 and r_bias.json()["tokens"][0]["id"] == bias_target,
          "logit_bias=+20 steers step 0 to target token")
    check(
        client.post("/api/pad/generate", json={**gen_req, "logit_bias": {str(i): 1.0 for i in range(33)}}).status_code == 400,
        "logit_bias > 32 entries returns 400",
    )
    r_push = client.post(
        "/api/pad/generate",
        json={
            **gen_req,
            "max_new_tokens": 3,
            "pushes": [
                {"layer": 2, "neuron": 1, "mode": "add", "dose": 0.8},
                {"layer": 3, "neuron": 2, "mode": "mul", "dose": 2.0},
                {"layer": 4, "neuron": 3, "mode": "act", "dose": 0.5},
            ],
        },
    )
    check(r_push.status_code == 200 and len(r_push.json()["tokens"]) >= 1, "generate with add/mul/act pushes succeeds")
    check(
        client.post("/api/pad/generate", json={**gen_req, "pushes": [{"layer": 99, "neuron": 0}]}).status_code == 400,
        "invalid push layer returns 400",
    )

    print("4. Trace: bfloat16 caches, exact target-token alignment, next_prediction, template & thought detection")
    all_gen_ids = done["all_token_ids"]
    n_prompt = meta["n_prompt"]
    r_tr_gen = client.post(
        "/api/pad/trace",
        json={"token_ids": all_gen_ids, "prompt_len": n_prompt},
    )
    check(r_tr_gen.status_code == 200, f"POST /api/pad/trace (generated seq) -> 200 (got {r_tr_gen.status_code})")
    tr_g = r_tr_gen.json()
    tr_g_id = tr_g["trace_id"]
    T_g = tr_g["n_tokens"]
    check(T_g == len(all_gen_ids) and len(tr_g["tokens"]) == T_g, "trace token count matches input")

    # Verify bfloat16 internal caches directly!
    cached_entry = pad_routes._TRACE_CACHE[tr_g_id]
    check(cached_entry["resid_post"].dtype == torch.bfloat16, "cached resid_post uses torch.bfloat16")
    check(cached_entry["pre"].dtype == torch.bfloat16, "cached pre uses torch.bfloat16")
    check(cached_entry["mid"].dtype == torch.bfloat16, "cached mid uses torch.bfloat16")
    check(cached_entry["mlp_act"].dtype == torch.bfloat16, "cached mlp_act uses torch.bfloat16")

    # Verify target-token alignment: token 0 has null metrics; tokens[k] matches P(token k | 0..k-1) from generate!
    tok0 = tr_g["tokens"][0]
    check(
        tok0["idx"] == 0 and tok0["decision_pos"] is None and tok0["prob"] is None and tok0["entropy"] is None and tok0["top_k"] == [],
        "token 0 (<bos>) has null decision metrics and empty top_k",
    )
    align_ok = True
    for j, gt in enumerate(g_toks):
        k = n_prompt + j
        tt = tr_g["tokens"][k]
        if tt["idx"] != k or tt["decision_pos"] != k - 1 or tt["id"] != gt["id"]:
            align_ok = False
        if not approx(tt["prob"], gt["prob"], 2e-4):
            align_ok = False
        if not approx(tt["entropy"], gt["entropy"], 2e-3):
            align_ok = False
        if not tt["top_k"] or tt["top_k"][0]["id"] != gt["top_k"][0]["id"]:
            align_ok = False
    check(align_ok, "target-token alignment exact: trace tokens[k].prob/entropy/top_k == P(token k | 0..k-1) from generate!")
    check(all(t["entropy"] > 0.1 for t in tr_g["tokens"][1:]), "all traced tokens 1..T-1 have entropy > 0.1")
    check(all(1 <= t["crystallization_layer"] <= N_LAYERS for t in tr_g["tokens"][1:]), "crystallization_layer in [1, L]")
    check(all(0.0 <= t["ffn_share"] <= 1.0 for t in tr_g["tokens"][1:]), "ffn_share in [0, 1]")
    check(all(0.0 <= t["j_shift"] <= 2.0001 for t in tr_g["tokens"][1:]), "j_shift in [0, 2]")
    check(
        all(t["top_neuron"] is not None and len(t["top_neuron"]["lens_words"]) > 0 for t in tr_g["tokens"][1:]),
        "trace top_neuron carries live readable lens_words even without Atlas index",
    )

    # Verify next_prediction ghost token
    np_pred = tr_g.get("next_prediction")
    check(isinstance(np_pred, dict), "next_prediction present in trace response")
    check(
        np_pred["idx"] == T_g and np_pred["decision_pos"] == T_g - 1 and len(np_pred["top_k"]) == 10,
        "next_prediction aligned to idx=T, decision_pos=T-1, top_k len 10",
    )
    check(np_pred["entropy"] > 0.1 and 1 <= np_pred["crystallization_layer"] <= N_LAYERS,
          f"next_prediction entropy > 0.1 ({np_pred['entropy']}) and crystallization_layer valid")
    check(np_pred["top_neuron"] is not None and len(np_pred["top_neuron"]["lens_words"]) > 0,
          "next_prediction top_neuron has live readable lens_words")

    # Verify template & thought span classification in trace
    th_str = "<bos><|turn>model\n<|channel>thought\nplan step<channel|>final answer"
    th_ids = rt.tokenizer.encode(th_str, add_special_tokens=False)
    prompt_cut = th_ids.index(rt.tokenizer.convert_tokens_to_ids("<|channel>"))
    r_tr_th = client.post(
        "/api/pad/trace",
        json={"token_ids": th_ids, "prompt_len": prompt_cut, "pushes": [{"layer": 1, "neuron": 0, "mode": "mul", "dose": 0.0}]},
    )
    check(r_tr_th.status_code == 200, "trace with thought span & push succeeds")
    th_toks = r_tr_th.json()["tokens"]
    tpl_pieces = [t["str"] for t in th_toks if t["is_template"]]
    thought_body = [t for t in th_toks if t["in_thought"]]
    answer_body = [t for t in th_toks if t["role"] == "answer"]
    check(
        "<bos>" in tpl_pieces and "<|turn>" in tpl_pieces and "<|channel>" in tpl_pieces and "<channel|>" in tpl_pieces,
        f"template framing specials detected (got {tpl_pieces})",
    )
    check(
        "".join(t["str"] for t in thought_body) == "plan step" and all(t["role"] == "thought" and not t["is_template"] for t in thought_body),
        f"thought body tokens exact (got {''.join(t['str'] for t in thought_body)!r})",
    )
    check(
        "".join(t["str"] for t in answer_body) == "final answer" and all(not t["in_thought"] and not t["is_template"] for t in answer_body),
        f"answer body tokens exact (got {''.join(t['str'] for t in answer_body)!r})",
    )

    # Length guard > 512 and T == 1 single-token edge case
    check(client.post("/api/pad/trace", json={"token_ids": [10] * 513}).status_code == 400, "trace > 512 returns 400")
    r_tr_one = client.post("/api/pad/trace", json={"token_ids": [rt.tokenizer.bos_token_id]})
    check(
        r_tr_one.status_code == 200
        and r_tr_one.json()["n_tokens"] == 1
        and r_tr_one.json()["tokens"][0]["decision_pos"] is None
        and r_tr_one.json()["next_prediction"]["decision_pos"] == 0,
        "T == 1 single-token trace succeeds cleanly with next_prediction at decision_pos=0",
    )

    print("5. Token inspection WITHOUT Atlas index: BOS, target alignment, phases, on-the-fly words, rank_by=write|score")
    sample_text = "Alice called Bob because she wanted to borrow his car. He said yes."
    r_tr_plain = client.post("/api/pad/trace", json={"text": sample_text, "chat": False})
    check(r_tr_plain.status_code == 200, "plain text trace succeeds")
    tr_p = r_tr_plain.json()
    tr_p_id = tr_p["trace_id"]
    T_p = tr_p["n_tokens"]

    # BOS (idx = 0)
    r_bos = client.get("/api/pad/token/0", params={"trace_id": tr_p_id})
    check(r_bos.status_code == 200 and r_bos.json()["is_bos"] is True and r_bos.json()["decision_pos"] is None,
          "GET /api/pad/token/0 returns graceful BOS metadata")

    # Regular token idx in 1..T-1
    inspect_idx = min(6, T_p - 1)
    r_tok_w = client.get(
        f"/api/pad/token/{inspect_idx}",
        params={"trace_id": tr_p_id, "top_neurons": 16, "rank_by": "write"},
    )
    check(r_tok_w.status_code == 200, f"GET /api/pad/token/{inspect_idx} (rank_by=write) -> 200")
    tw = r_tok_w.json()
    check(tw["token_idx"] == inspect_idx and tw["decision_pos"] == inspect_idx - 1 and tw["is_bos"] is False,
          "token inspection aligned to decision_pos = token_idx - 1")
    check(tw["target_token"]["id"] == tr_p["tokens"][inspect_idx]["id"], "target_token matches tokens[idx]")
    check(tw["context_token"]["id"] == tr_p["tokens"][inspect_idx - 1]["id"], "context_token matches tokens[idx-1]")
    check(tw["entropy"] > 0.1, f"token inspection entropy > 0.1 ({tw['entropy']})")
    check(len(tw["top_k"]) == 10 and len(tw["runner_tokens"]) == 2, "top_k (10) and runner_tokens (2) present")
    check(len(tw["layers"]) == N_LAYERS, f"all {N_LAYERS} layers populated")
    check({lay["trust_band"] for lay in tw["layers"]} == {"unvalidated", "ranking_only", "validated"},
          "all 3 trust bands represented")

    # Concept Phases
    phases = tw["phases"]
    check(3 <= len(phases) <= 5, f"phases count in [3, 5] (got {len(phases)})")
    check(phases[0]["start_layer"] == 1 and phases[-1]["end_layer"] == N_LAYERS, "phases span 1..N_LAYERS")
    check(all(phases[i + 1]["start_layer"] == phases[i]["end_layer"] + 1 for i in range(len(phases) - 1)),
          "phases are contiguous without gaps")
    check(
        all(
            isinstance(ph["top_word"], str)
            and isinstance(ph["alt_words"], list)
            and 0.0 <= ph["mean_ffn_share"] <= 1.0
            and isinstance(ph["summary"], str)
            and len(ph["summary"]) > 5
            for ph in phases
        ),
        "each phase has top_word, alt_words, mean_ffn_share, summary",
    )
    check(isinstance(tw["thought_summary"], str) and len(tw["thought_summary"]) > 20, "thought_summary populated")

    # On-the-fly neuron words + write_size ordering (without Atlas index!)
    nw = tw["neurons"]
    check(len(nw) == 16 and tw["rank_by"] == "write", "rank_by=write returns 16 neurons")
    check(all(nw[i]["write_size"] >= nw[i + 1]["write_size"] - 1e-6 for i in range(15)),
          "rank_by=write sorted descending by write_size")
    check(
        all(
            neu["words_source"] == "live"
            and len(neu["lens_words"]) == 5
            and len(neu["eye_words"]) == 5
            and isinstance(neu["label_check"], dict)
            for neu in nw
        ),
        "every neuron has on-the-fly 5 J++ lens_words, 5 eye_words, and label_check even without Atlas index!",
    )

    # rank_by=score
    r_tok_s = client.get(
        f"/api/pad/token/{inspect_idx}",
        params={"trace_id": tr_p_id, "top_neurons": 16, "rank_by": "score"},
    )
    check(r_tok_s.status_code == 200, "rank_by=score -> 200")
    ns = r_tok_s.json()["neurons"]
    check(len(ns) == 16 and r_tok_s.json()["rank_by"] == "score", "rank_by=score returns 16 neurons")
    check(all(ns[i]["score"] >= ns[i + 1]["score"] - 1e-6 for i in range(15)),
          "rank_by=score sorted descending by score")
    check(all(neu["write_size"] >= 0.0 and len(neu["lens_words"]) == 5 for neu in ns),
          "rank_by=score neurons also carry write_size and on-the-fly lens_words")

    # Ghost next-token prediction inspection (token_idx == T)
    r_next_tok = client.get(f"/api/pad/token/{T_p}", params={"trace_id": tr_p_id, "top_neurons": 8})
    check(r_next_tok.status_code == 200, f"GET /api/pad/token/{T_p} (next_prediction) -> 200")
    nt_d = r_next_tok.json()
    check(
        nt_d["is_next_predicted"] is True
        and nt_d["decision_pos"] == T_p - 1
        and nt_d["target_token"]["id"] == tr_p["next_prediction"]["predicted_id"]
        and nt_d["entropy"] > 0.1,
        "token_idx == T inspects next-token prediction at decision_pos = T - 1",
    )

    # Layer filtering & bounds checks
    r_lfilt = client.get(
        f"/api/pad/token/{inspect_idx}",
        params={"trace_id": tr_p_id, "top_neurons": 6, "rank_by": "write", "layer_lo": 2, "layer_hi": 4},
    )
    check(r_lfilt.status_code == 200 and all(2 <= u["layer"] <= 4 for u in r_lfilt.json()["neurons"]),
          "layer_lo/layer_hi filter respected")
    check(client.get(f"/api/pad/token/{T_p + 1}", params={"trace_id": tr_p_id}).status_code == 400,
          "token_idx > T returns 400")
    check(client.get("/api/pad/token/1", params={"trace_id": "missing"}).status_code == 404,
          "unknown trace_id returns 404")

    print("6. Contrast ('Why A over B?') Direct Logit Attribution & exact antisymmetry")
    chosen_a = tw["target_token"]["id"]
    alt_b = tw["runner_tokens"][0]["id"]
    r_cab = client.get(
        f"/api/pad/contrast/{inspect_idx}",
        params={"trace_id": tr_p_id, "alt_id": alt_b},
    )
    check(r_cab.status_code == 200, f"GET /api/pad/contrast/{inspect_idx} -> 200")
    cab = r_cab.json()
    check(cab["token_idx"] == inspect_idx and cab["decision_pos"] == inspect_idx - 1, "contrast aligned to decision_pos")
    check(cab["chosen"]["id"] == chosen_a and cab["alt"]["id"] == alt_b, "contrast chosen/alt ids match")
    check(len(cab["layers"]) == N_LAYERS, f"contrast returns all {N_LAYERS} layer splits")
    check(
        all(approx(lay["attn_delta"] + lay["ffn_delta"], lay["total_delta"], 1e-4) for lay in cab["layers"]),
        "total_delta == attn_delta + ffn_delta on every layer",
    )
    check(
        approx(cab["layers"][-1]["cum_jpp_logit_diff"], cab["logit_gap"], 2e-3),
        "final layer cum_jpp_logit_diff matches logit_gap",
    )
    check(len(cab["pro_chosen"]) > 0 and len(cab["pro_alt"]) > 0, "pro_chosen and pro_alt neurons populated")
    check(all(u["logit_push"] > 0 and len(u["lens_words"]) > 0 for u in cab["pro_chosen"]),
          "pro_chosen neurons have positive logit_push and readable lens_words")
    check(all(u["logit_push"] < 0 and len(u["lens_words"]) > 0 for u in cab["pro_alt"]),
          "pro_alt neurons have negative logit_push and readable lens_words")
    check(isinstance(cab["summary"], str) and len(cab["summary"]) > 20, "contrast summary populated")

    # Exact antisymmetry: compare (B, A) against (A, B)
    r_cba = client.get(
        f"/api/pad/contrast/{inspect_idx}",
        params={"trace_id": tr_p_id, "chosen_id": alt_b, "alt_id": chosen_a},
    )
    check(r_cba.status_code == 200, "swapped contrast (B vs A) -> 200")
    cba = r_cba.json()
    check(approx(cab["logit_gap"], -cba["logit_gap"], 1e-4),
          f"exact antisymmetry: logit_gap(A,B)={cab['logit_gap']} == -logit_gap(B,A)={-cba['logit_gap']}")
    check(approx(cab["raw_logit_gap"], -cba["raw_logit_gap"], 1e-4), "raw_logit_gap strictly antisymmetric")
    check(approx(cab["attn_total"], -cba["attn_total"], 1e-4) and approx(cab["ffn_total"], -cba["ffn_total"], 1e-4),
          "attn_total & ffn_total strictly antisymmetric")
    layer_anti = all(
        approx(la["attn_delta"], -lb["attn_delta"], 1e-4)
        and approx(la["ffn_delta"], -lb["ffn_delta"], 1e-4)
        and approx(la["total_delta"], -lb["total_delta"], 1e-4)
        and approx(la["cum_jpp_logit_diff"], -lb["cum_jpp_logit_diff"], 1e-4)
        for la, lb in zip(cab["layers"], cba["layers"])
    )
    check(layer_anti, "every layer's attn_delta, ffn_delta, total_delta, cum_jpp_logit_diff strictly antisymmetric")
    neuron_anti = (
        len(cab["pro_chosen"]) == len(cba["pro_alt"])
        and all(
            a["layer"] == b["layer"] and a["n"] == b["n"] and approx(a["logit_push"], -b["logit_push"], 1e-4)
            for a, b in zip(cab["pro_chosen"], cba["pro_alt"])
        )
    )
    check(neuron_anti, "pro_chosen(A,B) == negated pro_alt(B,A) neuron-for-neuron")

    # Contrast works at token_idx == T and refuses token_idx == 0
    check(client.get(f"/api/pad/contrast/{T_p}", params={"trace_id": tr_p_id}).status_code == 200,
          "contrast works for next_prediction (token_idx == T) with default runner-up")
    check(client.get("/api/pad/contrast/0", params={"trace_id": tr_p_id}).status_code == 400,
          "contrast refuses token_idx == 0 with 400")

    print("7. Atlas index + field-notes enrichment, neuron_trace, and aligned attention")
    out_idx = index_dir()
    ab.build_stats(rt, out_idx, [th_ids, rt.tokenize_prompt(sample_text)], "pad-stand-in-check")
    ab.build_lens(rt, out_idx, layers=list(range(N_LAYERS)))
    asyncio.run(fn.write_note("neuron", 3, 5, "pad-test-pole", "verified by check_pad", "reader"))

    r_tr_idx = client.post("/api/pad/trace", json={"text": sample_text, "chat": False})
    check(r_tr_idx.status_code == 200, "re-trace after Atlas index build succeeds")
    tr_i_id = r_tr_idx.json()["trace_id"]
    check(client.get("/api/pad/status").json()["has_atlas_index"] is True, "status.has_atlas_index True after build")

    r_tok_idx = client.get(f"/api/pad/token/{inspect_idx}", params={"trace_id": tr_i_id, "top_neurons": 10})
    ti_d = r_tok_idx.json()
    check(ti_d["scale_source"] == "act_scale", "scale_source switches to act_scale when index built")
    check(all(u["words_source"] == "atlas" and len(u["lens_words"]) > 0 for u in ti_d["neurons"]),
          "neurons switch seamlessly to words_source='atlas' when lens.npz present")

    # Neuron trace alignment & field notes
    r_nt = client.get("/api/pad/neuron_trace", params={"trace_id": tr_i_id, "layer": 3, "n": 5})
    check(r_nt.status_code == 200, "GET /api/pad/neuron_trace -> 200")
    ntd = r_nt.json()
    check(ntd["name"] == "pad-test-pole", "neuron_trace picks up field note name")
    check(len(ntd["acts"]) == T_p and len(ntd["decision_acts"]) == T_p and ntd["decision_acts"][0] is None,
          "neuron_trace returns both raw and decision-aligned series")

    top_u = ti_d["neurons"][0]
    ntd_u = client.get("/api/pad/neuron_trace", params={"trace_id": tr_i_id, "layer": top_u["layer"], "n": top_u["n"]}).json()
    check(
        approx(ntd_u["decision_acts"][inspect_idx], top_u["act"], 1e-3)
        and approx(ntd_u["acts"][inspect_idx - 1], top_u["act"], 1e-3),
        "neuron_trace decision_acts[idx] == acts[idx-1] == token/{idx} neuron act",
    )
    check(
        approx(ntd_u["decision_scores"][inspect_idx], top_u["signed_score"], 1e-3),
        "neuron_trace decision_scores[idx] matches token/{idx} signed_score",
    )
    check(client.get("/api/pad/neuron_trace", params={"trace_id": tr_i_id, "layer": 99, "n": 0}).status_code == 400,
          "neuron_trace invalid layer -> 400")

    # Aligned attention (token_idx == T -> decision_pos == T - 1)
    r_att_s = client.get(f"/api/pad/attention/{T_p}", params={"trace_id": tr_i_id, "layer": 0})
    check(r_att_s.status_code == 200, "GET /api/pad/attention/{T} (sliding L0) -> 200")
    att_s = r_att_s.json()
    check(att_s["token_idx"] == T_p and att_s["decision_pos"] == T_p - 1 and att_s["is_global"] is False,
          "attention cleanly aligned to decision_pos = token_idx - 1")
    check(len(att_s["mean_weights"]) == T_p and approx(sum(att_s["mean_weights"]), 1.0, 1e-2),
          "sliding attention mean_weights sum to 1.0")
    if T_p - 1 >= WINDOW:
        check(all(w == 0.0 for w in att_s["mean_weights"][: (T_p - 1) - WINDOW + 1]),
              "sliding window zeros weights outside window")
    check(len(att_s["top_heads"]) == 4, "all 4 heads returned on stand-in")

    r_att_g = client.get(f"/api/pad/attention/{inspect_idx}", params={"trace_id": tr_i_id, "layer": N_LAYERS - 1})
    check(r_att_g.status_code == 200 and r_att_g.json()["is_global"] is True, "global attention layer returns is_global=True")
    check(len(r_att_g.json()["mean_weights"]) == inspect_idx and approx(sum(r_att_g.json()["mean_weights"]), 1.0, 1e-2),
          "global attention aligned to decision_pos = inspect_idx - 1 and sums to 1.0")
    check(client.get("/api/pad/attention/0", params={"trace_id": tr_i_id, "layer": 0}).status_code == 400,
          "attention refuses token_idx == 0 with 400")
    check(client.get(f"/api/pad/attention/{inspect_idx}", params={"trace_id": tr_i_id, "layer": 99}).status_code == 400,
          "attention refuses invalid layer with 400")

    print("8. Free-run (unbounded=True) generation & truncate_tail=True trace")
    # 8a. Bounded meta echoes unbounded=False and effective_max_tokens == max_new_tokens
    check(meta.get("unbounded") is False and meta.get("effective_max_tokens") == 6,
          "bounded generate meta reports unbounded=False and effective_max_tokens=6")

    # 8b. Unbounded streaming runs past default 48 tokens even when max_new_tokens=8, and stops cleanly on client abort
    unb_meta = None
    unb_toks: List[Dict[str, Any]] = []
    with client.stream(
        "POST",
        "/api/pad/generate",
        json={
            "prompt": "Who are you?",
            "chat": True,
            "max_new_tokens": 8,
            "unbounded": True,
            "temperature": 0.0,
            "stop_at_end_of_turn": False,
            "stream": True,
        },
    ) as resp:
        check(resp.status_code == 200, f"unbounded stream -> 200 (got {resp.status_code})")
        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            ev = json.loads(raw_line)
            if ev["type"] == "meta":
                unb_meta = ev
            elif ev["type"] == "token":
                unb_toks.append(ev)
                if len(unb_toks) >= 56:
                    break
    check(
        unb_meta is not None
        and unb_meta.get("unbounded") is True
        and unb_meta.get("effective_max_tokens") == pad_routes.MAX_GENERATE_SEQ - unb_meta["n_prompt"],
        f"unbounded stream meta reports unbounded=True and effective_max_tokens=2048-P (got {unb_meta})",
    )
    check(len(unb_toks) >= 56 and all(t["entropy"] > 0.1 for t in unb_toks),
          f"unbounded generation runs continuously past default 48 tokens (got {len(unb_toks)})")

    # 8b-ii. Direct cancel-event termination in unbounded mode stops cleanly with stop_reason='cancelled'
    import threading

    cancel_ev = threading.Event()
    cancel_events: List[Dict[str, Any]] = []
    cancel_req = pad_routes.PadGenerateRequest(
        prompt="Who are you?",
        chat=True,
        max_new_tokens=8,
        unbounded=True,
        stop_at_end_of_turn=False,
        stream=True,
    )
    cancel_bundle = pad_routes._helper_bundle(rt, vault)
    cancel_prep = pad_routes._prepare_generate(cancel_bundle, cancel_req)

    def _emit_and_cancel(ev: Dict[str, Any]) -> None:
        cancel_events.append(ev)
        if ev.get("type") == "token" and ev.get("index", 0) >= 59:
            cancel_ev.set()

    pad_routes._run_generate_sync(cancel_bundle, cancel_req, cancel_prep, _emit_and_cancel, cancel_ev)
    cancel_done = next((e for e in cancel_events if e["type"] == "done"), None)
    cancel_meta = next((e for e in cancel_events if e["type"] == "meta"), None)
    check(
        cancel_meta is not None
        and cancel_meta["unbounded"] is True
        and cancel_done is not None
        and cancel_done["stop_reason"] == "cancelled"
        and cancel_done["n_generated"] == 60,
        f"unbounded cancel stops cleanly at 60 tokens with stop_reason='cancelled' (got {cancel_done})",
    )

    # 8c. Unbounded generation stops naturally on stop token (<eos>/<turn|>)
    eos_id = int(rt.tokenizer.eos_token_id)
    r_unb_stop = client.post(
        "/api/pad/generate",
        json={
            "prompt": "Who are you?",
            "chat": True,
            "max_new_tokens": 5,
            "unbounded": True,
            "logit_bias": {str(eos_id): 20.0},
            "stop_at_end_of_turn": True,
            "stream": False,
        },
    )
    check(r_unb_stop.status_code == 200, "unbounded stop-token generation -> 200")
    us_d = r_unb_stop.json()
    check(
        us_d["meta"]["unbounded"] is True
        and us_d["meta"]["effective_max_tokens"] == pad_routes.MAX_GENERATE_SEQ - us_d["meta"]["n_prompt"]
        and us_d["done"]["stop_reason"] == "stop_token"
        and us_d["done"]["n_generated"] == 1
        and us_d["tokens"][0]["is_stop"] is True,
        "unbounded generation halts cleanly on stop token with stop_reason='stop_token'",
    )

    # 8d. High max_new_tokens (up to 2048) accepted, >2048 refused, and exact ceiling prefix handled cleanly
    r_high_max = client.post(
        "/api/pad/generate",
        json={
            "prompt": "Who are you?",
            "chat": True,
            "max_new_tokens": 600,
            "unbounded": False,
            "logit_bias": {str(eos_id): 20.0},
            "stream": False,
        },
    )
    check(r_high_max.status_code == 200 and r_high_max.json()["meta"]["effective_max_tokens"] == 600,
          "max_new_tokens=600 (>512, <=2048) accepted")
    check(client.post("/api/pad/generate", json={"prompt": "hi", "max_new_tokens": 2049, "stream": False}).status_code == 422,
          "max_new_tokens=2049 refused with 422")
    r_ceil = client.post(
        "/api/pad/generate",
        json={"prefix_token_ids": [10] * pad_routes.MAX_GENERATE_SEQ, "unbounded": True, "stream": False},
    )
    check(
        r_ceil.status_code == 200
        and r_ceil.json()["meta"]["unbounded"] is True
        and r_ceil.json()["meta"]["effective_max_tokens"] == 0
        and r_ceil.json()["done"]["n_generated"] == 0,
        "unbounded generation at MAX_GENERATE_SEQ ceiling returns effective_max_tokens=0 cleanly",
    )

    # 8e. POST /api/pad/trace with truncate_tail=True
    long_ids = [int(rt.tokenizer.bos_token_id)] + [10 + (i % 40) for i in range(549)]  # 550 tokens
    check(client.post("/api/pad/trace", json={"token_ids": long_ids, "prompt_len": 60}).status_code == 400,
          "trace > 512 with default truncate_tail=False still returns 400")
    r_trunc = client.post(
        "/api/pad/trace",
        json={"token_ids": long_ids, "prompt_len": 60, "truncate_tail": True},
    )
    check(r_trunc.status_code == 200, f"POST /api/pad/trace (truncate_tail=True, 550 tokens) -> 200 (got {r_trunc.status_code})")
    tr_t = r_trunc.json()
    expected_offset = len(long_ids) - pad_routes.MAX_TRACE_TOKENS
    check(
        tr_t["n_tokens"] == pad_routes.MAX_TRACE_TOKENS
        and tr_t["truncated"] is True
        and tr_t["traced_offset"] == expected_offset
        and tr_t["prompt_len"] == 60 - expected_offset,
        f"truncate_tail slices trailing 512 tokens and adjusts prompt_len cleanly (got truncated={tr_t.get('truncated')}, "
        f"offset={tr_t.get('traced_offset')}, prompt_len={tr_t.get('prompt_len')})",
    )
    check([t["id"] for t in tr_t["tokens"]] == long_ids[expected_offset:],
          "truncate_tail preserves exact trailing 512 token IDs")
    check(
        client.get(f"/api/pad/token/{pad_routes.MAX_TRACE_TOKENS}", params={"trace_id": tr_t["trace_id"]}).status_code == 200
        and client.get(f"/api/pad/contrast/{pad_routes.MAX_TRACE_TOKENS - 1}", params={"trace_id": tr_t["trace_id"]}).status_code == 200,
        "token and contrast inspection work cleanly on tail-truncated trace",
    )

    # prompt_len smaller than offset clamps cleanly to 0; short sequence with truncate_tail=True is not truncated
    r_trunc_clamped = client.post(
        "/api/pad/trace",
        json={"token_ids": long_ids, "prompt_len": 20, "truncate_tail": True},
    )
    check(
        r_trunc_clamped.status_code == 200
        and r_trunc_clamped.json()["truncated"] is True
        and r_trunc_clamped.json()["prompt_len"] == 0,
        "truncate_tail clamps prompt_len to 0 when prompt falls completely before traced_offset",
    )
    r_short_trunc = client.post(
        "/api/pad/trace",
        json={"token_ids": long_ids[:16], "prompt_len": 6, "truncate_tail": True},
    )
    check(
        r_short_trunc.status_code == 200
        and r_short_trunc.json()["truncated"] is False
        and r_short_trunc.json()["traced_offset"] == 0
        and r_short_trunc.json()["n_tokens"] == 16
        and r_short_trunc.json()["prompt_len"] == 6,
        "truncate_tail=True on <= 512 tokens reports truncated=False and traced_offset=0",
    )

    print("9. Scientist Levelling tools via scientist_tools.call (1-based page layers)")

    async def check_scientist_level_tools() -> None:
        api = sc.InProcessApi(app)
        try:
            # Verify all 5 tools are registered in TOOLS and openai_tools()
            tool_names = [t["name"] for t in st_tools.TOOLS]
            for expected_name in ("level_status", "level_briefs", "level_estimate", "level_compare", "level_book"):
                check(expected_name in tool_names, f"scientist_tools.TOOLS registers {expected_name}")

            # 9a. level_status
            ls = await st_tools.call("level_status", {}, api)
            check(
                ls["runtime_ready"] is True
                and ls["is_base"] is True
                and ls["active_vault_edits"] == 0
                and ls["n_layers"] == N_LAYERS
                and ls["d_ff"] == FFN,
                f"level_status returns clean stand-in readiness & dims ({ls.get('n_layers')}, {ls.get('d_ff')})",
            )

            # 9b. level_briefs
            lb_res = await st_tools.call("level_briefs", {}, api)
            check(
                lb_res["count"] == 4
                and {b["name"] for b in lb_res["briefs"]} == {"pronoun_pull", "spider_legs_bleed", "canary_null", "enumeration_loop"},
                "level_briefs returns all 4 public starter briefs",
            )

            # 9c. level_estimate (1-based layer -> 0-based wire; layer 0 refused!)
            est_res = await st_tools.call(
                "level_estimate",
                {
                    "op": "silence",
                    "linear": "down_proj",
                    "layer": 3,
                    "neurons": [0, 1],
                    "controls_family": "other_sites",
                    "controls_count": 2,
                    "include_paired": True,
                    "max_new": 10,
                },
                api,
            )
            check(
                est_res["total_forwards"] > 0
                and est_res["total_seconds"] > 0
                and est_res["paired"] is not None
                and est_res["edit"]["layer"] == 3
                and est_res["edit"]["cited"] == ["L3 N0", "L3 N1"],
                f"level_estimate quotes written+paired in page layers ({est_res.get('edit')})",
            )
            est_l0_refused = False
            try:
                await st_tools.call("level_estimate", {"layer": 0, "neurons": [0]}, api)
            except st_tools.ToolError as exc:
                est_l0_refused = "count from 1" in str(exc)
            check(est_l0_refused, "level_estimate refuses layer=0 (1-based page layers enforced)")

            # 9d. level_compare (runs live non-destructive audition; verifies 1-based -> 0-based wire conversion!)
            cmp_res = await st_tools.call(
                "level_compare",
                {
                    "op": "silence",
                    "linear": "down_proj",
                    "layer": 3,
                    "neurons": [0, 1],
                    "question": "Why does the moon show phases?",
                    "answer": "Because of sunlight.",
                    "controls_family": "other_sites",
                    "controls_count": 2,
                    "include_paired": True,
                    "max_new": 8,
                },
                api,
            )
            check(
                cmp_res["status"] == "ok"
                and cmp_res["base_after"] is True
                and cmp_res["edit"]["layer"] == 3
                and cmp_res["edit"]["page_layer"] == 3
                and cmp_res["edit"]["cited"] == ["L3 N0", "L3 N1"]
                and cmp_res["edit"]["linears"] == ["layers.2.mlp.down_proj"],
                f"level_compare converts page layer 3 -> wire layer 2 and cites L3 N0/N1 ({cmp_res.get('edit')})",
            )
            check(
                cmp_res["voices"] is not None
                and len(cmp_res["voices"]["controls"]) == 2
                and cmp_res["paired"] is not None
                and "small" in cmp_res["paired"]["classes"]
                and "large" in cmp_res["paired"]["classes"]
                and cmp_res["book"]["written_seq"] == 0
                and cmp_res["book"]["paired_seq"] == 1,
                f"level_compare returns voices, paired small/large, and book seqs 0 & 1 ({cmp_res.get('book')})",
            )
            cmp_l0_refused = False
            try:
                await st_tools.call("level_compare", {"layer": 0, "neurons": [0], "question": "Hi"}, api)
            except st_tools.ToolError as exc:
                cmp_l0_refused = "count from 1" in str(exc)
            check(cmp_l0_refused, "level_compare refuses layer=0 (1-based page layers enforced)")

            # 9e. level_book (list & single seq replay, plus recorded 31B book replay)
            bk_list = await st_tools.call("level_book", {"book": "live", "tail": 15}, api)
            check(
                bk_list["book"] == "live"
                and bk_list["verify"]["ok"] is True
                and len(bk_list["entries"]) == 2,
                f"level_book list returns 2 verified live entries (got {len(bk_list.get('entries', []))})",
            )
            bk_seq0 = await st_tools.call("level_book", {"book": "live", "seq": 0}, api)
            check(
                bk_seq0["card"]["seq"] == 0
                and bk_seq0["card"]["voices"] is not None
                and bk_seq0["plan"]["edit"]["terms"][0]["layer"] == 3,
                f"level_book seq=0 replays three-voice card and converts plan term layer to 1-based (got {bk_seq0.get('plan', {}).get('edit')})",
            )
            if any(b["id"] == "verify_claim" for b in ls["books"]):
                bk_rec = await st_tools.call("level_book", {"book": "verify_claim", "seq": 10}, api)
                check(
                    bk_rec["recorded"] is True and bk_rec["card"]["verdict"] == "works but harms",
                    "level_book replays verified recorded 31B book entry cleanly",
                )
        finally:
            await api.close()

    asyncio.run(check_scientist_level_tools())

    print(f"\ncheck_pad: {PASSED} passed, {FAILED} failed")
    if FAILURES:
        print("Failures:", FAILURES)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
