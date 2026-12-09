#!/usr/bin/env python3
"""CPU verification suite for Lens-Free Direct Logit Attribution (`scripts/check_dla.py`).

Tests on `scripts/atlas_stand_in.py` (6-layer Gemma 4 CPU stand-in, zero GPU required):
1. `backend.dla.compute_dla`:
   - `lens_free: true`, dynamic 6-layer shape, 0-based & 1-based layer indices
   - auto-foil defaults (#2 when target is #1, #1 when target is not #1) and auto-target (#1)
   - exact antisymmetry: `dla(A, B) == -dla(B, A)` across totals, every layer, and pro-target/pro-foil neurons
   - exact additive reconstruction: `embed_contrib + attn_total + ffn_total == raw_logit_gap` and `cum_margin[-1] == raw_logit_gap`
   - exact per-layer neuron attribution sum matching `ffn_delta` and monotonicity of `top_pro_target` / `top_pro_foil`
   - strict J++ independence (corrupting `runtime.jpp_lenses` changes nothing)
   - field-notes `name` / `label` propagation and plain-English refusals (blank prompt, identical tokens, multi-piece word)
2. `POST /api/instrument/dla`:
   - HTTP 200 valid attribution, HTTP 400 on bad words / identical target & foil
   - HTTP 403 refusal on foreign `Origin` header (`local_pages_only` / `LocalOnly`)
   - HTTP antisymmetry check
3. Scientist tool `direct_logit_attribution` (`backend/scientist_tools.py`):
   - schema registration in `TOOLS` and `openai_tools()`
   - live invocation returning `lens_free: true`, 1-based page layers (`1..6`), and `L<layer> N<n>` neuron citations

Run:
    /home/eric/bin/ai/theodolite2/.venv/bin/python -I scripts/check_dla.py
"""
from __future__ import annotations

import asyncio
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT_DIR = Path(__file__).resolve().parent.parent
for p in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import torch

torch.set_num_threads(1)

from fastapi.testclient import TestClient  # noqa: E402

from atlas_stand_in import bind_server, stand_in, use_stand_in_atlas  # noqa: E402
from backend import atlas_ops as ao  # noqa: E402
from backend import dla  # noqa: E402
from backend import scientist_tools as st  # noqa: E402
from backend.causal_check import language_model  # noqa: E402

PASSED = 0
FAILED = 0


def check(cond: bool, msg: str) -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
    else:
        FAILED += 1
        print(f"  [FAIL] {msg}", flush=True)


def approx(a: float, b: float, tol: float = 1e-3) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol


def _pick_distinct_single_tokens(tok: Any, k: int = 3) -> List[Tuple[int, str]]:
    """Find `k` ordinary single-piece ASCII tokens in the stand-in tokenizer."""
    picked: List[Tuple[int, str]] = []
    seen: set = set()
    for cand in ("the", "is", "in", "of", "and", "to", "a", "for", "was", "she", "he", "cat", "dog"):
        for form in (f" {cand}", cand):
            ids = tok.encode(form, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in seen:
                seen.add(ids[0])
                picked.append((int(ids[0]), tok.decode([ids[0]], clean_up_tokenization_spaces=False)))
                break
        if len(picked) >= k:
            break
    if len(picked) < k:
        for tid in range(20, len(tok)):
            if tid in seen:
                continue
            s = tok.decode([tid], clean_up_tokenization_spaces=False)
            if s.strip() and len(tok.encode(s, add_special_tokens=False)) == 1:
                seen.add(tid)
                picked.append((tid, s))
                if len(picked) >= k:
                    break
    return picked


class _TestClientApi:
    """Minimal async API adapter around FastAPI `TestClient` for `scientist_tools.call`."""

    def __init__(self, client: TestClient) -> None:
        self.client = client

    async def get(self, path: str, **query: Any) -> Any:
        r = self.client.get(path, params={k: v for k, v in query.items() if v is not None})
        if r.status_code >= 400:
            raise st.ToolError(r.json().get("detail", r.text))
        return r.json()

    async def post(self, path: str, body: Dict[str, Any]) -> Any:
        r = self.client.post(path, json=body)
        if r.status_code >= 400:
            raise st.ToolError(r.json().get("detail", r.text))
        return r.json()


def run_all(tmp: Path) -> None:
    os.environ["THEODOLITE_ATLAS_DIR"] = str(tmp / "atlas")
    os.environ["THEODOLITE_FIELD_NOTES"] = str(tmp / "field_notes.json")
    os.environ["THEODOLITE_CENSUS_DIR"] = str(tmp / "census")
    use_stand_in_atlas()

    rt, vault = stand_in()
    tok = rt.tokenizer
    prompt = "Alice called Bob because"

    print("Section 1: backend.dla.compute_dla exactness, antisymmetry, and lens-freedom", flush=True)

    # 1a. Auto target (#1) and auto foil (#2)
    res_auto = dla.compute_dla(rt, prompt, target_word=None, foil_word=None, chat=True, top_neurons=8)
    check(res_auto["lens_free"] is True, "compute_dla sets lens_free=True")
    check(res_auto["n_layers"] == 6 and len(res_auto["layers"]) == 6, f"dynamic 6 layers (got {len(res_auto['layers'])})")
    check(
        [lay["layer"] for lay in res_auto["layers"]] == [0, 1, 2, 3, 4, 5]
        and [lay["layer_1based"] for lay in res_auto["layers"]] == [1, 2, 3, 4, 5, 6],
        "layers report both 0-based `layer` and 1-based `layer_1based`",
    )
    check(res_auto["layers"][-1]["is_global"] is True and res_auto["layers"][0]["is_global"] is False,
          "stand-in global attention flag matches layer 6 full / layer 1 sliding")
    top_next = res_auto["top_next_tokens"]
    check(len(top_next) >= 2, "top_next_tokens returns competing candidates")
    check(res_auto["target"]["id"] == top_next[0]["id"] and res_auto["foil"]["id"] == top_next[1]["id"],
          "omitting target & foil defaults to #1 vs #2 next token")
    check(res_auto["final_logit_gap"] >= 0.0, f"#1 vs #2 final_logit_gap >= 0 (got {res_auto['final_logit_gap']})")
    check(0.0 < res_auto["target_prob"] <= 1.0 and 0.0 < res_auto["foil_prob"] <= 1.0,
          "target_prob and foil_prob are valid probabilities")
    check(isinstance(res_auto["summary"], str) and "lens-free" in res_auto["summary"].lower(),
          "plain-English summary describes lens-free attribution")

    # 1b. Target != #1 with foil_word=None -> foil defaults to #1!
    non_top1_id = top_next[2]["id"] if len(top_next) > 2 else top_next[1]["id"]
    res_non1 = dla.compute_dla(rt, prompt, target_word=non_top1_id, foil_word=None, chat=True)
    check(res_non1["target"]["id"] == non_top1_id and res_non1["foil"]["id"] == top_next[0]["id"],
          "when target is not #1 and foil is omitted, foil defaults to #1 competing token")
    check(res_non1["final_logit_gap"] <= 0.0,
          f"non-#1 vs #1 final_logit_gap <= 0 (got {res_non1['final_logit_gap']})")

    # 1c. Exact additive reconstruction: embed_contrib + attn_total + ffn_total == raw_logit_gap
    recon_sum = res_auto["embed_contrib"] + res_auto["attn_total"] + res_auto["ffn_total"]
    check(approx(recon_sum, res_auto["raw_logit_gap"], tol=5e-4),
          f"embed + attn_total + ffn_total ({recon_sum:.6f}) == raw_logit_gap ({res_auto['raw_logit_gap']:.6f})")
    check(res_auto["reconstruction_error"] < 5e-4,
          f"reconstruction_error < 5e-4 (got {res_auto['reconstruction_error']})")
    check(approx(res_auto["layers"][-1]["cum_margin"], res_auto["raw_logit_gap"], tol=5e-4),
          f"final layer cum_margin ({res_auto['layers'][-1]['cum_margin']:.6f}) == raw_logit_gap ({res_auto['raw_logit_gap']:.6f})")
    sum_attn = sum(lay["attn_delta"] for lay in res_auto["layers"])
    sum_ffn = sum(lay["ffn_delta"] for lay in res_auto["layers"])
    check(approx(sum_attn, res_auto["attn_total"], tol=1e-4) and approx(sum_ffn, res_auto["ffn_total"], tol=1e-4),
          "per-layer attn_delta and ffn_delta sum exactly to attn_total and ffn_total")
    check(all(approx(lay["attn_delta"] + lay["ffn_delta"], lay["total_delta"], tol=1e-4) for lay in res_auto["layers"]),
          "each layer's total_delta == attn_delta + ffn_delta")

    # 1d. Exact antisymmetry: dla(A, B) == -dla(B, A)
    toks = _pick_distinct_single_tokens(tok, 2)
    word_a, word_b = toks[0][1], toks[1][1]
    res_ab = dla.compute_dla(rt, prompt, word_a, word_b, chat=False, top_neurons=10)
    res_ba = dla.compute_dla(rt, prompt, word_b, word_a, chat=False, top_neurons=10)

    check(approx(res_ab["final_logit_gap"], -res_ba["final_logit_gap"], tol=1e-4),
          f"antisymmetry final_logit_gap: {res_ab['final_logit_gap']} vs {-res_ba['final_logit_gap']}")
    check(approx(res_ab["raw_logit_gap"], -res_ba["raw_logit_gap"], tol=1e-4),
          f"antisymmetry raw_logit_gap: {res_ab['raw_logit_gap']} vs {-res_ba['raw_logit_gap']}")
    check(approx(res_ab["embed_contrib"], -res_ba["embed_contrib"], tol=1e-4),
          "antisymmetry embed_contrib")
    check(approx(res_ab["attn_total"], -res_ba["attn_total"], tol=1e-4),
          "antisymmetry attn_total")
    check(approx(res_ab["ffn_total"], -res_ba["ffn_total"], tol=1e-4),
          "antisymmetry ffn_total")
    layers_anti = all(
        approx(la["attn_delta"], -lb["attn_delta"], tol=1e-4)
        and approx(la["ffn_delta"], -lb["ffn_delta"], tol=1e-4)
        and approx(la["total_delta"], -lb["total_delta"], tol=1e-4)
        and approx(la["cum_margin"], -lb["cum_margin"], tol=1e-4)
        for la, lb in zip(res_ab["layers"], res_ba["layers"])
    )
    check(layers_anti, "antisymmetry holds across every layer's attn_delta, ffn_delta, total_delta, cum_margin")

    pro_t_ab = [(n["layer"], n["n"], n["logit_delta"]) for n in res_ab["top_pro_target"]]
    pro_f_ba = [(n["layer"], n["n"], -n["logit_delta"]) for n in res_ba["top_pro_foil"]]
    pro_f_ab = [(n["layer"], n["n"], n["logit_delta"]) for n in res_ab["top_pro_foil"]]
    pro_t_ba = [(n["layer"], n["n"], -n["logit_delta"]) for n in res_ba["top_pro_target"]]
    check(
        len(pro_t_ab) > 0 and len(pro_t_ab) == len(pro_f_ba)
        and all(a[0] == b[0] and a[1] == b[1] and approx(a[2], b[2], tol=1e-4) for a, b in zip(pro_t_ab, pro_f_ba)),
        "antisymmetry: top_pro_target(A, B) mirrors top_pro_foil(B, A)",
    )
    check(
        len(pro_f_ab) > 0 and len(pro_f_ab) == len(pro_t_ba)
        and all(a[0] == b[0] and a[1] == b[1] and approx(a[2], b[2], tol=1e-4) for a, b in zip(pro_f_ab, pro_t_ba)),
        "antisymmetry: top_pro_foil(A, B) mirrors top_pro_target(B, A)",
    )

    # 1e. Top neuron ordering, signs, and exact per-layer neuron sum == ffn_delta
    check(all(n["logit_delta"] > 0 for n in res_ab["top_pro_target"]), "top_pro_target deltas strictly > 0")
    check(all(n["logit_delta"] < 0 for n in res_ab["top_pro_foil"]), "top_pro_foil deltas strictly < 0")
    t_deltas = [n["logit_delta"] for n in res_ab["top_pro_target"]]
    f_deltas = [n["logit_delta"] for n in res_ab["top_pro_foil"]]
    check(t_deltas == sorted(t_deltas, reverse=True), "top_pro_target sorted descending")
    check(f_deltas == sorted(f_deltas), "top_pro_foil sorted ascending (most negative first)")
    # Verify every layer's exact sum over ALL d_ff neurons matches ffn_delta (proving zero missing norm/scalar terms)
    lm = language_model(rt.hf_model)
    w = ao.Weights(lm, rt)
    ids_ab = rt.tokenize_prompt(rt.compose_prompt(prompt, chat=False))
    x_ab = torch.tensor([ids_ab], dtype=torch.long)
    acts_ref: Dict[int, torch.Tensor] = {}
    rms_ref: Dict[int, float] = {}
    post_ref: Dict[int, torch.Tensor] = {}
    hooks_ref = []
    try:
        for li, lay_m in enumerate(lm.layers):
            eps_p = float(getattr(lay_m.post_feedforward_layernorm, "eps", 1e-6))
            hooks_ref.append(lay_m.mlp.down_proj.register_forward_pre_hook(
                lambda _m, args, li=li: acts_ref.__setitem__(li, args[0][0, -1].detach().float())
            ))
            hooks_ref.append(lay_m.post_feedforward_layernorm.register_forward_pre_hook(
                lambda _m, args, li=li, ep=eps_p: rms_ref.__setitem__(li, float(torch.sqrt(args[0][0, -1].detach().float().pow(2).mean() + ep).item()))
            ))
            hooks_ref.append(lay_m.register_forward_hook(
                lambda _m, _a, out, li=li: post_ref.__setitem__(li, (out[0] if isinstance(out, tuple) else out)[0, -1].detach().float())
            ))
        with torch.no_grad():
            lm(input_ids=x_ab, use_cache=False)
    finally:
        for h in hooks_ref:
            h.remove()
    h_f = post_ref[w.n_layers - 1]
    rms_f = float(torch.sqrt(h_f.pow(2).mean() + float(getattr(lm.norm, "eps", 1e-6))).item())
    dir_v = (rt.final_norm_weight.float() * (rt.lm_head_weight[res_ab["target"]["id"]].float() - rt.lm_head_weight[res_ab["foil"]["id"]].float())) / rms_f
    sc_list = w.scalars.tolist()
    carry_list = [1.0] * w.n_layers
    for li in range(w.n_layers - 2, -1, -1):
        carry_list[li] = carry_list[li + 1] * sc_list[li + 1]
    neuron_sums_ok = True
    for li in range(w.n_layers):
        v_eff = (w.norm(li, "post_feedforward") * dir_v) * (carry_list[li] * sc_list[li] / rms_ref[li])
        nd = acts_ref[li] * (v_eff @ w.w_down(li).float())
        if not approx(float(nd.sum().item()), res_ab["layers"][li]["ffn_delta"], tol=5e-4):
            neuron_sums_ok = False
    check(neuron_sums_ok, "summing exact neuron logit_delta across all d_ff neurons equals ffn_delta at every layer")

    # Verify that top_pro_target[0] has exact fields and positive/negative face matching act
    n0 = res_ab["top_pro_target"][0]
    check(
        {"layer", "layer_1based", "n", "face", "act", "logit_delta", "name", "label"} <= set(n0.keys())
        and n0["layer_1based"] == n0["layer"] + 1
        and (n0["face"] == "+") == (n0["act"] >= 0),
        "neuron entries include exact required schema and consistent face/act sign",
    )
    res_all_n = dla.compute_dla(rt, prompt, word_a, word_b, chat=False, top_neurons=100)
    check(len(res_all_n["top_pro_target"]) <= 100, "top_neurons cap respected")

    # 1f. Strict lens-free proof: corrupt runtime.jpp_lenses and verify identical output!
    saved_jpp = dict(rt.jpp_lenses)
    try:
        for l_idx in list(rt.jpp_lenses.keys()):
            rt.jpp_lenses[l_idx] = torch.zeros_like(rt.jpp_lenses[l_idx])
        res_no_jpp = dla.compute_dla(rt, prompt, word_a, word_b, chat=False, top_neurons=10)
        check(
            res_no_jpp["final_logit_gap"] == res_ab["final_logit_gap"]
            and res_no_jpp["attn_total"] == res_ab["attn_total"]
            and res_no_jpp["ffn_total"] == res_ab["ffn_total"]
            and res_no_jpp["layers"] == res_ab["layers"]
            and res_no_jpp["top_pro_target"] == res_ab["top_pro_target"]
            and res_no_jpp["top_pro_foil"] == res_ab["top_pro_foil"],
            "zeroing runtime.jpp_lenses leaves compute_dla bit-identical (100% lens-free!)",
        )
    finally:
        rt.jpp_lenses = saved_jpp

    # 1g. Field-notes propagation into `name` and `label`
    key0 = f"{n0['layer']}:{n0['n']}"
    res_named = dla.compute_dla(
        rt, prompt, word_a, word_b, chat=False, top_neurons=10,
        notes_map={key0: {"name": "test contrast neuron"}},
    )
    hit0 = res_named["top_pro_target"][0]
    check(hit0["name"] == "test contrast neuron" and hit0["label"] == "test contrast neuron",
          "field notes populate neuron `name` and `label` cleanly")

    # 1h. Refusals
    def raises_val(fn_call) -> bool:
        try:
            fn_call()
            return False
        except ValueError:
            return True

    check(raises_val(lambda: dla.compute_dla(rt, "   ", word_a, word_b)), "blank prompt refused with ValueError")
    check(raises_val(lambda: dla.compute_dla(rt, prompt, word_a, word_a)), "same target & foil refused with ValueError")
    check(raises_val(lambda: dla.compute_dla(rt, prompt, "unsplit_xyz_1234567890", word_b)),
          "multi-piece target word refused cleanly with ValueError")

    print("Section 2: POST /api/instrument/dla HTTP contract & foreign-Origin 403 guard", flush=True)
    app = bind_server(rt, vault)
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    r_ok = client.post("/api/instrument/dla", json={
        "prompt": prompt,
        "target_word": word_a,
        "foil_word": word_b,
        "chat": False,
        "top_neurons": 8,
    })
    check(r_ok.status_code == 200, f"POST /api/instrument/dla -> 200 (got {r_ok.status_code}: {r_ok.text[:160]})")
    d_ok = r_ok.json()
    check(d_ok["lens_free"] is True and len(d_ok["layers"]) == 6 and len(d_ok["top_pro_target"]) > 0,
          "HTTP response includes lens_free, 6 layers, and top_pro_target")

    # Antisymmetry over HTTP
    r_swap = client.post("/api/instrument/dla", json={
        "prompt": prompt,
        "target_word": word_b,
        "foil_word": word_a,
        "chat": False,
        "top_neurons": 8,
    })
    check(r_swap.status_code == 200 and approx(d_ok["final_logit_gap"], -r_swap.json()["final_logit_gap"], tol=1e-4),
          "HTTP POST /api/instrument/dla preserves exact antisymmetry")

    # Integer token-ID round-trip over HTTP (covers partial UTF-8 / U+FFFD byte pieces that cannot re-encode as text)
    raw_byte_ids = [
        tid for tid in range(len(tok))
        if "\ufffd" in tok.decode([tid], clean_up_tokenization_spaces=False)
    ]
    id_a = raw_byte_ids[0] if raw_byte_ids else d_ok["target"]["id"]
    id_b = raw_byte_ids[1] if len(raw_byte_ids) > 1 else (d_ok["foil"]["id"] if d_ok["foil"]["id"] != id_a else (id_a + 1) % len(tok))
    r_id_ab = client.post("/api/instrument/dla", json={
        "prompt": prompt,
        "target_word": id_a,
        "foil_word": id_b,
        "chat": False,
        "top_neurons": 6,
    })
    r_id_ba = client.post("/api/instrument/dla", json={
        "prompt": prompt,
        "target_word": id_b,
        "foil_word": id_a,
        "chat": False,
        "top_neurons": 6,
    })
    check(
        r_id_ab.status_code == 200
        and r_id_ba.status_code == 200
        and r_id_ab.json()["target"]["id"] == id_a
        and r_id_ab.json()["foil"]["id"] == id_b
        and approx(r_id_ab.json()["final_logit_gap"], -r_id_ba.json()["final_logit_gap"], tol=1e-4),
        f"HTTP integer token-ID round-trip & swap works for non-UTF-8/byte pieces (ids {id_a}, {id_b}; codes {r_id_ab.status_code}, {r_id_ba.status_code})",
    )

    # Foreign Origin 403 refusal
    r_foreign = client.post(
        "/api/instrument/dla",
        headers={"Origin": "https://evil.example"},
        json={"prompt": prompt, "chat": False},
    )
    check(r_foreign.status_code == 403, f"foreign Origin refused with HTTP 403 (got {r_foreign.status_code})")

    # Bad requests -> 400
    r_same = client.post("/api/instrument/dla", json={"prompt": prompt, "target_word": word_a, "foil_word": word_a})
    check(r_same.status_code == 400, f"identical target/foil returns HTTP 400 (got {r_same.status_code})")
    r_multi = client.post("/api/instrument/dla", json={"prompt": prompt, "target_word": "not_one_piece_987654"})
    check(r_multi.status_code == 400, f"multi-piece target_word returns HTTP 400 (got {r_multi.status_code})")

    print("Section 3: Scientist tool `direct_logit_attribution` (1-based page layers & cite())", flush=True)
    check("direct_logit_attribution" in st.NAMES, "direct_logit_attribution registered in scientist_tools.NAMES")
    oai_names = [f["function"]["name"] for f in st.openai_tools()]
    check("direct_logit_attribution" in oai_names, "direct_logit_attribution exposed in openai_tools()")

    api = _TestClientApi(client)
    sci_res = asyncio.run(st.call("direct_logit_attribution", {
        "prompt": prompt,
        "target_word": word_a,
        "foil_word": word_b,
        "chat": False,
        "top_neurons": 6,
    }, api))
    check(sci_res["lens_free"] is True, "scientist tool returns lens_free=True")
    sci_layers = [lay["layer"] for lay in sci_res["layers"]]
    check(sci_layers == [1, 2, 3, 4, 5, 6], f"scientist tool returns 1-based page layers [1..6] (got {sci_layers})")
    cite_re = re.compile(r"^L[1-6] N\d+$")
    all_sci_neurons = sci_res["top_pro_target"] + sci_res["top_pro_foil"]
    check(
        len(all_sci_neurons) > 0
        and all(cite_re.match(n["neuron"]) and 1 <= n["layer"] <= 6 for n in all_sci_neurons),
        f"scientist tool cites neurons as L<1..6> N<n> with 1-based layers (sample: {all_sci_neurons[:2]})",
    )
    check(
        approx(sci_res["final_logit_gap"], d_ok["final_logit_gap"], tol=1e-4),
        "scientist tool final_logit_gap matches HTTP route",
    )

    # Also test auto-defaulting target & foil through Scientist tool
    sci_auto = asyncio.run(st.call("direct_logit_attribution", {"prompt": prompt, "chat": True}, api))
    check(sci_auto["lens_free"] is True and sci_auto["final_logit_gap"] >= 0.0 and len(sci_auto["layers"]) == 6,
          "scientist tool works cleanly when target_word and foil_word are omitted")


def main() -> int:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="check-dla-") as td:
        run_all(Path(td))
    elapsed = time.perf_counter() - t0
    print(f"\nDirect Logit Attribution checks complete in {elapsed:.1f} s: {PASSED} passed, {FAILED} failed [CPU stand-in].")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
