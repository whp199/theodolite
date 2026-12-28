#!/usr/bin/env python3
"""CPU-only end-to-end verification for Lower-Layer Input-Side Natural-Firing (L0–L29) Atlas wiring.

Tests (no GPU required):
1. Fresh-clone fallback (no `atlas_data/census/natural_firing/`): verifies all 30 layers L0–L29
   load from `experiments/results/lower_whole_pilot/` alone with exact aggregate totals
   (185,579 emp_q<=0.05, 175,156 margin_fdp05, 200,928 union).
2. Optional deeper `atlas_data/census/natural_firing/` enrichment (if present on disk):
   provenance + numeric-only causal audit sample metrics (never raw text).
3. Unified 60-layer `/arch`, `/census/layers`, `/census/levels`, and `/census/search`
   explicitly distinguishing `track: "natural_firing_4c"` (input-side L0–L29) vs
   `track: "push"` (output-side L30–L59).
4. Layer table pagination, substring search, regex search (and 400 on bad regex),
   `pass_emp_q05` / `pass_margin_fdp05` filters, face filters, and sorting.
5. Single-neuron inspection (including synthetic dual-face pos+neg fixture) + `/census/unit`,
   `/neuron`, and `/hover` integration.
6. Layer-aware vault-edit staleness (`el < layer` only).
7. LLM Scientist tools (`overview`, `search_lower_census`, `search_census`, `top_units`, `neuron`)
   in 1-based page layers with explicit track separation.
8. Plain 6-layer CPU stand-in compatibility (both isolated unit-test mode and `--serve` NF mode).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"

ROOT_DIR = Path(__file__).resolve().parent.parent
for p in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

TMP = Path(tempfile.mkdtemp(prefix="verify-atlas-nf-"))
os.environ["THEODOLITE_ATLAS_DIR"] = str(TMP / "atlas")
os.environ["THEODOLITE_CENSUS_DIR"] = str(TMP / "atlas" / "census" / "runs")
os.environ["THEODOLITE_FIELD_NOTES"] = str(TMP / "atlas" / "field_notes.json")
os.environ["THEODOLITE_FIELD_BOOK"] = str(TMP / "atlas" / "field_book.json")
os.environ["THEODOLITE_FIELD_PROPOSALS"] = str(TMP / "atlas" / "field_proposals.json")
os.environ["THEODOLITE_FIELD_TESTS"] = str(TMP / "atlas" / "field_tests.json")
os.environ["THEODOLITE_NF_ATLAS_DIR"] = str(TMP / "nonexistent_nf_atlas")

from fastapi.testclient import TestClient  # noqa: E402

import backend.atlas as atlas_routes  # noqa: E402
from atlas_stand_in import GEMMA4_31B_MODEL_ID, bind_server, stand_in, stand_in_60  # noqa: E402
from backend import census as cz  # noqa: E402
from backend import natural_firing_views as nfv  # noqa: E402
from backend import scientist_tools as st  # noqa: E402
from backend.label_gate import LABEL_GATE_CARD  # noqa: E402
from backend.larql_vault import PatchOperationRecord  # noqa: E402

BASE = "http://127.0.0.1:8765"
passed = 0
failures: List[str] = []


def check(ok: bool, what: str) -> None:
    global passed
    if ok:
        passed += 1
    else:
        failures.append(what)
        print(f"  FAIL  {what}")


class ClientApi:
    """Async adapter over FastAPI TestClient matching `scientist_tools.call`'s `api` protocol."""

    def __init__(self, client: TestClient) -> None:
        self.c = client

    async def get(self, path: str, **query: Any) -> Any:
        params = {k: v for k, v in query.items() if v is not None}
        r = self.c.get(path, params=params)
        if r.status_code >= 400:
            raise st.ToolError(f"{r.status_code}: {r.text[:400]}")
        return r.json()

    async def post(self, path: str, body: Any) -> Any:
        r = self.c.post(path, json=body or {})
        if r.status_code >= 400:
            raise st.ToolError(f"{r.status_code}: {r.text[:400]}")
        return r.json()


def _plant_push_run(runs_dir: Path, layer: int, model_id: str) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    run = runs_dir / f"L{layer}-break_rel.jsonl"
    rows = [
        {"layer": layer, "kind": "baseline", "neuron": -1, "prompt": "who", "dose": 0.0, "push": 0.0, "rel_push": 0.0,
         "text": "I am a helpful model.", "finish": "stop", "n_gen": 5, "token_ids": [1, 2, 3, 4, 5],
         "logprob": [-0.5] * 5, "top_ids": [], "top_lps": []},
    ]
    for n_, w_ in ((7, "ocean waves"), (9, "banana bread")):
        for d in (0.5, 0.8):
            rows.append({**rows[0], "kind": "neuron", "neuron": n_, "dose": d, "rel_push": d,
                         "text": f"{w_} and {w_} again " * 25})
    for c_ in range(4):
        for d in (0.5, 0.8):
            rows.append({**rows[0], "kind": "random", "neuron": c_, "dose": d, "rel_push": d,
                         "text": f"plain ordinary text number {c_} here " * 20})
    run.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
    cz.meta_path_of(run).write_text(
        json.dumps({
            "layer": layer,
            "model": model_id,
            "design_name": "break_rel",
            "prompts": cz.PROMPTS,
            "version": cz.CENSUS_VERSION,
            "doses_from": cz.DOSES_FROM["break_rel"],
            "p50_source": "stand-in",
        }),
        encoding="utf-8",
    )
    cz.write_units(run)
    return run


def main() -> int:
    try:
        # ----------------------------------------------------- 1. 60-layer CPU stand-in + fresh-clone fallback
        runs_dir = TMP / "atlas" / "census" / "runs"
        _plant_push_run(runs_dir, 45, GEMMA4_31B_MODEL_ID)
        atlas_routes._runs_cache.clear()
        atlas_routes._tables.clear()
        atlas_routes._census_cache.clear()
        nfv.clear_cache()

        rt60, vault60 = stand_in_60()
        app = bind_server(rt60, vault60)
        c = TestClient(app, base_url=BASE)

        arch = c.get("/api/atlas/arch").json()
        check(arch["stand_in"] is True and arch["n_layers"] == 60 and arch["d_ff"] == 21504,
              f"stand_in_60 /arch shape ({arch['n_layers']}x{arch['d_ff']})")
        check(list(arch)[-2:] == ["label_gate", "lens"] and arch["label_gate"] == LABEL_GATE_CARD,
              "/arch ends with label_gate and lens")
        check(len(arch.get("natural_firing_census") or {}) == 30 and "0" in arch["natural_firing_census"] and "29" in arch["natural_firing_census"],
              f"/arch lists all 30 L0-L29 natural_firing_census layers ({len(arch.get('natural_firing_census') or {})})")
        check("45" in arch["census"] and "0" not in arch["census"],
              "/arch keeps push census strictly separate from natural_firing_census")

        # ----------------------------------------------------- 2. /census/natural_firing/layers (fresh clone)
        nf_layers = c.get("/api/atlas/census/natural_firing/layers").json()
        check(nf_layers["available"] is True and nf_layers["track"] == "natural_firing_4c" and nf_layers["side"] == "input",
              "/census/natural_firing/layers track & side metadata")
        check(nf_layers["n_layers"] == 30 and nf_layers["has_deeper_atlas_data"] is False,
              f"fresh-clone fallback works without atlas_data/census/natural_firing (n_layers={nf_layers['n_layers']})")
        check(nf_layers["total_emp_q05"] == 185579 and nf_layers["total_margin_fdp05"] == 175156 and nf_layers["total_named_union"] == 200928,
              f"exact aggregate totals across L0-L29 ({nf_layers['total_emp_q05']}, {nf_layers['total_margin_fdp05']}, {nf_layers['total_named_union']})")
        check(nf_layers["layers"][0]["provenance"] is None and bool(nf_layers["layers"][0]["causality_audit"]),
              "L0 summary has causality_audit and graceful provenance=None without atlas_data")

        # ----------------------------------------------------- 3. Unified /census/layers & /census/levels
        all_layers = c.get("/api/atlas/census/layers").json()
        nf_in_all = [r for r in all_layers if r.get("track") == "natural_firing_4c"]
        push_in_all = [r for r in all_layers if r.get("track") == "push"]
        check(len(nf_in_all) == 30 and len(push_in_all) == 1 and push_in_all[0]["layer"] == 45,
              f"/census/layers returns both tracks cleanly ({len(nf_in_all)} NF + {len(push_in_all)} push)")
        check(all(r["side"] == "input" for r in nf_in_all) and all(r["side"] == "output" for r in push_in_all),
              "/census/layers distinguishes input-side vs output-side")
        check(len(c.get("/api/atlas/census/layers", params={"track": "natural_firing_4c"}).json()) == 30,
              "/census/layers?track=natural_firing_4c filters to NF only")
        check(len(c.get("/api/atlas/census/layers", params={"track": "push"}).json()) == 1,
              "/census/layers?track=push filters to push only")
        check(c.get("/api/atlas/census/layers", params={"track": "bogus"}).status_code == 400,
              "/census/layers rejects invalid track")

        lv = c.get("/api/atlas/census/levels").json()
        raw_lv = base64.b64decode(lv["levels"])
        check(len(lv["layers"]) == 31 and lv["tracks"]["0"] == "natural_firing_4c" and lv["tracks"]["45"] == "push"
              and len(raw_lv) == 31 * 21504,
              f"/census/levels inks all 30 NF layers + push layer ({len(lv['layers'])} layers)")

        # ----------------------------------------------------- 4. Layer table: pagination, search, regex, filters, sort
        p1 = c.get("/api/atlas/census/natural_firing/units", params={"layer": 0, "offset": 0, "limit": 25}).json()
        p2 = c.get("/api/atlas/census/natural_firing/units", params={"layer": 0, "offset": 25, "limit": 25}).json()
        check(p1["available"] and p1["total"] == 5856 and len(p1["rows"]) == 25 and p1["has_more"] is True,
              f"L0 table pagination page 1 (total={p1['total']}, rows={len(p1['rows'])})")
        check(len(p2["rows"]) == 25 and p1["rows"][0]["rank"] == 1 and p2["rows"][0]["rank"] == 26
              and set(r["key"] for r in p1["rows"]).isdisjoint(r["key"] for r in p2["rows"]),
              "L0 table pagination page 2 non-overlapping & contiguous ranks")

        q05 = c.get("/api/atlas/census/natural_firing/units", params={"layer": 0, "filter": "emp_q05", "limit": 50}).json()
        m05 = c.get("/api/atlas/census/natural_firing/units", params={"layer": 0, "filter": "margin_fdp05", "limit": 50}).json()
        only_q = c.get("/api/atlas/census/natural_firing/units",
                       params={"layer": 0, "pass_emp_q05": "true", "pass_margin_fdp05": "false", "limit": 50}).json()
        check(q05["matched"] == 5424 and all(r["pass_emp_q05"] for r in q05["rows"]),
              f"filter=emp_q05 exact count ({q05['matched']})")
        check(m05["matched"] == 5136 and all(r["pass_margin_fdp05"] for r in m05["rows"]),
              f"filter=margin_fdp05 exact count ({m05['matched']})")
        check(only_q["matched"] > 0 and all(r["pass_emp_q05"] and not r["pass_margin_fdp05"] for r in only_q["rows"]),
              f"boolean pass_emp_q05 & pass_margin_fdp05 filters ({only_q['matched']})")

        sub = c.get("/api/atlas/census/natural_firing/units", params={"layer": 0, "q": "York"}).json()
        rx_ok = c.get("/api/atlas/census/natural_firing/units", params={"layer": 0, "q": r"\bYork\b", "regex": "true"}).json()
        by_id = c.get("/api/atlas/census/natural_firing/units", params={"layer": 0, "q": "N2"}).json()
        check(any(r["neuron"] == 2 for r in sub["rows"]) and any(r["neuron"] == 2 for r in rx_ok["rows"])
              and any(r["neuron"] == 2 for r in by_id["rows"]),
              "substring, regex, and neuron-id search all find L0 N2 (York)")
        check(c.get("/api/atlas/census/natural_firing/units", params={"layer": 0, "q": "[unclosed", "regex": "true"}).status_code == 400,
              "invalid regex returns 400")
        check(c.get("/api/atlas/census/natural_firing/units", params={"layer": 30}).status_code == 400,
              "layer 30 rejected on lower-layer NF route with 400")

        pos_only = c.get("/api/atlas/census/natural_firing/units", params={"layer": 0, "face": "pos", "limit": 30}).json()
        neg_only = c.get("/api/atlas/census/natural_firing/units", params={"layer": 0, "face": "neg", "limit": 30}).json()
        by_margin = c.get("/api/atlas/census/natural_firing/units", params={"layer": 0, "sort": "margin", "limit": 30}).json()
        check(all(r["face"] == "pos" and r["sign"] == "+" for r in pos_only["rows"])
              and all(r["face"] == "neg" and r["sign"] == "-" for r in neg_only["rows"]),
              "face filter pos/neg works cleanly")
        margins = [r["own_margin"] for r in by_margin["rows"]]
        check(margins == sorted(margins, reverse=True), "sort=margin returns non-increasing margins")

        # ----------------------------------------------------- 5. Single-neuron record + /census/unit + /neuron + /hover
        n2 = c.get("/api/atlas/census/natural_firing/neuron", params={"layer": 0, "n": 2}).json()
        check(n2["available"] and n2["n_named_faces"] == 1 and n2["by_face"]["neg"] is not None
              and n2["by_face"]["pos"] is None and n2["by_face"]["neg"]["own_right"] == 12
              and n2["by_face"]["neg"]["n_items"] == 12 and "York" in n2["by_face"]["neg"]["pattern"]
              and bool(n2["layer_summary"]["causality_audit"]) and bool(n2["layer_summary"]["causality_cond_whole_q05"]),
              "single-neuron L0 N2 record carries pattern, 12/12, margin, q_emp, and layer causal audit")

        n3 = c.get("/api/atlas/census/natural_firing/neuron", params={"layer": 0, "n": 3}).json()
        check(n3["available"] and n3["n_named_faces"] == 0 and n3["faces"] == [] and bool(n3["layer_summary"]),
              "unnamed neuron L0 N3 returns empty faces with layer summary intact")

        cu = c.get("/api/atlas/census/unit", params={"layer": 0, "n": 2}).json()
        nu = c.get("/api/atlas/neuron", params={"layer": 0, "n": 2}).json()
        hv = c.get("/api/atlas/hover", params={"layer": 0, "n": 2}).json()
        check(cu.get("natural_firing", {}).get("n_named_faces") == 1
              and nu.get("natural_firing", {}).get("n_named_faces") == 1 and nu.get("census") is None
              and len((hv.get("natural_firing") or {}).get("faces") or []) == 1,
              "/census/unit, /neuron, and /hover integrate L0-L29 natural_firing cleanly without conflating with push census")

        # ----------------------------------------------------- 6. Cross-layer search (NF + unified 60-layer)
        nf_s = c.get("/api/atlas/census/natural_firing/search", params={"q": "New York", "limit": 50}).json()
        nf_s_rng = c.get("/api/atlas/census/natural_firing/search", params={"q": "New York", "lo": 0, "hi": 4, "limit": 50}).json()
        check(nf_s["total"] >= 50 and len(nf_s["layers"]) == 30 and all(r["track"] == "natural_firing_4c" for r in nf_s["results"]),
              f"/census/natural_firing/search across all 30 layers ({nf_s['total']} hits)")
        check(all(0 <= r["layer"] <= 4 for r in nf_s_rng["results"]) and nf_s_rng["total"] <= nf_s["total"],
              f"layer range lo/hi filter works ({nf_s_rng['total']} hits in L0-L4)")

        both_s = c.get("/api/atlas/census/search", params={"q": "ocean", "limit": 50}).json()
        check(both_s["total"] == 1 and both_s["results"][0]["layer"] == 45 and both_s["results"][0]["n"] == 7
              and (both_s.get("natural_firing") or {}).get("total", 0) > 0,
              f"unified /census/search returns BOTH L45 push hit and L0-L29 NF hits ({both_s['natural_firing']['total']} NF hits)")

        # ----------------------------------------------------- 7. Layer-aware vault-edit staleness
        vault60.active_patches.append(
            PatchOperationRecord(patch_id=99, op_type="DELETE", layer_idx=5, neuron_idx=1, polarity=1.0,
                                 target_concept="", strength=0.0, statement="DELETE LAYER 5 SLOT 1",
                                 timestamp=time.time(), orig_norm=1.0, new_norm=0.0)
        )
        try:
            u5 = c.get("/api/atlas/census/natural_firing/units", params={"layer": 5, "limit": 5}).json()
            u6 = c.get("/api/atlas/census/natural_firing/units", params={"layer": 6, "limit": 5}).json()
            n5 = c.get("/api/atlas/census/natural_firing/neuron", params={"layer": 5, "n": 0}).json()
            n6 = c.get("/api/atlas/census/natural_firing/neuron", params={"layer": 6, "n": 0}).json()
            check("stale" not in u5 and "stale" in u6 and "stale" not in n5 and "stale" in n6,
                  "vault edit at L5 marks L6+ natural_firing stale while leaving L0-L5 unstale")
        finally:
            vault60.active_patches.clear()

        # ----------------------------------------------------- 8. LLM Scientist tools (1-based page layers)
        async def run_scientist_checks() -> None:
            api = ClientApi(c)
            ov = await st.call("overview", {}, api)
            check(ov["census_layers"] == [46] and ov.get("natural_firing_layers") == list(range(1, 31)),
                  f"Scientist overview lists push [46] and natural_firing_layers 1..30")

            sl = await st.call("search_lower_census", {"query": "New York", "layers": [1, 5], "filter": "emp_q05", "limit": 20}, api)
            check(sl["track"] == "natural_firing_4c" and sl["side"] == "input" and sl["total"] > 0
                  and any(x["neuron"] == "L1 N2" for x in sl["results"])
                  and all(1 <= lay["layer"] <= 5 for lay in sl["layers"]),
                  f"Scientist search_lower_census finds L1 N2 in 1-based page layers ({sl['total']} hits)")

            sc_all = await st.call("search_census", {"query": "ocean", "track": "all", "limit": 20}, api)
            check(sc_all["total"] == 1 and sc_all["results"][0]["neuron"] == "L46 N7"
                  and sc_all["results"][0]["track"] == "push" and sc_all["results"][0]["side"] == "output"
                  and sc_all["natural_firing"]["track"] == "natural_firing_4c"
                  and sc_all["natural_firing"]["side"] == "input" and sc_all["natural_firing"]["total"] > 0,
                  "Scientist search_census(track='all') searches all 60 layers with explicit track separation")

            sc_nf = await st.call("search_census", {"query": "York", "track": "natural_firing_4c", "limit": 10}, api)
            check(sc_nf["track"] == "natural_firing_4c" and sc_nf["total"] > 0,
                  "Scientist search_census(track='natural_firing_4c') returns input-side NF matches")

            tu1 = await st.call("top_units", {"layer": 1, "limit": 10, "filter": "emp_q05"}, api)
            tu46 = await st.call("top_units", {"layer": 46, "limit": 10}, api)
            check(tu1["track"] == "natural_firing_4c" and tu1["side"] == "input" and tu1["layer"] == 1
                  and len(tu1["ranked"]) == 10 and bool(tu1.get("causality_audit")),
                  "Scientist top_units(layer=1) returns ranked Input-Side NF rows + causality_audit")
            check("track" not in tu46 and len(tu46["ranked"]) == 2 and tu46["ranked"][0]["neuron"] in ("L46 N7", "L46 N9"),
                  "Scientist top_units(layer=46) preserves L30-L59 Output-Side Push behavior")

            nv1 = await st.call("neuron", {"layer": 1, "n": 2}, api)
            check(nv1["neuron"] == "L1 N2" and nv1["census"] is None
                  and nv1["natural_firing"]["track"] == "natural_firing_4c"
                  and nv1["natural_firing"]["faces"][0]["own_right"] == 12
                  and bool(nv1["natural_firing"]["layer_causality_audit"]),
                  "Scientist neuron(layer=1, n=2) returns natural_firing with causal audit and keeps push census=None")

        asyncio.run(run_scientist_checks())

        # ----------------------------------------------------- 9. Dual-face (pos + neg on same neuron) unit test
        dual_dir = TMP / "dual_fixture"
        dual_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT_DIR / "experiments" / "results" / "lower_whole_pilot" / "L0_whole_summary.json",
                    dual_dir / "L0_whole_summary.json")
        dual_rows = [
            {"layer": 0, "neuron": 42, "face": "pos", "key": "L0-n42p", "track": "natural_firing_4c",
             "pattern": "Positive face pattern for testing dual faces.", "n_items": 10, "own_right": 10,
             "own_margin": 14.2, "n_strict": 5, "strict_right": 5, "q_emp": 0.0002, "q_nom": 0.0001,
             "pass_emp_q05": True, "pass_emp_q10": True, "pass_margin_fdp05": True, "pass_acc_fdp05": True},
            {"layer": 0, "neuron": 42, "face": "neg", "key": "L0-n42m", "track": "natural_firing_4c",
             "pattern": "Negative face pattern for testing dual faces.", "n_items": 10, "own_right": 8,
             "own_margin": 8.5, "n_strict": 4, "strict_right": 3, "q_emp": 0.009, "q_nom": 0.003,
             "pass_emp_q05": True, "pass_emp_q10": True, "pass_margin_fdp05": True, "pass_acc_fdp05": False},
        ]
        (dual_dir / "L0_named.jsonl").write_text("".join(json.dumps(x) + "\n" for x in dual_rows), encoding="utf-8")
        dv = nfv.neuron_view(0, 42, root=dual_dir, atlas_nf_root=TMP / "nonexistent_nf_atlas")
        check(dv["n_named_faces"] == 2 and dv["by_face"]["pos"] is not None and dv["by_face"]["neg"] is not None
              and dv["by_face"]["pos"]["sign"] == "+" and dv["by_face"]["neg"]["sign"] == "-",
              "neuron_view returns BOTH pos and neg faces when both are present")

        # ----------------------------------------------------- 10. Optional local atlas_data enrichment (if present)
        local_nf_atlas = Path("/home/eric/bin/ai/theodolite2/atlas_data/census/natural_firing")
        if local_nf_atlas.is_dir():
            os.environ["THEODOLITE_NF_ATLAS_DIR"] = str(local_nf_atlas)
            nfv.clear_cache()
            n385 = c.get("/api/atlas/census/natural_firing/neuron", params={"layer": 0, "n": 385}).json()
            prov = (n385.get("layer_summary") or {}).get("provenance")
            check(prov is not None and prov.get("exact_match") is True and bool(prov.get("card")),
                  f"optional atlas_data provenance loaded cleanly ({prov})")
            # Check audited face numeric metrics (no raw text keys)
            audit_idx = nfv._load_audit_index(0, atlas_nf_root=local_nf_atlas)
            sample = audit_idx.get("L0-n385p")
            check(sample is not None and "fire_rels" in sample and "text" not in json.dumps(sample),
                  "optional audit.json exposes numeric fire/quiet/other rels only (zero raw text)")
            os.environ["THEODOLITE_NF_ATLAS_DIR"] = str(TMP / "nonexistent_nf_atlas")
            nfv.clear_cache()

        # ----------------------------------------------------- 11. Local 60-layer atlas_data/census/runs check (if present)
        local_runs = Path("/home/eric/bin/ai/theodolite2/atlas_data/census/runs")
        if local_runs.is_dir():
            old_cdir = os.environ.get("THEODOLITE_CENSUS_DIR")
            os.environ["THEODOLITE_CENSUS_DIR"] = str(local_runs)
            atlas_routes._runs_cache.clear()
            try:
                all60 = c.get("/api/atlas/census/layers").json()
                nf_cnt = sum(1 for r in all60 if r.get("track") == "natural_firing_4c")
                push_cnt = sum(1 for r in all60 if r.get("track") == "push")
                check(len(all60) == 60 and nf_cnt == 30 and push_cnt == 30,
                      f"full 60-layer census list against local atlas_data: {nf_cnt} NF + {push_cnt} push = {len(all60)}")
            finally:
                if old_cdir is not None:
                    os.environ["THEODOLITE_CENSUS_DIR"] = old_cdir
                atlas_routes._runs_cache.clear()

        # ----------------------------------------------------- 12. Plain 6-layer stand-in isolation vs --serve mode
        rt6, vault6 = stand_in()
        app6 = bind_server(rt6, vault6)
        c6 = TestClient(app6, base_url=BASE)
        check(c6.get("/api/atlas/arch").json()["natural_firing_census"] == {},
              "plain 6-layer unit-test stand-in keeps natural_firing_census empty by default")
        os.environ["THEODOLITE_NF_ALLOW_STAND_IN"] = "1"
        try:
            check(len(c6.get("/api/atlas/arch").json()["natural_firing_census"]) == 30
                  and c6.get("/api/atlas/census/natural_firing/neuron", params={"layer": 0, "n": 2}).json()["n_named_faces"] == 1,
                  "6-layer stand-in serves L0-L29 natural_firing cleanly when THEODOLITE_NF_ALLOW_STAND_IN=1 (--serve mode)")
        finally:
            os.environ.pop("THEODOLITE_NF_ALLOW_STAND_IN", None)

    finally:
        shutil.rmtree(TMP, ignore_errors=True)

    print(f"atlas natural-firing check: {passed} passed, {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
