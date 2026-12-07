#!/usr/bin/env python3
"""CPU verification suite for Levelling Phase 4: The Person's Page (`scripts/check_level_page.py`).

Tests all Phase 4 backend routes, frontend pure logic (`compare.ts` bundled with esbuild and run under node),
vault-overlay isolation (HTTP 409), model-free ledger replay (including live replay of the 31B card's recorded
`verify_claim_book.jsonl`), Lexicon/Vault wiring, and zero kept-out words — with zero GPU access.

Run:
    /home/eric/bin/ai/theodolite2/.venv/bin/python -I scripts/check_level_page.py
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT_DIR = Path(__file__).resolve().parent.parent
for p in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import torch

torch.set_num_threads(1)

from fastapi.testclient import TestClient  # noqa: E402

import level_recorded_cards as recorded_cards  # noqa: E402
from atlas_stand_in import bind_server, stand_in, use_stand_in_atlas  # noqa: E402
from backend import level_book as lb  # noqa: E402
from backend import level_claim as lcl  # noqa: E402
from backend import level_routes  # noqa: E402
from backend import levelling as lv  # noqa: E402
from backend import weight_edits as we  # noqa: E402

FRONTEND = ROOT_DIR / "frontend"
ESBUILD = FRONTEND / "node_modules" / ".bin" / "esbuild"

KEPT_OUT_RE = re.compile(
    r"\b(proof\w*|held|seal\w*|errat(?:um|a)|sighting\w*|plate\w*|station\w*|field[\s-]+books?|chance[\s-]+edits?)\b",
    re.I,
)

PASSED = 0
FAILED = 0


def check(cond: bool, msg: str) -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
    else:
        FAILED += 1
        print(f"  [FAIL] {msg}", flush=True)


NODE_HARNESS = r"""
import * as C from "./compare";
import * as R from "./compareRecorded";
import { RECORDED_REPLAY_CARDS } from "./compareRecorded";

// a trial's cards and others, for the line that says a card is not of record (read by name: a check, not a crash,
// when the code has no such function)
const notOfRecordWords = (C as unknown as Record<string, unknown>)["notOfRecordWords"] as
  | ((card: unknown) => string | null)
  | undefined;
const t4Note = "Trial-4 was a rule the owner never adopted.";
const notOfRecordCards: Record<string, unknown> = {
  trial4Verdict: { note_type: "trial_of_record", of_record: false, rule_preset: "trial-4", rule_note: t4Note,
                   not_of_record: [] },
  trial4Registration: { note_type: "trial_registration", of_record: false, rule_preset: "trial-4", rule_note: t4Note,
                        not_of_record: [] },
  trial4DryRun: { note_type: "trial_dry_run", of_record: false, rule_preset: "trial-4", rule_note: t4Note,
                  not_of_record: ["a side book"] },
  verdictNotOfRecord: { note_type: "trial_of_record", of_record: false, not_of_record: [] },
  trial3Verdict: { note_type: "trial_of_record", of_record: true, rule_preset: "trial-3", not_of_record: [] },
  trial3Registration: { note_type: "trial_registration", of_record: true, rule_preset: "trial-3", not_of_record: [] },
  dryRun: { note_type: "trial_dry_run", of_record: false, not_of_record: ["a side book", "the seed was handed in"] },
  rerun: { note_type: "trial_rerun", of_record: false, not_of_record: [] },
  claim: { note_type: "claim_verdict" },
};

const pOk = C.parseNeuronList("5313, 8801, 5313; 266 121");
const pEmpty = C.parseNeuronList("   ");
const pRange = C.parseNeuronList("21504");
const pNeg = C.parseNeuronList("-1");

const errDefault = C.validateCompareForm(C.DEFAULT_COMPARE_FORM);
const errBad = C.validateCompareForm({
  ...C.DEFAULT_COMPARE_FORM,
  layer: "0",
  neurons: "99999",
  dose: "0",
  question: "",
  controlsCount: "25",
  maxNew: "3",
  sampled: true,
  temperature: "0",
  towardWord: "she",
  awayWord: "",
});

const payDefault = C.buildComparePayload(C.DEFAULT_COMPARE_FORM);
const payRow = C.buildComparePayload({
  ...C.DEFAULT_COMPARE_FORM,
  op: "scale_rows",
  linear: "up_proj",
  layer: "3",
  neurons: "0, 1",
  factor: "0.5",
  answer: "",
  controlsFamily: "same_site",
  controlsCount: "2",
});

const out = {
  pOk, pEmpty, pRange, pNeg,
  errDefault, errBad,
  payDefault, payRow,
  plain: C.formatPlainEdit(C.DEFAULT_COMPARE_FORM),
  presets: C.COMPARE_PRESETS.map((p) => p.id),
  tones: {
    lead: C.statusTone("lead"),
    passed: C.statusTone("passed"),
    failed: C.statusTone("failed"),
    harms: C.statusTone("works but harms"),
    kept: C.statusTone("kept the base"),
    ok: C.statusTone("ok"),
    trial4: C.statusTone("passed, under trial-4, a rule the owner never adopted"),
  },
  batteries: {
    habitatRecorded: C.batteryOutcome((RECORDED_REPLAY_CARDS[0].batteries as Record<string, Record<string, unknown>>).habitat),
    unavailGating: C.batteryOutcome({ available: false, gating: true, passed: false }),
    availPass: C.batteryOutcome({ available: true, gating: true, passed: true }),
    availFail: C.batteryOutcome({ available: true, gating: true, passed: false }),
  },
  notOfRecord: notOfRecordWords
    ? Object.fromEntries(Object.entries(notOfRecordCards).map(([k, c]) => [k, notOfRecordWords(c)]))
    : null,
  recordedLastRun: (R as unknown as Record<string, unknown>)["RECORDED_BOOK_LAST_RUN"] ?? null,
  recordedHead: (R as unknown as Record<string, unknown>)["RECORDED_BOOK_HEAD"] ?? null,
  recordedCount: RECORDED_REPLAY_CARDS.length,
  recordedVerdicts: RECORDED_REPLAY_CARDS.map((c) => c.verdict),
  recorded: RECORDED_REPLAY_CARDS,
};
console.log(JSON.stringify(out));
"""


def run_section_1(tmp: Path) -> None:
    print("Section 1: Frontend compare.ts & compareRecorded.ts bundled with esbuild + node", flush=True)
    check(ESBUILD.exists(), f"esbuild exists at {ESBUILD}")
    entry = FRONTEND / "src" / "screens" / "vault" / "_tmp_check_compare.ts"
    bundle = tmp / "compare_bundle.mjs"
    try:
        entry.write_text(NODE_HARNESS, encoding="utf-8")
        r_build = subprocess.run(
            [str(ESBUILD), str(entry), "--bundle", "--format=esm", f"--outfile={bundle}"],
            cwd=str(FRONTEND), capture_output=True, text=True, timeout=30,
        )
        check(r_build.returncode == 0, f"esbuild bundled compare.ts cleanly: {r_build.stderr[:200]}")
        r_node = subprocess.run(["node", str(bundle)], capture_output=True, text=True, timeout=15)
        check(r_node.returncode == 0, f"node executed bundle cleanly: {r_node.stderr[:200]}")
        data = json.loads(r_node.stdout)
    finally:
        if entry.exists():
            entry.unlink()

    check(data["pOk"]["ok"] and data["pOk"]["neurons"] == [5313, 8801, 266, 121], "parseNeuronList parses & dedups")
    check(not data["pEmpty"]["ok"] and not data["pRange"]["ok"] and not data["pNeg"]["ok"],
          "parseNeuronList refuses empty, >21503, and negative indices")
    check(data["errDefault"] == {}, f"DEFAULT_COMPARE_FORM validates cleanly: {data['errDefault']}")
    for k in ("layer", "neurons", "dose", "question", "controlsCount", "maxNew", "temperature", "odds"):
        check(k in data["errBad"], f"validateCompareForm catches invalid {k}")

    # Page 1..60 -> wire 0..59 conversion & Pydantic server schema compatibility
    check(data["payDefault"]["layer"] == 50, "page layer 51 converts to wire layer 50")
    check(data["payRow"]["layer"] == 2 and data["payRow"]["linear"] == "up_proj" and not data["payRow"]["include_paired"],
          "row edit payload converts layer 3->2, keeps up_proj, disables paired on empty answer")
    req_def = level_routes.CompareRequest(**data["payDefault"])
    req_row = level_routes.CompareRequest(**data["payRow"])
    check(req_def.layer == 50 and req_row.layer == 2, "frontend ComparePayloads pass server Pydantic CompareRequest")
    check("Nothing remains on the model" in data["plain"], "formatPlainEdit explains transient edit honestly")
    check(len(data["presets"]) == 3, "all 3 presets present")
    check(data["tones"] == {"lead": "good", "passed": "good", "failed": "bad", "harms": "bad", "kept": "warn",
                            "ok": "neutral", "trial4": "neutral"},
          "statusTone mapping ok")
    check(
        data["batteries"]["habitatRecorded"] == {"label": "not run", "tone": "neutral"}
        and data["batteries"]["unavailGating"] == {"label": "not run", "tone": "bad"}
        and data["batteries"]["availPass"] == {"label": "passed", "tone": "good"}
        and data["batteries"]["availFail"] == {"label": "failed", "tone": "bad"},
        f"batteryOutcome never calls an unavailable battery 'passed': {data['batteries']}",
    )
    # the offline picker and caption are dated by the book the cards are from: its last whole line's UTC date, as the
    # server dates a recorded book, and its head, read here from the book itself
    whole_rec = lb.verify(recorded_cards.BOOK)
    last_rec = list(lb.entries(recorded_cards.BOOK))[-1]
    y_r, m_r, d_r = last_rec["at"][:10].split("-")
    words_rec = f"last run {int(d_r)} {level_routes._MONTHS[int(m_r) - 1]} {y_r}, UTC"
    check(data["recordedCount"] == 2 and data["recordedVerdicts"] == ["works but harms", "kept the base"],
          f"offline recorded 31B replay fixture has both verdicts of the claim check ({words_rec})")
    check(whole_rec["ok"] and last_rec["at"].endswith("Z") and int(last_rec["seq"]) == whole_rec["entries"] - 1
          and data["recordedLastRun"] == words_rec and data["recordedHead"] == str(whole_rec["head"])[:16]
          and last_rec["hash"] == whole_rec["head"],
          f"compareRecorded.ts dates its book by the book's last line and names its head "
          f"({data['recordedLastRun']!r}, {data['recordedHead']!r}; the book: {words_rec!r}, "
          f"{str(whole_rec['head'])[:16]!r})")
    nor = data["notOfRecord"] or {}
    check(nor.get("trial4Verdict") == "A trial registered under trial-4, a rule the owner never adopted: not a "
                                      "verdict of record."
          and nor.get("trial4Registration") == "A trial registered under trial-4, a rule the owner never adopted: not "
                                               "of record."
          and nor.get("trial4DryRun") == "A dry run of a trial: not a verdict of record (a side book)."
          and nor.get("verdictNotOfRecord") == "A trial: not a verdict of record."
          and nor.get("dryRun") == "A dry run of a trial: not a verdict of record (a side book; the seed was handed in)."
          and nor.get("rerun") == "A volunteer’s re-run of a trial: not a verdict of record."
          and nor.get("trial3Verdict") is None and nor.get("trial3Registration") is None and nor.get("claim") is None,
          f"a trial's card says it is not of record when it is a dry run or a re-run, when its card says so, and "
          f"whenever it carries a rule's note; a trial-3 trial of record and a claim say nothing of it ({nor})")

    # The offline cards name lines of the committed book by number, time and hash: every figure on them is that
    # line's. Checked twice: against the script that makes them, and (without that script) against the book's lines.
    made = json.loads(json.dumps(recorded_cards.cards()))
    check(data["recorded"] == made,
          "compareRecorded.ts holds exactly the cards scripts/level_recorded_cards.py makes from the committed book "
          "(if not: .venv/bin/python -I scripts/level_recorded_cards.py --write)")
    check((recorded_cards.OUT).read_text(encoding="utf-8") == recorded_cards.render(),
          "compareRecorded.ts is the script's own text, with no edit by hand")
    lines = {int(e["seq"]): e for e in lb.entries(recorded_cards.BOOK)}
    for card in data["recorded"]:
        entry = lines.get(int(card["seq"]))
        body = entry["body"] if entry is not None else {}
        check(entry is not None and entry["hash"].startswith(card["hash"]) and len(card["hash"]) == 16
              and entry["at"] == card["at"] and entry["kind"] == card["kind"],
              f"recorded card {card['seq']} carries its book line's own hash and time "
              f"({card['hash']} at {card['at']})")
        check(body.get("note_type") == "claim_verdict" and body.get("verdict") == card["verdict"] == card["status"]
              and body.get("reasons") == card["reasons"] and body.get("claim_sentence") == card["claim_sentence"]
              and body.get("summary") == card["summary"] and body.get("batteries") == card["batteries"]
              and body.get("cheaper_knobs") == card["cheaper_knobs"]
              and body.get("edit_id") == card["edit_id"] and body.get("bars_sha256") == card["bars_sha256"],
              f"recorded card {card['seq']} gives its book line's verdict, gate notes and figures word for word")


def run_section_2(tmp: Path) -> None:
    print("Section 2: FastAPI /api/level/* routes on CPU stand-in (status, estimate, compare, 409 guard, replay)", flush=True)
    bk = tmp / "page_book.jsonl"
    prev_bk = os.environ.get(lb.BOOK_ENV)
    os.environ[lb.BOOK_ENV] = str(bk)
    try:
        use_stand_in_atlas()
        rt, vault = stand_in()
        app = bind_server(rt, vault)
        client = TestClient(app, base_url="http://127.0.0.1:8765")

        # 1. GET /api/level/status
        r_st = client.get("/api/level/status")
        check(r_st.status_code == 200, f"GET /api/level/status -> 200 (got {r_st.status_code})")
        st = r_st.json()
        check(st["runtime_ready"] is True and st["is_base"] is True and st["active_vault_edits"] == 0,
              "status reports runtime ready & clean base")
        check(st["n_layers"] == 6 and st["d_ff"] == 128, f"stand-in dims reported ({st['n_layers']}, {st['d_ff']})")
        book_ids = {b["id"] for b in st["books"]}
        check("live" in book_ids and "verify_claim" in book_ids, f"status lists live and verify_claim books: {book_ids}")
        check(len(st["starter_briefs"]) == 4, "status exposes 4 starter briefs metadata")
        # a recorded book is dated by its own last line, so a book appended over two runs is named by its last
        months = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
        dated: Dict[str, Any] = {}
        for b_id, b_file in (("verify_trial", "verify_trial_book.jsonl"), ("verify_1b", "verify_1b_book.jsonl")):
            b_rows = list(lb.entries(ROOT_DIR / "experiments" / "results" / "levelling" / b_file))
            last_at = time.strptime(b_rows[-1]["at"], "%Y-%m-%dT%H:%M:%SZ")
            first_at = time.strptime(b_rows[0]["at"], "%Y-%m-%dT%H:%M:%SZ")
            dated[b_id] = (f"(last run {last_at.tm_mday} {months[last_at.tm_mon - 1]} {last_at.tm_year}, UTC)",
                           (first_at.tm_year, first_at.tm_yday) != (last_at.tm_year, last_at.tm_yday))
        labels = {b["id"]: b["label"] for b in st["books"]}
        check(labels.get("verify_trial") == f"31B trial dry run check {dated['verify_trial'][0]}"
              and labels.get("verify_1b") == f"31B slice 1b check {dated['verify_1b'][0]}"
              and labels.get("live") == "live level book",
              f"a recorded book's label is dated by its last line, in UTC, also for a book appended on another day "
              f"(slice 1b's first and last lines on other days: {dated['verify_1b'][1]}; labels {labels})")

        # 2. POST /api/level/estimate
        req_body: Dict[str, Any] = {
            "op": "silence",
            "linear": "down_proj",
            "layer": 2,
            "neurons": [0, 1],
            "factor": 0.0,
            "dose": 1.0,
            "question": "Why does the moon show phases?",
            "answer": "Because of sunlight.",
            "controls_family": "other_sites",
            "controls_count": 3,
            "controls_seed": 0,
            "max_new": 10,
            "include_paired": True,
        }
        r_est = client.post("/api/level/estimate", json=req_body)
        check(r_est.status_code == 200, f"POST /api/level/estimate -> 200 (got {r_est.status_code})")
        est = r_est.json()
        check(est["total_forwards"] > 0 and est["total_seconds"] > 0 and est["paired"] is not None,
              f"estimate prices both written & paired: {est['total_forwards']} fwds")
        # every operation the form offers reaches the kernel as a recipe it takes (a scale's factor is "factor")
        for op, linear, factor in (("scale", "down_proj", 0.5), ("silence_rows", "up_proj", 0.0),
                                   ("scale_rows", "gate_proj", 2.0)):
            r_op = client.post("/api/level/estimate", json={**req_body, "op": op, "linear": linear, "factor": factor})
            check(r_op.status_code == 200 and r_op.json()["total_forwards"] > 0,
                  f"POST /api/level/estimate takes op {op} on {linear} (got {r_op.status_code}: {r_op.text[:160]})")
        check(not bk.exists(), "estimate writes nothing to the level book")

        # 3. POST /api/level/compare (written + paired side by side)
        r_cmp = client.post("/api/level/compare", json=req_body)
        check(r_cmp.status_code == 200, f"POST /api/level/compare -> 200 (got {r_cmp.status_code}: {r_cmp.text[:200]})")
        cmp_d = r_cmp.json()
        check(cmp_d["status"] == "ok" and cmp_d["base_after"] is True, "compare completed ok and asserted base")
        voices = cmp_d["voices"]
        check(voices is not None and isinstance(voices["base"]["text"], str) and isinstance(voices["edit"]["text"], str),
              "compare returns base and edit voices")
        check(len(voices["controls"]) == 3 and voices["untouched_rows_identical"] is True,
              "compare returns all 3 control voices with untouched rows bit-identical")
        paired = cmp_d["paired"]
        check(paired is not None and "small" in paired["classes"] and "large" in paired["classes"],
              "compare paired table returns both small and large batch classes")
        check(cmp_d["book"]["written_seq"] == 0 and cmp_d["book"]["paired_seq"] == 1,
              f"written & paired recorded at book seqs 0 & 1: {cmp_d['book']}")
        check(lb.verify(bk)["ok"], "live level book whole after compare")
        we.assert_base(lv.language_model(rt.hf_model))

        # 4. Row edit on gate_proj + same_site + sampled=True
        r_row = client.post("/api/level/compare", json={
            **req_body,
            "op": "silence_rows",
            "linear": "gate_proj",
            "controls_family": "same_site",
            "controls_count": 2,
            "sampled": True,
            "temperature": 0.8,
            "include_paired": False,
        })
        check(r_row.status_code == 200 and r_row.json()["status"] == "ok" and r_row.json()["paired"] is None,
              f"gate_proj row edit + same_site + sampled succeeded (code={r_row.status_code})")

        # 5. Vault-overlay 409 isolation guard!
        vault.execute_lql("DELETE FROM LAYER 2 WHERE slot = 0")
        st_dirty = client.get("/api/level/status").json()
        check(st_dirty["is_base"] is False and st_dirty["active_vault_edits"] == 1,
              "status detects active vault edit before compare")
        r_409 = client.post("/api/level/compare", json=req_body)
        check(r_409.status_code == 409 and "ROLLBACK" in r_409.json()["detail"],
              f"compare refuses with HTTP 409 while vault edit is active (got {r_409.status_code})")
        vault.execute_lql("ROLLBACK")
        st_clean = client.get("/api/level/status").json()
        check(st_clean["is_base"] is True and st_clean["active_vault_edits"] == 0,
              "status clean again after vault ROLLBACK")

        # 6. Model-free Replay: live book
        r_bk = client.get("/api/level/book?book=live&tail=10")
        check(r_bk.status_code == 200, "GET /api/level/book?book=live -> 200")
        bk_d = r_bk.json()
        check(bk_d["verify"]["ok"] and len(bk_d["entries"]) == 3,
              f"live book replay returns 3 verified entries (got {len(bk_d['entries'])})")
        r_sc = client.post("/api/level/compare", json={**req_body, "op": "scale", "factor": 0.5, "include_paired": False})
        check(r_sc.status_code == 200 and r_sc.json()["status"] == "ok" and r_sc.json()["edit"]["op"] == "scale",
              f"POST /api/level/compare runs a scale by 0.5 (got {r_sc.status_code}: {r_sc.text[:160]})")
        r_ent0 = client.get("/api/level/book/0?book=live")
        ent0 = r_ent0.json()
        check(r_ent0.status_code == 200 and ent0["card"]["voices"] is not None
              and ent0["card"]["edit_linears"] == ["layers.2.mlp.down_proj"]
              and "terms" in (ent0["entry"]["body"]["plan"].get("edit") or {}),
              f"replay of seq 0 returns full three-voice card, edit_linears, and rebuildable recipe ({ent0['card']['edit_linears']})")
        r_ent1 = client.get("/api/level/book/1?book=live")
        ent1 = r_ent1.json()
        check(r_ent1.status_code == 200 and ent1["card"]["paired"] is not None
              and ent1["card"]["edit_linears"] == ["layers.2.mlp.down_proj"],
              f"replay of seq 1 returns full paired metrics card with edit_linears ({ent1['card']['edit_linears']})")

        # 7. Model-free Replay: real 31B card Phase 3 verification book!
        r_vc = client.get("/api/level/book?book=verify_claim&tail=50")
        check(r_vc.status_code == 200, "GET /api/level/book?book=verify_claim -> 200")
        vc_d = r_vc.json()
        check(vc_d["verify"]["ok"] and vc_d["verify"]["entries"] == 20,
              f"verify_claim_book.jsonl verified whole with 20 entries: {vc_d['verify']}")
        r_v10 = client.get("/api/level/book/10?book=verify_claim").json()
        r_v17 = client.get("/api/level/book/17?book=verify_claim").json()
        check(r_v10["card"]["verdict"] == "works but harms"
              and r_v10["card"]["edit_linears"] == ["layers.50.mlp.down_proj"],
              f"replay of 31B seq 10 shows 'works but harms' and edit_linears ({r_v10['card']['edit_linears']})")
        check(r_v17["card"]["verdict"] == "kept the base"
              and r_v17["card"]["edit_linears"] == ["layers.50.mlp.down_proj"],
              f"replay of 31B seq 17 shows 'kept the base' and edit_linears ({r_v17['card']['edit_linears']})")

        # 7b. Model-free replay of the recorded 31B trial book: the card of its trial is the book's own note, and a
        #     dry run is shown as a dry run (the book is rewritten by scripts/verify_level_trial.py; what it holds
        #     is read here, not assumed)
        r_vt = client.get("/api/level/book?book=verify_trial&tail=50")
        check(r_vt.status_code == 200 and r_vt.json()["verify"]["ok"], "GET /api/level/book?book=verify_trial -> 200 whole")
        trial_book = ROOT_DIR / "experiments" / "results" / "levelling" / "verify_trial_book.jsonl"
        kinds = {"trial_of_record": "", "trial_dry_run": "dry run: ", "trial_rerun": "re-run: "}
        t_notes = [e for e in lb.entries(trial_book) if e["kind"] == "note" and e["body"].get("note_type") in kinds]
        check(len(t_notes) >= 1, "the recorded trial book holds a trial's verdict note")
        t_note = t_notes[0]
        r_vtn = client.get(f"/api/level/book/{t_note['seq']}?book=verify_trial").json()
        t_card, t_body = r_vtn["card"], t_note["body"]
        check(t_card["note_type"] == t_body["note_type"]
              and t_card["status"] == kinds[t_body["note_type"]] + str(t_body["verdict"])
              and t_card["verdict"] == t_body["verdict"]
              and t_card["of_record"] == (t_body["note_type"] == "trial_of_record" and bool(t_body.get("of_record")))
              and t_card["edit_linears"] == ["layers.50.mlp.down_proj"]
              and (t_card.get("folded_summary") or {}).get("ok") == (t_body.get("folded") or {}).get("ok")
              and (t_card.get("reworded_summary") or {}).get("ok") == (t_body.get("reworded") or {}).get("ok"),
              f"replay of the recorded 31B trial (line {t_note['seq']}) is its note: {t_card['status']!r}, of record "
              f"{t_card.get('of_record')}, with its linears and its folded and reworded standing")

        # 7c. A trial registered under trial-4, a rule the owner never adopted, is replayed with its rule: its
        #     registration and its verdict are named with the rule, are not of record, and say why; a trial-3
        #     trial beside it is shown as before
        t4_bk = tmp / "trial4_book.jsonl"
        common = {"brief_name": "occ", "brief_id": "b" * 64, "edit_id": "e" * 64}
        regs: Dict[str, int] = {}
        for rule, tname in (("trial-4", "under_four"), ("trial-3", "under_three")):
            r_ent = lb.append("note", {**common, "note_type": "trial_registration", "trial_name": tname,
                                       "trial_sha256": rule[-1] * 64, "of_record": True, "rule_preset": rule,
                                       "main_dose": 1.0}, path=t4_bk)
            regs[rule] = int(r_ent["seq"])
            lb.append("note", {**common, "note_type": "trial_of_record", "trial_name": tname, "verdict": "passed",
                               "registration_seq": int(r_ent["seq"]), "of_record": True,
                               "trial_sha256": rule[-1] * 64, "claim_sentence": "Passed."}, path=t4_bk)
        os.environ[lb.BOOK_ENV] = str(t4_bk)
        try:
            t4_list = {c["seq"]: c for c in client.get("/api/level/book?book=live&tail=10").json()["entries"]}
            t4_one = client.get(f"/api/level/book/{regs['trial-4'] + 1}?book=live").json()["card"]
            t4_red = client.get(f"/api/level/book/{regs['trial-4'] + 1}?book=live&redacted=true").json()["card"]
        finally:
            os.environ[lb.BOOK_ENV] = str(bk)
        words4, note4 = lcl.not_adopted_words("trial-4"), lcl.not_adopted_note("trial-4")
        v4, r4 = t4_list[regs["trial-4"] + 1], t4_list[regs["trial-4"]]
        v3, r3 = t4_list[regs["trial-3"] + 1], t4_list[regs["trial-3"]]
        check(note4 is not None and note4.startswith("Trial-4 was a rule the owner never adopted")
              and v4["status"] == f"passed{words4}" and v4["of_record"] is False and v4["rule_note"] == note4
              and v4["rule_preset"] == "trial-4" and v4["verdict"] == "passed"
              and r4["status"] == f"registered{words4}" and r4["of_record"] is False and r4["rule_note"] == note4
              and t4_one["status"] == v4["status"] and t4_one["rule_note"] == note4 and t4_red["rule_note"] == note4
              and v4["name"] == "trial under trial-4, never adopted · under_four" == t4_one["name"] == t4_red["name"]
              and r4["name"] == "register trial under trial-4, never adopted · under_four"
              and v3["status"] == "passed" and v3["of_record"] is True and "rule_note" not in v3
              and v3["name"] == "trial of record · under_three" and r3["name"] == "register trial · under_three"
              and r3["status"] == "registered" and r3["of_record"] is True and "rule_note" not in r3,
              f"a trial registered under trial-4 is replayed with its rule in its name and status, not of record, in "
              f"the index and alone ({v4['name']!r}, {v4['status']!r}); a trial-3 trial beside it is a verdict of "
              f"record ({v3['name']!r}, {v3['status']!r})")

        # 7d. A recorded book is dated by the UTC date of its last whole line; a time with no UTC date (before year 1
        # or after year 9999 once put in UTC) gives no date, and no error
        lr_said: Dict[str, Any] = {}
        real_now = lb._now
        try:
            for i_lr, at_lr in enumerate(("2026-11-21T23:30:00-06:00", "0001-01-01T00:00:00+05:00",
                                          "9999-12-31T23:00:00-05:00")):
                bk_lr = tmp / f"last_run_{i_lr}.jsonl"
                lb._now = lambda at_lr=at_lr: at_lr  # type: ignore[assignment]
                lb.append("note", {"says": "a line"}, path=bk_lr)
                try:
                    lr_said[at_lr] = level_routes.last_run_words(bk_lr, lb.verify(bk_lr)["entries"])
                except Exception as exc:  # a check that fails, not one that ends the run
                    lr_said[at_lr] = f"RAISED {type(exc).__name__}"
        finally:
            lb._now = real_now  # type: ignore[assignment]
        check(lr_said == {"2026-11-21T23:30:00-06:00": "last run 22 Nov 2026, UTC", "0001-01-01T00:00:00+05:00": "",
                          "9999-12-31T23:00:00-05:00": ""},
              f"a recorded book's last line is dated in UTC, and one whose time has no UTC date is not dated "
              f"({lr_said})")

        # 8. Path traversal & foreign-origin guards
        r_bad_bk = client.get("/api/level/book?book=../../etc/passwd")
        check(r_bad_bk.status_code == 400, "unknown book id refused with HTTP 400")
        r_foreign = client.get("/api/level/status", headers={"Origin": "https://evil.example"})
        check(r_foreign.status_code == 403, f"foreign Origin refused with HTTP 403 (got {r_foreign.status_code})")

        # 9. A live book whose last line is cut short: the whole lines before it are still replayed
        n_whole = lb.verify(bk)["entries"]
        with open(bk, "ab") as f:
            f.write(b'{"seq": 9999, "kind": "note", "body": {"cut')
        r_cut1 = client.get("/api/level/book/1?book=live")
        r_cutl = client.get(f"/api/level/book?book=live&tail={min(n_whole, 3)}")
        check(r_cut1.status_code == 200 and r_cut1.json()["card"]["edit_linears"] == ["layers.2.mlp.down_proj"]
              and r_cut1.json()["verify"]["ok"] is False,
              f"replay of a whole line of a damaged book still answers, and says the book is not whole (got {r_cut1.status_code})")
        check(r_cutl.status_code == 200 and len(r_cutl.json()["entries"]) == min(n_whole, 3),
              f"the replay index of a damaged book still lists the whole lines asked for (got {r_cutl.status_code})")
    finally:
        if prev_bk is None:
            os.environ.pop(lb.BOOK_ENV, None)
        else:
            os.environ[lb.BOOK_ENV] = prev_bk


def run_section_3() -> None:
    print("Section 3: Lexicon/Vault wiring, modern-web-guidance compliance & zero kept-out words audit", flush=True)
    vault_txt = (FRONTEND / "src" / "screens" / "Vault.tsx").read_text(encoding="utf-8")
    cmp_txt = (FRONTEND / "src" / "screens" / "vault" / "ComparePanel.tsx").read_text(encoding="utf-8")
    lvl_txt = (FRONTEND / "src" / "screens" / "Levelling.tsx").read_text(encoding="utf-8")
    inc_txt = (FRONTEND / "src" / "screens" / "Incipit.tsx").read_text(encoding="utf-8")
    css_txt = (FRONTEND / "src" / "index.css").read_text(encoding="utf-8")
    lex_txt = (FRONTEND / "src" / "screens" / "Lexicon.tsx").read_text(encoding="utf-8")
    ent_txt = (FRONTEND / "src" / "screens" / "lexicon" / "entries.ts").read_text(encoding="utf-8")

    # Vault, Levelling, Incipit & modern-web-guidance compliance
    check('"compare"' in vault_txt and "<ComparePanel />" in vault_txt and "href.levelling()" in vault_txt,
          "Vault.tsx wires compare tab, ComparePanel, and link to #/levelling")
    check("export const Levelling" in lvl_txt and "<ComparePanel standalone" in lvl_txt
          and "/api/level/status" in lvl_txt,
          "Levelling.tsx exports Levelling, reads /api/level/status, and embeds standalone ComparePanel")
    check("standalone?: boolean" in cmp_txt and 'role: "tabpanel"' in cmp_txt,
          "ComparePanel.tsx supports standalone mode while preserving tabpanel semantics in Vault")
    check("href.levelling()" in inc_txt and "href.pad()" in inc_txt,
          "Incipit.tsx features Levelling and Mind Pad links")
    check("vault-tablist" in vault_txt and "aria-controls" not in vault_txt,
          "Vault.tsx uses single-row .vault-tablist and omits aria-controls per tabs guide")
    check('role="region"' in cmp_txt and 'tabIndex={0}' in cmp_txt and "lvl-table-wrap" in cmp_txt,
          "ComparePanel uses accessible scrollable region wrapper per responsive-table guide")
    check("@container (width < 600px)" in css_txt and "container-type: inline-size" in css_txt,
          "index.css defines @container stacked responsive table layout")
    check('aria-invalid={showError(' in cmp_txt and 'aria-describedby={showError(' in cmp_txt and 'aria-live="polite"' in cmp_txt,
          "ComparePanel syncs aria-invalid, dynamic aria-describedby, and single polite live region")

    # Lexicon Arbiter Row 30 + Phase 5 trial-of-record entry
    check('id="control-edit"' in lex_txt and 'id: "control-edit"' in ent_txt, "Lexicon adds control-edit entry and index")
    check("compare tab" in lex_txt and "never left on the model" in lex_txt,
          "Lexicon addresses 'An edit stays until you undo it' for transient compare readings")
    check(lex_txt.count('id="control-edit"') == 1, "Lexicon has exactly one control-edit entry (no duplicates)")
    check('id="trial-of-record"' in lex_txt and 'id: "trial-of-record"' in ent_txt
          and all(k in ent_txt for k in ('"dry-run"', '"re-run"', '"folded-form"', '"reworded-set"', '"not-run"')),
          "Lexicon adds trial-of-record entry and index/aliases for Phase 5 page words")
    check(lex_txt.count('id="trial-of-record"') == 1, "Lexicon has exactly one trial-of-record entry (no duplicates)")
    lex_flat = " ".join(lex_txt.split())
    check("a trial of the edit’s direction (the payload over every site either edit changes, equal up to a scale, "
          "sign included, with each entry at its own site or with a neuron’s scale one site at its down_proj column "
          "or up_proj row, or its gate_proj row at factor 0, and a neuron scaled to 0 that site alone)" in lex_flat
          and "(the same sites, its change up to a scale)" not in lex_flat
          and "or a reading of another edit that may change what it changes and that it cannot tell apart, refuses "
              "the trial too" in lex_flat and "a reading on its sites it cannot tell apart" not in lex_flat,
          "the Lexicon's trial of record says an edit's direction as the code compares it")
    check("{card.rule_note}" in cmp_txt, "the replay inspector prints a trial's rule_note")
    check("const notOfRecord = notOfRecordWords(card);" in cmp_txt and "{notOfRecord}</p>" in cmp_txt
          and 'card.note_type !== "trial_of_record" ?' not in cmp_txt,
          "the replay inspector prints the not-of-record line notOfRecordWords gives, for a trial-4 verdict too, and "
          "not only for a dry run and a re-run")
    check("recorded 31B claim check (${RECORDED_BOOK_LAST_RUN})" in cmp_txt
          and "Phase 3 verdicts ({RECORDED_BOOK_LAST_RUN}) offline" in cmp_txt and "head: RECORDED_BOOK_HEAD" in cmp_txt
          and not re.search(r"\(\d{1,2} (Nov|November) 20\d\d\)", cmp_txt) and "6cf3621dbee8c2a3" not in cmp_txt,
          "the offline picker entry and caption are dated, and headed, by compareRecorded.ts's constants, with no date "
          "or head written by hand")

    # Zero kept-out words across ALL 12 Levelling backend/CLI files AND all 3 new Phase 4 frontend files
    audit_files = [
        "backend/level_book.py", "backend/weight_edits.py", "backend/levelling.py",
        "backend/weight_reader.py", "backend/level_sandbox.py", "backend/level_session.py",
        "backend/level_mcp.py", "backend/level_briefs.py", "backend/level_claim.py",
        "backend/level_routes.py", "scripts/levelling.py", "scripts/level_recorded_cards.py",
        "frontend/src/screens/vault/compare.ts",
        "frontend/src/screens/vault/compareRecorded.ts",
        "frontend/src/screens/vault/ComparePanel.tsx",
        "frontend/src/screens/Levelling.tsx",
    ]
    for rel in audit_files:
        txt = (ROOT_DIR / rel).read_text(encoding="utf-8")
        hits = [m.group(0) for m in KEPT_OUT_RE.finditer(txt)]
        check(not hits, f"{rel} has zero kept-out words (found: {hits})")


def main() -> int:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="check-level-page-") as td:
        tmp = Path(td)
        run_section_1(tmp)
        run_section_2(tmp)
        run_section_3()
    elapsed = time.perf_counter() - t0
    print(f"\nPhase 4 CPU & interface checks complete in {elapsed:.1f} s: {PASSED} passed, {FAILED} failed [ran on CPU stand-ins].")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
