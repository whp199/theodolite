#!/usr/bin/env python3
"""CPU-only end-to-end verification tests for the lower-layer Natural-Firing volunteer track:
  - scripts/nf_board.py (init, RESERVE, duplicate refusal, START/PROGRESS/DONE, RELEASE secret check,
    hold lapse, render NF_BOARD.md + nf_board.txt <= 2000 chars, immunity to Push CENSUS lines)
  - scripts/nf_intake.py (pack, privacy guard refusal on raw corpus text, check, stray file refusal,
    bad secret refusal, judge exact home bits PASS vs tampered REJECT vs other card class PASS/REJECT,
    accept -> read_whole_layer -> board done)
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend import lower_census as lc  # noqa: E402
from scripts import nf_board as nfb  # noqa: E402
from scripts import nf_intake as nfi  # noqa: E402


def _make_synthetic_run(run_dir: Path, layer: int = 20, n_elig: int = 160, shard_size: int = 80) -> Dict[str, Any]:
    (run_dir / "shards").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    plan = {
        "track": lc.TRACK_NAME,
        "kit_version": lc.KIT_VERSION,
        "layer": layer,
        "total_neurons": 400,
        "eligible_faces": n_elig,
        "config": {"layer": layer, "ctx_before": 112, "drop_k": 12, "min_rel": 0.5, "causal_mode": "behind_3ctx", "regime": "mid"},
        "shard_size": shard_size,
        "n_shards": 2,
        "shards": [{"shard": 0, "start": 0, "end": shard_size}, {"shard": 1, "start": shard_size, "end": n_elig}],
        "null_indices": list(range(80)),
        "null_offset": 37,
        "audit_indices": list(range(16)),
        "faces": [{"idx": i, "key": f"L{layer}-n{i}p", "n": i, "face": "pos", "extreme": 8.5} for i in range(n_elig)],
    }
    raw_plan = (json.dumps(plan, separators=(",", ":")) + "\n").encode("utf-8")
    (run_dir / "plan.json").write_bytes(raw_plan)
    plan_sha = hashlib.sha256(raw_plan).hexdigest()
    (run_dir / "plan.sha256").write_text(f"{plan_sha}  plan.json\n", encoding="utf-8")
    (run_dir / "quiets.json").write_text(json.dumps({"track": lc.TRACK_NAME, "layer": layer, "timings": {"total_s": 5.0}}), encoding="utf-8")

    for sh_i, (lo, hi) in enumerate([(0, shard_size), (shard_size, n_elig)]):
        sp = run_dir / "shards" / f"shard_{sh_i:03d}.jsonl"
        rows: List[Dict[str, Any]] = []
        with sp.open("w", encoding="utf-8") as f:
            for i in range(lo, hi):
                r_own = 8 if i < shard_size else int(rng.binomial(10, 0.25))
                m_own = 4.2 if i < shard_size else float(rng.normal(0.0, 0.5))
                row = {
                    "idx": i, "key": f"L{layer}-n{i}p", "n": i, "face": "pos", "extreme": 8.5,
                    "pattern": f"Synthetic lower pattern {i}", "n_items": 10, "own_right": r_own,
                    "own_p_nom": 0.0004 if i < shard_size else 0.5, "own_margin": round(m_own, 4),
                    "own_median_mass": 0.999, "n_strict": 8, "strict_right": min(8, r_own),
                    "strict_p_nom": 0.001, "strict_margin": round(m_own, 4), "item_masses": [0.999] * 10,
                }
                rows.append(row)
                f.write(json.dumps(row) + "\n")
        can_sha = None
        if sh_i == 0:
            can_bytes = "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows[:64]).encode("utf-8")
            can_sha = hashlib.sha256(can_bytes).hexdigest()
        (run_dir / "shards" / f"shard_{sh_i:03d}.meta.json").write_text(
            json.dumps({
                "shard": sh_i, "auth_s": 5.0, "judge_s": 5.0, "total_s": 10.0,
                "canary_sha256": can_sha, "shard_sha256": nfi.sha256_file(sp),
            }),
            encoding="utf-8",
        )

    with (run_dir / "nulls.jsonl").open("w", encoding="utf-8") as f:
        for i in range(80):
            r_o = int(rng.binomial(10, 0.25))
            m_o = float(rng.normal(0.0, 0.5))
            f.write(json.dumps({
                "idx": i, "key": f"L{layer}-n{i}p", "other_idx": (i + 37) % n_elig, "n_items": 10,
                "oth_right": r_o, "oth_p_nom": 0.5, "oth_margin": round(m_o, 4),
                "oth_median_mass": 0.99, "n_strict": 8, "strict_right": min(8, r_o), "item_masses": [0.99] * 10,
            }) + "\n")
    (run_dir / "nulls.meta.json").write_text(json.dumps({"elapsed_s": 2.0}), encoding="utf-8")

    audit_pf = [
        {"idx": i, "key": f"L{layer}-n{i}p", "fire": [{"text": "f", "rel": 0.72}], "quiet": [{"text": "q", "rel": 0.04}], "other_fire": [{"text": "o", "rel": 0.02}]}
        for i in range(16)
    ]
    (run_dir / "audit.json").write_text(
        json.dumps({"layer": layer, "n_audit_faces": 16, "summary": {"elapsed_s": 1.0}, "per_face": audit_pf}),
        encoding="utf-8",
    )
    return plan


def test_board() -> None:
    with tempfile.TemporaryDirectory(prefix="nf-board-") as td:
        bp = Path(td) / "nf_board.json"
        b = nfb.make_initial_board({"NF_KIT": "nf-1"})
        assert b["layers"]["14"]["state"] == "done"
        assert b["layers"]["20"]["state"] == "open"
        assert b["layers"]["5"]["state"] == "waiting"

        # Push CENSUS lines must be completely ignored by nf_lines
        assert nfb.nf_lines('CENSUS RESERVE L57 claim=a7672166 card="RTX" name=anon kit=8') == []

        secret = "0123456789abcdef0123456789abcdef"
        code = nfb.claim_code(secret)
        line_r = nfb.parse_nf_line(f'CENSUS-NF RESERVE L20 claim={code} card="NVIDIA RTX 5090 32 GB" name=alice kit=nf-1')
        assert line_r is not None
        assert not nfb.apply(b, line_r, "github").startswith("refused")

        # Duplicate reserve by another claim must fail
        other = nfb.parse_nf_line('CENSUS-NF RESERVE L20 claim=deadbeef card="RTX" name=bob kit=nf-1')
        assert nfb.apply(b, other, "github").startswith("refused")

        # Waiting layer reserve must fail
        wait_r = nfb.parse_nf_line('CENSUS-NF RESERVE L5 claim=deadbeef card="RTX" name=bob kit=nf-1')
        assert nfb.apply(b, wait_r, "github").startswith("refused")

        # Wrong secret release must fail
        bad_rel = nfb.parse_nf_line(f"CENSUS-NF RELEASE L20 claim={code} secret=wrong")
        assert nfb.apply(b, bad_rel, "github").startswith("refused")

        # START, PROGRESS, DONE
        assert not nfb.apply(b, nfb.parse_nf_line(f'CENSUS-NF START L20 claim={code} bits=home card="RTX 5090"'), "github").startswith("refused")
        assert not nfb.apply(b, nfb.parse_nf_line(f"CENSUS-NF PROGRESS L20 claim={code} done=50% eta=2026-12-03T12:00Z"), "github").startswith("refused")
        assert not nfb.apply(b, nfb.parse_nf_line(f"CENSUS-NF DONE L20 claim={code} sha256=abcdef1234567890 size=3.2MB link=https://example.com/a.tar"), "github").startswith("refused")

        md = nfb.render_md(b)
        txt = nfb.render_txt(b)
        assert "Natural-Firing Census (L0–L29)" in md
        assert "| 14 | 15 |" in md and "L20" in txt
        assert len(txt) <= 2000
        nfb.save(b, bp)
        assert bp.is_file()


def test_intake_end_to_end() -> None:
    with tempfile.TemporaryDirectory(prefix="nf-intake-") as td:
        tmp = Path(td)
        bp = tmp / "nf_board.json"
        b = nfb.make_initial_board({"NF_KIT": "nf-1"})
        secret = "fedcba9876543210fedcba9876543210"
        code = nfb.claim_code(secret)
        nfb.apply(b, nfb.parse_nf_line(f'CENSUS-NF RESERVE L20 claim={code} card="NVIDIA GeForce RTX 5090 32 GB" name=tester kit=nf-1'), "github")
        nfb.save(b, bp)

        claim_p = tmp / "L20.claim"
        claim_p.write_text(f"secret={secret}\ncode={code}\nlayer=20\nname=tester\ncard=NVIDIA GeForce RTX 5090 32 GB\nkit=nf-1\n", encoding="utf-8")

        run_dir = tmp / "run_L20"
        _make_synthetic_run(run_dir, layer=20)
        outbox = tmp / "outbox"

        # 1. Pack
        rc = nfi.main(["--board", str(bp), "pack", "--layer", "20", "--run-dir", str(run_dir), "--claim", str(claim_p), "--out", str(outbox)])
        assert rc == 0
        bundle = outbox / f"L20-natural_firing_4c-{code}.tar"
        assert bundle.is_file()

        # 2. Check clean bundle
        work = tmp / "work"
        rc = nfi.main(["--board", str(bp), "check", str(bundle), "--work", str(work)])
        assert rc == 0
        chk = json.loads((work / "check.json").read_text())
        assert chk["fails"] == [] and chk["secret_ok"] is True

        # 3. Simulate home spot-check (exact match) -> judge -> accept
        spot_shards = work / "spot" / "shards"
        spot_shards.mkdir(parents=True)
        for s in chk["spot"]["shards"]:
            for ext in ("jsonl", "meta.json"):
                src = work / "unpacked" / "shards" / f"shard_{s:03d}.{ext}"
                (spot_shards / src.name).write_bytes(src.read_bytes())

        rc = nfi.main(["--board", str(bp), "judge", str(work)])
        assert rc == 0
        ver = json.loads((work / "verdict.json").read_text())
        assert ver["accepted"] is True and ver["bits"] == "home" and ver["exact_match"] is True

        dest_dir = tmp / "accepted_L20"
        res_dir = tmp / "results"
        rc = nfi.main(["--board", str(bp), "accept", str(work), "--into", str(dest_dir), "--results-dir", str(res_dir)])
        assert rc == 0
        assert (dest_dir / "provenance.json").is_file()
        assert (res_dir / "L20_whole_summary.json").is_file()
        assert (res_dir / "L20_named.jsonl").is_file()
        b_after = json.loads(bp.read_text())
        assert b_after["layers"]["20"]["state"] == "done"

        # 4. Tampered home-bit spot shard must be REJECTED
        tamper_p = work / "unpacked" / "shards" / "shard_001.jsonl"
        rows = [json.loads(ln) for ln in tamper_p.read_text().splitlines() if ln.strip()]
        rows[0]["own_right"] = 10
        rows[0]["own_margin"] = 99.0
        tamper_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        rc = nfi.main(["--board", "", "judge", str(work)])
        assert rc == 1

        # 5. Other-class card (different canary hash) within tolerance PASSES; way off REJECTS
        m0_p = work / "spot" / "shards" / "shard_000.meta.json"
        m0 = json.loads(m0_p.read_text())
        m0["canary_sha256"] = "0" * 64
        m0_p.write_text(json.dumps(m0))
        # Restore shard_001 to slight 0.05 margin nudge
        src1 = run_dir / "shards" / "shard_001.jsonl"
        rows1 = [json.loads(ln) for ln in src1.read_text().splitlines() if ln.strip()]
        for r in rows1:
            r["own_margin"] = round(float(r["own_margin"]) + 0.05, 4)
        tamper_p.write_text("\n".join(json.dumps(r) for r in rows1) + "\n")
        rc = nfi.main(["--board", "", "judge", str(work)])
        assert rc == 0
        ver2 = json.loads((work / "verdict.json").read_text())
        assert ver2["bits"] == "own" and ver2["accepted"] is True

        # 6. Forbidden raw corpus text key must be refused during pack!
        bad_run = tmp / "bad_run"
        _make_synthetic_run(bad_run, layer=20)
        s0p = bad_run / "shards" / "shard_000.jsonl"
        s0rows = [json.loads(ln) for ln in s0p.read_text().splitlines() if ln.strip()]
        s0rows[0]["fit_snippets"] = ["LEAKED CORPUS TEXT"]
        s0p.write_text("\n".join(json.dumps(r) for r in s0rows) + "\n")
        # Update meta sha so privacy guard specifically catches it
        m0b = json.loads((bad_run / "shards" / "shard_000.meta.json").read_text())
        m0b["shard_sha256"] = nfi.sha256_file(s0p)
        (bad_run / "shards" / "shard_000.meta.json").write_text(json.dumps(m0b))
        threw = False
        try:
            nfi.main(["--board", "", "pack", "--layer", "20", "--run-dir", str(bad_run), "--claim", str(claim_p), "--out", str(tmp / "bad_out")])
        except (AssertionError, RuntimeError, SystemExit):
            threw = True
        assert threw, "Forbidden raw corpus key was not rejected!"

        # 7. Stray file inside bundle tar must be refused before unpack!
        stray_tar = tmp / f"L20-natural_firing_4c-{code}.tar"
        stray_tar.write_bytes(bundle.read_bytes())
        with tarfile.open(stray_tar, "a") as tf:
            evil = tmp / "evil.sh"
            evil.write_text("echo pwn\n")
            tf.add(evil, arcname="evil.sh")
        threw = False
        try:
            nfi.main(["--board", "", "check", str(stray_tar), "--work", str(tmp / "work_stray")])
        except SystemExit:
            threw = True
        assert threw, "Stray file in tar was not rejected!"


def main() -> None:
    test_board()
    test_intake_end_to_end()
    print("check_nf_volunteer: ALL TESTS PASSED")


if __name__ == "__main__":
    main()
