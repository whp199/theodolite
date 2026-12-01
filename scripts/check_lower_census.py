#!/usr/bin/env python3
"""CPU verification tests for the lower-layer whole-layer census engine (`backend/lower_census.py`)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend import lower_census as lc  # noqa: E402


def test_fast_cut_span() -> None:
    row = np.array([10, 11, 2, 13, 14, 15, 16, 17, 1, 19], dtype=np.int32)
    is_mark = np.zeros(30, dtype=bool)
    is_mark[1] = True
    is_mark[2] = True
    s, e = lc._fast_cut_span(row, 10, at=5, before=4, after=4, is_mark=is_mark)
    assert (s, e) == (3, 8), f"Expected (3,8), got {(s, e)}"


def test_read_whole_layer_synthetic() -> None:
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "run"
        res_dir = Path(td) / "res"
        (out_dir / "shards").mkdir(parents=True)

        n_elig = 200
        rng = np.random.default_rng(7)
        plan = {
            "track": lc.TRACK_NAME,
            "kit_version": lc.KIT_VERSION,
            "layer": 14,
            "total_neurons": 400,
            "eligible_faces": n_elig,
            "config": {"layer": 14, "ctx_before": 60, "drop_k": 8, "min_rel": 0.5, "causal_mode": "behind_3ctx", "regime": "early_mid"},
            "shard_size": 100,
            "n_shards": 2,
            "shards": [{"shard": 0, "start": 0, "end": 100}, {"shard": 1, "start": 100, "end": 200}],
            "null_indices": list(range(100)),
            "null_offset": 37,
            "audit_indices": list(range(20)),
            "faces": [{"idx": i, "key": f"L14-n{i}p", "n": i, "face": "pos", "extreme": 10.0} for i in range(n_elig)],
        }
        (out_dir / "quiets.json").write_text(json.dumps({"timings": {"total_s": 12.5}}), encoding="utf-8")

        # Write 2 synthetic shards: first 100 faces strong signal (8/10), next 100 null (2-3/10)
        for sh_i, (lo, hi) in enumerate([(0, 100), (100, 200)]):
            with (out_dir / "shards" / f"shard_{sh_i:03d}.jsonl").open("w", encoding="utf-8") as f:
                for i in range(lo, hi):
                    r_own = 8 if i < 100 else int(rng.binomial(10, 0.25))
                    m_own = 3.5 if i < 100 else float(rng.normal(0.0, 0.6))
                    row = {
                        "idx": i, "key": f"L14-n{i}p", "n": i, "face": "pos", "extreme": 10.0,
                        "pattern": f"Synthetic pattern {i}", "n_items": 10, "own_right": r_own,
                        "own_p_nom": 0.0004 if i < 100 else 0.5, "own_margin": round(m_own, 4),
                        "own_median_mass": 0.999, "n_strict": 8, "strict_right": min(8, r_own),
                        "strict_p_nom": 0.001, "strict_margin": round(m_own, 4), "item_masses": [0.999] * 10,
                    }
                    f.write(json.dumps(row) + "\n")
            (out_dir / "shards" / f"shard_{sh_i:03d}.meta.json").write_text(
                json.dumps({"shard": sh_i, "auth_s": 10.0, "judge_s": 10.0, "total_s": 20.0, "canary_sha256": "abc" if sh_i == 0 else None}),
                encoding="utf-8",
            )

        with (out_dir / "nulls.jsonl").open("w", encoding="utf-8") as f:
            for i in range(100):
                r_o = int(rng.binomial(10, 0.25))
                m_o = float(rng.normal(0.0, 0.6))
                rec = {
                    "idx": i, "key": f"L14-n{i}p", "other_idx": (i + 37) % n_elig, "n_items": 10,
                    "oth_right": r_o, "oth_p_nom": 0.5, "oth_margin": round(m_o, 4),
                    "oth_median_mass": 0.995, "n_strict": 8, "strict_right": min(8, r_o), "item_masses": [0.995] * 10,
                }
                f.write(json.dumps(rec) + "\n")
        (out_dir / "nulls.meta.json").write_text(json.dumps({"elapsed_s": 5.0}), encoding="utf-8")

        audit_pf = [
            {"idx": i, "key": f"L14-n{i}p", "fire": [{"text": "f", "rel": 0.7}], "quiet": [{"text": "q", "rel": 0.05}], "other_fire": [{"text": "o", "rel": 0.02}]}
            for i in range(20)
        ]
        (out_dir / "audit.json").write_text(json.dumps({"layer": 14, "n_audit_faces": 20, "summary": {"elapsed_s": 4.0}, "per_face": audit_pf}), encoding="utf-8")

        s = lc.read_whole_layer(plan, out_dir, res_dir, trial_faces_path=Path(td) / "nonexistent.txt")
        assert s["yield_whole"]["emp_q05_count"] >= 95, s["yield_whole"]
        assert s["yield_whole"]["margin_fdp05_count"] >= 95, s["yield_whole"]
        assert s["yield_whole"]["null_q05_rate"] <= 0.05, s["yield_whole"]
        assert (res_dir / "L14_named.jsonl").is_file()
        assert (res_dir / "L14_whole_summary.json").is_file()


def test_encode_four_choice() -> None:
    class _FakeTok:
        def encode(self, s: str, add_special_tokens: bool = False) -> list:
            return [7925, 236787] if s == "Answer:" else [999]

    class _FakeRT:
        tokenizer = _FakeTok()
        def compose_prompt(self, pmt: str, system: str = "", chat: bool = True, thinking: bool = False) -> str:
            return f"SYS:{pmt}"
        def tokenize_prompt(self, s: str) -> list:
            return [1, 2, 3]

    rt = _FakeRT()
    assert lc._encode_four_choice(rt, "hi", "") == [1, 2, 3]
    assert lc._encode_four_choice(rt, "hi", "Answer:") == [1, 2, 3, 7925, 236787]


def main() -> None:
    test_fast_cut_span()
    test_encode_four_choice()
    test_read_whole_layer_synthetic()
    print("check_lower_census: ALL TESTS PASSED")


if __name__ == "__main__":
    main()
