#!/usr/bin/env python3
"""CPU verification tests for the `in_use_4c_trial` lower-layer confirmatory pipeline."""
from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.in_use_4c_trial import (  # noqa: E402
    assert_no_forbidden_keys,
    check_sumfile,
    evaluate_gates,
    layer_config,
    load_face_list,
)


def test_layer_configs() -> None:
    assert layer_config(2) == {"layer": 2, "ctx_before": 60, "drop_k": 8, "min_rel": 0.5, "causal_mode": "behind_3ctx", "regime": "early_mid"}
    assert layer_config(10)["min_rel"] == 0.3 and layer_config(10)["ctx_before"] == 60
    assert layer_config(20)["ctx_before"] == 112 and layer_config(20)["causal_mode"] == "behind_3ctx"
    assert layer_config(26)["ctx_before"] == 160 and layer_config(26)["causal_mode"] == "written_long" and layer_config(26)["regime"] == "long_ctx"
    assert layer_config(29)["ctx_before"] == 160 and layer_config(29)["causal_mode"] == "written_long"


def test_gate_evaluator_pass_and_failures() -> None:
    ok_4c = {"faces_ge8": 62, "pooled_median_mass": 0.99, "own_minus_other": 0.24, "wilcoxon_acc_p": 1e-6, "margin_mw_p": 1e-6, "margin_fdp05_rate": 0.25}
    ok_s = {"own_share": 0.52, "mean_other_share": 0.27, "wilcoxon_acc_p": 5e-4}
    ok_aud = {"emp_q10_rate": 0.35, "emp_q05_rate": 0.28, "other_q05_counts": [0, 1, 0], "acc_fdp05_rate": 0.15}
    ok_em = {"mean_fire_rel": 0.30, "mean_quiet_rel": 0.08, "mean_other_rel": 0.03, "wilcoxon_fire_gt_quiet_p": 1e-5, "quiet_fire_rate": 0.04, "other_fire_rate": 0.01, "lift_fdp05_vs_other_rate": 0.35}
    ok_lc = {"mean_fire_rel": 0.22, "mean_quiet_rel": 0.08, "mean_other_rel": 0.09, "paired_fire_gt_quiet_rate": 0.72, "wilcoxon_fire_gt_quiet_p": 5e-4, "quiet_fire_rate": 0.0, "other_fire_rate": 0.0, "cond_4c_q10": {"pass": {"mean_fire": 0.30, "mean_quiet": 0.07}, "fail": {"mean_fire": 0.16, "mean_quiet": 0.10}}}

    # Pass both regimes
    assert evaluate_gates(cfg=layer_config(14), n_faces=64, res_4c=ok_4c, res_4c_strict=ok_s, audit_4c=ok_aud, res_causal=ok_em, own_holds_ge_minrel=0.92, g4_provenance_ok=True)["passed"]
    assert evaluate_gates(cfg=layer_config(29), n_faces=64, res_4c=ok_4c, res_4c_strict=ok_s, audit_4c=ok_aud, res_causal=ok_lc, own_holds_ge_minrel=0.80, g4_provenance_ok=True)["passed"]

    # Low mass fails G1
    bad_mass = {**ok_4c, "pooled_median_mass": 0.45}
    g = evaluate_gates(cfg=layer_config(10), n_faces=64, res_4c=bad_mass, res_4c_strict=ok_s, audit_4c=ok_aud, res_causal=ok_em, own_holds_ge_minrel=0.95, g4_provenance_ok=True)
    assert not g["G1"]["pass"] and not g["passed"]

    # High null false-discovery rate fails G2
    bad_null = {**ok_aud, "other_q05_counts": [3, 4, 3]}
    g = evaluate_gates(cfg=layer_config(20), n_faces=64, res_4c=ok_4c, res_4c_strict=ok_s, audit_4c=bad_null, res_causal=ok_em, own_holds_ge_minrel=0.92, g4_provenance_ok=True)
    assert not g["G2"]["pass"] and not g["passed"]

    # Strict same-token failure fails G2
    bad_strict = {**ok_s, "own_share": 0.30, "mean_other_share": 0.27}
    g = evaluate_gates(cfg=layer_config(26), n_faces=64, res_4c=ok_4c, res_4c_strict=bad_strict, audit_4c=ok_aud, res_causal=ok_lc, own_holds_ge_minrel=0.79, g4_provenance_ok=True)
    assert not g["G2"]["pass"] and not g["passed"]

    # Inverted conditional lift fails G3 on long_ctx
    bad_cond = {**ok_lc, "cond_4c_q10": {"pass": {"mean_fire": 0.12, "mean_quiet": 0.10}, "fail": {"mean_fire": 0.28, "mean_quiet": 0.08}}}
    g = evaluate_gates(cfg=layer_config(29), n_faces=64, res_4c=ok_4c, res_4c_strict=ok_s, audit_4c=ok_aud, res_causal=bad_cond, own_holds_ge_minrel=0.80, g4_provenance_ok=True)
    assert not g["G3"]["pass"] and not g["passed"]

    # Dirty provenance fails G4
    g = evaluate_gates(cfg=layer_config(2), n_faces=64, res_4c=ok_4c, res_4c_strict=ok_s, audit_4c=ok_aud, res_causal=ok_em, own_holds_ge_minrel=0.98, g4_provenance_ok=False)
    assert not g["G4"]["pass"] and not g["passed"]


def test_tamper_and_privacy_guards() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        f = p / "x.txt"
        f.write_text("abc\n", encoding="utf-8")
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        sf = p / "SHA256SUMS"
        sf.write_text(f"{h}  x.txt\n", encoding="utf-8")
        assert check_sumfile(sf, p)[0] is True
        f.write_text("tampered\n", encoding="utf-8")
        assert check_sumfile(sf, p)[0] is False

    assert_no_forbidden_keys({"pattern": "clean", "fire": [{"text": "synthetic"}]})
    try:
        assert_no_forbidden_keys({"nested": {"kept_tail": "raw corpus"}})
        raise AssertionError("Expected privacy guard error")
    except RuntimeError:
        pass


def test_prereg_faces_and_hashes_if_present() -> None:
    prereg_dir = REPO_ROOT / "experiments/results/in_use_4c_trial/prereg"
    if not (prereg_dir / "SHA256SUMS").is_file():
        return
    ok_p, errs_p = check_sumfile(prereg_dir / "SHA256SUMS", prereg_dir)
    assert ok_p, f"SHA256SUMS failed: {errs_p}"
    ok_c, errs_c = check_sumfile(prereg_dir / "CODE_SHA256SUMS", REPO_ROOT)
    assert ok_c, f"CODE_SHA256SUMS failed: {errs_c}"

    # Import exclusion loader to assert zero overlap
    sys.path.insert(0, str(prereg_dir))
    import draw_faces  # type: ignore

    excl = draw_faces.load_all_prior_exclusions()
    for l in (2, 10, 14, 20, 26, 29):
        faces = load_face_list(prereg_dir / f"faces_L{l}.txt", l)
        assert len(faces) == 64, f"L{l}: expected 64 faces, got {len(faces)}"
        ns = [n for n, _ in faces]
        assert len(set(ns)) == 64, f"L{l}: duplicate neurons"
        assert not ({(l, n) for n in ns} & excl), f"L{l}: overlaps prior exploratory/trial faces"


def main() -> None:
    test_layer_configs()
    test_gate_evaluator_pass_and_failures()
    test_tamper_and_privacy_guards()
    test_prereg_faces_and_hashes_if_present()
    print("check_in_use_4c_trial: ALL TESTS PASSED")


if __name__ == "__main__":
    main()
