#!/usr/bin/env python3
"""Export the 60-layer Gemma-4-31B-it Theodolite Census to Hugging Face Tier-1 Parquet & Neuronpedia format.

Produces reproducible, Apache-2.0 Parquet subsets + Neuronpedia-compatible JSONL + HF Dataset Card:
  - data/layer_manifest/train-00000-of-00001.parquet           (60 rows, L0-L59)
  - data/lower_natural_firing/train-00000-of-00001.parquet     (472,591 eligible faces, L0-L29)
  - data/lower_deranged_nulls/train-00000-of-00001.parquet     (61,440 deranged null evaluations, L0-L29)
  - data/lower_causal_audits/train-00000-of-00001.parquet      (3,840 counterfactual causal audits, L0-L29)
  - data/upper_push_units/train-00000-of-00001.parquet         (706,560 rows = 645,120 neurons + 61,440 controls, L30-L59)
  - data/neuronpedia_explanations/train-00000-of-00001.parquet (344,749 validated explanations, L0-L59)
  - neuronpedia/explanations.jsonl.gz                          (standard Neuronpedia bulk JSONL)
  - README.md                                                  (HF Dataset Card with YAML configs)
  - export_manifest.json                                       (checksums, row counts, schema audit)

Privacy invariant: enforces `assert_no_forbidden_keys` from `scripts/in_use_4c_trial.py` on every
source record, every emitted lower-layer record, and every exported Parquet column name so zero raw
corpus text can ever enter the export.

Usage:
  .venv/bin/python scripts/export_hf_census.py \
      --atlas-dir /home/eric/bin/ai/theodolite2/atlas_data \
      --out-dir /home/eric/bin/ai/theodolite2/atlas_data/exports/hf_census \
      --repo-id anon135/theodolite-gemma4-31b-census
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend import census as cz  # noqa: E402
from backend import input_census as ic  # noqa: E402
from backend import lower_census as lc  # noqa: E402
from scripts.in_use_4c_trial import (  # noqa: E402
    FORBIDDEN_CORPUS_KEYS,
    assert_no_forbidden_keys,
    sha256_file,
)
from scripts.in_use_pattern_trial import _bh_pvals  # noqa: E402
from scripts.lower_layer_pattern_pilot import binom_tail_p  # noqa: E402

MODEL_ID = "google/gemma-4-31B-it-qat-w4a16-ct"
DEFAULT_MODEL_COMMIT_SHA = "52f3f65bc7a02d555763bc923bd1d9094898219d"
NEURONPEDIA_MODEL_ID = "gemma-4-31b-it"
TOTAL_NEURONS_PER_LAYER = 21_504
N_LAYERS = 60
HIDDEN_SIZE = 5_376
VOCAB_SIZE = 262_144
DEFAULT_REPO_ID = "anon135/theodolite-gemma4-31b-census"
ROW_GROUP_SIZE = 32_768


# --------------------------------------------------------------------------- helpers

def detect_model_commit_sha(override: Optional[str] = None) -> str:
    if override:
        return override.strip()
    cache_ref = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--google--gemma-4-31B-it-qat-w4a16-ct"
        / "refs"
        / "main"
    )
    try:
        if cache_ref.is_file():
            sha = cache_ref.read_text(encoding="utf-8").strip()
            if sha:
                return sha
    except OSError:
        pass
    return DEFAULT_MODEL_COMMIT_SHA


def parse_face_key(key: str) -> Tuple[int, int, str]:
    m = re.fullmatch(r"L(\d+)-n(\d+)([pm])", key)
    if not m:
        raise ValueError(f"Unexpected face key format: {key!r}")
    return int(m.group(1)), int(m.group(2)), ("pos" if m.group(3) == "p" else "neg")


def parse_kit_from_provenance(prov: Dict[str, Any]) -> str:
    if not prov:
        return "home"
    if prov.get("kit"):
        return str(prov["kit"])
    what = str(prov.get("what", ""))
    m = re.search(r"\bkit\s+(\d+)\b", what)
    if m:
        return f"kit-{m.group(1)}"
    return "volunteer"


def normalize_volunteer_credit(
    *,
    layer: int,
    side: str,
    prov: Dict[str, Any],
    board_layer: Dict[str, Any],
    claim_entry: Optional[Dict[str, Any]],
) -> Tuple[str, str, Optional[bool], Optional[str], Optional[str]]:
    """Return (volunteer_credit, bits_class, bit_exact_match, claim_code, bundle_sha256)."""
    if not prov:
        by = str(board_layer.get("by", "home card"))
        if "RunPod" in by or "owner" in by:
            return "owner (RunPod)", "owner_runpod", None, None, None
        return "home card (owner)", "home", None, None, None

    name = str(prov.get("name") or "anon")
    claim = str(prov.get("claim") or "")
    bits = str(prov.get("bits") or "own")
    bundle_sha = str(prov.get("bundle_sha256") or "") or None
    link = str((claim_entry or {}).get("link") or "")

    # Respect volunteer naming on board while accurately crediting @Zlorthishen
    # (whose GitHub releases contributed 25/25 lower volunteer layers and 6 upper layers).
    if name == "anon" and "github.com/Zlorthishen/" in link:
        credit = f"@Zlorthishen (anon {claim})"
    elif name == "anon":
        credit = f"anon {claim}"
    else:
        credit = f"{name} ({claim})" if claim else name

    if side == "input":
        exact = bool((prov.get("verdict") or {}).get("exact_match", bits == "home"))
    else:
        exact = True if bits == "home" else False

    return credit, bits, exact, (claim or None), bundle_sha


def assert_schema_clean(schema: pa.Schema, table_name: str) -> None:
    bad = [f.name for f in schema if f.name in FORBIDDEN_CORPUS_KEYS]
    if bad:
        raise RuntimeError(f"Privacy guard tripped on schema {table_name}: forbidden columns {bad}")


def write_parquet(table: pa.Table, path: Path, *, row_group_size: int = ROW_GROUP_SIZE) -> Dict[str, Any]:
    assert_schema_clean(table.schema, path.parent.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(
        table,
        tmp,
        compression="zstd",
        compression_level=3,
        row_group_size=row_group_size,
        use_dictionary=True,
        write_statistics=True,
    )
    os.replace(tmp, path)
    return {
        "path": str(path),
        "rows": table.num_rows,
        "columns": table.num_columns,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "schema": {f.name: str(f.type) for f in table.schema},
    }


def load_board_maps(repo_root: Path) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[Tuple[int, str], Dict[str, Any]], Dict[Tuple[int, str], Dict[str, Any]]]:
    push_board = json.loads((repo_root / "volunteers" / "board.json").read_text(encoding="utf-8"))
    nf_board = json.loads((repo_root / "volunteers" / "nf_board.json").read_text(encoding="utf-8"))
    push_claims = {
        (int(c["layer"]), str(c["code"])): c
        for c in push_board.get("claims", [])
        if c.get("state") == "accepted"
    }
    nf_claims = {
        (int(c["layer"]), str(c["code"])): c
        for c in nf_board.get("claims", [])
        if c.get("state") == "accepted"
    }
    return push_board, nf_board, push_claims, nf_claims


# --------------------------------------------------------------------------- Lower half (L0-L29)

def build_lower_tables(
    atlas_dir: Path,
    results_dir: Path,
    nf_board: Dict[str, Any],
    nf_claims: Dict[Tuple[int, str], Dict[str, Any]],
    model_commit_sha: str,
) -> Tuple[pa.Table, pa.Table, pa.Table, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build lower_natural_firing, lower_deranged_nulls, lower_causal_audits, manifest rows, and NP records."""
    nf_root = atlas_dir / "census" / "natural_firing"
    lwp_root = results_dir / "lower_whole_pilot"

    nf_records: List[Dict[str, Any]] = []
    null_records: List[Dict[str, Any]] = []
    audit_records: List[Dict[str, Any]] = []
    manifest_rows: List[Dict[str, Any]] = []
    np_lower_rows: List[Dict[str, Any]] = []

    for layer in range(30):
        ldir = nf_root / f"L{layer}"
        plan = json.loads((ldir / "plan.json").read_text(encoding="utf-8"))
        assert_no_forbidden_keys(plan)
        summary = json.loads((lwp_root / f"L{layer}_whole_summary.json").read_text(encoding="utf-8"))
        assert_no_forbidden_keys(summary)
        named_disk = [
            json.loads(ln)
            for ln in (lwp_root / f"L{layer}_named.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

        all_rows = lc.load_all_shard_rows(plan, ldir)
        for r in all_rows:
            assert_no_forbidden_keys(r)

        null_rows = [
            json.loads(ln)
            for ln in (ldir / "nulls.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        for nr in null_rows:
            assert_no_forbidden_keys(nr)

        audit_obj = json.loads((ldir / "audit.json").read_text(encoding="utf-8"))
        assert_no_forbidden_keys(audit_obj)

        prov_path = ldir / "provenance.json"
        prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else {}
        if prov:
            assert_no_forbidden_keys(prov)

        # Recompute exact BH q_emp, q_nom, and empirical FDP masks identically to backend/lower_census.py
        null_items = sum(int(r["n_items"]) for r in null_rows)
        null_right = sum(int(r["oth_right"]) for r in null_rows)
        null_share = null_right / max(null_items, 1)
        p0_emp = max(0.25, null_share)

        ge8_rows = [r for r in all_rows if int(r["n_items"]) >= 8]
        ge8_nulls = [r for r in null_rows if int(r["n_items"]) >= 8]
        qs_nom = _bh_pvals([binom_tail_p(int(r["own_right"]), int(r["n_items"]), p0=0.25) for r in ge8_rows])
        qs_emp = _bh_pvals([binom_tail_p(int(r["own_right"]), int(r["n_items"]), p0=p0_emp) for r in ge8_rows])

        own_margins = np.asarray([float(r["own_margin"]) for r in ge8_rows], dtype=np.float64)
        null_margins = np.asarray([float(r["oth_margin"]) for r in ge8_nulls], dtype=np.float64)
        own_accs = np.asarray([int(r["own_right"]) / int(r["n_items"]) for r in ge8_rows], dtype=np.float64)
        null_accs = np.asarray([int(r["oth_right"]) / int(r["n_items"]) for r in ge8_nulls], dtype=np.float64)

        m_fdp05_mask = ic.empirical_fdp_1d(own_margins, null_margins, alpha=0.05)["selected_mask"]
        a_fdp05_mask = ic.empirical_fdp_1d(own_accs - 0.25, null_accs - 0.25, alpha=0.05)["selected_mask"]

        ge8_stats: Dict[int, Tuple[float, float, bool, bool, bool, bool]] = {}
        for i, r in enumerate(ge8_rows):
            qe = round(float(qs_emp[i]), 6)
            qn = round(float(qs_nom[i]), 6)
            ge8_stats[int(r["idx"])] = (
                qe,
                qn,
                float(qs_emp[i]) <= 0.05,
                float(qs_emp[i]) <= 0.10,
                bool(m_fdp05_mask[i]),
                bool(a_fdp05_mask[i]),
            )

        cfg = summary["config"]
        kit_ver = str(summary.get("kit_version") or "nf-2")
        regime = str(cfg["regime"])
        ctx_before = int(cfg["ctx_before"])
        min_rel = float(cfg["min_rel"])
        causal_mode = str(cfg["causal_mode"])

        by_idx: Dict[int, Dict[str, Any]] = {}
        layer_union_keys: List[str] = []
        c_q05 = c_q10 = c_m05 = c_a05 = c_union = 0

        # Emit ALL eligible faces sorted by (neuron, face)
        for r in sorted(all_rows, key=lambda x: (int(x["n"]), str(x["face"]))):
            idx = int(r["idx"])
            n_it = int(r["n_items"])
            own_r = int(r["own_right"])
            eligible_ge8 = idx in ge8_stats
            if eligible_ge8:
                qe, qn, p_q05, p_q10, p_m05, p_a05 = ge8_stats[idx]
            else:
                qe = qn = None
                p_q05 = p_q10 = p_m05 = p_a05 = False
            p_union = bool(p_q05 or p_m05)
            c_q05 += int(p_q05)
            c_q10 += int(p_q10)
            c_m05 += int(p_m05)
            c_a05 += int(p_a05)
            c_union += int(p_union)

            own_acc = round(own_r / n_it, 6) if n_it > 0 else None
            rec = {
                "layer": layer,
                "page": layer + 1,
                "neuron": int(r["n"]),
                "face": str(r["face"]),
                "key": str(r["key"]),
                "idx": idx,
                "track": lc.TRACK_NAME,
                "kit": kit_ver,
                "regime": regime,
                "ctx_before": ctx_before,
                "min_rel": float(min_rel),
                "extreme": float(r["extreme"]),
                "pattern": str(r["pattern"]),
                "n_items": n_it,
                "eligible_ge8": eligible_ge8,
                "own_right": own_r,
                "own_acc": own_acc,
                "own_margin": float(r["own_margin"]),
                "own_p_nom": float(r["own_p_nom"]),
                "own_median_mass": float(r["own_median_mass"]),
                "n_strict": int(r["n_strict"]),
                "strict_right": int(r["strict_right"]),
                "strict_p_nom": float(r["strict_p_nom"]),
                "strict_margin": float(r["strict_margin"]),
                "q_emp": qe,
                "q_nom": qn,
                "pass_emp_q05": p_q05,
                "pass_emp_q10": p_q10,
                "pass_margin_fdp05": p_m05,
                "pass_acc_fdp05": p_a05,
                "pass_named_union": p_union,
                "item_masses": [float(m) for m in r["item_masses"]],
            }
            assert_no_forbidden_keys(rec)
            nf_records.append(rec)
            by_idx[idx] = rec

            if p_union:
                layer_union_keys.append(rec["key"])
                np_lower_rows.append(
                    {
                        "modelId": NEURONPEDIA_MODEL_ID,
                        "layer": f"{layer}-mlp-theodolite-nf",
                        "index": rec["neuron"],
                        "description": rec["pattern"],
                        "explanationType": "theodolite_natural_firing_4c",
                        "scores": {
                            "q_emp": qe,
                            "own_acc": own_acc,
                            "own_margin": float(rec["own_margin"]),
                            "pass_emp_q05": p_q05,
                            "pass_margin_fdp05": p_m05,
                            "mass": None,
                            "z": None,
                            "p": None,
                            "q": None,
                            "null_pct": None,
                            "beats_all_controls": None,
                            "doses_calibrated": None,
                            "u2_pass_2a": None,
                            "u2_pass_2b": None,
                        },
                        "layer_num": layer,
                        "page": layer + 1,
                        "face": rec["face"],
                        "side": "input",
                        "hf_model_id": MODEL_ID,
                    }
                )

        # Strict exact cross-check against L{layer}_whole_summary.json and L{layer}_named.jsonl
        y = summary["yield_whole"]
        assert (c_q05, c_q10, c_m05, c_a05, c_union) == (
            int(y["emp_q05_count"]),
            int(y["emp_q10_count"]),
            int(y["margin_fdp05_count"]),
            int(y["acc_fdp05_count"]),
            int(y["named_union_count"]),
        ), f"L{layer} yield mismatch: {(c_q05, c_q10, c_m05, c_a05, c_union)} vs {y}"
        assert set(layer_union_keys) == {d["key"] for d in named_disk}, f"L{layer} named_union key set mismatch"

        # Deranged nulls (2,048 rows/layer)
        assert len(null_rows) == 2048, f"L{layer} expected 2048 nulls, got {len(null_rows)}"
        for nr in null_rows:
            idx = int(nr["idx"])
            oth_idx = int(nr["other_idx"])
            l_chk, neu_id, face_s = parse_face_key(str(nr["key"]))
            assert l_chk == layer
            oth_rec = by_idx[oth_idx]
            n_it = int(nr["n_items"])
            oth_r = int(nr["oth_right"])
            nrec = {
                "layer": layer,
                "page": layer + 1,
                "idx": idx,
                "key": str(nr["key"]),
                "neuron": neu_id,
                "face": face_s,
                "other_idx": oth_idx,
                "other_key": str(oth_rec["key"]),
                "n_items": n_it,
                "oth_right": oth_r,
                "oth_acc": round(oth_r / n_it, 6) if n_it > 0 else None,
                "oth_p_nom": float(nr["oth_p_nom"]),
                "oth_margin": float(nr["oth_margin"]),
                "oth_median_mass": float(nr["oth_median_mass"]),
                "n_strict": int(nr["n_strict"]),
                "strict_right": int(nr["strict_right"]),
                "item_masses": [float(m) for m in nr["item_masses"]],
            }
            assert_no_forbidden_keys(nrec)
            null_records.append(nrec)

        # Causal audits (128 faces/layer; synthetic model-generated counterfactuals ONLY)
        per_face = audit_obj.get("per_face") or []
        assert len(per_face) == 128, f"L{layer} expected 128 audit faces, got {len(per_face)}"
        for af in per_face:
            idx = int(af["idx"])
            src = by_idx[idx]
            fire_list = af.get("fire") or []
            quiet_list = af.get("quiet") or []
            oth_list = af.get("other_fire") or []
            f_rels = [float(x["rel"]) for x in fire_list]
            q_rels = [float(x["rel"]) for x in quiet_list]
            o_rels = [float(x["rel"]) for x in oth_list]
            f_texts = [str(x["text"]) for x in fire_list]
            q_texts = [str(x["text"]) for x in quiet_list]
            o_texts = [str(x["text"]) for x in oth_list]
            f_hits = sum(1 for v in f_rels if v >= 0.5)
            q_hits = sum(1 for v in q_rels if v >= 0.5)
            p_tot = min(len(f_rels), len(q_rels))
            p_wins = sum(1 for a, b in zip(f_rels, q_rels) if a > b)
            arec = {
                "layer": layer,
                "page": layer + 1,
                "idx": idx,
                "key": str(af["key"]),
                "neuron": int(src["neuron"]),
                "face": str(src["face"]),
                "causal_mode": causal_mode,
                "min_rel": float(min_rel),
                "pattern": str(src["pattern"]),
                "q_emp": src["q_emp"],
                "pass_emp_q05": bool(src["pass_emp_q05"]),
                "pass_margin_fdp05": bool(src["pass_margin_fdp05"]),
                "n_fire": len(f_rels),
                "n_quiet": len(q_rels),
                "n_other_fire": len(o_rels),
                "mean_fire_rel": round(float(np.mean(f_rels)), 4) if f_rels else None,
                "mean_quiet_rel": round(float(np.mean(q_rels)), 4) if q_rels else None,
                "mean_other_fire_rel": round(float(np.mean(o_rels)), 4) if o_rels else None,
                "max_fire_rel": round(float(np.max(f_rels)), 4) if f_rels else None,
                "max_quiet_rel": round(float(np.max(q_rels)), 4) if q_rels else None,
                "fire_hits_ge05": f_hits,
                "quiet_hits_ge05": q_hits,
                "pair_wins": p_wins,
                "pair_total": p_tot,
                "clean_2of3_0quiet": bool(f_hits >= 2 and q_hits == 0),
                "fire_rels": f_rels,
                "quiet_rels": q_rels,
                "other_fire_rels": o_rels,
                "fire_texts": f_texts,
                "quiet_texts": q_texts,
                "other_fire_texts": o_texts,
            }
            assert_no_forbidden_keys(arec)
            audit_records.append(arec)

        # Layer manifest row (L0-L29)
        board_layer = (nf_board.get("layers") or {}).get(str(layer), {})
        claim_entry = nf_claims.get((layer, str(prov.get("claim") or ""))) if prov else None
        vol_credit, bits_cls, bit_exact, claim_code, bundle_sha = normalize_volunteer_credit(
            layer=layer, side="input", prov=prov, board_layer=board_layer, claim_entry=claim_entry
        )
        hw_card = str(prov.get("card") or board_layer.get("card") or "")
        jw = summary["judge_whole"]
        ca = summary["causality_audit"]
        cal_note = (
            "nf-1 pilot (pre-forced Answer: prefix); empirical deranged-null calibrated"
            if kit_ver == "nf-1"
            else f"{kit_ver} with forced 'Answer:' judge prefix; empirical deranged-null calibrated (2,048 nulls)"
        )
        manifest_rows.append(
            {
                "layer": layer,
                "page": layer + 1,
                "model_id": MODEL_ID,
                "model_commit_sha": model_commit_sha,
                "total_neurons": TOTAL_NEURONS_PER_LAYER,
                "side": "input",
                "track": lc.TRACK_NAME,
                "regime": regime,
                "design": lc.TRACK_NAME,
                "kit": kit_ver,
                "doses_calibrated": None,
                "calibration_status": "empirical_null_calibrated",
                "calibration_note": cal_note,
                "dose_unit": None,
                "doses_json": None,
                "ctx_before": ctx_before,
                "min_rel": float(min_rel),
                "causal_mode": causal_mode,
                "eligible_units": int(summary["eligible_faces"]),
                "evaluated_units": int(summary["faces_ge8"]),
                "primary_yield_count": int(y["emp_q05_count"]),
                "primary_yield_rate": round(int(y["emp_q05_count"]) / TOTAL_NEURONS_PER_LAYER, 6),
                "nf_emp_q05_count": int(y["emp_q05_count"]),
                "nf_emp_q10_count": int(y["emp_q10_count"]),
                "nf_margin_fdp05_count": int(y["margin_fdp05_count"]),
                "nf_acc_fdp05_count": int(y["acc_fdp05_count"]),
                "nf_named_union_count": int(y["named_union_count"]),
                "nf_own_share": float(jw["own_share"]),
                "nf_null_share": float(jw["null_share"]),
                "nf_own_minus_null": float(jw["own_minus_null"]),
                "nf_strict_lead": float(jw["strict_lead"]),
                "nf_p0_emp": float(y["p0_emp"]),
                "nf_null_q05_rate": float(y["null_q05_rate"]),
                "nf_null_q10_rate": float(y["null_q10_rate"]),
                "nf_margin_auc": float(jw["margin_auc"]),
                "nf_causal_fire_rate": float(ca["fire_rate"]),
                "nf_causal_quiet_rate": float(ca["quiet_fire_rate"]),
                "nf_causal_other_rate": float(ca["other_fire_rate"]),
                "nf_causal_pair_win": float(ca["paired_fire_gt_quiet_rate"]),
                "nf_causal_wilcoxon_p": float(ca["wilcoxon_fire_gt_quiet_p"]),
                "nf_causal_lift_fdp05_rate": float(ca["lift_fdp05_vs_other_rate"]),
                "nf_causal_own_holds_ge_minrel": float(ca["own_holds_ge_minrel"]),
                "nf_gpu_hours": float(summary["timings"]["total_gpu_h"]),
                "push_n_controls": None,
                "push_q05_count": None,
                "push_beats_all_controls_count": None,
                "push_verdict_pass": None,
                "push_mass_c_auc": None,
                "push_rep_ab_auc": None,
                "push_rep_ba_auc": None,
                "u2_pass_2a": None,
                "u2_pass_2b": None,
                "u2_2a_count": None,
                "u2_2b_count": None,
                "hardware_card": hw_card,
                "bits_class": bits_cls,
                "bit_exact_match": bit_exact,
                "volunteer_credit": vol_credit,
                "claim_code": claim_code,
                "bundle_sha256": bundle_sha,
                "canary_sha256": summary.get("canary_sha256"),
            }
        )

    nf_schema = pa.schema(
        [
            ("layer", pa.int16()),
            ("page", pa.int16()),
            ("neuron", pa.int32()),
            ("face", pa.string()),
            ("key", pa.string()),
            ("idx", pa.int32()),
            ("track", pa.string()),
            ("kit", pa.string()),
            ("regime", pa.string()),
            ("ctx_before", pa.int16()),
            ("min_rel", pa.float32()),
            ("extreme", pa.float32()),
            ("pattern", pa.string()),
            ("n_items", pa.int16()),
            ("eligible_ge8", pa.bool_()),
            ("own_right", pa.int16()),
            ("own_acc", pa.float32()),
            ("own_margin", pa.float32()),
            ("own_p_nom", pa.float64()),
            ("own_median_mass", pa.float32()),
            ("n_strict", pa.int16()),
            ("strict_right", pa.int16()),
            ("strict_p_nom", pa.float64()),
            ("strict_margin", pa.float32()),
            ("q_emp", pa.float64()),
            ("q_nom", pa.float64()),
            ("pass_emp_q05", pa.bool_()),
            ("pass_emp_q10", pa.bool_()),
            ("pass_margin_fdp05", pa.bool_()),
            ("pass_acc_fdp05", pa.bool_()),
            ("pass_named_union", pa.bool_()),
            ("item_masses", pa.list_(pa.float32())),
        ]
    )
    null_schema = pa.schema(
        [
            ("layer", pa.int16()),
            ("page", pa.int16()),
            ("idx", pa.int32()),
            ("key", pa.string()),
            ("neuron", pa.int32()),
            ("face", pa.string()),
            ("other_idx", pa.int32()),
            ("other_key", pa.string()),
            ("n_items", pa.int16()),
            ("oth_right", pa.int16()),
            ("oth_acc", pa.float32()),
            ("oth_p_nom", pa.float64()),
            ("oth_margin", pa.float32()),
            ("oth_median_mass", pa.float32()),
            ("n_strict", pa.int16()),
            ("strict_right", pa.int16()),
            ("item_masses", pa.list_(pa.float32())),
        ]
    )
    audit_schema = pa.schema(
        [
            ("layer", pa.int16()),
            ("page", pa.int16()),
            ("idx", pa.int32()),
            ("key", pa.string()),
            ("neuron", pa.int32()),
            ("face", pa.string()),
            ("causal_mode", pa.string()),
            ("min_rel", pa.float32()),
            ("pattern", pa.string()),
            ("q_emp", pa.float64()),
            ("pass_emp_q05", pa.bool_()),
            ("pass_margin_fdp05", pa.bool_()),
            ("n_fire", pa.int16()),
            ("n_quiet", pa.int16()),
            ("n_other_fire", pa.int16()),
            ("mean_fire_rel", pa.float32()),
            ("mean_quiet_rel", pa.float32()),
            ("mean_other_fire_rel", pa.float32()),
            ("max_fire_rel", pa.float32()),
            ("max_quiet_rel", pa.float32()),
            ("fire_hits_ge05", pa.int16()),
            ("quiet_hits_ge05", pa.int16()),
            ("pair_wins", pa.int16()),
            ("pair_total", pa.int16()),
            ("clean_2of3_0quiet", pa.bool_()),
            ("fire_rels", pa.list_(pa.float32())),
            ("quiet_rels", pa.list_(pa.float32())),
            ("other_fire_rels", pa.list_(pa.float32())),
            ("fire_texts", pa.list_(pa.string())),
            ("quiet_texts", pa.list_(pa.string())),
            ("other_fire_texts", pa.list_(pa.string())),
        ]
    )

    nf_table = pa.Table.from_pylist(nf_records, schema=nf_schema)
    null_table = pa.Table.from_pylist(null_records, schema=null_schema)
    audit_table = pa.Table.from_pylist(audit_records, schema=audit_schema)
    return nf_table, null_table, audit_table, manifest_rows, np_lower_rows


# --------------------------------------------------------------------------- Upper half (L30-L59)

def _format_upper_np_description(
    words: Sequence[Sequence[Any]],
    *,
    doses_calibrated: bool,
    has_collapse: bool,
    u2_2a: Optional[bool],
    u2_2b: Optional[bool],
) -> str:
    top_parts = [f"{str(w[0])} (z={float(w[2]):.1f})" for w in words[:6]]
    if top_parts:
        body = f"[Output-Side Push] Promotes: {', '.join(top_parts)}"
    else:
        body = "[Output-Side Push] Validated above controls (no individual word count >= 2)"
    tags: List[str] = []
    if not doses_calibrated:
        tags.append("doses uncalibrated")
    if u2_2a or u2_2b:
        t = "/".join(x for x, ok in (("2A", u2_2a), ("2B", u2_2b)) if ok)
        tags.append(f"U2-{t}")
    if has_collapse:
        tags.append("collapse-flagged")
    if tags:
        body += f" [{'; '.join(tags)}]"
    return body


def build_upper_tables(
    atlas_dir: Path,
    results_dir: Path,
    push_board: Dict[str, Any],
    push_claims: Dict[Tuple[int, str], Dict[str, Any]],
    model_commit_sha: str,
) -> Tuple[pa.Table, List[Dict[str, Any]], List[Dict[str, Any]], int, int]:
    """Build upper_push_units (neurons + random controls), L30-L59 manifest rows, NP records, rollout sum, U2 union."""
    runs_root = atlas_dir / "census" / "runs"
    u2_root = results_dir / "u2_whole_read"

    neuron_records: List[Dict[str, Any]] = []
    control_records: List[Dict[str, Any]] = []
    manifest_rows: List[Dict[str, Any]] = []
    np_upper_rows: List[Dict[str, Any]] = []
    total_rollout_rows = 0
    total_u2_passing_union = 0

    for layer in range(30, 60):
        ufs = sorted(runs_root.glob(f"L{layer}-*.units.jsonl"))
        if len(ufs) != 1:
            raise FileNotFoundError(f"Expected 1 units.jsonl for L{layer}, found {ufs}")
        uf = ufs[0]
        stem = uf.name.replace(".units.jsonl", "")
        design = stem.split("-", 1)[1]
        meta = json.loads((runs_root / f"{stem}.meta.json").read_text(encoding="utf-8"))
        total_rollout_rows += int((meta.get("jobs") or {}).get("n") or 0)
        prov_path = runs_root / f"{stem}.provenance.json"
        prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else {}

        kit = parse_kit_from_provenance(prov)
        dose_unit = str(meta.get("dose_unit") or "stream")
        doses_cal = bool(cz.doses_calibrated(design, layer))
        is_u2 = layer >= 55
        reading_track = "u2_dual_control" if is_u2 else "single_control"
        unique_doses = sorted({float(d) for _, d in (meta.get("design") or [])})

        # Load layer verdicts BEFORE scanning units so failed gates/tracks are strictly gated out.
        u2_2a_raw_set: set[int] = set()
        u2_2b_raw_set: set[int] = set()
        u2_2a_pass_set: set[int] = set()
        u2_2b_pass_set: set[int] = set()
        if not is_u2:
            vdir = results_dir / f"census_L{layer}_whole"
            vpath = vdir / f"L{layer}_verdict.whole.json"
            if not vpath.is_file():
                vpath = vdir / f"L{layer}_verdict.json"
            vd = json.loads(vpath.read_text(encoding="utf-8"))
            figs = (vd.get("readings") or {}).get("48", {}).get("figures", {})
            verdict_pass = bool(vd.get("pass"))
            mass_c_auc = float(figs["mass_c"]["auc"]) if "mass_c" in figs else None
            rep_ab_auc = float(figs["rep_AB"]["auc"]) if "rep_AB" in figs else None
            rep_ba_auc = float(figs["rep_BA"]["auc"]) if "rep_BA" in figs else None
            u2_p2a = u2_p2b = None
            u2_c2a = u2_c2b = None
        else:
            nm = json.loads((u2_root / f"L{layer}_named.json").read_text(encoding="utf-8"))
            u2_verdict = json.loads((u2_root / f"L{layer}_verdict.json").read_text(encoding="utf-8"))
            verdict_pass = bool(u2_verdict.get("pass_whole"))
            t2a = u2_verdict.get("track_2a_u2_tdec") or {}
            vs_iso = t2a.get("vs_iso") or {}
            mass_c_auc = float(vs_iso["mass_c_auc"]) if "mass_c_auc" in vs_iso else None
            rep_ab_auc = float(vs_iso["rep_AB_auc"]) if "rep_AB_auc" in vs_iso else None
            rep_ba_auc = float(vs_iso["rep_BA_auc"]) if "rep_BA_auc" in vs_iso else None
            u2_p2a = bool(u2_verdict.get("pass_track_2a"))
            u2_p2b = bool(u2_verdict.get("pass_track_2b"))
            u2_2a_raw_set = {int(n) for n in nm.get("track_2a_dual05_n3", [])}
            u2_2b_raw_set = {int(n) for n in nm.get("track_2b_dual_q05", [])}
            u2_2a_pass_set = u2_2a_raw_set if u2_p2a else set()
            u2_2b_pass_set = u2_2b_raw_set if u2_p2b else set()
            u2_c2a = len(u2_2a_raw_set)
            u2_c2b = len(u2_2b_raw_set)
            total_u2_passing_union += len(u2_2a_pass_set | u2_2b_pass_set)

        layer_neurons: List[Dict[str, Any]] = []
        layer_controls: List[Dict[str, Any]] = []
        n_q05 = 0
        n_beats_all = 0

        with uf.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                kind = str(r["kind"])
                neu_id = int(r["neuron"])
                words = r.get("words") or []
                top_words = [str(w[0]) for w in words]
                top_counts = [int(w[1]) for w in words]
                top_z = [float(w[2]) for w in words]
                collapse_words = [str(w) for w in (r.get("collapse") or [])]
                has_collapse = len(collapse_words) > 0
                shift_up = r.get("shift_up") or []
                shift_down = r.get("shift_down") or []
                q_val = float(r["q"]) if r.get("q") is not None else None
                p_val = float(r["p"]) if r.get("p") is not None else None
                npct = float(r["null_pct"]) if r.get("null_pct") is not None else None
                is_neuron = kind == "neuron"
                pass_q05 = bool(is_neuron and q_val is not None and q_val <= 0.05)
                beats_all = bool(is_neuron and npct == 1.0)
                # Strictly gate per-neuron U2 booleans by whether that layer PASSED Track 2A / Track 2B.
                u2_2a = (neu_id in u2_2a_pass_set) if (is_neuron and is_u2) else None
                u2_2b = (neu_id in u2_2b_pass_set) if (is_neuron and is_u2) else None

                rec = {
                    "layer": layer,
                    "page": layer + 1,
                    "kind": kind,
                    "neuron": neu_id,
                    "key": f"L{layer}-n{neu_id}" if is_neuron else f"L{layer}-c{neu_id}",
                    "track": "push",
                    "reading_track": reading_track,
                    "design": design,
                    "dose_unit": dose_unit,
                    "kit": kit,
                    "doses_calibrated": doses_cal,
                    "z": float(r["z"]),
                    "mass": float(r["mass"]),
                    "mass_shown": float(r["mass_shown"]),
                    "collapse_mass": float(r["collapse_mass"]),
                    "has_collapse": has_collapse,
                    "collapse_words": collapse_words,
                    "shift": float(r["shift"]),
                    "shift_up_words": [str(x[0]) for x in shift_up],
                    "shift_up_z": [float(x[1]) for x in shift_up],
                    "shift_down_words": [str(x[0]) for x in shift_down],
                    "shift_down_z": [float(x[1]) for x in shift_down],
                    "null_pct": npct,
                    "p": p_val,
                    "q": q_val,
                    "pass_q05": pass_q05,
                    "beats_all_controls": beats_all,
                    "u2_pass_2a": u2_2a,
                    "u2_pass_2b": u2_2b,
                    "top_word": top_words[0] if top_words else "",
                    "words_text": ", ".join(top_words),
                    "top_words": top_words,
                    "top_word_counts": top_counts,
                    "top_word_z": top_z,
                    "per_prompt_json": json.dumps(r.get("per_prompt") or {}, separators=(",", ":"), ensure_ascii=False),
                    "dose_metrics_json": json.dumps(r.get("dose") or {}, separators=(",", ":"), ensure_ascii=False),
                    "reading_json": json.dumps(r.get("reading") or {}, separators=(",", ":"), ensure_ascii=False),
                }
                if is_neuron:
                    layer_neurons.append(rec)
                    n_q05 += int(pass_q05)
                    n_beats_all += int(beats_all)
                    # Validated Neuronpedia inclusion rule:
                    # - L31-L54 (passed-gate single-control): pass_q05 OR beats_all_controls (excludes failed-gate L30)
                    # - L55-L59 (dual-control U2): passing U2 tracks only (u2_pass_2a OR u2_pass_2b)
                    include_in_np = (
                        (bool(u2_2a) or bool(u2_2b))
                        if is_u2
                        else (verdict_pass and (pass_q05 or beats_all))
                    )
                    if include_in_np:
                        np_upper_rows.append(
                            {
                                "modelId": NEURONPEDIA_MODEL_ID,
                                "layer": f"{layer}-mlp-theodolite-push",
                                "index": neu_id,
                                "description": _format_upper_np_description(
                                    words,
                                    doses_calibrated=doses_cal,
                                    has_collapse=has_collapse,
                                    u2_2a=u2_2a,
                                    u2_2b=u2_2b,
                                ),
                                "explanationType": "theodolite_output_push",
                                "scores": {
                                    "q_emp": None,
                                    "own_acc": None,
                                    "own_margin": None,
                                    "pass_emp_q05": None,
                                    "pass_margin_fdp05": None,
                                    "mass": float(rec["mass"]),
                                    "z": float(rec["z"]),
                                    "p": p_val,
                                    "q": q_val,
                                    "null_pct": npct,
                                    "beats_all_controls": beats_all,
                                    "doses_calibrated": doses_cal,
                                    "u2_pass_2a": u2_2a,
                                    "u2_pass_2b": u2_2b,
                                },
                                "layer_num": layer,
                                "page": layer + 1,
                                "face": None,
                                "side": "output",
                                "hf_model_id": MODEL_ID,
                            }
                        )
                elif kind == "random":
                    layer_controls.append(rec)
                else:
                    raise ValueError(f"Unexpected unit kind {kind!r} in {uf}")

        assert len(layer_neurons) == TOTAL_NEURONS_PER_LAYER, f"L{layer}: {len(layer_neurons)} neurons"
        assert len(layer_controls) == 2048, f"L{layer}: {len(layer_controls)} controls"

        # Sort neurons by -mass within each layer (matches Atlas ranking & helps Parquet stats)
        layer_neurons.sort(key=lambda x: (-x["mass"], x["neuron"]))
        layer_controls.sort(key=lambda x: (-x["mass"], x["neuron"]))
        neuron_records.extend(layer_neurons)
        control_records.extend(layer_controls)

        board_layer = (push_board.get("layers") or {}).get(str(layer), {})
        claim_entry = push_claims.get((layer, str(prov.get("claim") or ""))) if prov else None
        vol_credit, bits_cls, bit_exact, claim_code, bundle_sha = normalize_volunteer_credit(
            layer=layer, side="output", prov=prov, board_layer=board_layer, claim_entry=claim_entry
        )
        hw_card = str(
            (claim_entry or {}).get("card")
            or board_layer.get("card")
            or prov.get("card")
            or (meta.get("runtime") or {}).get("device")
            or ""
        )

        if doses_cal:
            cal_status = "doses_calibrated"
            if layer == 36:
                cal_note = "Calibrated by trial; whole-layer run passed 2/3 gates and missed lower-dose rep_BA by 0.006 (0.564 vs 0.57)"
            else:
                cal_note = f"Doses calibrated for {design} at L{layer}; whole-layer gates passed"
        elif layer == 30:
            cal_status = "uncalibrated_trial_miss"
            cal_note = "Doses uncalibrated; whole-layer run missed trial carry bar on rep_BA (0.553 vs 0.57)"
        elif layer in (53, 54):
            cal_status = "uncalibrated_single_control"
            cal_note = "Doses not counted calibrated in backend/census.py; passed both single-control trial checks read whole"
        else:
            cal_status = "uncalibrated_u2_dual_control"
            cal_note = (
                f"Doses not counted calibrated in backend/census.py; passed dual-control U2 whole-layer read "
                f"(2A={u2_c2a} [{'pass' if u2_p2a else 'fail'}], 2B={u2_c2b} [{'pass' if u2_p2b else 'fail'}])"
            )

        manifest_rows.append(
            {
                "layer": layer,
                "page": layer + 1,
                "model_id": MODEL_ID,
                "model_commit_sha": model_commit_sha,
                "total_neurons": TOTAL_NEURONS_PER_LAYER,
                "side": "output",
                "track": "push",
                "regime": "push_u2_dual_control" if is_u2 else "push_single_control",
                "design": design,
                "kit": kit,
                "doses_calibrated": doses_cal,
                "calibration_status": cal_status,
                "calibration_note": cal_note,
                "dose_unit": dose_unit,
                "doses_json": json.dumps(unique_doses),
                "ctx_before": None,
                "min_rel": None,
                "causal_mode": None,
                "eligible_units": TOTAL_NEURONS_PER_LAYER,
                "evaluated_units": TOTAL_NEURONS_PER_LAYER,
                "primary_yield_count": n_q05,
                "primary_yield_rate": round(n_q05 / TOTAL_NEURONS_PER_LAYER, 6),
                "nf_emp_q05_count": None,
                "nf_emp_q10_count": None,
                "nf_margin_fdp05_count": None,
                "nf_acc_fdp05_count": None,
                "nf_named_union_count": None,
                "nf_own_share": None,
                "nf_null_share": None,
                "nf_own_minus_null": None,
                "nf_strict_lead": None,
                "nf_p0_emp": None,
                "nf_null_q05_rate": None,
                "nf_null_q10_rate": None,
                "nf_margin_auc": None,
                "nf_causal_fire_rate": None,
                "nf_causal_quiet_rate": None,
                "nf_causal_other_rate": None,
                "nf_causal_pair_win": None,
                "nf_causal_wilcoxon_p": None,
                "nf_causal_lift_fdp05_rate": None,
                "nf_causal_own_holds_ge_minrel": None,
                "nf_gpu_hours": None,
                "push_n_controls": 2048,
                "push_q05_count": n_q05,
                "push_beats_all_controls_count": n_beats_all,
                "push_verdict_pass": verdict_pass,
                "push_mass_c_auc": mass_c_auc,
                "push_rep_ab_auc": rep_ab_auc,
                "push_rep_ba_auc": rep_ba_auc,
                "u2_pass_2a": u2_p2a,
                "u2_pass_2b": u2_p2b,
                "u2_2a_count": u2_c2a,
                "u2_2b_count": u2_c2b,
                "hardware_card": hw_card,
                "bits_class": bits_cls,
                "bit_exact_match": bit_exact,
                "volunteer_credit": vol_credit,
                "claim_code": claim_code,
                "bundle_sha256": bundle_sha,
                "canary_sha256": None,
            }
        )

    # Order: all 'neuron' rows first (by layer, -mass), then all 'random' control rows (by layer, -mass).
    # This makes Parquet row-group min/max pruning skip all controls when filtering WHERE kind = 'neuron'!
    all_upper = neuron_records + control_records

    upper_schema = pa.schema(
        [
            ("layer", pa.int16()),
            ("page", pa.int16()),
            ("kind", pa.string()),
            ("neuron", pa.int32()),
            ("key", pa.string()),
            ("track", pa.string()),
            ("reading_track", pa.string()),
            ("design", pa.string()),
            ("dose_unit", pa.string()),
            ("kit", pa.string()),
            ("doses_calibrated", pa.bool_()),
            ("z", pa.float32()),
            ("mass", pa.float32()),
            ("mass_shown", pa.float32()),
            ("collapse_mass", pa.float32()),
            ("has_collapse", pa.bool_()),
            ("collapse_words", pa.list_(pa.string())),
            ("shift", pa.float32()),
            ("shift_up_words", pa.list_(pa.string())),
            ("shift_up_z", pa.list_(pa.float32())),
            ("shift_down_words", pa.list_(pa.string())),
            ("shift_down_z", pa.list_(pa.float32())),
            ("null_pct", pa.float32()),
            ("p", pa.float64()),
            ("q", pa.float64()),
            ("pass_q05", pa.bool_()),
            ("beats_all_controls", pa.bool_()),
            ("u2_pass_2a", pa.bool_()),
            ("u2_pass_2b", pa.bool_()),
            ("top_word", pa.string()),
            ("words_text", pa.string()),
            ("top_words", pa.list_(pa.string())),
            ("top_word_counts", pa.list_(pa.int32())),
            ("top_word_z", pa.list_(pa.float32())),
            ("per_prompt_json", pa.string()),
            ("dose_metrics_json", pa.string()),
            ("reading_json", pa.string()),
        ]
    )
    upper_table = pa.Table.from_pylist(all_upper, schema=upper_schema)
    return upper_table, manifest_rows, np_upper_rows, total_rollout_rows, total_u2_passing_union


# --------------------------------------------------------------------------- Manifest & Neuronpedia

def build_manifest_table(rows: List[Dict[str, Any]]) -> pa.Table:
    rows_sorted = sorted(rows, key=lambda r: int(r["layer"]))
    assert len(rows_sorted) == N_LAYERS and [r["layer"] for r in rows_sorted] == list(range(N_LAYERS))
    schema = pa.schema(
        [
            ("layer", pa.int16()),
            ("page", pa.int16()),
            ("model_id", pa.string()),
            ("model_commit_sha", pa.string()),
            ("total_neurons", pa.int32()),
            ("side", pa.string()),
            ("track", pa.string()),
            ("regime", pa.string()),
            ("design", pa.string()),
            ("kit", pa.string()),
            ("doses_calibrated", pa.bool_()),
            ("calibration_status", pa.string()),
            ("calibration_note", pa.string()),
            ("dose_unit", pa.string()),
            ("doses_json", pa.string()),
            ("ctx_before", pa.int16()),
            ("min_rel", pa.float32()),
            ("causal_mode", pa.string()),
            ("eligible_units", pa.int32()),
            ("evaluated_units", pa.int32()),
            ("primary_yield_count", pa.int32()),
            ("primary_yield_rate", pa.float32()),
            ("nf_emp_q05_count", pa.int32()),
            ("nf_emp_q10_count", pa.int32()),
            ("nf_margin_fdp05_count", pa.int32()),
            ("nf_acc_fdp05_count", pa.int32()),
            ("nf_named_union_count", pa.int32()),
            ("nf_own_share", pa.float32()),
            ("nf_null_share", pa.float32()),
            ("nf_own_minus_null", pa.float32()),
            ("nf_strict_lead", pa.float32()),
            ("nf_p0_emp", pa.float32()),
            ("nf_null_q05_rate", pa.float32()),
            ("nf_null_q10_rate", pa.float32()),
            ("nf_margin_auc", pa.float32()),
            ("nf_causal_fire_rate", pa.float32()),
            ("nf_causal_quiet_rate", pa.float32()),
            ("nf_causal_other_rate", pa.float32()),
            ("nf_causal_pair_win", pa.float32()),
            ("nf_causal_wilcoxon_p", pa.float64()),
            ("nf_causal_lift_fdp05_rate", pa.float32()),
            ("nf_causal_own_holds_ge_minrel", pa.float32()),
            ("nf_gpu_hours", pa.float32()),
            ("push_n_controls", pa.int32()),
            ("push_q05_count", pa.int32()),
            ("push_beats_all_controls_count", pa.int32()),
            ("push_verdict_pass", pa.bool_()),
            ("push_mass_c_auc", pa.float32()),
            ("push_rep_ab_auc", pa.float32()),
            ("push_rep_ba_auc", pa.float32()),
            ("u2_pass_2a", pa.bool_()),
            ("u2_pass_2b", pa.bool_()),
            ("u2_2a_count", pa.int32()),
            ("u2_2b_count", pa.int32()),
            ("hardware_card", pa.string()),
            ("bits_class", pa.string()),
            ("bit_exact_match", pa.bool_()),
            ("volunteer_credit", pa.string()),
            ("claim_code", pa.string()),
            ("bundle_sha256", pa.string()),
            ("canary_sha256", pa.string()),
        ]
    )
    return pa.Table.from_pylist(rows_sorted, schema=schema)


def build_neuronpedia_exports(
    np_rows: List[Dict[str, Any]],
    out_dir: Path,
) -> Tuple[pa.Table, Dict[str, Any]]:
    for r in np_rows:
        assert_no_forbidden_keys(r)

    np_rows.sort(key=lambda r: (int(r["layer_num"]), int(r["index"])))
    scores_struct = pa.struct(
        [
            ("q_emp", pa.float64()),
            ("own_acc", pa.float32()),
            ("own_margin", pa.float32()),
            ("pass_emp_q05", pa.bool_()),
            ("pass_margin_fdp05", pa.bool_()),
            ("mass", pa.float32()),
            ("z", pa.float32()),
            ("p", pa.float64()),
            ("q", pa.float64()),
            ("null_pct", pa.float32()),
            ("beats_all_controls", pa.bool_()),
            ("doses_calibrated", pa.bool_()),
            ("u2_pass_2a", pa.bool_()),
            ("u2_pass_2b", pa.bool_()),
        ]
    )
    np_schema = pa.schema(
        [
            ("modelId", pa.string()),
            ("layer", pa.string()),
            ("index", pa.int32()),
            ("description", pa.string()),
            ("explanationType", pa.string()),
            ("scores", scores_struct),
            ("layer_num", pa.int16()),
            ("page", pa.int16()),
            ("face", pa.string()),
            ("side", pa.string()),
            ("hf_model_id", pa.string()),
        ]
    )
    np_table = pa.Table.from_pylist(np_rows, schema=np_schema)

    # Also write standard Neuronpedia gzipped JSONL (stripping null keys inside `scores` for compact standard JSONL)
    jsonl_gz = out_dir / "neuronpedia" / "explanations.jsonl.gz"
    jsonl_gz.parent.mkdir(parents=True, exist_ok=True)
    tmp_gz = jsonl_gz.with_suffix(".gz.tmp")
    with gzip.open(tmp_gz, "wt", encoding="utf-8", compresslevel=6) as gz:
        for r in np_rows:
            compact_scores = {k: v for k, v in r["scores"].items() if v is not None}
            obj = {
                "modelId": r["modelId"],
                "layer": r["layer"],
                "index": r["index"],
                "description": r["description"],
                "explanationType": r["explanationType"],
                "scores": compact_scores,
                "layer_num": r["layer_num"],
                "page": r["page"],
                "face": r["face"],
                "side": r["side"],
                "hf_model_id": r["hf_model_id"],
            }
            gz.write(json.dumps(obj, ensure_ascii=False) + "\n")
    os.replace(tmp_gz, jsonl_gz)
    gz_info = {
        "path": str(jsonl_gz),
        "rows": len(np_rows),
        "bytes": jsonl_gz.stat().st_size,
        "sha256": sha256_file(jsonl_gz),
    }
    return np_table, gz_info


# --------------------------------------------------------------------------- HF Dataset Card

def render_dataset_card(
    *,
    repo_id: str,
    model_commit_sha: str,
    manifest_rows: List[Dict[str, Any]],
    file_stats: Dict[str, Dict[str, Any]],
    np_gz_info: Dict[str, Any],
    upper_rollout_rows: int,
    u2_passing_union_count: int,
) -> str:
    lower_m = [r for r in manifest_rows if r["side"] == "input"]
    upper_m = [r for r in manifest_rows if r["side"] == "output"]
    l14_row = next(r for r in lower_m if int(r["layer"]) == 14)

    tot_nf_elig = sum(int(r["eligible_units"]) for r in lower_m)
    tot_nf_ge8 = sum(int(r["evaluated_units"]) for r in lower_m)
    tot_nf_q05 = sum(int(r["nf_emp_q05_count"]) for r in lower_m)
    tot_nf_q10 = sum(int(r["nf_emp_q10_count"]) for r in lower_m)
    tot_nf_m05 = sum(int(r["nf_margin_fdp05_count"]) for r in lower_m)
    tot_nf_a05 = sum(int(r["nf_acc_fdp05_count"]) for r in lower_m)
    tot_nf_union = sum(int(r["nf_named_union_count"]) for r in lower_m)
    tot_nf_gpu_h = sum(float(r["nf_gpu_hours"]) for r in lower_m)
    nf_bit_exact = sum(1 for r in lower_m if r["bit_exact_match"] is True)
    nf_vol_count = sum(1 for r in lower_m if r["claim_code"] is not None)

    tot_push_q05 = sum(int(r["push_q05_count"]) for r in upper_m)
    tot_push_beats = sum(int(r["push_beats_all_controls_count"]) for r in upper_m)
    tot_u2_2a_pass = sum(int(r["u2_2a_count"] or 0) for r in upper_m if r["u2_pass_2a"] is True)
    tot_u2_2b_pass = sum(int(r["u2_2b_count"] or 0) for r in upper_m if r["u2_pass_2b"] is True)
    n_cal_upper = sum(1 for r in upper_m if r["doses_calibrated"] is True)

    np_rows_n = file_stats["neuronpedia_explanations"]["rows"]
    np_upper_n = np_rows_n - tot_nf_union
    np_upper_l31_54 = np_upper_n - u2_passing_union_count
    total_tier1_mb = (
        sum(s["bytes"] for s in file_stats.values()) + np_gz_info["bytes"]
    ) / (1024 * 1024)

    def _fmt_size(b: int) -> str:
        if b < 100 * 1024:
            return f"{b / 1024:.0f} KB"
        return f"{b / (1024 * 1024):.1f} MB"

    table_lines = [
        "| Layer | Page | Side | Track / Design | Kit | Calibrated | Yield (`q<=0.05`) | Secondary Yield | Provenance / Contributor |",
        "|---:|---:|---|---|---|---|---:|---:|---|",
    ]
    for r in sorted(manifest_rows, key=lambda x: int(x["layer"])):
        L = int(r["layer"])
        pg = int(r["page"])
        if r["side"] == "input":
            cal_str = "emp-null"
            y1 = f"{int(r['nf_emp_q05_count']):,} ({int(r['nf_emp_q05_count'])/TOTAL_NEURONS_PER_LAYER:.1%})"
            y2 = f"mFDP05: {int(r['nf_margin_fdp05_count']):,} / union: {int(r['nf_named_union_count']):,}"
            td = f"`natural_firing_4c` ({r['regime']}, c{r['ctx_before']}/r{r['min_rel']:g})"
        else:
            cal_str = "yes" if r["doses_calibrated"] else "no"
            if L == 36:
                cal_str = "yes*"
            y1 = f"{int(r['push_q05_count']):,} ({int(r['push_q05_count'])/TOTAL_NEURONS_PER_LAYER:.1%})"
            if L >= 55:
                s2a = f"{int(r['u2_2a_count']):,}" + ("" if r["u2_pass_2a"] else "(miss)")
                s2b = f"{int(r['u2_2b_count']):,}" + ("" if r["u2_pass_2b"] else "(miss)")
                y2 = f"beats all: {int(r['push_beats_all_controls_count']):,} · U2 2A:{s2a} / 2B:{s2b}"
            else:
                y2 = f"beats all 2,048: {int(r['push_beats_all_controls_count']):,}"
            td = f"`push` / `{r['design']}`"
        prov_str = f"{r['volunteer_credit']} · {r['hardware_card']}"
        table_lines.append(
            f"| {L} | {pg} | {r['side']} | {td} | `{r['kit']}` | {cal_str} | {y1} | {y2} | {prov_str} |"
        )
    manifest_md = "\n".join(table_lines)

    return f"""---
license: apache-2.0
language:
- en
pretty_name: Theodolite 60-Layer Gemma-4-31B-it Neuron Census
size_categories:
- 1M<n<10M
task_categories:
- text-classification
- feature-extraction
tags:
- mechanistic-interpretability
- gemma-4
- neurons
- auto-interpretability
- activation-steering
- neuronpedia
- theodolite
configs:
- config_name: layer_manifest
  default: true
  data_files:
  - split: train
    path: data/layer_manifest/train-*.parquet
- config_name: lower_natural_firing
  data_files:
  - split: train
    path: data/lower_natural_firing/train-*.parquet
- config_name: lower_deranged_nulls
  data_files:
  - split: train
    path: data/lower_deranged_nulls/train-*.parquet
- config_name: lower_causal_audits
  data_files:
  - split: train
    path: data/lower_causal_audits/train-*.parquet
- config_name: upper_push_units
  data_files:
  - split: train
    path: data/upper_push_units/train-*.parquet
- config_name: neuronpedia_explanations
  data_files:
  - split: train
    path: data/neuronpedia_explanations/train-*.parquet
---

# Theodolite 60-Layer Gemma-4-31B-it Neuron Census

A complete, Apache-2.0 60-layer feed-forward neuron census of **`{MODEL_ID}`** covering all **1,290,240 GeGLU MLP neurons** (`60 layers × 21,504 neurons/layer`), produced by [Theodolite](https://github.com/whp199/theodolite) with crowdsourced consumer-GPU verification.

> **Two Complementary Sides of the Network (Never Conflate Them):**
> - **Layers 0–29 (Pages 1–30) — Input-Side Natural-Firing (`natural_firing_4c`, kit `nf-2` / `nf-1`):** Measures *when a neuron fires* on unseen text, authored from `doc_h0` firing events and blind-scored via 4-choice near-miss log-probability on unseen `doc_h1` documents against **61,440** same-layer deranged pattern nulls (`2,048/layer`) plus **3,840** counterfactual forward-pass causality audits (`128/layer`).
>   - **{tot_nf_elig:,}** eligible neuron faces evaluated (**{tot_nf_ge8:,}** with `>= 8` unseen items); **{tot_nf_m05:,}** are named at `margin_fdp <= 0.05` (`pass_margin_fdp05`, estimated false share at most 5% in every layer: **the list to use**), **{tot_nf_q05:,}** pass the looser `q_emp <= 0.05`, **{tot_nf_union:,}** pass either (**{tot_nf_gpu_h:.2f} GPU-hours**; **{nf_bit_exact}/{nf_vol_count}** volunteer layers, all from one contributor, bit-exact to the home RTX 5090).
> - **Layers 30–59 (Pages 31–60) — Output-Side Push (`push`, kits 1–8 + U2 dual-control):** Measures *what the model writes when a neuron's write direction is pushed* across fixed prompts, ranked against **2,048** matched random-direction controls per layer (`61,440` controls total).
>   - **645,120** MLP neurons (`30 × 21,504`) + **61,440** matched random controls; **{tot_push_q05:,}** neurons pass single-pool `q <= 0.05`, **{tot_push_beats:,}** strictly beat all 2,048 random controls (`null_pct == 1.0`), plus passing dual-control `U2` tracks on L55–L59 (**{tot_u2_2a_pass:,}** Track 2A on L55/L56/L59, **{tot_u2_2b_pass:,}** Track 2B on L55–L58, **{u2_passing_union_count:,}** passing union).

---

## Pinned Model & Indexing Contract

| Property | Value |
|---|---|
| **Base Checkpoint** | [`{MODEL_ID}`](https://huggingface.co/{MODEL_ID}) |
| **Pinned HF Commit SHA** | `{model_commit_sha}` |
| **Tokenizer / Vocab** | Gemma-4 SentencePiece/BPE (`{VOCAB_SIZE:,}` tokens, from pinned checkpoint) |
| **Architecture** | `60` layers · `21,504` MLP neurons/layer (`1,290,240` total) · `d_model = {HIDDEN_SIZE:,}` |
| **Layer Indexing** | **`layer` is 0-indexed (`0..59`)** everywhere in code/Parquet; **`page = layer + 1` (`1..60`)** matches Theodolite's Atlas web UI (`#/atlas/<page>/<neuron>`). |
| **Neuron Indexing** | **`neuron` is 0-indexed (`0..21503`)**, corresponding to column `neuron` of `mlp.down_proj` (`W_down[:, neuron]`). |
| **GeGLU Pole Convention (`face`)** | On L0–L29, each neuron's dominant pre-`down_proj` GeGLU pole is recorded as `face = "pos"` (positive activation extreme, key suffix `p`, e.g. `L0-n385p`) or `face = "neg"` (negative activation extreme, key suffix `m`, e.g. `L0-n0m`). |
| **Zero Raw Corpus Text Guarantee** | Every lower-layer record and Parquet schema is strictly checked with `assert_no_forbidden_keys` (`scripts/in_use_4c_trial.py`). Zero raw corpus passages appear anywhere in this dataset; `lower_causal_audits` contains only synthetic model-generated counterfactual continuations/paragraphs. |

---

## Subsets (Tier-1 Parquet & Neuronpedia Export — {total_tier1_mb:.1f} MB total)

| Config (`name=...`) | File | Rows | Size | Description |
|---|---|---:|---:|---|
| `layer_manifest` *(default)* | `data/layer_manifest/train-00000-of-00001.parquet` | {file_stats['layer_manifest']['rows']:,} | {_fmt_size(file_stats['layer_manifest']['bytes'])} | Canonical 60-layer manifest (L0–L59): regime, kit, calibration flags, yields, null rates, causal audit p-values, hardware, bit-exact provenance, volunteer credits. |
| `lower_natural_firing` | `data/lower_natural_firing/train-00000-of-00001.parquet` | {file_stats['lower_natural_firing']['rows']:,} | {_fmt_size(file_stats['lower_natural_firing']['bytes'])} | All eligible L0–L29 neuron faces (both passing & non-passing), authored pattern descriptions, unseen `doc_h1` 4-choice accuracy/margin, strict same-token metrics, `q_emp`, `q_nom`, `pass_emp_q05`, `pass_emp_q10`, `pass_margin_fdp05`, `pass_acc_fdp05`, `pass_named_union`. |
| `lower_deranged_nulls` | `data/lower_deranged_nulls/train-00000-of-00001.parquet` | {file_stats['lower_deranged_nulls']['rows']:,} | {_fmt_size(file_stats['lower_deranged_nulls']['bytes'])} | All 61,440 same-layer deranged pattern calibration nulls (`2,048/layer × 30`) used to calibrate `p0_emp` and empirical FDP thresholds. |
| `lower_causal_audits` | `data/lower_causal_audits/train-00000-of-00001.parquet` | {file_stats['lower_causal_audits']['rows']:,} | {_fmt_size(file_stats['lower_causal_audits']['bytes'])} | All 3,840 forward-pass counterfactual causality audits (`128 faces/layer × 30`: `behind_3ctx` on L0–L22, `written_long` on L23–L29) with synthetic `fire`/`quiet`/`other_fire` activations. |
| `upper_push_units` | `data/upper_push_units/train-00000-of-00001.parquet` | {file_stats['upper_push_units']['rows']:,} | {_fmt_size(file_stats['upper_push_units']['bytes'])} | All 30 L30–L59 `*.units.jsonl` standardized (`645,120` `kind='neuron'` + `61,440` `kind='random'` controls; sorted by `kind, layer, -mass`), with `design`, `kit`, `doses_calibrated`, `z`, `mass`, `p`, `q`, `null_pct`, `beats_all_controls`, `u2_pass_2a`, `u2_pass_2b`, `words_text`, `top_words`, `shift`, collapse flags, and dose metrics. |
| `neuronpedia_explanations` | `data/neuronpedia_explanations/train-00000-of-00001.parquet` | {file_stats['neuronpedia_explanations']['rows']:,} | {_fmt_size(file_stats['neuronpedia_explanations']['bytes'])} | Neuronpedia-compatible explanation records mapping the **{tot_nf_union:,}** L0–L29 natural-firing neurons that pass either cut (`{{L}}-mlp-theodolite-nf`: `pass_emp_q05 OR pass_margin_fdp05`; filter on `scores.pass_margin_fdp05` for the **{tot_nf_m05:,}** we recommend) and **{np_upper_n:,}** passed-gate L31–L59 push neurons (`{{L}}-mlp-theodolite-push`: **{np_upper_l31_54:,}** on passed-gate L31–L54 [`pass_q05 OR beats_all_controls`, excluding failed-gate L30] + **{u2_passing_union_count:,}** on passing U2 tracks of L55–L59 [`u2_pass_2a OR u2_pass_2b`]). Also mirrored as standard bulk JSONL at `neuronpedia/explanations.jsonl.gz` ({_fmt_size(np_gz_info['bytes'])}). |

*Tier-2 raw archives:* The 30 upper-layer seekable Zstandard rollout archives (`runs/*.jsonl.zst` + `.idx`, **27.79 GiB / 29.84 GB**, **{upper_rollout_rows:,}** pushed rollout answers / ~{upper_rollout_rows / 1e6:.1f}M) and raw lower-layer phase artifacts (`natural_firing/L0..L29/`, **0.93 GiB / 1.00 GB**) are published in the companion Apache-2.0 Tier-2 repository **[`anon135/theodolite-gemma4-31b-census-raw`](https://huggingface.co/datasets/anon135/theodolite-gemma4-31b-census-raw)** (`2,299` payload files + `SHA256SUMS.txt`).

---

## Quick Start

### Python (`datasets`)
```python
from datasets import load_dataset

# 1. Load 60-layer manifest (default config)
manifest = load_dataset("{repo_id}", split="train")
print(manifest[0])

# 2. Load L0-L29 Input-Side Natural-Firing faces
lower = load_dataset("{repo_id}", name="lower_natural_firing", split="train")
named = lower.filter(lambda r: r["pass_margin_fdp05"] and "Python" in r["pattern"])

# 3. Load L30-L59 Output-Side Push units (filter kind == "neuron" to exclude random controls)
upper = load_dataset("{repo_id}", name="upper_push_units", split="train")

# 4. Load Neuronpedia-compatible explanations across all 60 layers
np_exp = load_dataset("{repo_id}", name="neuronpedia_explanations", split="train")
```

### Zero-Download SQL Querying (`duckdb`)
```python
import duckdb

BASE = "https://huggingface.co/datasets/{repo_id}/resolve/main"
con = duckdb.connect()

# Search L0-L29 input-side firing patterns and L30-L59 output-side push words in one query
df = con.sql(f\"\"\"
    SELECT layer, page, neuron, 'input_nf' AS side, face, q_emp AS q, pattern AS label
    FROM read_parquet('{{BASE}}/data/lower_natural_firing/train-00000-of-00001.parquet')
    WHERE pass_margin_fdp05 AND pattern ILIKE '%citation%'
    UNION ALL
    SELECT layer, page, neuron, 'output_push' AS side, NULL AS face, q, words_text AS label
    FROM read_parquet('{{BASE}}/data/upper_push_units/train-00000-of-00001.parquet')
    WHERE kind = 'neuron' AND pass_q05 AND words_text ILIKE '%citation%'
    ORDER BY layer, q
    LIMIT 25
\"\"\").df()
print(df)
```

See [`examples/census_quickstart.ipynb`](https://github.com/whp199/theodolite/blob/main/examples/census_quickstart.ipynb) for an end-to-end walkthrough including cross-layer search, input-side vs. output-side comparison, PyTorch activation hooks, and `llama.cpp` steering vector export.

---

## Methodological Caveats & Honest Limitations

Treat every single-neuron entry as a **lead to check, not proof of a monosemantic circuit**:

0. **False names in L0–L29.** `pass_margin_fdp05` holds an estimated false share of at most 5% in every layer. `pass_emp_q05` does not hold its nominal 5%: null descriptions vary 1.3–1.9× more than the binomial it assumes, 1.1–7.5% of them pass at its cut (median 3.6%), and an estimated 2.6–8.7% of its neurons are false. The manifest's `nf_null_q05_rate` (median 0.84%) is Benjamini–Hochberg run on the nulls alone; it is **not** a false-discovery rate for either list. Among audited neurons named at `pass_margin_fdp05`, 37.6% did not fire on any of three texts written from their description.
1. **Input-Side Firing ≠ Output-Side Push:** On L0–L29, `pattern` describes *input contexts that cause the neuron to fire* (`doc_h0` fit → `doc_h1` 4-choice blind test + forward-pass counterfactual audit). Push census was not run below L30, because pushes tried at L20, L25 and L29 put words to no neuron. Conversely, on L30–L59, `top_words` describes *words promoted when a scaled push is added to the residual stream* (`dose × p50_l × unit(w_post ⊙ W_down[:, n])` or ceiling-scaled) — often 1.5–2.8× a neuron's single-token write ceiling — which does **not** automatically mean the neuron fires on those words naturally.
2. **Upper-Half Dose Calibration Flags (`doses_calibrated`):** Only **{n_cal_upper}/30** upper layers (`L31–L52`) have `doses_calibrated = True` in `backend/census.py`:
   - `L30` (`match_things`): `doses_calibrated = False`; whole-layer run missed its trial carry gate (`rep_BA = 0.553` vs `0.57`), `0` neurons at `q <= 0.05` (`49` beat all 2,048 controls).
   - `L36` (`match_ceil`): `doses_calibrated = True` by trial, but its whole-layer run missed one lower-dose carry gate by `0.006` (`0.564` vs `0.57`), marked `yes*` below.
   - `L34–L36`: Outlier random directions induced non-English language shifts without text collapse, depressing single-control BH `q <= 0.05` counts to `0` even though whole-layer AUCs (`0.63–0.76`) passed.
   - `L53–L54` (`match_things`): `doses_calibrated = False` (passed single-control whole-layer checks).
   - `L55–L59` (`match_things`, `U2` dual-control): `doses_calibrated = False`; read under pre-registered dual-control (`columns` + `isotropic`) Track 2A / Track 2B reads (`u2_pass_2a` gated to passing layers `L55, L56, L59` = **{tot_u2_2a_pass:,}**; `u2_pass_2b` gated to passing layers `L55–L58` = **{tot_u2_2b_pass:,}**; **{u2_passing_union_count:,}** passing union; failed tracks `L57/L58` 2A and `L59` 2B are marked `(miss)` and set `False` in `upper_push_units` and excluded from `neuronpedia_explanations`).
3. **Lower-Half `nf-1` vs `nf-2` (`L14`):** `L14` was the initial `nf-1` whole-layer home pilot prior to locking the forced `Answer:` judge prefix in `nf-2` (`L0–L13`, `L15–L29`); its `q_emp` and empirical FDP are read against its own 2,048 deranged nulls (counterfactual audit `Wilcoxon p = {float(l14_row['nf_causal_wilcoxon_p']):.1e}`).
4. **Quantized Checkpoint (`QAT W4A16`):** All measurements were taken on `google/gemma-4-31B-it-qat-w4a16-ct` (commit `{model_commit_sha}`) with greedy decoding, thinking off, and `<bos>` unpushed. Activations and steering magnitudes on BF16 or GGUF quantizations may differ slightly.
5. **Collapse-Flagged Upper Units:** In `upper_push_units`, check `has_collapse`, `collapse_mass`, and `mass_shown` to separate clean lexical themes from repetitive collapse tokens.

---

## Complete 60-Layer Manifest

{manifest_md}

---

## Volunteer Credits & Provenance

This 60-layer census was completed through Theodolite's crowdsourced verification protocol (spot-checked bundles with cryptographic SHA-256 canaries; **25/25** lower volunteer layers, all from one contributor, matched the home RTX 5090 **bit-for-bit**):

- **`@Zlorthishen`** — contributed **all 25 lower-half volunteer layers** (`L0–L1, L3–L9, L11–L13, L15–L19, L21–L28`, bit-exact on RTX 5090) and **6 upper-half layers** (`L37–L39, L53, L58–L59`, bit-exact on RTX 5090).
- **`ReimusArmpit`** — contributed upper-half `L41` (RTX 5090, bit-exact) and `L47` (RTX PRO 6000).
- **`Kimi-chan`** — contributed upper-half `L44` (RTX PRO 6000).
- **`eigentactics`** — contributed upper-half `L51` and `L52` (first 24 GB RTX 3090 volunteer layers).
- **Anonymous claim contributors** (tracked by claim code on [Issue #1](https://github.com/whp199/theodolite/issues/1) and [Issue #13](https://github.com/whp199/theodolite/issues/13)) — contributed upper-half `L30–L35, L42, L48, L50, L54–L57` on RTX PRO 6000 Blackwell cards.
- **Project author / home card & RunPod pilots** (`Eric Juul`) — upper `L36, L40, L43, L45–L46, L49` and lower `L2, L10, L14, L20, L29`.

---

## License & Citation

Released under **Apache License 2.0**. Independent research, not affiliated with or endorsed by Google LLC. Gemma-4-31B-it weights remain subject to Google's Gemma 4 Apache-2.0 license.

```bibtex
@dataset{{juul_theodolite_census_2026,
  author       = {{Juul, Eric and Theodolite Contributors}},
  title        = {{Theodolite 60-Layer Gemma-4-31B-it Neuron Census}},
  year         = {{2026}},
  publisher    = {{Hugging Face}},
  url          = {{https://huggingface.co/datasets/{repo_id}}},
  note         = {{Code: https://github.com/whp199/theodolite}}
}}
```
"""


# --------------------------------------------------------------------------- CLI & verification

def verify_staged_export(out_dir: Path) -> Dict[str, Any]:
    """Independent post-write integrity & privacy verification over staged Parquet files."""
    manifest_p = out_dir / "export_manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing {manifest_p}")
    em = json.loads(manifest_p.read_text(encoding="utf-8"))

    lm = pq.read_table(out_dir / "data/layer_manifest/train-00000-of-00001.parquet")
    lnf = pq.read_table(out_dir / "data/lower_natural_firing/train-00000-of-00001.parquet")
    lnull = pq.read_table(out_dir / "data/lower_deranged_nulls/train-00000-of-00001.parquet")
    laud = pq.read_table(out_dir / "data/lower_causal_audits/train-00000-of-00001.parquet")
    upu = pq.read_table(out_dir / "data/upper_push_units/train-00000-of-00001.parquet")
    np_t = pq.read_table(out_dir / "data/neuronpedia_explanations/train-00000-of-00001.parquet")

    for name, tbl in (
        ("layer_manifest", lm),
        ("lower_natural_firing", lnf),
        ("lower_deranged_nulls", lnull),
        ("lower_causal_audits", laud),
        ("upper_push_units", upu),
        ("neuronpedia_explanations", np_t),
    ):
        assert_schema_clean(tbl.schema, name)

    assert lm.num_rows == 60
    assert lnf.num_rows == 472_591
    assert lnull.num_rows == 61_440
    assert laud.num_rows == 3_840
    assert upu.num_rows == 706_560

    q05_sum = int(np.sum(lnf["pass_emp_q05"].to_numpy(zero_copy_only=False)))
    m05_sum = int(np.sum(lnf["pass_margin_fdp05"].to_numpy(zero_copy_only=False)))
    union_sum = int(np.sum(lnf["pass_named_union"].to_numpy(zero_copy_only=False)))
    assert q05_sum == 185_579, f"Expected 185579 emp_q05, got {q05_sum}"
    assert m05_sum == 175_156, f"Expected 175156 margin_fdp05, got {m05_sum}"
    assert union_sum == 200_928, f"Expected 200928 union, got {union_sum}"

    kinds = upu["kind"].to_pylist()
    assert kinds.count("neuron") == 645_120
    assert kinds.count("random") == 61_440
    up_q05 = int(np.sum(upu["pass_q05"].to_numpy(zero_copy_only=False)))
    up_beats = int(np.sum(upu["beats_all_controls"].to_numpy(zero_copy_only=False)))
    assert up_q05 == 138_442, f"Expected 138442 upper pass_q05, got {up_q05}"
    assert up_beats == 48_408, f"Expected 48408 upper beats_all_controls, got {up_beats}"

    # Verify strict U2 passing-track gating in upper_push_units
    upu_layers = upu["layer"].to_pylist()
    u2_2a_vals = upu["u2_pass_2a"].to_pylist()
    u2_2b_vals = upu["u2_pass_2b"].to_pylist()
    u2_2a_cnt = sum(1 for v in u2_2a_vals if v is True)
    u2_2b_cnt = sum(1 for v in u2_2b_vals if v is True)
    u2_union_cnt = sum(1 for a, b in zip(u2_2a_vals, u2_2b_vals) if (a is True or b is True))
    assert u2_2a_cnt == 7_600, f"Expected 7600 gated u2_pass_2a, got {u2_2a_cnt}"
    assert u2_2b_cnt == 27_309, f"Expected 27309 gated u2_pass_2b, got {u2_2b_cnt}"
    assert u2_union_cnt == 30_544, f"Expected 30544 gated U2 union, got {u2_union_cnt}"
    assert not any(L in (57, 58) and a is True for L, a in zip(upu_layers, u2_2a_vals)), "Failed 2A leaked on L57/L58"
    assert not any(L == 59 and b is True for L, b in zip(upu_layers, u2_2b_vals)), "Failed 2B leaked on L59"

    assert np_t.num_rows == 344_749, f"Expected 344749 neuronpedia explanations, got {np_t.num_rows}"
    np_layers = np_t["layer_num"].to_pylist()
    assert 30 not in set(np_layers), "Failed-gate L30 should not appear in neuronpedia_explanations"

    # Verify gzipped JSONL line count matches Parquet
    gz_count = 0
    with gzip.open(out_dir / "neuronpedia/explanations.jsonl.gz", "rt", encoding="utf-8") as gz:
        for ln in gz:
            if ln.strip():
                if gz_count < 5:
                    obj = json.loads(ln)
                    assert_no_forbidden_keys(obj)
                    for req in ("modelId", "layer", "index", "description", "explanationType", "scores"):
                        assert req in obj
                gz_count += 1
    assert gz_count == np_t.num_rows, f"JSONL count {gz_count} != Parquet {np_t.num_rows}"

    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "license: apache-2.0" in readme
    assert "configs:" in readme
    for needle in ("21,479,658", "175,156", "**not** a false-discovery rate", "7,600", "27,309", "30,544", "344,749"):
        assert needle in readme, f"Expected {needle!r} in README.md"
    for cfg_name in (
        "layer_manifest",
        "lower_natural_firing",
        "lower_deranged_nulls",
        "lower_causal_audits",
        "upper_push_units",
        "neuronpedia_explanations",
    ):
        assert f"config_name: {cfg_name}" in readme

    return {
        "verified": True,
        "layer_manifest": lm.num_rows,
        "lower_natural_firing": lnf.num_rows,
        "lower_emp_q05": q05_sum,
        "lower_margin_fdp05": m05_sum,
        "lower_union": union_sum,
        "lower_deranged_nulls": lnull.num_rows,
        "lower_causal_audits": laud.num_rows,
        "upper_push_units": upu.num_rows,
        "upper_neurons": 645_120,
        "upper_controls": 61_440,
        "upper_pass_q05": up_q05,
        "upper_beats_all_controls": up_beats,
        "upper_u2_pass_2a": u2_2a_cnt,
        "upper_u2_pass_2b": u2_2b_cnt,
        "upper_u2_passing_union": u2_union_cnt,
        "neuronpedia_explanations": np_t.num_rows,
        "manifest_configs": len(em.get("files", {})),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Export 60-layer Gemma-4-31B-it Theodolite Census to HF Parquet")
    ap.add_argument(
        "--atlas-dir",
        type=Path,
        default=Path("/home/eric/bin/ai/theodolite2/atlas_data"),
        help="Path to atlas_data directory containing census/natural_firing and census/runs",
    )
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "experiments" / "results",
        help="Path to experiments/results directory",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/eric/bin/ai/theodolite2/atlas_data/exports/hf_census"),
        help="Staging directory for HF Dataset Parquet, Neuronpedia JSONL, and README.md",
    )
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Target Hugging Face dataset repo ID")
    ap.add_argument("--model-commit-sha", default=None, help="Override pinned HF checkpoint commit SHA")
    ap.add_argument("--verify-only", action="store_true", help="Only verify already-staged output directory")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = args.out_dir.expanduser().resolve()
    if args.verify_only:
        res = verify_staged_export(out_dir)
        print(json.dumps(res, indent=2))
        return 0

    atlas_dir = args.atlas_dir.expanduser().resolve()
    results_dir = args.results_dir.expanduser().resolve()
    model_commit_sha = detect_model_commit_sha(args.model_commit_sha)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Loading volunteer boards & provenance (commit={model_commit_sha[:12]})...", flush=True)
    push_board, nf_board, push_claims, nf_claims = load_board_maps(REPO_ROOT)

    print("[2/6] Building L0-L29 natural-firing, nulls, and causal audit tables...", flush=True)
    nf_table, null_table, audit_table, lower_manifest, np_lower = build_lower_tables(
        atlas_dir, results_dir, nf_board, nf_claims, model_commit_sha
    )

    print("[3/6] Building L30-L59 output-push units table...", flush=True)
    upper_table, upper_manifest, np_upper, upper_rollout_rows, u2_passing_union = build_upper_tables(
        atlas_dir, results_dir, push_board, push_claims, model_commit_sha
    )

    print("[4/6] Building 60-layer manifest & Neuronpedia exports...", flush=True)
    all_manifest_rows = lower_manifest + upper_manifest
    manifest_table = build_manifest_table(all_manifest_rows)
    np_table, np_gz_info = build_neuronpedia_exports(np_lower + np_upper, out_dir)

    print("[5/6] Writing ZSTD Parquet files & HF Dataset Card...", flush=True)
    file_stats = {
        "layer_manifest": write_parquet(
            manifest_table, out_dir / "data/layer_manifest/train-00000-of-00001.parquet"
        ),
        "lower_natural_firing": write_parquet(
            nf_table, out_dir / "data/lower_natural_firing/train-00000-of-00001.parquet"
        ),
        "lower_deranged_nulls": write_parquet(
            null_table, out_dir / "data/lower_deranged_nulls/train-00000-of-00001.parquet"
        ),
        "lower_causal_audits": write_parquet(
            audit_table, out_dir / "data/lower_causal_audits/train-00000-of-00001.parquet"
        ),
        "upper_push_units": write_parquet(
            upper_table, out_dir / "data/upper_push_units/train-00000-of-00001.parquet"
        ),
        "neuronpedia_explanations": write_parquet(
            np_table, out_dir / "data/neuronpedia_explanations/train-00000-of-00001.parquet"
        ),
    }

    card_md = render_dataset_card(
        repo_id=args.repo_id,
        model_commit_sha=model_commit_sha,
        manifest_rows=all_manifest_rows,
        file_stats=file_stats,
        np_gz_info=np_gz_info,
        upper_rollout_rows=upper_rollout_rows,
        u2_passing_union_count=u2_passing_union,
    )
    (out_dir / "README.md").write_text(card_md, encoding="utf-8")

    export_manifest = {
        "repo_id": args.repo_id,
        "model_id": MODEL_ID,
        "model_commit_sha": model_commit_sha,
        "license": "apache-2.0",
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "upper_rollout_rows": upper_rollout_rows,
        "u2_passing_union_count": u2_passing_union,
        "files": file_stats,
        "neuronpedia_jsonl_gz": np_gz_info,
    }
    (out_dir / "export_manifest.json").write_text(
        json.dumps(export_manifest, indent=2) + "\n", encoding="utf-8"
    )

    print("[6/6] Running post-write verification...", flush=True)
    ver = verify_staged_export(out_dir)
    ver["elapsed_s"] = round(time.time() - t0, 2)
    print(json.dumps(ver, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
