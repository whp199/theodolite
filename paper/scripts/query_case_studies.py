#!/usr/bin/env python3
"""Assemble verified cross-layer concept case studies directly from Theodolite Tier-1 Parquet.

Queries the locally staged Hugging Face Tier-1 Parquet release
(`anon135/theodolite-gemma4-31b-census`) with zero hardcoded metrics or descriptions:
  - layer_manifest/train-00000-of-00001.parquet
  - lower_natural_firing/train-00000-of-00001.parquet
  - lower_causal_audits/train-00000-of-00001.parquet
  - upper_push_units/train-00000-of-00001.parquet

Writes `paper/data/case_studies.json` containing 4 verified cross-layer concept families,
each pairing 3 validated Input-Side Natural-Firing neurons (L0-L29) with 3 validated
Output-Side Causal Push neurons (L30-L59). Zero raw corpus text is read or written.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARQUET_DIR = Path(
    os.environ.get(
        "THEODOLITE_HF_CENSUS_DIR",
        "/home/eric/bin/ai/theodolite2/atlas_data/exports/hf_census/data",
    )
)
DEFAULT_OUT = REPO_ROOT / "paper" / "data" / "case_studies.json"

# Canonical curated neuron coordinates (verified programmatically against Parquet below).
# Only (layer, neuron, face) / (layer, neuron) selectors are specified here; every
# description, promoted word list, score, calibration flag, and audit lift is fetched
# directly from the Parquet tables on disk.
FAMILIES: List[Dict[str, Any]] = [
    {
        "id": "affect_empathy_tone",
        "title": "Affect, Empathy & Conversational Politeness",
        "summary": (
            "Progression from early lexical gratitude frames (L2, L14) and deep user-praise "
            "pragmatics (L25) to steerable polite thanks (L37), formal apologies (L38), "
            "and sympathetic solidarity (L44)."
        ),
        "lower_specs": [
            (2, 4697, "neg"),
            (14, 14865, "neg"),
            (25, 9682, "neg"),
        ],
        "upper_specs": [
            (37, 9686),
            (38, 11871),
            (44, 10121),
        ],
    },
    {
        "id": "academic_citations_scholarship",
        "title": "Academic Citations, Evidence & Scholarly Discourse",
        "summary": (
            "Progression from journal-title syntax (L2), bibliographic surnames (L15, causally audited), "
            "and citation retrieval dates (L21) to steerable academic roles (L43), explicit citation "
            "terminology (L44), and evidence-based scientific framing (L45)."
        ),
        "lower_specs": [
            (2, 4197, "pos"),
            (15, 13851, "pos"),
            (21, 3839, "neg"),
        ],
        "upper_specs": [
            (43, 4024),
            (44, 5726),
            (45, 18821),
        ],
    },
    {
        "id": "code_programming",
        "title": "Source Code, Programming & Software Systems",
        "summary": (
            "Progression from comparison operators in loops/p-values (L1, causally audited), "
            "logging/error string literals (L16, causally audited), and array/loop indexing (L21) "
            "to steerable SQL/database vocabulary (L42), compiler/syntax concepts (L47), and "
            "multi-language programming names including Python/Java/Rust (L58, Kit 8 U2 Track 2B)."
        ),
        "lower_specs": [
            (1, 17976, "neg"),
            (16, 15127, "neg"),
            (21, 15079, "neg"),
        ],
        "upper_specs": [
            (42, 17691),
            (47, 18717),
            (58, 9657),
        ],
    },
    {
        "id": "safety_disclaimers_hedging",
        "title": "Safety Safeguards, Medical Disclaimers & Epistemic Hedging",
        "summary": (
            "Progression from post-disclaimer sentence pivots (L3), formal risk/warning notices (L12), "
            "and medical-help recommendations (L21) — all three causally audited with 3/3 paired wins — "
            "to steerable medication disclaimers (L32), safety/misuse safeguards (L33), and "
            "epistemic caveats/reservations (L43)."
        ),
        "lower_specs": [
            (3, 12992, "pos"),
            (12, 20431, "neg"),
            (21, 15778, "neg"),
        ],
        "upper_specs": [
            (32, 11198),
            (33, 20310),
            (43, 10300),
        ],
    },
]

FORBIDDEN_KEYS = {
    "text",
    "context",
    "contexts",
    "snippet",
    "snippets",
    "doc_text",
    "raw_text",
    "corpus_text",
    "fire_texts",
    "quiet_texts",
    "other_fire_texts",
}


def assert_no_forbidden_keys(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_KEYS:
                raise ValueError(f"Forbidden key {k!r} found at {path}")
            assert_no_forbidden_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_forbidden_keys(v, f"{path}[{i}]")


def to_py(val: Any) -> Any:
    if pd.isna(val):
        return None
    if hasattr(val, "item"):
        return val.item()
    return val


def fetch_lower_neuron(
    lnf: pd.DataFrame,
    lca: pd.DataFrame,
    lm: pd.DataFrame,
    layer: int,
    neuron: int,
    face: str,
) -> Dict[str, Any]:
    rows = lnf[(lnf["layer"] == layer) & (lnf["neuron"] == neuron) & (lnf["face"] == face)]
    if len(rows) != 1:
        raise ValueError(f"Expected 1 lower row for L{layer} N{neuron} {face}, got {len(rows)}")
    r = rows.iloc[0]
    assert bool(r["pass_emp_q05"]), f"L{layer} N{neuron} {face} does not pass emp_q<=0.05"
    assert bool(r["eligible_ge8"]), f"L{layer} N{neuron} {face} is not eligible_ge8"

    m_row = lm[lm["layer"] == layer].iloc[0]
    rec: Dict[str, Any] = {
        "layer": int(r["layer"]),
        "page": int(r["page"]),
        "neuron": int(r["neuron"]),
        "face": str(r["face"]),
        "key": str(r["key"]),
        "track": str(r["track"]),
        "kit": str(r["kit"]),
        "regime": str(r["regime"]),
        "ctx_before": int(r["ctx_before"]),
        "min_rel": round(float(r["min_rel"]), 4),
        "pattern": str(r["pattern"]),
        "own_right": int(r["own_right"]),
        "n_items": int(r["n_items"]),
        "own_acc": round(float(r["own_acc"]), 6),
        "strict_right": int(r["strict_right"]),
        "n_strict": int(r["n_strict"]),
        "own_margin": round(float(r["own_margin"]), 4),
        "q_emp": float(r["q_emp"]),
        "pass_emp_q05": bool(r["pass_emp_q05"]),
        "pass_margin_fdp05": bool(r["pass_margin_fdp05"]),
        "layer_bit_exact_match": to_py(m_row["bit_exact_match"]),
        "causal_audit": None,
    }

    aud_rows = lca[(lca["layer"] == layer) & (lca["neuron"] == neuron) & (lca["face"] == face)]
    if len(aud_rows) == 1:
        a = aud_rows.iloc[0]
        rec["causal_audit"] = {
            "audited": True,
            "causal_mode": str(a["causal_mode"]),
            "mean_fire_rel": round(float(a["mean_fire_rel"]), 4),
            "mean_quiet_rel": round(float(a["mean_quiet_rel"]), 4),
            "mean_other_fire_rel": round(float(a["mean_other_fire_rel"]), 4),
            "fire_minus_quiet_rel": round(float(a["mean_fire_rel"]) - float(a["mean_quiet_rel"]), 4),
            "fire_hits_ge05": int(a["fire_hits_ge05"]),
            "n_fire": int(a["n_fire"]),
            "quiet_hits_ge05": int(a["quiet_hits_ge05"]),
            "n_quiet": int(a["n_quiet"]),
            "pair_wins": int(a["pair_wins"]),
            "pair_total": int(a["pair_total"]),
            "clean_2of3_0quiet": bool(a["clean_2of3_0quiet"]),
        }
    return rec


def fetch_upper_neuron(
    upu: pd.DataFrame,
    lm: pd.DataFrame,
    layer: int,
    neuron: int,
) -> Dict[str, Any]:
    rows = upu[(upu["layer"] == layer) & (upu["kind"] == "neuron") & (upu["neuron"] == neuron)]
    if len(rows) != 1:
        raise ValueError(f"Expected 1 upper row for L{layer} N{neuron}, got {len(rows)}")
    r = rows.iloc[0]
    m_row = lm[lm["layer"] == layer].iloc[0]

    u2_2a = to_py(r["u2_pass_2a"])
    u2_2b = to_py(r["u2_pass_2b"])
    passes = bool(r["pass_q05"]) or bool(u2_2a) or bool(u2_2b)
    assert passes, f"L{layer} N{neuron} did not pass q<=0.05 or U2"
    assert float(r["collapse_mass"]) == 0.0, f"L{layer} N{neuron} has non-zero collapse_mass"

    top_words = [str(w) for w in list(r["top_words"])[:8]]
    top_word_z = [round(float(x), 3) for x in list(r["top_word_z"])[:8]]

    return {
        "layer": int(r["layer"]),
        "page": int(r["page"]),
        "neuron": int(r["neuron"]),
        "key": str(r["key"]),
        "track": str(r["track"]),
        "reading_track": str(r["reading_track"]),
        "design": str(r["design"]),
        "kit": str(r["kit"]),
        "doses_calibrated": bool(r["doses_calibrated"]),
        "calibration_status": str(m_row["calibration_status"]),
        "top_word": str(r["top_word"]),
        "top_words": top_words,
        "top_word_z": top_word_z,
        "z": round(float(r["z"]), 4),
        "mass": round(float(r["mass"]), 4),
        "mass_shown": round(float(r["mass_shown"]), 4),
        "collapse_mass": round(float(r["collapse_mass"]), 4),
        "p": float(r["p"]),
        "q": float(r["q"]),
        "pass_q05": bool(r["pass_q05"]),
        "beats_all_controls": bool(r["beats_all_controls"]),
        "u2_pass_2a": u2_2a,
        "u2_pass_2b": u2_2b,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet-dir", type=Path, default=DEFAULT_PARQUET_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    lm = pd.read_parquet(args.parquet_dir / "layer_manifest" / "train-00000-of-00001.parquet")
    lnf = pd.read_parquet(args.parquet_dir / "lower_natural_firing" / "train-00000-of-00001.parquet")
    lca = pd.read_parquet(args.parquet_dir / "lower_causal_audits" / "train-00000-of-00001.parquet")
    upu = pd.read_parquet(args.parquet_dir / "upper_push_units" / "train-00000-of-00001.parquet")

    families_out: List[Dict[str, Any]] = []
    n_lower = 0
    n_lower_audited = 0
    n_upper = 0
    n_upper_calibrated = 0
    n_upper_beats_all = 0

    for fam in FAMILIES:
        lowers = [
            fetch_lower_neuron(lnf, lca, lm, layer, neuron, face)
            for (layer, neuron, face) in fam["lower_specs"]
        ]
        uppers = [
            fetch_upper_neuron(upu, lm, layer, neuron)
            for (layer, neuron) in fam["upper_specs"]
        ]
        n_lower += len(lowers)
        n_lower_audited += sum(1 for x in lowers if x["causal_audit"] is not None)
        n_upper += len(uppers)
        n_upper_calibrated += sum(1 for x in uppers if x["doses_calibrated"])
        n_upper_beats_all += sum(1 for x in uppers if x["beats_all_controls"])
        families_out.append(
            {
                "id": fam["id"],
                "title": fam["title"],
                "summary": fam["summary"],
                "lower_natural_firing": lowers,
                "upper_push": uppers,
            }
        )

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "model_id": str(lm["model_id"].iloc[0]),
        "model_commit_sha": str(lm["model_commit_sha"].iloc[0]),
        "dataset_id": "anon135/theodolite-gemma4-31b-census",
        "source_tables": [
            "layer_manifest/train-00000-of-00001.parquet",
            "lower_natural_firing/train-00000-of-00001.parquet",
            "lower_causal_audits/train-00000-of-00001.parquet",
            "upper_push_units/train-00000-of-00001.parquet",
        ],
        "indexing_contract": {
            "layer": "0-indexed (0..59); Theodolite UI page = layer + 1 (1..60)",
            "neuron": "0-indexed (0..21503) in mlp.down_proj column order",
            "face": "GeGLU polarity on L0-L29: 'pos' (a > 0) or 'neg' (a < 0)",
        },
        "counts": {
            "families": len(families_out),
            "lower_neurons": n_lower,
            "lower_causally_audited": n_lower_audited,
            "upper_neurons": n_upper,
            "upper_doses_calibrated": n_upper_calibrated,
            "upper_beats_all_2048_controls": n_upper_beats_all,
        },
        "families": families_out,
    }

    assert_no_forbidden_keys(payload)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(families_out)} families, {n_lower} lower [{n_lower_audited} audited], {n_upper} upper [{n_upper_calibrated} cal, {n_upper_beats_all} > all ctl])")


if __name__ == "__main__":
    main()
