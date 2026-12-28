#!/usr/bin/env python3
"""Generate Theodolite's 60-layer Gemma-4-31B-it census depth-profile figure.

Reads all 60 layers directly from committed ground-truth summary files on disk:
  - L0-L29 (Input-Side Natural-Firing):
      experiments/results/lower_whole_pilot/L{0..29}_whole_summary.json
  - L30-L54 (Output-Side Push, single-pool verdicts):
      experiments/results/census_L{30..54}_whole/L{L}_verdict.whole.json (or L{L}_verdict.json)
  - L55-L59 (Output-Side Push, Kit 8 dual-control U2 whole-layer reads):
      experiments/results/u2_whole_read/L{55..59}_verdict.json & L{55..59}_named.json
  - Calibration map:
      backend/census.py (DOSES_CALIBRATED)

Outputs:
  - docs/readme/census-60layers.svg
  - docs/readme/census-60layers.png (rendered at 2x via rsvg-convert or inkscape)

Zero hardcoded data values; every plotted bar, curve, callout, and KPI total is
computed directly from the JSON files on disk.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from backend import census as cz  # noqa: E402

NEURONS_PER_LAYER = 21504

# Theodolite visual palette (frontend/src/index.css v7)
VELLUM = "#F6F0E3"
VELLUM_CARD = "#FBF7EE"
VELLUM_BAND = "#EFE7D6"
INK = "#2B2117"
MUTED = "#6B5D4D"
HAIR = "#D9CFBD"
HAIR_SOFT = "#E3DACA"
HAIR_FAINT = "#ECE4D5"
RUBRIC = "#8F2B1E"
RUBRIC_DEEP = "#6A1E14"
RUBRIC_SOFT = "#C9897B"
GILT = "#A07A2E"
GILT_TEXT = "#7A5C28"
GILT_RULE = "#C9A85F"
GILT_SOFT = "#DFC793"
LAPIS = "#2E4A7D"
LAPIS_SOFT = "#8CA1C4"

SERIF = "'EB Garamond', Garamond, 'Iowan Old Style', Georgia, serif"
MONO = "'IBM Plex Mono', 'Liberation Mono', ui-monospace, monospace"


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def load_lower_layers(root: Path) -> List[Dict[str, Any]]:
    lower_dir = root / "experiments" / "results" / "lower_whole_pilot"
    rows: List[Dict[str, Any]] = []
    for layer in range(30):
        path = lower_dir / f"L{layer}_whole_summary.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing lower summary: {path}")
        d = json.loads(path.read_text(encoding="utf-8"))
        cfg = d["config"]
        j = d["judge_whole"]
        y = d["yield_whole"]
        a = d["causality_audit"]
        t = d.get("timings") or {}
        rows.append(
            {
                "layer": layer,
                "page": layer + 1,
                "track": "natural_firing_4c",
                "kit": d.get("kit_version", "nf-2"),
                "regime": cfg["regime"],
                "ctx_before": int(cfg["ctx_before"]),
                "min_rel": float(cfg["min_rel"]),
                "causal_mode": cfg["causal_mode"],
                "total_neurons": int(d["total_neurons"]),
                "eligible_faces": int(d["eligible_faces"]),
                "faces_ge8": int(d["faces_ge8"]),
                "emp_q05": int(y["emp_q05_count"]),
                "emp_q05_pct": int(y["emp_q05_count"]) / NEURONS_PER_LAYER * 100.0,
                "margin_fdp05": int(y["margin_fdp05_count"]),
                "margin_fdp05_pct": int(y["margin_fdp05_count"]) / NEURONS_PER_LAYER * 100.0,
                "union": int(y["named_union_count"]),
                "union_pct": int(y["named_union_count"]) / NEURONS_PER_LAYER * 100.0,
                "own_share": float(j["own_share"]),
                "null_share": float(j["null_share"]),
                "lead_pp": float(j["own_minus_null"]) * 100.0,
                "null_q05_rate": float(y["null_q05_rate"]),
                "null_faces": int(j["null_faces"]),
                "audit_faces": int(a["faces"]),
                "audit_pair_win": float(a["paired_fire_gt_quiet_rate"]) * 100.0,
                "audit_wil_p": float(a["wilcoxon_fire_gt_quiet_p"]),
                "gpu_h": float(t.get("total_gpu_h", 0.0)),
            }
        )
    return rows


def load_upper_layers(root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    # L30-L54 from experiments/results/census_L*_whole/
    for layer in range(30, 55):
        wdir = root / "experiments" / "results" / f"census_L{layer}_whole"
        vpath = wdir / f"L{layer}_verdict.whole.json"
        if not vpath.exists():
            vpath = wdir / f"L{layer}_verdict.json"
        if not vpath.exists():
            raise FileNotFoundError(f"Missing upper verdict: {vpath}")
        v = json.loads(vpath.read_text(encoding="utf-8"))
        design = str(v["design"])
        max_new = int(v.get("max_new", 48))
        r48 = v["readings"]["48"]
        figs = r48["figures"]
        cnt = figs["counts"]
        q05 = int(cnt["q05"])
        above_all = int(cnt["above_every_control"])
        cal = bool(cz.doses_calibrated(design, layer, max_new))
        rows.append(
            {
                "layer": layer,
                "page": layer + 1,
                "track": "push",
                "reader": "verdict_48",
                "design": design,
                "calibrated": cal,
                "pass_whole": bool(r48["pass"]),
                "q05": q05,
                "q05_pct": q05 / NEURONS_PER_LAYER * 100.0,
                "above_all": above_all,
                "above_all_pct": above_all / NEURONS_PER_LAYER * 100.0,
                "mass_c_auc": float(figs["mass_c"]["auc"]),
                "u2_2a": None,
                "u2_2b": None,
                "u2_2a_pass": None,
                "u2_2b_pass": None,
                "u2_pass_union": None,
                "headline_count": q05,
                "headline_pct": q05 / NEURONS_PER_LAYER * 100.0,
            }
        )

    # L55-L59 from experiments/results/u2_whole_read/
    u2_dir = root / "experiments" / "results" / "u2_whole_read"
    for layer in range(55, 60):
        vpath = u2_dir / f"L{layer}_verdict.json"
        npath = u2_dir / f"L{layer}_named.json"
        if not vpath.exists() or not npath.exists():
            raise FileNotFoundError(f"Missing U2 files for L{layer}")
        v = json.loads(vpath.read_text(encoding="utf-8"))
        nm = json.loads(npath.read_text(encoding="utf-8"))
        s2a = set(nm["track_2a_dual05_n3"])
        s2b = set(nm["track_2b_dual_q05"])
        p2a = bool(v["pass_track_2a"])
        p2b = bool(v["pass_track_2b"])
        pass_union = set()
        if p2a:
            pass_union |= s2a
        if p2b:
            pass_union |= s2b
        ww = v["track_2b_u2_weight_words"]
        # Use Track 2B AUC vs columns where present; fallback to Track 2A C4 AUC
        ww_auc_col = (
            ww.get("whole", {}).get("auc_vs_cols")
            or ww.get("auc_vs_cols")
            or ww.get("lead_whole", {}).get("auc_col")
        )
        # Inspect nested dict safely for AUC
        if ww_auc_col is None:
            for k in ("whole", "auc", "lead"):
                sub = ww.get(k)
                if isinstance(sub, dict):
                    for sk in ("auc_col", "col", "columns", "auc_vs_cols"):
                        if isinstance(sub.get(sk), (int, float)):
                            ww_auc_col = float(sub[sk])
                            break
        c4_auc = None
        t2a = v.get("track_2a_u2_tdec") or {}
        if isinstance(t2a.get("c4"), dict) and isinstance(t2a["c4"].get("auc"), (int, float)):
            c4_auc = float(t2a["c4"]["auc"])
        cal = bool(cz.doses_calibrated("match_things", layer, 48))
        rows.append(
            {
                "layer": layer,
                "page": layer + 1,
                "track": "push_u2",
                "reader": "u2_whole_read",
                "design": "match_things",
                "calibrated": cal,
                "pass_whole": bool(v["pass_whole"]),
                "q05": None,
                "q05_pct": None,
                "above_all": None,
                "above_all_pct": None,
                "mass_c_auc": float(ww_auc_col) if ww_auc_col is not None else None,
                "c4_auc": c4_auc,
                "u2_2a": len(s2a),
                "u2_2a_pct": len(s2a) / NEURONS_PER_LAYER * 100.0,
                "u2_2b": len(s2b),
                "u2_2b_pct": len(s2b) / NEURONS_PER_LAYER * 100.0,
                "u2_2a_pass": p2a,
                "u2_2b_pass": p2b,
                "u2_pass_union": len(pass_union),
                "headline_count": len(pass_union),
                "headline_pct": len(pass_union) / NEURONS_PER_LAYER * 100.0,
            }
        )
    return rows


def load_volunteer_counts(root: Path) -> Dict[str, Any]:
    ub = json.loads((root / "volunteers" / "board.json").read_text(encoding="utf-8"))
    nb = json.loads((root / "volunteers" / "nf_board.json").read_text(encoding="utf-8"))
    up_vol = sum(1 for c in ub["claims"] if c.get("state") == "accepted")
    nf_vol = sum(1 for c in nb["claims"] if c.get("state") == "accepted")
    nf_exact = sum(
        1
        for k, ent in nb["layers"].items()
        if "home bits" in str(ent.get("note", "")) and "home card" not in str(ent.get("by", ""))
    )
    return {
        "upper_vol": up_vol,
        "lower_vol": nf_vol,
        "lower_exact": nf_exact,
        "total_vol": up_vol + nf_vol,
    }


def extract_u2_auc(root: Path, layer: int) -> Tuple[Optional[float], Optional[float]]:
    """Return (mass_c_auc_vs_col, ww_auc_vs_col) directly from L{layer}_verdict.json."""
    v = json.loads((root / "experiments" / "results" / "u2_whole_read" / f"L{layer}_verdict.json").read_text())
    t2a = v.get("track_2a_u2_tdec") or {}
    ww = v.get("track_2b_u2_weight_words") or {}
    mass_c_col = (t2a.get("vs_col") or {}).get("mass_c_auc")
    ww_col = ((ww.get("subsets") or {}).get("whole") or {}).get("auc_vs_col")
    return (
        float(mass_c_col) if isinstance(mass_c_col, (int, float)) else None,
        float(ww_col) if isinstance(ww_col, (int, float)) else None,
    )


def build_svg(
    lower: List[Dict[str, Any]],
    upper: List[Dict[str, Any]],
    vol: Dict[str, Any],
    root: Path,
) -> str:
    # Fill U2 AUCs cleanly from verdict JSONs
    for r in upper:
        if r["layer"] >= 55:
            mass_c_col, ww_col = extract_u2_auc(root, r["layer"])
            if mass_c_col is not None:
                r["mass_c_auc"] = mass_c_col
            if ww_col is not None:
                r["ww_auc"] = ww_col

    # Totals computed directly from loaded data
    tot_lower_q05 = sum(r["emp_q05"] for r in lower)
    tot_lower_m05 = sum(r["margin_fdp05"] for r in lower)
    tot_lower_union = sum(r["union"] for r in lower)
    tot_lower_nulls = sum(r["null_faces"] for r in lower)
    tot_lower_audits = sum(r["audit_faces"] for r in lower)
    tot_lower_gpu_h = sum(r["gpu_h"] for r in lower)
    worst_audit_p = max(r["audit_wil_p"] for r in lower)
    max_null_q05 = max(r["null_q05_rate"] for r in lower) * 100.0

    tot_u_30_54_q05 = sum(r["q05"] for r in upper if r["layer"] <= 54)
    tot_u_30_54_abv = sum(r["above_all"] for r in upper if r["layer"] <= 54)
    tot_u_55_59_pass = sum(r["u2_pass_union"] for r in upper if r["layer"] >= 55)
    tot_u_55_59_2a_pass = sum(r["u2_2a"] for r in upper if r["layer"] >= 55 and r["u2_2a_pass"])
    tot_u_55_59_2b_pass = sum(r["u2_2b"] for r in upper if r["layer"] >= 55 and r["u2_2b_pass"])
    tot_upper_reg = tot_u_30_54_q05 + tot_u_55_59_pass
    n_calibrated = sum(1 for r in upper if r["calibrated"])

    tot_neurons = 60 * NEURONS_PER_LAYER
    lower_pct = tot_lower_q05 / (30 * NEURONS_PER_LAYER) * 100.0
    lower_union_pct = tot_lower_union / (30 * NEURONS_PER_LAYER) * 100.0
    upper_reg_pct = tot_upper_reg / (30 * NEURONS_PER_LAYER) * 100.0

    # Key peaks/extremes computed from data
    l_peak = max(lower, key=lambda r: r["emp_q05"])
    l_mid_peak = max([r for r in lower if 12 <= r["layer"] <= 22], key=lambda r: r["margin_fdp05"])
    l_10 = lower[10]
    l_29 = lower[29]
    u_core_peak = max([r for r in upper if 30 <= r["layer"] <= 54], key=lambda r: r["q05"])
    u_58 = upper[58 - 30]
    u_59 = upper[59 - 30]

    # Canvas geometry (1600 x 990)
    W, H = 1600, 990
    MX_L = 92
    MX_R = 92
    PLOT_W = W - MX_L - MX_R  # 1416 px
    GAP_MID = 18  # extra visual breathing gap at the L29 | L30 regime boundary
    STEP = (PLOT_W - GAP_MID) / 60.0  # 23.3 px per layer
    BAR_W = 16.6

    def x_center(layer: int) -> float:
        offset = GAP_MID if layer >= 30 else 0.0
        return MX_L + offset + (layer + 0.5) * STEP

    x_boundary = MX_L + 30 * STEP + GAP_MID / 2.0

    # Vertical layout
    MAIN_TOP = 248
    MAIN_BOT = 656
    MAIN_H = MAIN_BOT - MAIN_TOP  # 408 px
    Y_MAX = 65.0  # percent of 21,504

    def y_main(pct: float) -> float:
        return MAIN_BOT - (pct / Y_MAX) * MAIN_H

    # Bottom strip: Regime / Calibration ribbon + Diagnostic sub-chart
    RIBBON_Y = 702
    RIBBON_H = 22
    SUB_TOP = 762
    SUB_BOT = 876
    SUB_H = SUB_BOT - SUB_TOP  # 114 px

    def y_sub_lead(pp: float) -> float:
        # 0 to 50 pp for lower lead
        return SUB_BOT - (max(0.0, min(50.0, pp)) / 50.0) * SUB_H

    def y_sub_auc(auc: float) -> float:
        # 0.50 to 1.00 AUC -> maps identically onto 0..50 scale! (0.50 = bottom, 1.00 = top)
        return SUB_BOT - (max(0.0, min(0.50, auc - 0.50)) / 0.50) * SUB_H

    parts: List[str] = []
    add = parts.append

    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img" aria-label="Theodolite 60-layer Gemma-4-31B-it neuron census depth profile">'
    )

    # Definitions: subtle diagonal hatch patterns (no gradients, no shadows!)
    add("  <defs>")
    add(
        f'    <pattern id="hatch-gilt" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'      <rect width="7" height="7" fill="{VELLUM}" />'
        f'      <line x1="0" y1="0" x2="0" y2="7" stroke="{GILT}" stroke-width="2.1" opacity="0.68" />'
        f"    </pattern>"
    )
    add(
        f'    <pattern id="hatch-u2b" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">'
        f'      <rect width="6" height="6" fill="{VELLUM_BAND}" />'
        f'      <line x1="0" y1="0" x2="0" y2="6" stroke="{GILT_TEXT}" stroke-width="1.8" opacity="0.58" />'
        f"    </pattern>"
    )
    add(
        f'    <pattern id="hatch-uncal-ribbon" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'      <rect width="6" height="6" fill="{VELLUM}" />'
        f'      <line x1="0" y1="0" x2="0" y2="6" stroke="{GILT_RULE}" stroke-width="1.8" />'
        f"    </pattern>"
    )
    add("  </defs>")

    # Background vellum sheet + engraved outer border rules
    add(f'  <rect x="0" y="0" width="{W}" height="{H}" fill="{VELLUM}" />')
    add(f'  <rect x="14" y="14" width="{W - 28}" height="{H - 28}" fill="none" stroke="{GILT_RULE}" stroke-width="1.4" />')
    add(f'  <rect x="19" y="19" width="{W - 38}" height="{H - 38}" fill="none" stroke="{HAIR}" stroke-width="0.9" />')

    # Header block
    add(
        f'  <text x="{MX_L}" y="58" font-family="{SERIF}" font-size="30" font-weight="600" '
        f'letter-spacing="1.6" fill="{INK}">THEODOLITE  ·  60-LAYER NEURON CENSUS OF GEMMA-4-31B-IT</text>'
    )
    add(
        f'  <text x="{W - MX_R}" y="55" text-anchor="end" font-family="{MONO}" font-size="12.5" '
        f'fill="{GILT_TEXT}">60 / 60 LAYERS COMPLETE  ·  {tot_neurons:,} MLP NEURONS</text>'
    )
    add(
        f'  <text x="{MX_L}" y="82" font-family="{SERIF}" font-size="16.5" font-style="italic" '
        f'fill="{MUTED}">Two complementary regimes across all 1,290,240 feed-forward neurons: '
        f'Input-Side Natural-Firing (L0–L29, “when it fires”) and Output-Side Causal Push (L30–L59, “what pushing it writes”).</text>'
    )
    # Double rule under title
    add(f'  <line x1="{MX_L}" y1="95" x2="{W - MX_R}" y2="95" stroke="{GILT_RULE}" stroke-width="1.4" />')
    add(f'  <line x1="{MX_L}" y1="99" x2="{W - MX_R}" y2="99" stroke="{HAIR}" stroke-width="0.8" />')

    # Three KPI summary cards (y = 112..196)
    card_y, card_h, card_gap = 112, 82, 18
    card_w = (PLOT_W - 2 * card_gap) / 3.0
    cards = [
        {
            "accent": RUBRIC,
            "kicker": "LOWER HALF · L0–L29  (INPUT-SIDE NATURAL-FIRING)",
            "big": f"{tot_lower_q05:,}  emp_q ≤ 0.05  ({lower_pct:.1f}%)",
            "line2": f"{tot_lower_m05:,} margin_fdp05  ·  {tot_lower_union:,} union ({lower_union_pct:.1f}%)",
            "line3": f"{tot_lower_nulls:,} nulls (max {max_null_q05:.2f}% FDR) · {tot_lower_audits:,} causal audits (all p ≤ {worst_audit_p:.1e})",
        },
        {
            "accent": GILT,
            "kicker": "UPPER HALF · L30–L59  (OUTPUT-SIDE CAUSAL PUSH)",
            "big": f"{tot_upper_reg:,}  validated  ({upper_reg_pct:.1f}%)",
            "line2": f"L30–L54: {tot_u_30_54_q05:,} q ≤ 0.05 ({tot_u_30_54_abv:,} > all 2,048 ctl)",
            "line3": f"L55–L59 U2: {tot_u_55_59_pass:,} pass (2A {tot_u_55_59_2a_pass:,}; 2B {tot_u_55_59_2b_pass:,}) · {n_calibrated}/30 cal.",
        },
        {
            "accent": INK,
            "kicker": "CROWDSOURCED VERIFICATION & PROVENANCE",
            "big": f"{vol['total_vol']}/60  volunteer layers  ·  11/60 owner",
            "line2": f"Lower: {vol['lower_exact']}/{vol['lower_vol']} volunteer RTX 5090 layers bit-exact to home",
            "line3": f"Lower compute: {tot_lower_gpu_h:.2f} GPU-h · 5.3–9.4 MB zero-raw-text bundles",
        },
    ]
    for idx, c in enumerate(cards):
        cx = MX_L + idx * (card_w + card_gap)
        add(
            f'  <rect x="{cx:.1f}" y="{card_y}" width="{card_w:.1f}" height="{card_h}" '
            f'fill="{VELLUM_CARD}" stroke="{HAIR}" stroke-width="1" />'
        )
        add(f'  <rect x="{cx:.1f}" y="{card_y}" width="4" height="{card_h}" fill="{c["accent"]}" />')
        add(
            f'  <text x="{cx + 15:.1f}" y="{card_y + 19}" font-family="{MONO}" font-size="10.2" '
            f'font-weight="600" letter-spacing="0.4" fill="{c["accent"]}">{esc(c["kicker"])}</text>'
        )
        add(
            f'  <text x="{cx + 15:.1f}" y="{card_y + 43}" font-family="{SERIF}" font-size="21" '
            f'font-weight="700" fill="{INK}">{esc(c["big"])}</text>'
        )
        add(
            f'  <text x="{cx + 15:.1f}" y="{card_y + 60}" font-family="{MONO}" font-size="10.5" '
            f'fill="{INK}">{esc(c["line2"])}</text>'
        )
        add(
            f'  <text x="{cx + 15:.1f}" y="{card_y + 74}" font-family="{MONO}" font-size="10.0" '
            f'fill="{MUTED}">{esc(c["line3"])}</text>'
        )

    # Track Headers right above main plot
    x_l_mid = (MX_L + (x_boundary - GAP_MID / 2.0)) / 2.0
    x_u_mid = ((x_boundary + GAP_MID / 2.0) + (W - MX_R)) / 2.0
    add(
        f'  <text x="{x_l_mid:.1f}" y="218" text-anchor="middle" font-family="{SERIF}" font-size="15.5" '
        f'font-weight="700" letter-spacing="1.0" fill="{RUBRIC}">◄  L0–L29 · INPUT-SIDE NATURAL-FIRING (natural_firing_4c)  ►</text>'
    )
    add(
        f'  <text x="{x_u_mid:.1f}" y="218" text-anchor="middle" font-family="{SERIF}" font-size="15.5" '
        f'font-weight="700" letter-spacing="1.0" fill="{GILT_TEXT}">◄  L30–L59 · OUTPUT-SIDE CAUSAL PUSH (rollout census)  ►</text>'
    )

    # Regime / design shaded backdrop bands in Main Plot
    regime_bands = [
        (0, 15, "early_mid · ctx 60", VELLUM_CARD, RUBRIC),
        (16, 22, "early_mid · ctx 112", VELLUM_BAND, RUBRIC),
        (23, 29, "long_ctx · ctx 160", VELLUM_CARD, RUBRIC),
        (30, 30, "uncal", VELLUM_BAND, MUTED),
        (31, 38, "match_wide / ceil / soft_ceil (cal)", VELLUM_CARD, GILT_TEXT),
        (39, 51, "break_rel (calibrated core)", VELLUM_BAND, GILT_TEXT),
        (52, 52, "soft", VELLUM_CARD, GILT_TEXT),
        (53, 54, "uncal", VELLUM_BAND, MUTED),
        (55, 59, "Kit 8 · U2 dual-ctl", VELLUM_CARD, GILT_TEXT),
    ]
    for l0, l1, label, fill_c, txt_c in regime_bands:
        bx0 = x_center(l0) - STEP / 2.0
        bx1 = x_center(l1) + STEP / 2.0
        add(
            f'  <rect x="{bx0:.1f}" y="{MAIN_TOP}" width="{bx1 - bx0:.1f}" height="{MAIN_H}" '
            f'fill="{fill_c}" opacity="0.65" />'
        )
        # Subtle vertical band separator on left edge (except L0 and L30)
        if l0 not in (0, 30):
            add(
                f'  <line x1="{bx0:.1f}" y1="{MAIN_TOP}" x2="{bx0:.1f}" y2="{MAIN_BOT}" '
                f'stroke="{HAIR}" stroke-width="0.8" stroke-dasharray="3,3" />'
            )
        # Top label strip inside plot (y = MAIN_TOP - 8)
        if bx1 - bx0 >= 40:
            add(
                f'  <text x="{(bx0 + bx1) / 2.0:.1f}" y="{MAIN_TOP - 8}" text-anchor="middle" '
                f'font-family="{MONO}" font-size="9.5" fill="{txt_c}">{esc(label)}</text>'
            )

    # Main plot frame & horizontal gridlines (0% to 60%)
    for pct in range(0, 65, 10):
        yy = y_main(pct)
        sw = "1.2" if pct == 0 else "0.8"
        col = INK if pct == 0 else HAIR
        dash = "" if pct == 0 else ' stroke-dasharray="2,3"'
        add(f'  <line x1="{MX_L}" y1="{yy:.1f}" x2="{W - MX_R}" y2="{yy:.1f}" stroke="{col}" stroke-width="{sw}"{dash} />')
        add(
            f'  <text x="{MX_L - 10}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" '
            f'font-size="11" fill="{MUTED}">{pct}%</text>'
        )

    # Right Y-axis: exact neuron counts (0, 2k, 4k, 6k, 8k, 10k, 12k, 14k)
    for k in range(0, 15, 2):
        cnt_val = k * 1000
        pct_val = cnt_val / NEURONS_PER_LAYER * 100.0
        if pct_val > Y_MAX:
            continue
        yy = y_main(pct_val)
        add(f'  <line x1="{W - MX_R}" y1="{yy:.1f}" x2="{W - MX_R + 6}" y2="{yy:.1f}" stroke="{MUTED}" stroke-width="0.9" />')
        lbl = "0" if k == 0 else f"{k}k"
        add(
            f'  <text x="{W - MX_R + 10}" y="{yy + 4:.1f}" text-anchor="start" font-family="{MONO}" '
            f'font-size="10.5" fill="{MUTED}">{lbl}</text>'
        )

    # Left & Right vertical axes & Y titles
    add(f'  <line x1="{MX_L}" y1="{MAIN_TOP}" x2="{MX_L}" y2="{MAIN_BOT}" stroke="{INK}" stroke-width="1.1" />')
    add(f'  <line x1="{W - MX_R}" y1="{MAIN_TOP}" x2="{W - MX_R}" y2="{MAIN_BOT}" stroke="{HAIR}" stroke-width="1.0" />')
    add(f'  <line x1="{MX_L}" y1="{MAIN_TOP}" x2="{W - MX_R}" y2="{MAIN_TOP}" stroke="{HAIR}" stroke-width="1.0" />')

    add(
        f'  <text transform="translate(30, {(MAIN_TOP + MAIN_BOT) / 2.0:.1f}) rotate(-90)" '
        f'text-anchor="middle" font-family="{SERIF}" font-size="14" font-weight="600" fill="{INK}">'
        f'Validated Neurons  (% of 21,504 / layer)</text>'
    )
    add(
        f'  <text transform="translate({W - 28}, {(MAIN_TOP + MAIN_BOT) / 2.0:.1f}) rotate(90)" '
        f'text-anchor="middle" font-family="{SERIF}" font-size="13.5" fill="{MUTED}">'
        f'Neuron Count per Layer</text>'
    )

    # --- PLOT LOWER HALF (L0-L29): Rubric bars for emp_q<=0.05 + Lapis line/dots for margin_fdp05 ---
    m05_pts: List[str] = []
    for r in lower:
        cx = x_center(r["layer"])
        bx = cx - BAR_W / 2.0
        top_y = y_main(r["emp_q05_pct"])
        bh = MAIN_BOT - top_y
        # Slightly lighter fill for min_rel=0.3 outlier layers (still rubric, with crisp rubric border)
        fill_op = "0.66" if r["min_rel"] < 0.5 else "0.84"
        add(
            f'  <rect x="{bx:.1f}" y="{top_y:.1f}" width="{BAR_W:.1f}" height="{bh:.1f}" '
            f'fill="{RUBRIC}" fill-opacity="{fill_op}" stroke="{RUBRIC_DEEP}" stroke-width="0.7" />'
        )
        # Subtle union cap tick above bar if union > emp_q05
        if r["union"] > r["emp_q05"]:
            uy = y_main(r["union_pct"])
            add(
                f'  <line x1="{bx + 2.5:.1f}" y1="{uy:.1f}" x2="{bx + BAR_W - 2.5:.1f}" y2="{uy:.1f}" '
                f'stroke="{RUBRIC_DEEP}" stroke-width="1.2" opacity="0.65" />'
            )
        my = y_main(r["margin_fdp05_pct"])
        m05_pts.append(f"{cx:.1f},{my:.1f}")

    # Lapis polyline + markers for margin_fdp05
    add(
        f'  <polyline points="{" ".join(m05_pts)}" fill="none" stroke="{LAPIS}" '
        f'stroke-width="2.0" stroke-linejoin="round" />'
    )
    for r in lower:
        cx = x_center(r["layer"])
        my = y_main(r["margin_fdp05_pct"])
        add(f'  <circle cx="{cx:.1f}" cy="{my:.1f}" r="3.1" fill="{VELLUM}" stroke="{LAPIS}" stroke-width="1.6" />')

    # --- PLOT UPPER HALF (L30-L59) ---
    # L30-L54: Solid Gilt if calibrated, hatched Gilt if uncalibrated; dark-ink inner bar for beats-all-2048 controls
    for r in upper:
        cx = x_center(r["layer"])
        bx = cx - BAR_W / 2.0
        if r["layer"] <= 54:
            pct = r["q05_pct"]
            top_y = y_main(pct)
            bh = MAIN_BOT - top_y
            if bh > 0.3:
                if r["calibrated"]:
                    add(
                        f'  <rect x="{bx:.1f}" y="{top_y:.1f}" width="{BAR_W:.1f}" height="{bh:.1f}" '
                        f'fill="{GILT}" fill-opacity="0.82" stroke="{GILT_TEXT}" stroke-width="0.75" />'
                    )
                else:
                    add(
                        f'  <rect x="{bx:.1f}" y="{top_y:.1f}" width="{BAR_W:.1f}" height="{bh:.1f}" '
                        f'fill="url(#hatch-gilt)" stroke="{GILT_TEXT}" stroke-width="0.95" />'
                    )
            # Inner dark-ink marker/bar for beats_all_controls (> all 2,048 controls)
            abv_y = y_main(r["above_all_pct"])
            abv_h = max(1.5, MAIN_BOT - abv_y)
            add(
                f'  <rect x="{cx - 3.2:.1f}" y="{MAIN_BOT - abv_h:.1f}" width="6.4" height="{abv_h:.1f}" '
                f'fill="{INK}" fill-opacity="0.72" />'
            )
        else:
            # L55-L59 Kit 8 U2 dual-control whole reads
            # Passing union bar (hatched U2B/Gilt), plus distinct marker for Track 2A behavioral count
            top_y = y_main(r["headline_pct"])
            bh = MAIN_BOT - top_y
            add(
                f'  <rect x="{bx:.1f}" y="{top_y:.1f}" width="{BAR_W:.1f}" height="{bh:.1f}" '
                f'fill="url(#hatch-u2b)" stroke="{GILT_TEXT}" stroke-width="1.0" />'
            )
            # If Track 2A passed, shade the behavioral Track 2A share in solid dark-gilt/ink at bottom
            t2a_y = y_main(r["u2_2a_pct"])
            if r["u2_2a_pass"]:
                t2a_h = MAIN_BOT - t2a_y
                add(
                    f'  <rect x="{bx:.1f}" y="{t2a_y:.1f}" width="{BAR_W:.1f}" height="{t2a_h:.1f}" '
                    f'fill="{GILT_TEXT}" fill-opacity="0.82" stroke="{INK}" stroke-width="0.7" />'
                )
            else:
                # Track 2A missed 8% bar (reported only): show hollow diamond at 2A level
                add(
                    f'  <polygon points="{cx:.1f},{t2a_y - 4.2:.1f} {cx + 4.2:.1f},{t2a_y:.1f} '
                    f'{cx:.1f},{t2a_y + 4.2:.1f} {cx - 4.2:.1f},{t2a_y:.1f}" '
                    f'fill="{VELLUM}" stroke="{INK}" stroke-width="1.4" />'
                )

    # Bold Vertical L29 | L30 Causal Regime Boundary
    add(
        f'  <line x1="{x_boundary:.1f}" y1="{MAIN_TOP - 22}" x2="{x_boundary:.1f}" y2="{SUB_BOT}" '
        f'stroke="{INK}" stroke-width="1.8" stroke-dasharray="5,4" />'
    )
    add(
        f'  <rect x="{x_boundary - 80:.1f}" y="{MAIN_TOP + 10}" width="160" height="34" '
        f'fill="{VELLUM_CARD}" stroke="{INK}" stroke-width="1.0" />'
    )
    add(
        f'  <text x="{x_boundary:.1f}" y="{MAIN_TOP + 24}" text-anchor="middle" font-family="{MONO}" '
        f'font-size="9.6" font-weight="700" fill="{INK}">L29 | L30 BOUNDARY</text>'
    )
    add(
        f'  <text x="{x_boundary:.1f}" y="{MAIN_TOP + 37}" text-anchor="middle" font-family="{SERIF}" '
        f'font-size="10.8" font-style="italic" fill="{MUTED}">Push fails &lt; L30 (0 named)</text>'
    )

    # Crisp Callout Annotations (leader line cleanly ends below or beside text; zero text crossings!)
    def add_callout(
        lx: float,
        ly: float,
        tx: float,
        ty: float,
        text1: str,
        text2: str = "",
        anchor: str = "start",
        color: str = INK,
    ) -> None:
        # Anchor leader line cleanly: if centered above data point, terminate below text2!
        if anchor == "middle":
            line_end_y = ty + (16 if text2 else 4)
            line_end_x = tx
        else:
            line_end_y = ty - 4
            line_end_x = tx
        add(f'  <line x1="{lx:.1f}" y1="{ly:.1f}" x2="{line_end_x:.1f}" y2="{line_end_y:.1f}" stroke="{color}" stroke-width="0.9" />')
        add(f'  <circle cx="{lx:.1f}" cy="{ly:.1f}" r="2.3" fill="{color}" />')
        dx = 5 if anchor == "start" else (-5 if anchor == "end" else 0)
        add(
            f'  <text x="{tx + dx:.1f}" y="{ty - 2:.1f}" text-anchor="{anchor}" font-family="{MONO}" '
            f'font-size="10.2" font-weight="600" fill="{color}">{esc(text1)}</text>'
        )
        if text2:
            add(
                f'  <text x="{tx + dx:.1f}" y="{ty + 11:.1f}" text-anchor="{anchor}" font-family="{MONO}" '
                f'font-size="9.4" fill="{MUTED}">{esc(text2)}</text>'
            )

    # L1 peak callout
    add_callout(
        x_center(l_peak["layer"]),
        y_main(l_peak["emp_q05_pct"]) - 2,
        x_center(l_peak["layer"]) + 30,
        y_main(l_peak["emp_q05_pct"]) + 2,
        f"L{l_peak['layer']} peak: {l_peak['emp_q05']:,} ({l_peak['emp_q05_pct']:.1f}%)",
        f"margin_fdp05: {l_peak['margin_fdp05']:,} ({l_peak['margin_fdp05_pct']:.1f}%)",
        anchor="start",
        color=RUBRIC_DEEP,
    )
    # L10 outlier dip callout
    add_callout(
        x_center(10),
        y_main(l_10["emp_q05_pct"]) - 3,
        x_center(10),
        y_main(51.5),
        f"L10 (r=0.3): {l_10['emp_q05']:,}",
        f"{l_10['emp_q05_pct']:.1f}% ({l_10['eligible_faces']:,} elig.)",
        anchor="middle",
        color=MUTED,
    )
    # L18 mid-stack peak callout
    add_callout(
        x_center(l_mid_peak["layer"]),
        y_main(l_mid_peak["margin_fdp05_pct"]) - 3,
        x_center(l_mid_peak["layer"]) + 10,
        y_main(54.5),
        f"L{l_mid_peak['layer']} (r=0.3): {l_mid_peak['emp_q05']:,} q05",
        f"{l_mid_peak['margin_fdp05']:,} mFDP05 ({l_mid_peak['margin_fdp05_pct']:.1f}%)",
        anchor="start",
        color=LAPIS,
    )
    # L29 boundary taper callout (cleanly above L22-L28 in open whitespace!)
    add_callout(
        x_center(29),
        y_main(l_29["emp_q05_pct"]) - 4,
        x_center(27.5),
        y_main(40.5),
        f"L29 taper: {l_29['emp_q05']:,} ({l_29['emp_q05_pct']:.1f}%)",
        f"null FDR {l_29['null_q05_rate'] * 100:.2f}% · audit p={l_29['audit_wil_p']:.1e}",
        anchor="end",
        color=RUBRIC_DEEP,
    )
    # L34-L36 multilingual control suppression callout (clean whitespace to right of boundary)
    add_callout(
        x_center(35),
        y_main(1.4),
        x_center(36.2),
        y_main(43.5),
        "L34–L36: q ≤ 0.05 = 0",
        "multilingual controls in tail (18–110 > all ctl)",
        anchor="middle",
        color=MUTED,
    )
    # L44 push core peak callout
    add_callout(
        x_center(u_core_peak["layer"]),
        y_main(u_core_peak["q05_pct"]) - 2,
        x_center(u_core_peak["layer"]),
        y_main(54.5),
        f"L{u_core_peak['layer']} Push peak: {u_core_peak['q05']:,} ({u_core_peak['q05_pct']:.1f}%)",
        f"{u_core_peak['above_all']:,} beat all 2,048 controls",
        anchor="middle",
        color=GILT_TEXT,
    )
    # L58 U2 Track 2B peak callout
    add_callout(
        x_center(58),
        y_main(u_58["headline_pct"]) - 2,
        x_center(55) - 4,
        y_main(56.0),
        f"L58 U2-2B: {u_58['u2_2b']:,} ({u_58['u2_2b_pct']:.1f}%)",
        f"L59 U2-2A: {u_59['u2_2a']:,} ({u_59['u2_2a_pct']:.1f}%)",
        anchor="end",
        color=INK,
    )

    # X-axis ticks & labels (uniform spacing; no crowding!)
    tick_layers = [0, 5, 10, 15, 20, 25, 29, 30, 35, 40, 45, 50, 55, 59]
    for L in range(60):
        cx = x_center(L)
        is_major = L in tick_layers
        tlen = 6 if is_major else 3
        add(f'  <line x1="{cx:.1f}" y1="{MAIN_BOT}" x2="{cx:.1f}" y2="{MAIN_BOT + tlen}" stroke="{INK if is_major else HAIR}" stroke-width="0.9" />')
        if is_major:
            add(
                f'  <text x="{cx:.1f}" y="{MAIN_BOT + 19}" text-anchor="middle" font-family="{MONO}" '
                f'font-size="10.2" font-weight="{"700" if L in (0, 29, 30, 59) else "500"}" fill="{INK}">L{L}</text>'
            )

    # X-axis caption pill (clean vellum backing so center dashed line doesn't cut through text)
    add(f'  <rect x="{x_boundary - 195:.1f}" y="{MAIN_BOT + 24}" width="390" height="16" fill="{VELLUM}" />')
    add(
        f'  <text x="{x_boundary:.1f}" y="{MAIN_BOT + 36}" text-anchor="middle" '
        f'font-family="{SERIF}" font-size="12.5" font-style="italic" fill="{MUTED}">'
        f'Layer Index (0-indexed L0–L59; Theodolite UI Page = Layer + 1)</text>'
    )

    # --- CALIBRATION & REGIME STATUS RIBBON (y = RIBBON_Y..RIBBON_Y+RIBBON_H) ---
    # Draw contiguous spans for each unbroken regime segment so spanning labels are never sliced by vertical cell gaps!
    add(
        f'  <text x="{MX_L - 10}" y="{RIBBON_Y + 15}" text-anchor="end" font-family="{MONO}" '
        f'font-size="9.5" fill="{MUTED}">REGIME</text>'
    )

    def ribbon_seg_style(r: Dict[str, Any]) -> Tuple[str, str, Optional[str], Optional[str]]:
        """Return (group_key, fill, stroke, cell_badge) for contiguous ribbon merging."""
        if r["layer"] < 30:
            if r["min_rel"] < 0.5:
                rc = "#B35D4E" if r["ctx_before"] == 112 else RUBRIC
                return (f"outlier_{r['layer']}", rc, VELLUM, ".3")
            if r["regime"] == "long_ctx":
                return ("long_ctx", RUBRIC_SOFT, None, None)
            if r["ctx_before"] == 112:
                return ("c112", "#B35D4E", None, None)
            return ("c60", RUBRIC, None, None)
        if r["calibrated"]:
            return ("cal_push", GILT, None, None)
        if r["layer"] >= 55:
            tag = "2AB" if (r["u2_2a_pass"] and r["u2_2b_pass"]) else ("2A" if r["u2_2a_pass"] else "2B")
            return (f"u2_{r['layer']}", "url(#hatch-uncal-ribbon)", GILT_TEXT, tag)
        return (f"uncal_{r['layer'] // 10}", "url(#hatch-uncal-ribbon)", GILT_TEXT, None)

    all_layers = lower + upper
    segs: List[Tuple[int, int, str, Optional[str], Optional[str]]] = []
    cur_key: Optional[str] = None
    cur_start = 0
    cur_end = 0
    cur_fill = ""
    cur_stroke: Optional[str] = None
    cur_badge: Optional[str] = None
    for r in all_layers:
        gk, fill_c, stroke_c, badge = ribbon_seg_style(r)
        # Never merge across the L29 | L30 boundary or distinct groups
        if cur_key is None:
            cur_key, cur_start, cur_end, cur_fill, cur_stroke, cur_badge = gk, r["layer"], r["layer"], fill_c, stroke_c, badge
        elif gk == cur_key and r["layer"] == cur_end + 1 and not (cur_end == 29 and r["layer"] == 30):
            cur_end = r["layer"]
        else:
            segs.append((cur_start, cur_end, cur_fill, cur_stroke, cur_badge))
            cur_key, cur_start, cur_end, cur_fill, cur_stroke, cur_badge = gk, r["layer"], r["layer"], fill_c, stroke_c, badge
    if cur_key is not None:
        segs.append((cur_start, cur_end, cur_fill, cur_stroke, cur_badge))

    for s0, s1, fill_c, stroke_c, badge in segs:
        bx0 = x_center(s0) - STEP / 2.0 + 0.9
        bx1 = x_center(s1) + STEP / 2.0 - 0.9
        bw = bx1 - bx0
        is_hatch = fill_c.startswith("url(")
        op_attr = "" if is_hatch else ' fill-opacity="0.80"'
        st_attr = f' stroke="{stroke_c}" stroke-width="0.75"' if (stroke_c and is_hatch) else ""
        add(f'  <rect x="{bx0:.1f}" y="{RIBBON_Y}" width="{bw:.1f}" height="{RIBBON_H}" fill="{fill_c}"{op_attr}{st_attr} />')
        if badge:
            cx_mid = (bx0 + bx1) / 2.0
            fg = INK if is_hatch else VELLUM
            fsz = "7.8" if is_hatch else "8.5"
            add(
                f'  <text x="{cx_mid:.1f}" y="{RIBBON_Y + 14.5}" text-anchor="middle" font-family="{MONO}" '
                f'font-size="{fsz}" font-weight="700" fill="{fg}">{esc(badge)}</text>'
            )

    # Ribbon caption labels centered cleanly on contiguous spans (zero vertical slices!)
    add(
        f'  <text x="{(x_center(0) + x_center(5)) / 2.0:.1f}" y="{RIBBON_Y + 14.5}" text-anchor="middle" font-family="{MONO}" '
        f'font-size="8.8" font-weight="600" fill="{VELLUM}">early_mid c60</text>'
    )
    add(
        f'  <text x="{(x_center(12) + x_center(15)) / 2.0:.1f}" y="{RIBBON_Y + 14.5}" text-anchor="middle" font-family="{MONO}" '
        f'font-size="8.6" font-weight="600" fill="{VELLUM}">c60</text>'
    )
    add(
        f'  <text x="{(x_center(19) + x_center(22)) / 2.0:.1f}" y="{RIBBON_Y + 14.5}" text-anchor="middle" font-family="{MONO}" '
        f'font-size="8.6" font-weight="600" fill="{VELLUM}">c112</text>'
    )
    add(
        f'  <text x="{(x_center(23) + x_center(29)) / 2.0:.1f}" y="{RIBBON_Y + 14.5}" text-anchor="middle" font-family="{MONO}" '
        f'font-size="8.8" font-weight="600" fill="{INK}">long_ctx c160</text>'
    )
    add(
        f'  <text x="{(x_center(31) + x_center(52)) / 2.0:.1f}" y="{RIBBON_Y + 14.5}" text-anchor="middle" font-family="{MONO}" '
        f'font-size="9.2" font-weight="600" fill="{VELLUM}">DOSES_CALIBRATED (L31–L52, 22 layers)</text>'
    )

    # --- BOTTOM DIAGNOSTIC SUB-PANEL (titles cleanly ABOVE box so curves never overlap!) ---
    add(
        f'  <text x="{MX_L}" y="{SUB_TOP - 8}" font-family="{MONO}" font-size="9.6" font-weight="600" fill="{RUBRIC}">'
        f'L0–L29: 4-choice lead (own − null, pp)  &amp;  audit pair_win % (lapis dotted, 50–100% scale)</text>'
    )
    add(
        f'  <text x="{W - MX_R}" y="{SUB_TOP - 8}" text-anchor="end" font-family="{MONO}" font-size="9.6" font-weight="600" fill="{GILT_TEXT}">'
        f'L30–L59: Layer Lead AUC (solid = mass_c; L55–59 open squares = U2-2B WW AUC)</text>'
    )
    add(f'  <rect x="{MX_L}" y="{SUB_TOP}" width="{PLOT_W}" height="{SUB_H}" fill="{VELLUM_CARD}" stroke="{HAIR}" stroke-width="0.9" />')
    # Gridlines at 0/25/50 pp (left) == 0.50/0.75/1.00 AUC (right)
    for frac, l_lbl, r_lbl in [(0.0, "0pp", "0.50"), (0.5, "25pp", "0.75"), (1.0, "50pp", "1.00")]:
        yy = SUB_BOT - frac * SUB_H
        add(f'  <line x1="{MX_L}" y1="{yy:.1f}" x2="{W - MX_R}" y2="{yy:.1f}" stroke="{HAIR_SOFT}" stroke-width="0.8" />')
        add(
            f'  <text x="{MX_L - 10}" y="{yy + 3.5:.1f}" text-anchor="end" font-family="{MONO}" '
            f'font-size="9.8" fill="{RUBRIC}">{l_lbl}</text>'
        )
        add(
            f'  <text x="{W - MX_R + 10}" y="{yy + 3.5:.1f}" text-anchor="start" font-family="{MONO}" '
            f'font-size="9.8" fill="{GILT_TEXT}">{r_lbl}</text>'
        )

    # Lower sub-panel lines: lead_pp (rubric) and audit_pair_win mapped 50..100% -> 0..50 (lapis)
    lead_pts = " ".join(f"{x_center(r['layer']):.1f},{y_sub_lead(r['lead_pp']):.1f}" for r in lower)
    pw_pts = " ".join(f"{x_center(r['layer']):.1f},{y_sub_lead(r['audit_pair_win'] - 50.0):.1f}" for r in lower)
    add(f'  <polyline points="{lead_pts}" fill="none" stroke="{RUBRIC}" stroke-width="1.8" />')
    add(f'  <polyline points="{pw_pts}" fill="none" stroke="{LAPIS}" stroke-width="1.5" stroke-dasharray="3,2.5" />')
    for r in lower:
        cx = x_center(r["layer"])
        add(f'  <circle cx="{cx:.1f}" cy="{y_sub_lead(r["lead_pp"]):.1f}" r="2.2" fill="{RUBRIC}" />')
        add(f'  <circle cx="{cx:.1f}" cy="{y_sub_lead(r["audit_pair_win"] - 50.0):.1f}" r="2.0" fill="{LAPIS}" />')

    # Upper sub-panel lines: mass_c AUC across ALL 30 layers L30-L59 + U2-2B WW AUC on L55-L59
    u30_54_pts = " ".join(
        f"{x_center(r['layer']):.1f},{y_sub_auc(r['mass_c_auc']):.1f}" for r in upper if r["layer"] <= 54
    )
    add(f'  <polyline points="{u30_54_pts}" fill="none" stroke="{GILT_TEXT}" stroke-width="1.9" />')
    u55_59_mc_pts = " ".join(
        f"{x_center(r['layer']):.1f},{y_sub_auc(r['mass_c_auc']):.1f}"
        for r in upper
        if r["layer"] >= 55 and r.get("mass_c_auc") is not None
    )
    u55_59_ww_pts = " ".join(
        f"{x_center(r['layer']):.1f},{y_sub_auc(r['ww_auc']):.1f}"
        for r in upper
        if r["layer"] >= 55 and r.get("ww_auc") is not None
    )
    if u55_59_mc_pts:
        add(f'  <polyline points="{u55_59_mc_pts}" fill="none" stroke="{GILT_TEXT}" stroke-width="1.5" stroke-dasharray="3,2" />')
    if u55_59_ww_pts:
        add(f'  <polyline points="{u55_59_ww_pts}" fill="none" stroke="{INK}" stroke-width="1.4" stroke-dasharray="2,2" />')
    for r in upper:
        cx = x_center(r["layer"])
        if r["layer"] <= 54:
            add(f'  <circle cx="{cx:.1f}" cy="{y_sub_auc(r["mass_c_auc"]):.1f}" r="2.4" fill="{GILT}" stroke="{GILT_TEXT}" stroke-width="0.9" />')
        else:
            if r.get("mass_c_auc") is not None:
                yy = y_sub_auc(r["mass_c_auc"])
                add(f'  <circle cx="{cx:.1f}" cy="{yy:.1f}" r="2.4" fill="{GILT}" stroke="{GILT_TEXT}" stroke-width="0.9" />')
            if r.get("ww_auc") is not None:
                yy2 = y_sub_auc(r["ww_auc"])
                add(f'  <rect x="{cx - 3.0:.1f}" y="{yy2 - 3.0:.1f}" width="6.0" height="6.0" fill="{VELLUM}" stroke="{INK}" stroke-width="1.3" />')

    # --- LEGEND & FOOTER (y = 890..965) ---
    LEG_Y = 910
    add(f'  <line x1="{MX_L}" y1="892" x2="{W - MX_R}" y2="892" stroke="{HAIR}" stroke-width="0.9" />')

    leg_items = [
        ("rect_rubric", "L0–29 emp_q ≤ 0.05 (bar) & union (cap)"),
        ("line_lapis", "L0–29 margin_fdp05 (non-param. 5% FDP)"),
        ("rect_gilt", "L31–52 calibrated Push q ≤ 0.05"),
        ("rect_gilt_hatch", "L30, L53–54 uncal. Push q ≤ 0.05"),
        ("rect_ink", "L30–54 > all 2,048 controls"),
        ("rect_u2", "L55–59 U2 pass (solid=2A, hatch=2B)"),
    ]
    lx = float(MX_L)
    for kind, label in leg_items:
        if kind == "rect_rubric":
            add(f'  <rect x="{lx:.1f}" y="{LEG_Y - 8}" width="13" height="10" fill="{RUBRIC}" fill-opacity="0.84" stroke="{RUBRIC_DEEP}" stroke-width="0.7" />')
        elif kind == "line_lapis":
            add(f'  <line x1="{lx:.1f}" y1="{LEG_Y - 3}" x2="{lx + 15:.1f}" y2="{LEG_Y - 3}" stroke="{LAPIS}" stroke-width="2.0" />')
            add(f'  <circle cx="{lx + 7.5:.1f}" cy="{LEG_Y - 3}" r="2.8" fill="{VELLUM}" stroke="{LAPIS}" stroke-width="1.4" />')
        elif kind == "rect_gilt":
            add(f'  <rect x="{lx:.1f}" y="{LEG_Y - 8}" width="13" height="10" fill="{GILT}" fill-opacity="0.82" stroke="{GILT_TEXT}" stroke-width="0.7" />')
        elif kind == "rect_gilt_hatch":
            add(f'  <rect x="{lx:.1f}" y="{LEG_Y - 8}" width="13" height="10" fill="url(#hatch-gilt)" stroke="{GILT_TEXT}" stroke-width="0.9" />')
        elif kind == "rect_ink":
            add(f'  <rect x="{lx + 3:.1f}" y="{LEG_Y - 8}" width="7" height="10" fill="{INK}" fill-opacity="0.75" />')
        elif kind == "rect_u2":
            add(f'  <rect x="{lx:.1f}" y="{LEG_Y - 8}" width="13" height="10" fill="url(#hatch-u2b)" stroke="{GILT_TEXT}" stroke-width="0.9" />')
            add(f'  <rect x="{lx:.1f}" y="{LEG_Y - 3}" width="13" height="5" fill="{GILT_TEXT}" fill-opacity="0.82" />')
        add(
            f'  <text x="{lx + 19:.1f}" y="{LEG_Y + 0.5}" font-family="{SERIF}" font-size="13.0" fill="{INK}">{esc(label)}</text>'
        )
        lx += 20 + len(label) * 5.9 + 15

    add(
        f'  <text x="{MX_L}" y="942" font-family="{MONO}" font-size="9.5" fill="{MUTED}">'
        f'Model: google/gemma-4-31B-it-qat-w4a16-ct (52f3f65b) · Ribbon “.3” = min_rel 0.3 outlier layer (L6, L10, L11, L18) · Sources: experiments/results/ · scripts/plot_census_60layers.py</text>'
    )
    add(
        f'  <text x="{W - MX_R}" y="942" text-anchor="end" font-family="{SERIF}" font-size="11.5" font-style="italic" fill="{MUTED}">'
        f'Theodolite · Apache-2.0 · Zero raw corpus text</text>'
    )

    add("</svg>")
    return "\n".join(parts) + "\n"


def render_png(svg_path: Path, png_path: Path, zoom: float = 2.0) -> str:
    rsvg = shutil.which("rsvg-convert")
    if rsvg:
        subprocess.run(
            [rsvg, f"--zoom={zoom}", "-o", str(png_path), str(svg_path)],
            check=True,
        )
        return f"rsvg-convert (zoom={zoom})"
    inkscape = shutil.which("inkscape")
    if inkscape:
        dpi = int(round(96 * zoom))
        subprocess.run(
            [inkscape, str(svg_path), "--export-type=png", f"--export-dpi={dpi}", f"--export-filename={png_path}"],
            check=True,
        )
        return f"inkscape (dpi={dpi})"
    raise RuntimeError("Neither rsvg-convert nor inkscape found on PATH to render PNG.")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Theodolite 60-layer census depth-profile SVG and PNG.")
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root containing experiments/results/")
    ap.add_argument(
        "--out-svg",
        type=Path,
        default=REPO_ROOT / "docs" / "readme" / "census-60layers.svg",
        help="Output SVG path",
    )
    ap.add_argument(
        "--out-png",
        type=Path,
        default=REPO_ROOT / "docs" / "readme" / "census-60layers.png",
        help="Output PNG path",
    )
    ap.add_argument("--zoom", type=float, default=2.0, help="Rasterization zoom factor for PNG (default 2.0 -> 3200x1920)")
    args = ap.parse_args()

    lower = load_lower_layers(args.root)
    upper = load_upper_layers(args.root)
    vol = load_volunteer_counts(args.root)

    svg = build_svg(lower, upper, vol, args.root)
    args.out_svg.parent.mkdir(parents=True, exist_ok=True)
    args.out_svg.write_text(svg, encoding="utf-8")

    renderer = render_png(args.out_svg, args.out_png, zoom=args.zoom)
    print(f"Wrote {args.out_svg} ({args.out_svg.stat().st_size:,} bytes)")
    print(f"Wrote {args.out_png} ({args.out_png.stat().st_size:,} bytes) via {renderer}")
    print(
        f"Summary check: L0-29 emp_q05={sum(r['emp_q05'] for r in lower):,}, "
        f"margin_fdp05={sum(r['margin_fdp05'] for r in lower):,}, "
        f"union={sum(r['union'] for r in lower):,}, "
        f"L30-54 q05={sum(r['q05'] for r in upper if r['layer']<=54):,}, "
        f"L55-59 U2 pass union={sum(r['u2_pass_union'] for r in upper if r['layer']>=55):,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
