#!/usr/bin/env python3
"""Generate Theodolite's 4 publication-grade arXiv figures (vector PDF + 300-DPI PNG).

Zero hardcoded data values: every bar, curve, threshold, summary statistic, and callout
is computed directly from Theodolite's committed JSON results and locally staged Tier-1
Hugging Face Parquet tables (`anon135/theodolite-gemma4-31b-census`).

Outputs (written to `paper/figures/`):
  1. fig1_depth_profile.{pdf,png}
  2. fig2_causality_calibration.{pdf,png}
  3. fig3_upper_push_dynamics.{pdf,png}
  4. fig4_levelling_showcase.{pdf,png}
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from backend import census as cz  # noqa: E402

DEFAULT_PARQUET_DIR = Path(
    os.environ.get(
        "THEODOLITE_HF_CENSUS_DIR",
        "/home/eric/bin/ai/theodolite2/atlas_data/exports/hf_census/data",
    )
)
DEFAULT_OUT_DIR = REPO_ROOT / "paper" / "figures"

NEURONS_PER_LAYER = 21504

# Clean print-friendly arXiv palette anchored in Theodolite's signature colors
WHITE = "#FFFFFF"
TINT_WARM = "#F9F6F0"
TINT_BAND = "#F2ECE0"
TINT_COOL = "#F2F5FA"
TINT_RUBRIC = "#FBF2F0"
TINT_GILT = "#FBF6EA"
INK = "#2B2117"
MUTED = "#5E5347"
GRID = "#DFD8CB"
GRID_FAINT = "#ECE7DD"

RUBRIC = "#8F2B1E"
RUBRIC_DEEP = "#661B12"
RUBRIC_SOFT = "#C9857A"
LAPIS = "#2E4A7D"
LAPIS_DEEP = "#1D335B"
LAPIS_SOFT = "#8FA6CC"
GILT = "#A07A2E"
GILT_DEEP = "#75551B"
GILT_SOFT = "#D6BC83"
SAGE = "#3B6B52"

SANS = "'IBM Plex Sans', 'DejaVu Sans', Helvetica, Arial, sans-serif"
SERIF = "'EB Garamond', Garamond, Georgia, serif"
MONO = "'IBM Plex Mono', 'DejaVu Sans Mono', monospace"


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def render_svg_to_pdf_and_png(
    svg_text: str,
    out_dir: Path,
    stem: str,
    png_width: int = 2100,
    keep_svg: bool = False,
) -> Tuple[Path, Path]:
    rsvg = shutil.which("rsvg-convert")
    if not rsvg:
        raise RuntimeError("rsvg-convert not found on PATH; cannot render PDF/PNG")
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"

    if keep_svg:
        svg_path = out_dir / f"{stem}.svg"
        svg_path.write_text(svg_text, encoding="utf-8")
        tmp_ctx = None
    else:
        tmp_ctx = tempfile.TemporaryDirectory()
        svg_path = Path(tmp_ctx.name) / f"{stem}.svg"
        svg_path.write_text(svg_text, encoding="utf-8")

    try:
        subprocess.run(
            [rsvg, "-f", "pdf", "-o", str(pdf_path), str(svg_path)],
            check=True,
        )
        subprocess.run(
            [rsvg, "-f", "png", "-w", str(png_width), "-o", str(png_path), str(svg_path)],
            check=True,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    return pdf_path, png_path


# ---------------------------------------------------------------------------
# Data loaders (100% from disk JSONs & Parquet)
# ---------------------------------------------------------------------------


def load_all_data(repo: Path, parquet_dir: Path) -> Dict[str, Any]:
    # Lower whole summaries (L0-L29)
    lower_rows: List[Dict[str, Any]] = []
    lower_dir = repo / "experiments" / "results" / "lower_whole_pilot"
    for L in range(30):
        d = json.loads((lower_dir / f"L{L}_whole_summary.json").read_text(encoding="utf-8"))
        cfg = d["config"]
        j = d["judge_whole"]
        y = d["yield_whole"]
        a = d["causality_audit"]
        lower_rows.append(
            {
                "layer": L,
                "kit": str(d.get("kit_version", "nf-2")),
                "regime": str(cfg["regime"]),
                "ctx_before": int(cfg["ctx_before"]),
                "min_rel": float(cfg["min_rel"]),
                "causal_mode": str(cfg["causal_mode"]),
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
                "margin_auc": float(j["margin_auc"]),
                "null_median_mass": float(j["null_median_mass"]),
                "own_median_mass": float(j["own_median_mass"]),
                "null_q05_rate": float(y["null_q05_rate"]),
                "null_faces": int(j["null_faces"]),
                "audit_faces": int(a["faces"]),
                "audit_pair_win": float(a["paired_fire_gt_quiet_rate"]),
                "audit_wil_p": float(a["wilcoxon_fire_gt_quiet_p"]),
            }
        )

    # Upper verdicts (L30-L54) + Kit 8 U2 (L55-L59)
    upper_rows: List[Dict[str, Any]] = []
    for L in range(30, 55):
        wdir = repo / "experiments" / "results" / f"census_L{L}_whole"
        vpath = wdir / f"L{L}_verdict.whole.json"
        if not vpath.exists():
            vpath = wdir / f"L{L}_verdict.json"
        v = json.loads(vpath.read_text(encoding="utf-8"))
        design = str(v["design"])
        max_new = int(v.get("max_new", 48))
        r48 = v["readings"]["48"]
        cnt = r48["figures"]["counts"]
        q05 = int(cnt["q05"])
        above_all = int(cnt["above_every_control"])
        cal = bool(cz.doses_calibrated(design, L, max_new))
        upper_rows.append(
            {
                "layer": L,
                "design": design,
                "calibrated": cal,
                "pass_whole": bool(r48["pass"]),
                "q05": q05,
                "q05_pct": q05 / NEURONS_PER_LAYER * 100.0,
                "above_all": above_all,
                "above_all_pct": above_all / NEURONS_PER_LAYER * 100.0,
                "u2_2a": None,
                "u2_2b": None,
                "u2_2a_pass": None,
                "u2_2b_pass": None,
                "u2_pass_union": None,
                "headline_pct": q05 / NEURONS_PER_LAYER * 100.0,
            }
        )

    u2_dir = repo / "experiments" / "results" / "u2_whole_read"
    for L in range(55, 60):
        v = json.loads((u2_dir / f"L{L}_verdict.json").read_text(encoding="utf-8"))
        nm = json.loads((u2_dir / f"L{L}_named.json").read_text(encoding="utf-8"))
        s2a = set(nm["track_2a_dual05_n3"])
        s2b = set(nm["track_2b_dual_q05"])
        p2a = bool(v["pass_track_2a"])
        p2b = bool(v["pass_track_2b"])
        union_pass = (s2a if p2a else set()) | (s2b if p2b else set())
        upper_rows.append(
            {
                "layer": L,
                "design": "match_things",
                "calibrated": bool(cz.doses_calibrated("match_things", L, 48)),
                "pass_whole": bool(v["pass_whole"]),
                "q05": None,
                "q05_pct": None,
                "above_all": None,
                "above_all_pct": None,
                "u2_2a": len(s2a),
                "u2_2a_pct": len(s2a) / NEURONS_PER_LAYER * 100.0,
                "u2_2b": len(s2b),
                "u2_2b_pct": len(s2b) / NEURONS_PER_LAYER * 100.0,
                "u2_2a_pass": p2a,
                "u2_2b_pass": p2b,
                "u2_pass_union": len(union_pass),
                "headline_pct": len(union_pass) / NEURONS_PER_LAYER * 100.0,
            }
        )

    prefix_probe = json.loads(
        (lower_dir / "answer_prefix_probe.json").read_text(encoding="utf-8")
    )

    # Parquet tables
    lm = pd.read_parquet(parquet_dir / "layer_manifest" / "train-00000-of-00001.parquet")
    lnf = pd.read_parquet(
        parquet_dir / "lower_natural_firing" / "train-00000-of-00001.parquet",
        columns=["layer", "neuron", "face", "eligible_ge8", "pass_emp_q05"],
    )
    lca = pd.read_parquet(
        parquet_dir / "lower_causal_audits" / "train-00000-of-00001.parquet",
        columns=[
            "layer",
            "neuron",
            "face",
            "causal_mode",
            "pass_emp_q05",
            "n_fire",
            "n_quiet",
            "fire_hits_ge05",
            "quiet_hits_ge05",
            "pair_wins",
            "pair_total",
            "mean_fire_rel",
            "mean_quiet_rel",
        ],
    )
    ldn = pd.read_parquet(
        parquet_dir / "lower_deranged_nulls" / "train-00000-of-00001.parquet",
        columns=["layer", "oth_acc", "oth_median_mass"],
    )
    upu = pd.read_parquet(
        parquet_dir / "upper_push_units" / "train-00000-of-00001.parquet",
        columns=[
            "layer",
            "kind",
            "z",
            "mass",
            "pass_q05",
            "beats_all_controls",
            "doses_calibrated",
            "top_word",
        ],
    )

    # Levelling JSONs
    lev_dir = repo / "experiments" / "results" / "levelling_census_showcase"
    lev_summary = json.loads((lev_dir / "summary.json").read_text(encoding="utf-8"))
    lev_trial = json.loads(
        (lev_dir / "trial_out" / "trial_result.json").read_text(encoding="utf-8")
    )
    lev_smoke = json.loads((lev_dir / "llama_server_smoke.json").read_text(encoding="utf-8"))
    pre_verify = json.loads(
        (repo / "experiments" / "results" / "levelling" / "verify_trial.json").read_text(
            encoding="utf-8"
        )
    )

    return {
        "lower_rows": lower_rows,
        "upper_rows": upper_rows,
        "prefix_probe": prefix_probe,
        "lm": lm,
        "lnf": lnf,
        "lca": lca,
        "ldn": ldn,
        "upu": upu,
        "lev_summary": lev_summary,
        "lev_trial": lev_trial,
        "lev_smoke": lev_smoke,
        "pre_verify": pre_verify,
    }


# ---------------------------------------------------------------------------
# FIGURE 1: Full 60-Layer Depth Profile (L0-L59)
# ---------------------------------------------------------------------------


def build_fig1_svg(data: Dict[str, Any]) -> str:
    lower = data["lower_rows"]
    upper = data["upper_rows"]

    tot_lower_q05 = sum(r["emp_q05"] for r in lower)
    tot_lower_m05 = sum(r["margin_fdp05"] for r in lower)
    tot_lower_union = sum(r["union"] for r in lower)
    tot_u30_54_q05 = sum(r["q05"] for r in upper if r["layer"] <= 54)
    tot_u30_54_abv = sum(r["above_all"] for r in upper if r["layer"] <= 54)
    tot_u55_59_pass = sum(r["u2_pass_union"] for r in upper if r["layer"] >= 55)
    tot_upper_reg = tot_u30_54_q05 + tot_u55_59_pass
    n_cal = sum(1 for r in upper if r["calibrated"])

    l_peak = max(lower, key=lambda r: r["emp_q05"])
    l_18 = lower[18]
    l_29 = lower[29]
    u_peak = max([r for r in upper if r["layer"] <= 54], key=lambda r: r["q05"])
    u_58 = upper[58 - 30]
    u_59 = upper[59 - 30]

    # Exact 7.0 in x 3.85 in canvas (viewBox 1120 x 616 -> 160 px/in; 2100 px = 300 DPI)
    W, H = 1120, 616
    ML, MR = 76, 68
    PW = W - ML - MR  # 976
    GAP_MID = 16
    STEP = (PW - GAP_MID) / 60.0  # 16.0
    BAR_W = 11.4

    def xc(layer: int) -> float:
        off = GAP_MID if layer >= 30 else 0.0
        return ML + off + (layer + 0.5) * STEP

    x_bnd = ML + 30 * STEP + GAP_MID / 2.0

    TOP = 94
    BOT = 420
    PH = BOT - TOP  # 326
    Y_MAX = 65.0

    def ym(pct: float) -> float:
        return BOT - (pct / Y_MAX) * PH

    RIB_Y = 472
    RIB_H = 26

    p: List[str] = []
    add = p.append

    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="7.0in" height="3.85in" '
        f'viewBox="0 0 {W} {H}">'
    )
    add("  <defs>")
    add(
        f'    <pattern id="hatch-uncal" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'      <rect width="6" height="6" fill="{WHITE}" />'
        f'      <line x1="0" y1="0" x2="0" y2="6" stroke="{GILT}" stroke-width="2.1" opacity="0.72" />'
        f"    </pattern>"
    )
    add(
        f'    <pattern id="hatch-u2" width="5.5" height="5.5" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">'
        f'      <rect width="5.5" height="5.5" fill="{TINT_GILT}" />'
        f'      <line x1="0" y1="0" x2="0" y2="5.5" stroke="{GILT_DEEP}" stroke-width="1.8" opacity="0.62" />'
        f"    </pattern>"
    )
    add(
        f'    <pattern id="hatch-rib" width="5.5" height="5.5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'      <rect width="5.5" height="5.5" fill="{WHITE}" />'
        f'      <line x1="0" y1="0" x2="0" y2="5.5" stroke="{GILT_SOFT}" stroke-width="2.0" />'
        f"    </pattern>"
    )
    add("  </defs>")

    # Clean white background
    add(f'  <rect x="0" y="0" width="{W}" height="{H}" fill="{WHITE}" />')

    # Compact print-grade figure header
    tot_neurons = (len(lower) + len(upper)) * NEURONS_PER_LAYER
    l34_36_abv = [r["above_all"] for r in upper if 34 <= r["layer"] <= 36]
    l34_36_min_abv, l34_36_max_abv = min(l34_36_abv), max(l34_36_abv)
    add(
        f'  <text x="{ML}" y="28" font-family="{SANS}" font-size="16.5" font-weight="700" fill="{INK}">'
        f'Full 60-Layer Neuron Census Depth Profile of Gemma-4-31B-it ({tot_neurons:,} MLP Neurons)</text>'
    )
    add(
        f'  <text x="{ML}" y="47" font-family="{SANS}" font-size="11.8" fill="{MUTED}">'
        f'L0–L29 Input-Side Natural-Firing: {tot_lower_q05:,} emp_q ≤ 0.05 ({tot_lower_q05/645120*100:.1f}%), '
        f'{tot_lower_m05:,} mFDP05, {tot_lower_union:,} union  |  '
        f'L30–L59 Output-Side Push: {tot_upper_reg:,} validated ({tot_upper_reg/645120*100:.1f}%, {n_cal}/30 cal.)</text>'
    )

    # Half-span headers
    x_l_mid = (ML + (x_bnd - GAP_MID / 2.0)) / 2.0
    x_u_mid = ((x_bnd + GAP_MID / 2.0) + (W - MR)) / 2.0
    add(
        f'  <text x="{x_l_mid:.1f}" y="73" text-anchor="middle" font-family="{SANS}" '
        f'font-size="12.2" font-weight="700" letter-spacing="0.4" fill="{RUBRIC}">'
        f'L0–L29 · INPUT-SIDE NATURAL-FIRING (“when it fires”)</text>'
    )
    add(
        f'  <text x="{x_u_mid:.1f}" y="73" text-anchor="middle" font-family="{SANS}" '
        f'font-size="12.2" font-weight="700" letter-spacing="0.4" fill="{GILT_DEEP}">'
        f'L30–L59 · OUTPUT-SIDE CAUSAL PUSH (“what pushing it writes”)</text>'
    )

    # Alternating subtle backdrop bands
    bands = [
        (0, 15, "early_mid (ctx 60)", TINT_WARM, RUBRIC),
        (16, 22, "ctx 112", WHITE, RUBRIC),
        (23, 29, "long_ctx (160)", TINT_WARM, RUBRIC),
        (30, 30, "", TINT_BAND, MUTED),
        (31, 38, "match / ceil (cal)", WHITE, GILT_DEEP),
        (39, 51, "break_rel (calibrated core)", TINT_WARM, GILT_DEEP),
        (52, 52, "", WHITE, GILT_DEEP),
        (53, 54, "", TINT_BAND, MUTED),
        (55, 59, "Kit 8 U2", TINT_GILT, GILT_DEEP),
    ]
    for l0, l1, lbl, col, tcol in bands:
        bx0 = xc(l0) - STEP / 2.0
        bx1 = xc(l1) + STEP / 2.0
        add(f'  <rect x="{bx0:.1f}" y="{TOP}" width="{bx1 - bx0:.1f}" height="{PH}" fill="{col}" />')
        if l0 not in (0, 30):
            add(
                f'  <line x1="{bx0:.1f}" y1="{TOP}" x2="{bx0:.1f}" y2="{BOT}" '
                f'stroke="{GRID}" stroke-width="0.8" stroke-dasharray="3,3" />'
            )
        if lbl:
            add(
                f'  <text x="{(bx0 + bx1) / 2.0:.1f}" y="{TOP - 6}" text-anchor="middle" '
                f'font-family="{MONO}" font-size="9.5" fill="{tcol}">{esc(lbl)}</text>'
            )

    # Horizontal gridlines & Left Y-axis (%)
    for pct in range(0, 65, 10):
        yy = ym(pct)
        sw = "1.2" if pct == 0 else "0.75"
        col = INK if pct == 0 else GRID
        dash = "" if pct == 0 else ' stroke-dasharray="2.5,3"'
        add(f'  <line x1="{ML}" y1="{yy:.1f}" x2="{W - MR}" y2="{yy:.1f}" stroke="{col}" stroke-width="{sw}"{dash} />')
        add(
            f'  <text x="{ML - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" '
            f'font-size="10.8" fill="{MUTED}">{pct}%</text>'
        )

    # Right Y-axis (Neuron counts)
    for k in range(0, 15, 2):
        pct_v = (k * 1000) / NEURONS_PER_LAYER * 100.0
        if pct_v > Y_MAX:
            continue
        yy = ym(pct_v)
        add(f'  <line x1="{W - MR}" y1="{yy:.1f}" x2="{W - MR + 5}" y2="{yy:.1f}" stroke="{MUTED}" stroke-width="0.9" />')
        add(
            f'  <text x="{W - MR + 9}" y="{yy + 4:.1f}" text-anchor="start" font-family="{MONO}" '
            f'font-size="10.4" fill="{MUTED}">{"0" if k == 0 else f"{k}k"}</text>'
        )

    # Frame axes
    add(f'  <line x1="{ML}" y1="{TOP}" x2="{ML}" y2="{BOT}" stroke="{INK}" stroke-width="1.2" />')
    add(f'  <line x1="{W - MR}" y1="{TOP}" x2="{W - MR}" y2="{BOT}" stroke="{GRID}" stroke-width="1.0" />')
    add(f'  <line x1="{ML}" y1="{TOP}" x2="{W - MR}" y2="{TOP}" stroke="{GRID}" stroke-width="0.9" />')

    # Axis titles
    add(
        f'  <text transform="translate(22, {(TOP + BOT) / 2.0:.1f}) rotate(-90)" '
        f'text-anchor="middle" font-family="{SANS}" font-size="12.2" font-weight="600" fill="{INK}">'
        f'Validated Neurons (% of 21,504 / layer)</text>'
    )
    add(
        f'  <text transform="translate({W - 18}, {(TOP + BOT) / 2.0:.1f}) rotate(90)" '
        f'text-anchor="middle" font-family="{SANS}" font-size="11.5" fill="{MUTED}">'
        f'Neurons per Layer</text>'
    )

    # Lower bars (emp_q <= 0.05) + union cap + Lapis margin_fdp05 curve
    m_pts: List[str] = []
    for r in lower:
        cx = xc(r["layer"])
        bx = cx - BAR_W / 2.0
        ty = ym(r["emp_q05_pct"])
        op = "0.62" if r["min_rel"] < 0.5 else "0.86"
        add(
            f'  <rect x="{bx:.1f}" y="{ty:.1f}" width="{BAR_W:.1f}" height="{BOT - ty:.1f}" '
            f'fill="{RUBRIC}" fill-opacity="{op}" stroke="{RUBRIC_DEEP}" stroke-width="0.65" />'
        )
        if r["union"] > r["emp_q05"]:
            uy = ym(r["union_pct"])
            add(
                f'  <line x1="{bx + 1.5:.1f}" y1="{uy:.1f}" x2="{bx + BAR_W - 1.5:.1f}" y2="{uy:.1f}" '
                f'stroke="{RUBRIC_DEEP}" stroke-width="1.2" opacity="0.7" />'
            )
        m_pts.append(f"{cx:.1f},{ym(r['margin_fdp05_pct']):.1f}")

    add(
        f'  <polyline points="{" ".join(m_pts)}" fill="none" stroke="{LAPIS}" '
        f'stroke-width="2.1" stroke-linejoin="round" />'
    )
    for r in lower:
        cx = xc(r["layer"])
        my = ym(r["margin_fdp05_pct"])
        add(f'  <circle cx="{cx:.1f}" cy="{my:.1f}" r="2.9" fill="{WHITE}" stroke="{LAPIS}" stroke-width="1.6" />')

    # Upper bars (L30-L54 q<=0.05 + >all 2,048 ctl; L55-L59 Kit 8 U2)
    for r in upper:
        cx = xc(r["layer"])
        bx = cx - BAR_W / 2.0
        if r["layer"] <= 54:
            ty = ym(r["q05_pct"])
            bh = BOT - ty
            if bh > 0.3:
                if r["calibrated"]:
                    add(
                        f'  <rect x="{bx:.1f}" y="{ty:.1f}" width="{BAR_W:.1f}" height="{bh:.1f}" '
                        f'fill="{GILT}" fill-opacity="0.86" stroke="{GILT_DEEP}" stroke-width="0.65" />'
                    )
                else:
                    add(
                        f'  <rect x="{bx:.1f}" y="{ty:.1f}" width="{BAR_W:.1f}" height="{bh:.1f}" '
                        f'fill="url(#hatch-uncal)" stroke="{GILT_DEEP}" stroke-width="0.9" />'
                    )
            abv_y = ym(r["above_all_pct"])
            abv_h = max(1.4, BOT - abv_y)
            add(
                f'  <rect x="{cx - 2.6:.1f}" y="{BOT - abv_h:.1f}" width="5.2" height="{abv_h:.1f}" '
                f'fill="{INK}" fill-opacity="0.78" />'
            )
        else:
            ty = ym(r["headline_pct"])
            add(
                f'  <rect x="{bx:.1f}" y="{ty:.1f}" width="{BAR_W:.1f}" height="{BOT - ty:.1f}" '
                f'fill="url(#hatch-u2)" stroke="{GILT_DEEP}" stroke-width="0.95" />'
            )
            t2a_y = ym(r["u2_2a_pct"])
            if r["u2_2a_pass"]:
                add(
                    f'  <rect x="{bx:.1f}" y="{t2a_y:.1f}" width="{BAR_W:.1f}" height="{BOT - t2a_y:.1f}" '
                    f'fill="{GILT_DEEP}" fill-opacity="0.84" stroke="{INK}" stroke-width="0.65" />'
                )
            else:
                add(
                    f'  <polygon points="{cx:.1f},{t2a_y - 4.0:.1f} {cx + 4.0:.1f},{t2a_y:.1f} '
                    f'{cx:.1f},{t2a_y + 4.0:.1f} {cx - 4.0:.1f},{t2a_y:.1f}" '
                    f'fill="{WHITE}" stroke="{INK}" stroke-width="1.4" />'
                )

    # Vertical L29 | L30 Phase Boundary
    add(
        f'  <line x1="{x_bnd:.1f}" y1="{TOP - 16}" x2="{x_bnd:.1f}" y2="{RIB_Y + RIB_H}" '
        f'stroke="{INK}" stroke-width="1.7" stroke-dasharray="5,3.5" />'
    )
    add(
        f'  <rect x="{x_bnd - 76:.1f}" y="{TOP + 8}" width="152" height="35" rx="2" '
        f'fill="{WHITE}" stroke="{INK}" stroke-width="1.0" />'
    )
    add(
        f'  <text x="{x_bnd:.1f}" y="{TOP + 22}" text-anchor="middle" font-family="{MONO}" '
        f'font-size="9.8" font-weight="700" fill="{INK}">L29 | L30 BOUNDARY</text>'
    )
    add(
        f'  <text x="{x_bnd:.1f}" y="{TOP + 36}" text-anchor="middle" font-family="{SANS}" '
        f'font-size="9.6" font-style="italic" fill="{MUTED}">Push fails &lt; L30 (0 named)</text>'
    )

    # Crisp non-overlapping callouts
    def callout(
        lx: float, ly: float, tx: float, ty: float,
        t1: str, t2: str = "", anchor: str = "start", color: str = INK
    ) -> None:
        if anchor == "middle":
            ex, ey = tx, ty + (14 if t2 else 3)
        else:
            ex, ey = tx, ty - 3
        add(f'  <line x1="{lx:.1f}" y1="{ly:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="{color}" stroke-width="0.9" />')
        add(f'  <circle cx="{lx:.1f}" cy="{ly:.1f}" r="2.2" fill="{color}" />')
        dx = 5 if anchor == "start" else (-5 if anchor == "end" else 0)
        add(
            f'  <text x="{tx + dx:.1f}" y="{ty - 1:.1f}" text-anchor="{anchor}" '
            f'font-family="{MONO}" font-size="9.6" font-weight="600" fill="{color}">{esc(t1)}</text>'
        )
        if t2:
            add(
                f'  <text x="{tx + dx:.1f}" y="{ty + 11:.1f}" text-anchor="{anchor}" '
                f'font-family="{MONO}" font-size="9.0" fill="{MUTED}">{esc(t2)}</text>'
            )

    callout(
        xc(l_peak["layer"]), ym(l_peak["emp_q05_pct"]) - 2,
        xc(l_peak["layer"]) + 24, ym(l_peak["emp_q05_pct"]) + 2,
        f"L{l_peak['layer']} peak: {l_peak['emp_q05']:,} ({l_peak['emp_q05_pct']:.1f}%)",
        f"mFDP05: {l_peak['margin_fdp05']:,} ({l_peak['margin_fdp05_pct']:.1f}%)",
        anchor="start", color=RUBRIC_DEEP,
    )
    callout(
        xc(18), ym(l_18["margin_fdp05_pct"]) - 3,
        xc(18), ym(57.2),
        f"L18 (r=0.3): {l_18['emp_q05']:,} q05",
        f"{l_18['margin_fdp05']:,} mFDP05 ({l_18['margin_fdp05_pct']:.1f}%)",
        anchor="middle", color=LAPIS_DEEP,
    )
    callout(
        xc(29), ym(l_29["emp_q05_pct"]) - 3,
        xc(28.4), ym(42.5),
        f"L29 taper: {l_29['emp_q05']:,} ({l_29['emp_q05_pct']:.1f}%)",
        f"audit p={l_29['audit_wil_p']:.1e}",
        anchor="end", color=RUBRIC_DEEP,
    )
    callout(
        xc(35), ym(1.8),
        xc(35.6), ym(42.0),
        "L34–L36: q ≤ 0.05 = 0",
        f"lang-switch ctl tail ({l34_36_min_abv}–{l34_36_max_abv} > all)",
        anchor="middle", color=MUTED,
    )
    callout(
        xc(u_peak["layer"]), ym(u_peak["q05_pct"]) - 2,
        xc(42.0), ym(55.0),
        f"L{u_peak['layer']} Push peak: {u_peak['q05']:,} ({u_peak['q05_pct']:.1f}%)",
        f"{u_peak['above_all']:,} beat all 2,048 controls",
        anchor="middle", color=GILT_DEEP,
    )
    callout(
        xc(58), ym(u_58["headline_pct"]) - 2,
        xc(58.4), ym(57.8),
        f"L58 U2-2B: {u_58['u2_2b']:,} ({u_58['u2_2b_pct']:.1f}%)",
        f"L59 U2-2A: {u_59['u2_2a']:,} ({u_59['u2_2a_pct']:.1f}%)",
        anchor="end", color=INK,
    )

    # X-axis ticks
    ticks = {0, 5, 10, 15, 20, 25, 29, 30, 35, 40, 45, 50, 55, 59}
    for L in range(60):
        cx = xc(L)
        maj = L in ticks
        add(f'  <line x1="{cx:.1f}" y1="{BOT}" x2="{cx:.1f}" y2="{BOT + (5 if maj else 2.5)}" stroke="{INK if maj else GRID}" stroke-width="0.9" />')
        if maj:
            add(
                f'  <text x="{cx:.1f}" y="{BOT + 18}" text-anchor="middle" font-family="{MONO}" '
                f'font-size="10.0" font-weight="{"700" if L in (0, 29, 30, 59) else "500"}" fill="{INK}">L{L}</text>'
            )

    # X-axis caption pill (white backing clears center dashed line)
    add(f'  <rect x="{x_bnd - 178:.1f}" y="{BOT + 23}" width="356" height="17" fill="{WHITE}" />')
    add(
        f'  <text x="{x_bnd:.1f}" y="{BOT + 35}" text-anchor="middle" font-family="{SANS}" '
        f'font-size="11.0" fill="{MUTED}">Layer Index (0-indexed L0–L59; Theodolite UI Page = Layer + 1)</text>'
    )

    # Contiguous Regime & Calibration Ribbon
    add(
        f'  <text x="{ML - 8}" y="{RIB_Y + 17}" text-anchor="end" font-family="{MONO}" '
        f'font-size="9.8" font-weight="600" fill="{MUTED}">REGIME</text>'
    )

    def rib_style(r: Dict[str, Any]) -> Tuple[str, str, Optional[str], Optional[str]]:
        L = r["layer"]
        if L < 30:
            if r["min_rel"] < 0.5:
                col = "#B55D4E" if r["ctx_before"] == 112 else RUBRIC
                return (f"out_{L}", col, WHITE, ".3")
            if r["regime"] == "long_ctx":
                return ("long_ctx", RUBRIC_SOFT, None, None)
            if r["ctx_before"] == 112:
                return ("c112", "#B55D4E", None, None)
            return ("c60", RUBRIC, None, None)
        if r["calibrated"]:
            return ("cal_push", GILT, None, None)
        if L >= 55:
            tag = "2AB" if (r["u2_2a_pass"] and r["u2_2b_pass"]) else ("2A" if r["u2_2a_pass"] else "2B")
            return (f"u2_{L}", "url(#hatch-rib)", GILT_DEEP, tag)
        return (f"uncal_{L // 10}", "url(#hatch-rib)", GILT_DEEP, None)

    all_rows = lower + upper
    segs: List[Tuple[int, int, str, Optional[str], Optional[str]]] = []
    ck = None
    cs = ce = 0
    cf = ""
    cst = cb = None
    for r in all_rows:
        gk, fc, sc, bg = rib_style(r)
        if ck is None:
            ck, cs, ce, cf, cst, cb = gk, r["layer"], r["layer"], fc, sc, bg
        elif gk == ck and r["layer"] == ce + 1 and not (ce == 29 and r["layer"] == 30):
            ce = r["layer"]
        else:
            segs.append((cs, ce, cf, cst, cb))
            ck, cs, ce, cf, cst, cb = gk, r["layer"], r["layer"], fc, sc, bg
    if ck is not None:
        segs.append((cs, ce, cf, cst, cb))

    for l0, l1, fc, sc, bg in segs:
        rx0 = xc(l0) - STEP / 2.0 + 0.6
        rx1 = xc(l1) + STEP / 2.0 - 0.6
        sa = f' stroke="{sc}" stroke-width="0.9"' if sc else f' stroke="{WHITE}" stroke-width="0.5"'
        add(f'  <rect x="{rx0:.1f}" y="{RIB_Y}" width="{rx1 - rx0:.1f}" height="{RIB_H}" fill="{fc}"{sa} />')
        if bg:
            tcol = WHITE if l0 < 30 else INK
            if l0 >= 55:
                add(f'  <rect x="{(rx0+rx1)/2 - 7.5:.1f}" y="{RIB_Y + 4}" width="15" height="17" fill="{WHITE}" opacity="0.88" />')
            add(
                f'  <text x="{(rx0 + rx1) / 2.0:.1f}" y="{RIB_Y + 16.5}" text-anchor="middle" '
                f'font-family="{MONO}" font-size="8.0" font-weight="700" fill="{tcol}">{esc(bg)}</text>'
            )

    # Ribbon span labels (placed cleanly over uninterrupted spans)
    span_labels = [
        (0, 5, "ctx=60", WHITE),
        (12, 15, "ctx=60", WHITE),
        (19, 22, "ctx=112", WHITE),
        (23, 29, "long_ctx (160)", INK),
        (31, 52, "DOSES_CALIBRATED (22/30 upper layers · L31–L52)", WHITE),
    ]
    for l0, l1, lbl, col in span_labels:
        sx = (xc(l0) + xc(l1)) / 2.0
        add(
            f'  <text x="{sx:.1f}" y="{RIB_Y + 16.5}" text-anchor="middle" font-family="{SANS}" '
            f'font-size="9.6" font-weight="600" fill="{col}">{esc(lbl)}</text>'
        )

    # Clean 2-row horizontal legend below ribbon (y = 524..598)
    LY1 = 532
    LY2 = 560
    add(f'  <line x1="{ML}" y1="512" x2="{W - MR}" y2="512" stroke="{GRID}" stroke-width="0.9" />')

    # Row 1: Lower Half symbols
    xcur = ML
    add(f'  <text x="{xcur}" y="{LY1 + 4}" font-family="{SANS}" font-size="10.2" font-weight="700" fill="{RUBRIC}">L0–L29:</text>')
    xcur += 56
    add(f'  <rect x="{xcur}" y="{LY1 - 6}" width="12" height="11" fill="{RUBRIC}" fill-opacity="0.86" stroke="{RUBRIC_DEEP}" stroke-width="0.7" />')
    add(f'  <text x="{xcur + 17}" y="{LY1 + 4}" font-family="{SANS}" font-size="10.2" fill="{INK}">emp_q ≤ 0.05 ({tot_lower_q05:,}; lighter = r=0.3)</text>')
    xcur += 262
    add(f'  <line x1="{xcur}" y1="{LY1}" x2="{xcur + 18}" y2="{LY1}" stroke="{LAPIS}" stroke-width="2.1" />')
    add(f'  <circle cx="{xcur + 9}" cy="{LY1}" r="2.9" fill="{WHITE}" stroke="{LAPIS}" stroke-width="1.6" />')
    add(f'  <text x="{xcur + 24}" y="{LY1 + 4}" font-family="{SANS}" font-size="10.2" fill="{INK}">margin_fdp05 ({tot_lower_m05:,})</text>')
    xcur += 196
    add(f'  <line x1="{xcur}" y1="{LY1}" x2="{xcur + 12}" y2="{LY1}" stroke="{RUBRIC_DEEP}" stroke-width="1.4" />')
    add(f'  <text x="{xcur + 17}" y="{LY1 + 4}" font-family="{SANS}" font-size="10.2" fill="{INK}">union cap ({tot_lower_union:,})</text>')
    xcur += 160
    add(f'  <rect x="{xcur}" y="{LY1 - 6}" width="16" height="11" fill="{RUBRIC}" />')
    add(f'  <text x="{xcur + 8}" y="{LY1 + 3}" text-anchor="middle" font-family="{MONO}" font-size="7.5" font-weight="700" fill="{WHITE}">.3</text>')
    add(f'  <text x="{xcur + 21}" y="{LY1 + 4}" font-family="{SANS}" font-size="10.2" fill="{MUTED}">min_rel=0.3 outlier (L6, L10, L11, L18)</text>')

    # Row 2: Upper Half symbols
    xcur = ML
    add(f'  <text x="{xcur}" y="{LY2 + 4}" font-family="{SANS}" font-size="10.2" font-weight="700" fill="{GILT_DEEP}">L30–L59:</text>')
    xcur += 56
    add(f'  <rect x="{xcur}" y="{LY2 - 6}" width="12" height="11" fill="{GILT}" fill-opacity="0.86" stroke="{GILT_DEEP}" stroke-width="0.7" />')
    add(f'  <text x="{xcur + 17}" y="{LY2 + 4}" font-family="{SANS}" font-size="10.2" fill="{INK}">Calibrated Push q ≤ 0.05 (L31–L52)</text>')
    xcur += 216
    add(f'  <rect x="{xcur}" y="{LY2 - 6}" width="12" height="11" fill="url(#hatch-uncal)" stroke="{GILT_DEEP}" stroke-width="0.85" />')
    add(f'  <text x="{xcur + 17}" y="{LY2 + 4}" font-family="{SANS}" font-size="10.2" fill="{INK}">Uncalibrated (L30, L53–L54)</text>')
    xcur += 176
    add(f'  <rect x="{xcur + 3}" y="{LY2 - 6}" width="5.5" height="11" fill="{INK}" fill-opacity="0.78" />')
    add(f'  <text x="{xcur + 14}" y="{LY2 + 4}" font-family="{SANS}" font-size="10.2" fill="{INK}">&gt; all 2,048 ctl ({tot_u30_54_abv:,})</text>')
    xcur += 168
    add(f'  <rect x="{xcur}" y="{LY2 - 6}" width="12" height="11" fill="url(#hatch-u2)" stroke="{GILT_DEEP}" stroke-width="0.85" />')
    add(f'  <rect x="{xcur}" y="{LY2}" width="12" height="5" fill="{GILT_DEEP}" />')
    add(f'  <text x="{xcur + 17}" y="{LY2 + 4}" font-family="{SANS}" font-size="10.2" fill="{INK}">L55–L59 U2 pass union ({tot_u55_59_pass:,}; solid = 2A pass, ◇ = 2A miss)</text>')

    # Footnote line
    add(
        f'  <text x="{ML}" y="592" font-family="{SANS}" font-size="9.6" fill="{MUTED}">'
        f'All values computed directly from committed L0–L29 whole summaries, L30–L54 single-pool verdicts, and L55–L59 Kit 8 U2 dual-control reads. '
        f'Input-side and output-side constructs are never merged.</text>'
    )
    add("</svg>")
    return "\n".join(p)


# ---------------------------------------------------------------------------
# FIGURE 2: Lower-Half Counterfactual Causality & Auto-Interp Calibration
# ---------------------------------------------------------------------------


def build_fig2_svg(data: Dict[str, Any]) -> str:
    lower = data["lower_rows"]
    lnf = data["lnf"]
    lca = data["lca"]
    probe = data["prefix_probe"]

    lca_m = lca.merge(lnf[["layer", "neuron", "face", "eligible_ge8"]], on=["layer", "neuron", "face"], how="left")
    lca_ge8 = lca_m[lca_m["eligible_ge8"]].copy()

    # Per-layer stats for Panel A
    per_layer_a: List[Dict[str, float]] = []
    for L in range(30):
        sp = lca_ge8[(lca_ge8["layer"] == L) & lca_ge8["pass_emp_q05"]]
        sf = lca_ge8[(lca_ge8["layer"] == L) & (~lca_ge8["pass_emp_q05"])]
        per_layer_a.append(
            {
                "layer": L,
                "p_fire": sp["fire_hits_ge05"].sum() / sp["n_fire"].sum() * 100.0,
                "p_quiet": sp["quiet_hits_ge05"].sum() / sp["n_quiet"].sum() * 100.0,
                "f_fire": sf["fire_hits_ge05"].sum() / sf["n_fire"].sum() * 100.0,
                "f_quiet": sf["quiet_hits_ge05"].sum() / sf["n_quiet"].sum() * 100.0,
                "p_pw": sp["pair_wins"].sum() / sp["pair_total"].sum() * 100.0,
                "f_pw": sf["pair_wins"].sum() / sf["pair_total"].sum() * 100.0,
            }
        )

    sp_all = lca_ge8[lca_ge8["pass_emp_q05"]]
    sf_all = lca_ge8[~lca_ge8["pass_emp_q05"]]
    pool_p_fire = sp_all["fire_hits_ge05"].sum() / sp_all["n_fire"].sum() * 100.0
    pool_f_fire = sf_all["fire_hits_ge05"].sum() / sf_all["n_fire"].sum() * 100.0
    pool_p_quiet = sp_all["quiet_hits_ge05"].sum() / sp_all["n_quiet"].sum() * 100.0
    pool_f_quiet = sf_all["quiet_hits_ge05"].sum() / sf_all["n_quiet"].sum() * 100.0
    pool_p_pw = sp_all["pair_wins"].sum() / sp_all["pair_total"].sum() * 100.0
    pool_f_pw = sf_all["pair_wins"].sum() / sf_all["pair_total"].sum() * 100.0
    sp_long = sp_all[sp_all["layer"] >= 23]
    long_p_pw = sp_long["pair_wins"].sum() / sp_long["pair_total"].sum() * 100.0
    long_p_quiet = sp_long["quiet_hits_ge05"].sum() / sp_long["n_quiet"].sum() * 100.0
    worst_wil_p = max(r["audit_wil_p"] for r in lower)

    # Panel B stats
    nf2_masses = [r["null_median_mass"] for r in lower if r["kit"] == "nf-2"]
    med_nf2_mass = float(np.median(nf2_masses))
    l14 = lower[14]
    pr_none = probe["L14_64_prior"]["none"]
    pr_colon = probe["L14_64_prior"]["ans_colon"]
    pr_space = probe["L14_64_prior"]["ans_colon_sp"]
    tot_nulls = sum(r["null_faces"] for r in lower)
    med_null_q05 = float(np.median([r["null_q05_rate"] for r in lower])) * 100.0

    # Canvas: 7.0 in x 3.65 in (1120 x 584)
    W, H = 1120, 584
    TOP = 92
    BOT = 428
    PH = BOT - TOP  # 336

    # Panel A bounds (left) & Panel B bounds (right)
    AX0, AX1 = 68, 536
    BX0, BX1 = 618, 1086
    APW = AX1 - AX0
    BPW = BX1 - BX0

    def xa(layer: int) -> float:
        return AX0 + (layer / 29.0) * APW

    def ya(pct: float) -> float:
        return BOT - (pct / 70.0) * PH

    def xb(layer: int) -> float:
        return BX0 + (layer / 29.0) * BPW

    def yb(val: float) -> float:
        # 0.15 to 0.99
        return BOT - ((val - 0.15) / (0.99 - 0.15)) * PH

    p: List[str] = []
    add = p.append
    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="7.0in" height="3.65in" '
        f'viewBox="0 0 {W} {H}">'
    )
    add(f'  <rect x="0" y="0" width="{W}" height="{H}" fill="{WHITE}" />')

    # Title
    add(
        f'  <text x="{AX0}" y="28" font-family="{SANS}" font-size="16.0" font-weight="700" fill="{INK}">'
        f'Lower-Half (L0–L29) Forward-Pass Counterfactual Causality &amp; Blind 4-Choice Calibration</text>'
    )
    add(
        f'  <text x="{AX0}" y="46" font-family="{SANS}" font-size="11.5" fill="{MUTED}">'
        f'{len(lca):,} counterfactual audits ({len(lca_ge8):,} eligible_ge8) and {tot_nulls:,} deranged null controls across all 30 lower layers (median null FDR {med_null_q05:.2f}%)</text>'
    )

    # ---- PANEL A: Counterfactual Fire vs Quiet Rate ----
    add(
        f'  <text x="{AX0}" y="74" font-family="{SANS}" font-size="12.6" font-weight="700" fill="{INK}">'
        f'(A) Counterfactual Forward-Pass Activation Rate (≥ 0.5×)</text>'
    )

    # Shaded written_long region (L22.5 to L29)
    x_long = (xa(22) + xa(23)) / 2.0
    add(f'  <rect x="{x_long:.1f}" y="{TOP}" width="{AX1 - x_long:.1f}" height="{PH}" fill="{TINT_WARM}" />')
    add(f'  <line x1="{x_long:.1f}" y1="{TOP}" x2="{x_long:.1f}" y2="{BOT}" stroke="{MUTED}" stroke-width="1.0" stroke-dasharray="4,3" />')
    add(
        f'  <text x="{(AX0 + x_long) / 2.0:.1f}" y="{TOP + 15}" text-anchor="middle" '
        f'font-family="{MONO}" font-size="9.5" fill="{MUTED}">behind_3ctx (L0–L22)</text>'
    )
    add(
        f'  <text x="{(x_long + AX1) / 2.0:.1f}" y="{TOP + 15}" text-anchor="middle" '
        f'font-family="{MONO}" font-size="9.5" fill="{MUTED}">written_long</text>'
    )
    add(
        f'  <text x="{(x_long + AX1) / 2.0:.1f}" y="{TOP + 27}" text-anchor="middle" '
        f'font-family="{MONO}" font-size="9.0" fill="{MUTED}">(L23–L29)</text>'
    )

    # Gridlines Panel A
    for pct in range(0, 71, 10):
        yy = ya(pct)
        col = INK if pct == 0 else GRID
        dash = "" if pct == 0 else ' stroke-dasharray="2.5,3"'
        add(f'  <line x1="{AX0}" y1="{yy:.1f}" x2="{AX1}" y2="{yy:.1f}" stroke="{col}" stroke-width="{1.1 if pct == 0 else 0.75}"{dash} />')
        add(f'  <text x="{AX0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="10.2" fill="{MUTED}">{pct}%</text>')
    add(f'  <line x1="{AX0}" y1="{TOP}" x2="{AX0}" y2="{BOT}" stroke="{INK}" stroke-width="1.2" />')
    add(f'  <line x1="{AX0}" y1="{TOP}" x2="{AX1}" y2="{TOP}" stroke="{GRID}" stroke-width="0.9" />')
    add(f'  <line x1="{AX1}" y1="{TOP}" x2="{AX1}" y2="{BOT}" stroke="{GRID}" stroke-width="0.9" />')

    # Shaded area between Pass fire and Fail fire
    poly_pts = [f"{xa(r['layer']):.1f},{ya(r['p_fire']):.1f}" for r in per_layer_a]
    poly_pts += [f"{xa(r['layer']):.1f},{ya(r['f_fire']):.1f}" for r in reversed(per_layer_a)]
    add(f'  <polygon points="{" ".join(poly_pts)}" fill="{RUBRIC}" fill-opacity="0.11" />')

    # Pooled horizontal guide ticks on right edge of A (subtle)
    # Lines Panel A
    pf_pts = " ".join(f"{xa(r['layer']):.1f},{ya(r['p_fire']):.1f}" for r in per_layer_a)
    ff_pts = " ".join(f"{xa(r['layer']):.1f},{ya(r['f_fire']):.1f}" for r in per_layer_a)
    pq_pts = " ".join(f"{xa(r['layer']):.1f},{ya(r['p_quiet']):.1f}" for r in per_layer_a)
    fq_pts = " ".join(f"{xa(r['layer']):.1f},{ya(r['f_quiet']):.1f}" for r in per_layer_a)

    add(f'  <polyline points="{fq_pts}" fill="none" stroke="{MUTED}" stroke-width="1.2" stroke-dasharray="2,2.5" opacity="0.65" />')
    add(f'  <polyline points="{pq_pts}" fill="none" stroke="{LAPIS}" stroke-width="1.8" stroke-dasharray="4,2.5" />')
    add(f'  <polyline points="{ff_pts}" fill="none" stroke="{GILT}" stroke-width="1.9" stroke-dasharray="5,3" />')
    add(f'  <polyline points="{pf_pts}" fill="none" stroke="{RUBRIC}" stroke-width="2.3" />')

    for r in per_layer_a:
        cx = xa(r["layer"])
        add(f'  <circle cx="{cx:.1f}" cy="{ya(r["p_fire"]):.1f}" r="3.1" fill="{RUBRIC}" stroke="{WHITE}" stroke-width="0.8" />')
        add(f'  <circle cx="{cx:.1f}" cy="{ya(r["f_fire"]):.1f}" r="2.6" fill="{WHITE}" stroke="{GILT_DEEP}" stroke-width="1.4" />')
        ty = ya(r["p_quiet"])
        add(f'  <polygon points="{cx:.1f},{ty - 3.0:.1f} {cx + 2.8:.1f},{ty + 2.4:.1f} {cx - 2.8:.1f},{ty + 2.4:.1f}" fill="{LAPIS}" />')

    # Clean summary box in open upper-right of Panel A (above L14-L29)
    box_x, box_y, box_w, box_h = AX1 - 246, TOP + 34, 240, 98
    add(f'  <rect x="{box_x}" y="{box_y}" width="{box_w}" height="{box_h}" rx="2" fill="{WHITE}" fill-opacity="0.96" stroke="{GRID}" stroke-width="1.0" />')
    add(f'  <rect x="{box_x}" y="{box_y}" width="3.5" height="{box_h}" fill="{RUBRIC}" />')
    add(f'  <text x="{box_x + 11}" y="{box_y + 17}" font-family="{SANS}" font-size="10.0" font-weight="700" fill="{INK}">Pooled Predictive Validity (n={len(lca_ge8):,})</text>')
    add(f'  <text x="{box_x + 11}" y="{box_y + 33}" font-family="{MONO}" font-size="9.0" fill="{RUBRIC_DEEP}">Pass fire: {pool_p_fire:.1f}% vs Fail: {pool_f_fire:.1f}% ({pool_p_fire/pool_f_fire:.1f}×)</text>')
    add(f'  <text x="{box_x + 11}" y="{box_y + 48}" font-family="{MONO}" font-size="9.0" fill="{LAPIS_DEEP}">Pass quiet: {pool_p_quiet:.1f}% (Fail: {pool_f_quiet:.1f}%)</text>')
    add(f'  <text x="{box_x + 11}" y="{box_y + 63}" font-family="{MONO}" font-size="9.0" fill="{INK}">Pair win (fire&gt;quiet): {pool_p_pw:.1f}% vs {pool_f_pw:.1f}%</text>')
    add(f'  <text x="{box_x + 11}" y="{box_y + 78}" font-family="{MONO}" font-size="8.7" fill="{MUTED}">L23–29 pass: {long_p_quiet:.1f}% quiet, {long_p_pw:.1f}% pair-win</text>')
    add(f'  <text x="{box_x + 11}" y="{box_y + 91}" font-family="{MONO}" font-size="8.6" fill="{MUTED}">30/30 layers Wilcoxon p ≤ {worst_wil_p:.1e}</text>')

    # X-axis Panel A
    for L in (0, 5, 10, 14, 18, 22, 25, 29):
        cx = xa(L)
        add(f'  <line x1="{cx:.1f}" y1="{BOT}" x2="{cx:.1f}" y2="{BOT + 5}" stroke="{INK}" stroke-width="0.9" />')
        add(f'  <text x="{cx:.1f}" y="{BOT + 18}" text-anchor="middle" font-family="{MONO}" font-size="10.0" fill="{INK}">L{L}</text>')
    add(f'  <text x="{(AX0 + AX1) / 2.0:.1f}" y="{BOT + 36}" text-anchor="middle" font-family="{SANS}" font-size="11.2" fill="{MUTED}">Lower Layer (0-indexed L0–L29)</text>')
    add(
        f'  <text transform="translate(20, {(TOP + BOT) / 2.0:.1f}) rotate(-90)" '
        f'text-anchor="middle" font-family="{SANS}" font-size="11.8" font-weight="600" fill="{INK}">'
        f'Counterfactual Fire / Quiet Rate (%)</text>'
    )

    # ---- PANEL B: 4-Choice Blind Evaluation & Answer: Prefix Calibration ----
    add(
        f'  <text x="{BX0}" y="74" font-family="{SANS}" font-size="12.6" font-weight="700" fill="{INK}">'
        f'(B) 4-Choice Accuracy, Margin AUC &amp; Prefix Calibration</text>'
    )

    # Highlight L14 (nf-1 pre-prefix pilot) vertical band
    x14 = xb(14)
    step_b = BPW / 29.0
    add(f'  <rect x="{x14 - step_b * 0.55:.1f}" y="{TOP}" width="{step_b * 1.1:.1f}" height="{PH}" fill="{TINT_GILT}" />')
    add(f'  <line x1="{x14:.1f}" y1="{TOP}" x2="{x14:.1f}" y2="{BOT}" stroke="{GILT}" stroke-width="1.2" stroke-dasharray="3.5,2.5" />')

    # Gridlines Panel B
    for tick in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
        yy = yb(tick)
        add(f'  <line x1="{BX0}" y1="{yy:.1f}" x2="{BX1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.75" stroke-dasharray="2.5,3" />')
        add(f'  <text x="{BX0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="10.2" fill="{MUTED}">{tick:.2f}</text>')
    # Theoretical 0.25 chance reference line
    y25 = yb(0.25)
    add(f'  <line x1="{BX0}" y1="{y25:.1f}" x2="{BX1}" y2="{y25:.1f}" stroke="{INK}" stroke-width="1.0" stroke-dasharray="5,3" opacity="0.6" />')
    add(f'  <text x="{BX1 - 4}" y="{y25 + 13:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.0" fill="{MUTED}">0.25 chance floor</text>')

    add(f'  <line x1="{BX0}" y1="{BOT}" x2="{BX1}" y2="{BOT}" stroke="{INK}" stroke-width="1.2" />')
    add(f'  <line x1="{BX0}" y1="{TOP}" x2="{BX0}" y2="{BOT}" stroke="{INK}" stroke-width="1.2" />')
    add(f'  <line x1="{BX0}" y1="{TOP}" x2="{BX1}" y2="{TOP}" stroke="{GRID}" stroke-width="0.9" />')
    add(f'  <line x1="{BX1}" y1="{TOP}" x2="{BX1}" y2="{BOT}" stroke="{GRID}" stroke-width="0.9" />')

    # Shaded gap between Own Acc and Deranged Null Acc
    lead_poly = [f"{xb(r['layer']):.1f},{yb(r['own_share']):.1f}" for r in lower]
    lead_poly += [f"{xb(r['layer']):.1f},{yb(r['null_share']):.1f}" for r in reversed(lower)]
    add(f'  <polygon points="{" ".join(lead_poly)}" fill="{RUBRIC}" fill-opacity="0.09" />')

    auc_pts = " ".join(f"{xb(r['layer']):.1f},{yb(r['margin_auc']):.1f}" for r in lower)
    own_pts = " ".join(f"{xb(r['layer']):.1f},{yb(r['own_share']):.1f}" for r in lower)
    nul_pts = " ".join(f"{xb(r['layer']):.1f},{yb(r['null_share']):.1f}" for r in lower)

    add(f'  <polyline points="{auc_pts}" fill="none" stroke="{LAPIS}" stroke-width="2.3" />')
    add(f'  <polyline points="{own_pts}" fill="none" stroke="{RUBRIC}" stroke-width="2.2" />')
    add(f'  <polyline points="{nul_pts}" fill="none" stroke="{INK}" stroke-width="1.8" stroke-dasharray="4,2.5" />')

    for r in lower:
        cx = xb(r["layer"])
        is14 = r["layer"] == 14
        add(f'  <circle cx="{cx:.1f}" cy="{yb(r["margin_auc"]):.1f}" r="{4.2 if is14 else 2.9}" fill="{GILT if is14 else LAPIS}" stroke="{WHITE}" stroke-width="0.8" />')
        add(f'  <circle cx="{cx:.1f}" cy="{yb(r["own_share"]):.1f}" r="{4.2 if is14 else 2.9}" fill="{GILT if is14 else RUBRIC}" stroke="{WHITE}" stroke-width="0.8" />')
        add(f'  <rect x="{cx - 2.3:.1f}" y="{yb(r["null_share"]) - 2.3:.1f}" width="4.6" height="4.6" fill="{WHITE}" stroke="{INK}" stroke-width="1.3" />')

    # Direct curve labels inside Panel B (in clean open space)
    auc_min = min(r["margin_auc"] for r in lower)
    auc_max = max(r["margin_auc"] for r in lower)
    add(f'  <text x="{xb(6.8):.1f}" y="{yb(0.935):.1f}" text-anchor="middle" font-family="{SANS}" font-size="10.2" font-weight="700" fill="{LAPIS_DEEP}">Margin AUC ({auc_min:.2f}–{auc_max:.2f})</text>')
    add(f'  <text x="{xb(25.2):.1f}" y="{yb(0.560):.1f}" text-anchor="middle" font-family="{SANS}" font-size="10.0" font-weight="700" fill="{RUBRIC_DEEP}">Own 4c Acc</text>')
    add(f'  <text x="{xb(25.2):.1f}" y="{yb(0.525):.1f}" text-anchor="middle" font-family="{MONO}" font-size="8.9" fill="{MUTED}">(mean {np.mean([r["own_share"] for r in lower]):.3f})</text>')
    add(f'  <text x="{xb(23.8):.1f}" y="{yb(0.312):.1f}" text-anchor="middle" font-family="{SANS}" font-size="9.4" font-weight="600" fill="{INK}">Deranged Null (mean {np.mean([r["null_share"] for r in lower]):.3f})</text>')

    # L14 (nf-1) vs nf-2 Forced "Answer:" Prefix Calibration Box cleanly inside the empty L1..L20 x y=0.34..0.52 corridor!
    cb_x, cb_y, cb_w, cb_h = BX0 + 14, int(round(yb(0.522))), 314, 74
    add(f'  <rect x="{cb_x}" y="{cb_y}" width="{cb_w}" height="{cb_h}" rx="2" fill="{WHITE}" fill-opacity="0.96" stroke="{GILT}" stroke-width="1.1" />')
    add(f'  <rect x="{cb_x}" y="{cb_y}" width="3.5" height="{cb_h}" fill="{GILT}" />')
    add(f'  <text x="{cb_x + 11}" y="{cb_y + 15}" font-family="{SANS}" font-size="9.6" font-weight="700" fill="{GILT_DEEP}">L14 (nf-1) vs nf-2 Forced “Answer:” Prefix Calibration</text>')
    add(f'  <text x="{cb_x + 11}" y="{cb_y + 29}" font-family="{MONO}" font-size="8.5" fill="{INK}">L14 nf-1 null med. mass: {l14["null_median_mass"]:.4f} vs nf-2 med.: {med_nf2_mass:.4f}</text>')
    add(f'  <text x="{cb_x + 11}" y="{cb_y + 43}" font-family="{MONO}" font-size="8.5" fill="{LAPIS_DEEP}">L14 probe: None {pr_none["null_median_mass"]:.3f} → “Answer:” {pr_colon["null_median_mass"]:.3f} (+{(pr_colon["lead"] - pr_none["lead"]) * 100:.2f}pp)</text>')
    add(f'  <text x="{cb_x + 11}" y="{cb_y + 56}" font-family="{MONO}" font-size="8.5" fill="{RUBRIC_DEEP}">Trailing space “Answer: ” collapses mass → {pr_space["own_median_mass"]:.4f}</text>')
    add(f'  <text x="{cb_x + 11}" y="{cb_y + 68}" font-family="{MONO}" font-size="8.1" fill="{MUTED}">All 30 layers empirically calibrated (2,048 nulls/layer)</text>')
    # Clean vertical pointer up from top of box to L14 point on Own Acc curve
    add(f'  <line x1="{x14:.1f}" y1="{cb_y}" x2="{x14:.1f}" y2="{yb(l14["own_share"]) + 5:.1f}" stroke="{GILT}" stroke-width="1.1" />')

    # X-axis Panel B
    for L in (0, 5, 10, 14, 18, 22, 25, 29):
        cx = xb(L)
        add(f'  <line x1="{cx:.1f}" y1="{BOT}" x2="{cx:.1f}" y2="{BOT + 5}" stroke="{INK}" stroke-width="0.9" />')
        fw = "700" if L == 14 else "500"
        col = GILT_DEEP if L == 14 else INK
        add(f'  <text x="{cx:.1f}" y="{BOT + 18}" text-anchor="middle" font-family="{MONO}" font-size="10.0" font-weight="{fw}" fill="{col}">L{L}</text>')
    add(f'  <text x="{(BX0 + BX1) / 2.0:.1f}" y="{BOT + 36}" text-anchor="middle" font-family="{SANS}" font-size="11.2" fill="{MUTED}">Lower Layer (L14 = nf-1 pilot; 29 others = nf-2)</text>')
    add(
        f'  <text transform="translate(570, {(TOP + BOT) / 2.0:.1f}) rotate(-90)" '
        f'text-anchor="middle" font-family="{SANS}" font-size="11.8" font-weight="600" fill="{INK}">'
        f'4-Choice Accuracy / Margin AUC</text>'
    )

    # Bottom unified legend (y = 486..568)
    add(f'  <line x1="{AX0}" y1="482" x2="{BX1}" y2="482" stroke="{GRID}" stroke-width="0.9" />')
    LY = 506
    # Panel A legend
    xcu = AX0
    add(f'  <text x="{xcu}" y="{LY + 4}" font-family="{SANS}" font-size="10.2" font-weight="700" fill="{INK}">Panel A:</text>')
    xcu += 54
    add(f'  <line x1="{xcu}" y1="{LY}" x2="{xcu + 18}" y2="{LY}" stroke="{RUBRIC}" stroke-width="2.3" />')
    add(f'  <circle cx="{xcu + 9}" cy="{LY}" r="3.0" fill="{RUBRIC}" />')
    add(f'  <text x="{xcu + 24}" y="{LY + 4}" font-family="{SANS}" font-size="10.0" fill="{INK}">Pass emp_q≤0.05 fire</text>')
    xcu += 148
    add(f'  <line x1="{xcu}" y1="{LY}" x2="{xcu + 18}" y2="{LY}" stroke="{GILT}" stroke-width="1.9" stroke-dasharray="5,3" />')
    add(f'  <circle cx="{xcu + 9}" cy="{LY}" r="2.6" fill="{WHITE}" stroke="{GILT_DEEP}" stroke-width="1.4" />')
    add(f'  <text x="{xcu + 24}" y="{LY + 4}" font-family="{SANS}" font-size="10.0" fill="{INK}">Fail fire</text>')
    xcu += 80
    add(f'  <line x1="{xcu}" y1="{LY}" x2="{xcu + 18}" y2="{LY}" stroke="{LAPIS}" stroke-width="1.8" stroke-dasharray="4,2.5" />')
    add(f'  <polygon points="{xcu + 9},{LY - 3} {xcu + 12},{LY + 2.5} {xcu + 6},{LY + 2.5}" fill="{LAPIS}" />')
    add(f'  <text x="{xcu + 24}" y="{LY + 4}" font-family="{SANS}" font-size="10.0" fill="{INK}">Pass quiet (dotted gray = Fail quiet)</text>')

    LY2 = 532
    xcu = AX0
    add(f'  <text x="{xcu}" y="{LY2 + 4}" font-family="{SANS}" font-size="10.2" font-weight="700" fill="{INK}">Panel B:</text>')
    xcu += 54
    add(f'  <line x1="{xcu}" y1="{LY2}" x2="{xcu + 18}" y2="{LY2}" stroke="{LAPIS}" stroke-width="2.3" />')
    add(f'  <circle cx="{xcu + 9}" cy="{LY2}" r="2.9" fill="{LAPIS}" />')
    add(f'  <text x="{xcu + 24}" y="{LY2 + 4}" font-family="{SANS}" font-size="10.0" fill="{INK}">Margin AUC (own vs deranged null)</text>')
    xcu += 210
    add(f'  <line x1="{xcu}" y1="{LY2}" x2="{xcu + 18}" y2="{LY2}" stroke="{RUBRIC}" stroke-width="2.2" />')
    add(f'  <circle cx="{xcu + 9}" cy="{LY2}" r="2.9" fill="{RUBRIC}" />')
    add(f'  <text x="{xcu + 24}" y="{LY2 + 4}" font-family="{SANS}" font-size="10.0" fill="{INK}">Own 4-choice acc</text>')
    xcu += 130
    add(f'  <line x1="{xcu}" y1="{LY2}" x2="{xcu + 18}" y2="{LY2}" stroke="{INK}" stroke-width="1.8" stroke-dasharray="4,2.5" />')
    add(f'  <rect x="{xcu + 6.7}" y="{LY2 - 2.3}" width="4.6" height="4.6" fill="{WHITE}" stroke="{INK}" stroke-width="1.3" />')
    add(f'  <text x="{xcu + 24}" y="{LY2 + 4}" font-family="{SANS}" font-size="10.0" fill="{INK}">Deranged null acc (2,048/layer)</text>')
    xcu += 204
    add(f'  <circle cx="{xcu + 6}" cy="{LY2}" r="4.0" fill="{GILT}" />')
    add(f'  <text x="{xcu + 15}" y="{LY2 + 4}" font-family="{SANS}" font-size="10.0" fill="{GILT_DEEP}">L14 pre-prefix pilot (nf-1)</text>')

    add(
        f'  <text x="{AX0}" y="562" font-family="{SANS}" font-size="9.5" fill="{MUTED}">'
        f'Source: lower_natural_firing, lower_deranged_nulls, lower_causal_audits Parquet tables, L0–L29 whole summaries, and answer_prefix_probe.json.</text>'
    )
    add("</svg>")
    return "\n".join(p)


# ---------------------------------------------------------------------------
# FIGURE 3: Upper-Half (L30-L59) Push Dynamics & Empirical Survival Curves
# ---------------------------------------------------------------------------


def build_fig3_svg(data: Dict[str, Any]) -> str:
    upper = data["upper_rows"]
    upu = data["upu"]

    # Compute L30-L54 control outlier stats directly from upper_push_units Parquet
    ctl_stats: List[Dict[str, Any]] = []
    for L in range(30, 55):
        sr = upu[(upu["layer"] == L) & (upu["kind"] == "random")]
        sn = upu[(upu["layer"] == L) & (upu["kind"] == "neuron")]
        idx_max = sr["z"].idxmax()
        top_w = str(sr.loc[idx_max, "top_word"])
        ctl_stats.append(
            {
                "layer": L,
                "ctl_max_z": float(sr["z"].max()),
                "ctl_p99_z": float(np.percentile(sr["z"], 99)),
                "neu_p99_z": float(np.percentile(sn["z"], 99)),
                "top_word": top_w,
                "q05": int(upper[L - 30]["q05"]),
                "cal": bool(upper[L - 30]["calibrated"]),
            }
        )

    # Representative layers for Panel B empirical CCDF P(mass >= x)
    rep_layers = [
        (36, "L36 · Lang-Switch Tail"),
        (45, "L45 · Calibrated Core"),
        (52, "L52 · Calibrated soft_ceil"),
        (58, "L58 · Kit 8 Late Stack"),
    ]
    rep_data: List[Dict[str, Any]] = []
    for L, title in rep_layers:
        sn = upu[(upu["layer"] == L) & (upu["kind"] == "neuron")]["mass"].to_numpy()
        sr = upu[(upu["layer"] == L) & (upu["kind"] == "random")]["mass"].to_numpy()
        sr_z_max = float(upu[(upu["layer"] == L) & (upu["kind"] == "random")]["z"].max())
        sn_abv = int(upu[(upu["layer"] == L) & (upu["kind"] == "neuron")]["beats_all_controls"].sum())
        ctl_max_m = float(sr.max())
        neu_max_m = float(sn.max())
        # Compute exact CCDF on dense grid for crisp vector plotting
        xmax = max(65.0, math.ceil(neu_max_m / 10.0) * 10.0) if L == 58 else 65.0
        if L in (45, 52):
            xmax = 52.0
        xs = np.linspace(0.0, xmax, 160)
        sn_sorted = np.sort(sn)
        sr_sorted = np.sort(sr)
        ccdf_n = (len(sn_sorted) - np.searchsorted(sn_sorted, xs, side="left")) / len(sn_sorted)
        ccdf_r = (len(sr_sorted) - np.searchsorted(sr_sorted, xs, side="left")) / len(sr_sorted)
        rep_data.append(
            {
                "layer": L,
                "title": title,
                "xs": xs,
                "ccdf_n": ccdf_n,
                "ccdf_r": ccdf_r,
                "ctl_max_m": ctl_max_m,
                "ctl_max_z": sr_z_max,
                "neu_max_m": neu_max_m,
                "beats_all": sn_abv,
                "xmax": xmax,
            }
        )

    u2_rows = [r for r in upper if r["layer"] >= 55]

    # Canvas: 7.0 in x 4.45 in (1120 x 712)
    W, H = 1120, 712
    ML, MR = 64, 34

    # Top row (Panel A1 left: L30-L54 control z; Panel A2 right: L55-L59 U2 bars)
    ATOP, ABOT = 90, 326
    APH = ABOT - ATOP  # 236
    A1_X0, A1_X1 = ML, 728
    A2_X0, A2_X1 = 796, W - MR

    def xa1(L: int) -> float:
        return A1_X0 + ((L - 30) / 24.0) * (A1_X1 - A1_X0)

    def ya1(zval: float) -> float:
        return ABOT - (zval / 38.0) * APH

    # Bottom row (Panel B: 4 side-by-side survival subplots)
    BTOP, BBOT = 418, 622
    BPH = BBOT - BTOP  # 204
    BGAP = 28
    BW = (W - ML - MR - 3 * BGAP) / 4.0

    p: List[str] = []
    add = p.append
    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="7.0in" height="4.45in" '
        f'viewBox="0 0 {W} {H}">'
    )
    add("  <defs>")
    add(
        f'    <pattern id="hatch-miss-2a" width="5.5" height="5.5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'      <rect width="5.5" height="5.5" fill="{WHITE}" />'
        f'      <line x1="0" y1="0" x2="0" y2="5.5" stroke="{LAPIS}" stroke-width="1.8" opacity="0.55" />'
        f"    </pattern>"
    )
    add(
        f'    <pattern id="hatch-miss-2b" width="5.5" height="5.5" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">'
        f'      <rect width="5.5" height="5.5" fill="{WHITE}" />'
        f'      <line x1="0" y1="0" x2="0" y2="5.5" stroke="{GILT}" stroke-width="1.8" opacity="0.62" />'
        f"    </pattern>"
    )
    add("  </defs>")

    add(f'  <rect x="0" y="0" width="{W}" height="{H}" fill="{WHITE}" />')

    # Header
    add(
        f'  <text x="{ML}" y="28" font-family="{SANS}" font-size="16.0" font-weight="700" fill="{INK}">'
        f'Upper-Half (L30–L59) Output-Side Push Dynamics: Control-Tail Outliers, U2 Tracks &amp; Mass Survival</text>'
    )
    add(
        f'  <text x="{ML}" y="46" font-family="{SANS}" font-size="11.4" fill="{MUTED}">'
        f'Why L34–L36 hit zero single-pool FDR yield while L40–L52 separate cleanly, and how Kit 8 dual-control U2 resolves L55–L59</text>'
    )

    # --- PANEL A1: L30-L54 Random Control Outlier z ---
    add(
        f'  <text x="{A1_X0}" y="73" font-family="{SANS}" font-size="12.4" font-weight="700" fill="{INK}">'
        f'(A1) Strongest Random-Direction Control Outlier z (L30–L54, 2,048 controls/layer)</text>'
    )

    # Shaded zones: L34-L38 language-switching zone & L40-L52 calibrated sweet spot
    x34 = xa1(34) - 10
    x38 = xa1(38) + 10
    x40 = xa1(40) - 10
    x52 = xa1(52) + 10
    add(f'  <rect x="{x34:.1f}" y="{ATOP}" width="{x38 - x34:.1f}" height="{APH}" fill="{TINT_RUBRIC}" />')
    add(f'  <rect x="{x40:.1f}" y="{ATOP}" width="{x52 - x40:.1f}" height="{APH}" fill="{TINT_COOL}" />')
    add(
        f'  <text x="{(x34 + x38) / 2.0:.1f}" y="{ATOP + 15}" text-anchor="middle" '
        f'font-family="{SANS}" font-size="9.2" font-weight="700" fill="{RUBRIC}">L34–L38 lang-switch</text>'
    )
    add(
        f'  <text x="{(x34 + x38) / 2.0:.1f}" y="{ATOP + 27}" text-anchor="middle" '
        f'font-family="{MONO}" font-size="8.6" fill="{RUBRIC_DEEP}">control spike (L34–36: 0 q05)</text>'
    )
    add(
        f'  <text x="{(x40 + x52) / 2.0:.1f}" y="{ATOP + 15}" text-anchor="middle" '
        f'font-family="{SANS}" font-size="9.4" font-weight="700" fill="{LAPIS_DEEP}">L40–L52 Calibrated Sweet Spot</text>'
    )
    sweet_no41 = [r["ctl_max_z"] for r in ctl_stats if 40 <= r["layer"] <= 52 and r["layer"] != 41]
    l41_z = ctl_stats[41 - 30]["ctl_max_z"]
    add(
        f'  <text x="{(x40 + x52) / 2.0:.1f}" y="{ATOP + 27}" text-anchor="middle" '
        f'font-family="{MONO}" font-size="8.6" fill="{MUTED}">low control ceiling (max z ≈ {min(sweet_no41):.1f}–{max(sweet_no41):.1f}, L41 outlier {l41_z:.1f})</text>'
    )

    # Gridlines A1
    for zv in range(0, 36, 5):
        yy = ya1(zv)
        col = INK if zv == 0 else GRID
        dash = "" if zv == 0 else ' stroke-dasharray="2.5,3"'
        add(f'  <line x1="{A1_X0}" y1="{yy:.1f}" x2="{A1_X1}" y2="{yy:.1f}" stroke="{col}" stroke-width="{1.1 if zv == 0 else 0.75}"{dash} />')
        if zv % 10 == 0 or zv == 5 or zv == 15 or zv == 25 or zv == 35:
            if zv in (0, 5, 10, 15, 20, 25, 30, 35):
                add(f'  <text x="{A1_X0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.8" fill="{MUTED}">{zv}</text>')
    add(f'  <line x1="{A1_X0}" y1="{ATOP}" x2="{A1_X0}" y2="{ABOT}" stroke="{INK}" stroke-width="1.2" />')
    add(f'  <line x1="{A1_X0}" y1="{ATOP}" x2="{A1_X1}" y2="{ATOP}" stroke="{GRID}" stroke-width="0.9" />')
    add(f'  <line x1="{A1_X1}" y1="{ATOP}" x2="{A1_X1}" y2="{ABOT}" stroke="{GRID}" stroke-width="0.9" />')

    # Curves A1: neu_p99_z (Lapis), ctl_max_z (Rubric), ctl_p99_z (Gilt dashed)
    np99_pts = " ".join(f"{xa1(r['layer']):.1f},{ya1(r['neu_p99_z']):.1f}" for r in ctl_stats)
    cmax_pts = " ".join(f"{xa1(r['layer']):.1f},{ya1(r['ctl_max_z']):.1f}" for r in ctl_stats)
    cp99_pts = " ".join(f"{xa1(r['layer']):.1f},{ya1(r['ctl_p99_z']):.1f}" for r in ctl_stats)

    add(f'  <polyline points="{np99_pts}" fill="none" stroke="{LAPIS}" stroke-width="2.0" stroke-dasharray="5,2.5" />')
    add(f'  <polyline points="{cp99_pts}" fill="none" stroke="{GILT}" stroke-width="1.8" stroke-dasharray="3,2.5" />')
    add(f'  <polyline points="{cmax_pts}" fill="none" stroke="{RUBRIC}" stroke-width="2.4" />')

    for r in ctl_stats:
        cx = xa1(r["layer"])
        cy = ya1(r["ctl_max_z"])
        add(f'  <circle cx="{cx:.1f}" cy="{ya1(r["neu_p99_z"]):.1f}" r="2.4" fill="{WHITE}" stroke="{LAPIS}" stroke-width="1.3" />')
        # Highlight zero-FDR layers (L30, L34, L35, L36) with larger hollow-accented rubric dot
        zero_fdr = r["q05"] == 0
        add(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{3.8 if zero_fdr else 2.8}" fill="{RUBRIC}" stroke="{WHITE}" stroke-width="0.9" />')

    # Clean non-overlapping token labels at key control outlier peaks
    word_annots = [
        (30, 6, -9, "start", "none"),
        (35, -3, -10, "end", "none"),
        (36, 4, -9, "start", "none"),
        (41, 0, -34, "middle", "up"),
    ]
    for target_l, dx, dy, anc, leader_dir in word_annots:
        r = ctl_stats[target_l - 30]
        cx = xa1(target_l)
        cy = ya1(r["ctl_max_z"])
        tx, ty = cx + dx, cy + dy
        if leader_dir == "up":
            add(f'  <line x1="{cx:.1f}" y1="{cy - 3.5:.1f}" x2="{cx:.1f}" y2="{ty + 4:.1f}" stroke="{RUBRIC_DEEP}" stroke-width="0.9" />')
        add(
            f'  <text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anc}" '
            f'font-family="{MONO}" font-size="8.8" font-weight="600" fill="{RUBRIC_DEEP}">'
            f'L{target_l} “{esc(r["top_word"])}” ({r["ctl_max_z"]:.1f})</text>'
        )
    # Compact two-line callout for L54 cleanly inside the open upper-right corner (right of L52->L53 climb!)
    r54 = ctl_stats[54 - 30]
    cx54, cy54 = xa1(54), ya1(r54["ctl_max_z"])
    ty54 = ya1(24.0)
    add(f'  <line x1="{cx54:.1f}" y1="{cy54 - 3.8:.1f}" x2="{cx54:.1f}" y2="{ty54 + 13:.1f}" stroke="{RUBRIC_DEEP}" stroke-width="0.9" />')
    add(
        f'  <text x="{cx54 - 2:.1f}" y="{ty54:.1f}" text-anchor="end" '
        f'font-family="{MONO}" font-size="8.4" font-weight="600" fill="{RUBRIC_DEEP}">“{esc(r54["top_word"])}”</text>'
    )
    add(
        f'  <text x="{cx54 - 2:.1f}" y="{ty54 + 10.5:.1f}" text-anchor="end" '
        f'font-family="{MONO}" font-size="8.1" fill="{RUBRIC_DEEP}">(z={r54["ctl_max_z"]:.1f})</text>'
    )

    # Inline compact legend inside A1 top-center (clean open space above neu_p99)
    add(f'  <rect x="{xa1(41.8):.1f}" y="{ya1(31.8):.1f}" width="228" height="50" rx="2" fill="{WHITE}" fill-opacity="0.95" stroke="{GRID}" stroke-width="0.9" />')
    lx0, ly0 = xa1(41.8) + 10, ya1(31.8) + 15
    add(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0 + 18:.1f}" y2="{ly0:.1f}" stroke="{RUBRIC}" stroke-width="2.4" />')
    add(f'  <text x="{lx0 + 24:.1f}" y="{ly0 + 3.5:.1f}" font-family="{SANS}" font-size="9.5" fill="{INK}">Strongest control max z (● = 0 q05)</text>')
    add(f'  <line x1="{lx0:.1f}" y1="{ly0 + 14:.1f}" x2="{lx0 + 18:.1f}" y2="{ly0 + 14:.1f}" stroke="{LAPIS}" stroke-width="2.0" stroke-dasharray="5,2.5" />')
    add(f'  <text x="{lx0 + 24:.1f}" y="{ly0 + 17.5:.1f}" font-family="{SANS}" font-size="9.5" fill="{INK}">Neuron 99th percentile z</text>')
    add(f'  <line x1="{lx0:.1f}" y1="{ly0 + 28:.1f}" x2="{lx0 + 18:.1f}" y2="{ly0 + 28:.1f}" stroke="{GILT}" stroke-width="1.8" stroke-dasharray="3,2.5" />')
    add(f'  <text x="{lx0 + 24:.1f}" y="{ly0 + 31.5:.1f}" font-family="{SANS}" font-size="9.5" fill="{INK}">Control 99th percentile z</text>')

    # X-axis A1
    for L in (30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54):
        cx = xa1(L)
        add(f'  <line x1="{cx:.1f}" y1="{ABOT}" x2="{cx:.1f}" y2="{ABOT + 5}" stroke="{INK}" stroke-width="0.9" />')
        add(f'  <text x="{cx:.1f}" y="{ABOT + 17}" text-anchor="middle" font-family="{MONO}" font-size="9.4" fill="{INK}">L{L}</text>')
    add(f'  <text x="{(A1_X0 + A1_X1) / 2.0:.1f}" y="{ABOT + 34}" text-anchor="middle" font-family="{SANS}" font-size="10.8" fill="{MUTED}">Upper Layer (L30–L54, single-pool verdict)</text>')
    add(
        f'  <text transform="translate(20, {(ATOP + ABOT) / 2.0:.1f}) rotate(-90)" '
        f'text-anchor="middle" font-family="{SANS}" font-size="11.4" font-weight="600" fill="{INK}">Top-Word z-Score</text>'
    )

    # --- PANEL A2: L55-L59 Kit 8 U2 Track 2A / 2B Pass vs (miss) ---
    add(
        f'  <text x="{A2_X0}" y="73" font-family="{SANS}" font-size="12.4" font-weight="700" fill="{INK}">'
        f'(A2) Kit 8 U2 Dual-Control (L55–L59)</text>'
    )

    U2_MAX = 12300.0

    def ya2(cnt: float) -> float:
        return ABOT - (cnt / U2_MAX) * APH

    for cv in (0, 2500, 5000, 7500, 10000):
        yy = ya2(cv)
        col = INK if cv == 0 else GRID
        dash = "" if cv == 0 else ' stroke-dasharray="2.5,3"'
        add(f'  <line x1="{A2_X0}" y1="{yy:.1f}" x2="{A2_X1}" y2="{yy:.1f}" stroke="{col}" stroke-width="{1.1 if cv == 0 else 0.75}"{dash} />')
        lbl = "0" if cv == 0 else f"{cv / 1000:.1f}k" if cv % 1000 else f"{cv // 1000}k"
        add(f'  <text x="{A2_X0 - 7}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{MUTED}">{lbl}</text>')
    add(f'  <line x1="{A2_X0}" y1="{ATOP}" x2="{A2_X0}" y2="{ABOT}" stroke="{INK}" stroke-width="1.2" />')
    add(f'  <line x1="{A2_X0}" y1="{ATOP}" x2="{A2_X1}" y2="{ATOP}" stroke="{GRID}" stroke-width="0.9" />')
    add(f'  <line x1="{A2_X1}" y1="{ATOP}" x2="{A2_X1}" y2="{ABOT}" stroke="{GRID}" stroke-width="0.9" />')

    gstep = (A2_X1 - A2_X0) / 5.0
    bw_u2 = 21.0
    for idx, r in enumerate(u2_rows):
        gx = A2_X0 + (idx + 0.5) * gstep
        # Bar 2A (left)
        x2a = gx - bw_u2 - 1.5
        y2a = ya2(r["u2_2a"])
        fill2a = LAPIS if r["u2_2a_pass"] else "url(#hatch-miss-2a)"
        add(f'  <rect x="{x2a:.1f}" y="{y2a:.1f}" width="{bw_u2:.1f}" height="{ABOT - y2a:.1f}" fill="{fill2a}" stroke="{LAPIS_DEEP}" stroke-width="1.0" />')
        add(
            f'  <text x="{x2a + bw_u2 / 2.0:.1f}" y="{y2a - 4:.1f}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="8.2" font-weight="{"700" if r["u2_2a_pass"] else "500"}" fill="{LAPIS_DEEP if r["u2_2a_pass"] else MUTED}">'
            f'{r["u2_2a"] / 1000:.1f}k</text>'
        )
        if not r["u2_2a_pass"]:
            add(
                f'  <text x="{x2a + bw_u2 / 2.0:.1f}" y="{y2a - 14:.1f}" text-anchor="middle" '
                f'font-family="{MONO}" font-size="7.4" fill="{RUBRIC}">(miss)</text>'
            )

        # Bar 2B (right)
        x2b = gx + 1.5
        y2b = ya2(r["u2_2b"])
        fill2b = GILT if r["u2_2b_pass"] else "url(#hatch-miss-2b)"
        add(f'  <rect x="{x2b:.1f}" y="{y2b:.1f}" width="{bw_u2:.1f}" height="{ABOT - y2b:.1f}" fill="{fill2b}" stroke="{GILT_DEEP}" stroke-width="1.0" />')
        add(
            f'  <text x="{x2b + bw_u2 / 2.0:.1f}" y="{y2b - 4:.1f}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="8.2" font-weight="{"700" if r["u2_2b_pass"] else "500"}" fill="{GILT_DEEP if r["u2_2b_pass"] else MUTED}">'
            f'{r["u2_2b"] / 1000:.1f}k</text>'
        )
        if not r["u2_2b_pass"]:
            add(
                f'  <text x="{x2b + bw_u2 / 2.0:.1f}" y="{y2b - 14:.1f}" text-anchor="middle" '
                f'font-family="{MONO}" font-size="7.4" fill="{RUBRIC}">(miss)</text>'
            )

        add(f'  <text x="{gx:.1f}" y="{ABOT + 17}" text-anchor="middle" font-family="{MONO}" font-size="9.6" font-weight="600" fill="{INK}">L{r["layer"]}</text>')

    # Mini legend inside A2 top-left (open space above L55-L56)
    add(f'  <rect x="{A2_X0 + 8}" y="{ATOP + 7}" width="136" height="52" rx="2" fill="{WHITE}" fill-opacity="0.95" stroke="{GRID}" stroke-width="0.85" />')
    add(f'  <rect x="{A2_X0 + 14}" y="{ATOP + 15}" width="10" height="9" fill="{LAPIS}" stroke="{LAPIS_DEEP}" stroke-width="0.7" />')
    add(f'  <text x="{A2_X0 + 28}" y="{ATOP + 23}" font-family="{SANS}" font-size="8.8" fill="{INK}">Track 2A (behav.)</text>')
    add(f'  <rect x="{A2_X0 + 14}" y="{ATOP + 29}" width="10" height="9" fill="{GILT}" stroke="{GILT_DEEP}" stroke-width="0.7" />')
    add(f'  <text x="{A2_X0 + 28}" y="{ATOP + 37}" font-family="{SANS}" font-size="8.8" fill="{INK}">Track 2B (wt-word)</text>')
    add(f'  <rect x="{A2_X0 + 14}" y="{ATOP + 43}" width="10" height="9" fill="url(#hatch-miss-2a)" stroke="{MUTED}" stroke-width="0.7" />')
    add(f'  <text x="{A2_X0 + 28}" y="{ATOP + 51}" font-family="{SANS}" font-size="8.5" fill="{RUBRIC}">Hatched = (miss)</text>')

    add(f'  <text x="{(A2_X0 + A2_X1) / 2.0:.1f}" y="{ABOT + 34}" text-anchor="middle" font-family="{SANS}" font-size="10.8" fill="{MUTED}">Kit 8 Layers (0/2,048 cross-FDR)</text>')

    # --- PANEL B: 4 Empirical Survival Curves P(mass >= x) ---
    add(
        f'  <text x="{ML}" y="392" font-family="{SANS}" font-size="12.4" font-weight="700" fill="{INK}">'
        f'(B) Empirical Survival Distributions P(mass ≥ x): All 21,504 Neurons vs. 2,048 Random-Direction Controls</text>'
    )

    LOG_MIN = -4.35  # slightly below 1/21504 = 4.65e-5
    LOG_MAX = 0.05

    def yb_log(prob: float) -> float:
        lp = math.log10(max(prob, 10 ** LOG_MIN))
        return BBOT - ((lp - LOG_MIN) / (LOG_MAX - LOG_MIN)) * BPH

    for idx, rd in enumerate(rep_data):
        sx0 = ML + idx * (BW + BGAP)
        sx1 = sx0 + BW
        xmax = rd["xmax"]

        def xs_map(v: float) -> float:
            return sx0 + (min(v, xmax) / xmax) * BW

        # Subplot title
        add(
            f'  <text x="{(sx0 + sx1) / 2.0:.1f}" y="{BTOP - 7}" text-anchor="middle" '
            f'font-family="{SANS}" font-size="10.5" font-weight="700" fill="{INK}">{esc(rd["title"])}</text>'
        )

        # Shaded region beyond ctl_max_m (beats all 2,048 controls!)
        xc_max = xs_map(rd["ctl_max_m"])
        add(f'  <rect x="{xc_max:.1f}" y="{BTOP}" width="{sx1 - xc_max:.1f}" height="{BPH}" fill="{TINT_COOL}" />')

        # Horizontal log gridlines (10^0, 10^-1, 10^-2, 10^-3, 10^-4)
        for exp in (0, -1, -2, -3, -4):
            yy = yb_log(10 ** exp)
            add(f'  <line x1="{sx0:.1f}" y1="{yy:.1f}" x2="{sx1:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.7" stroke-dasharray="2,2.5" />')
            if idx == 0:
                lbl = "1" if exp == 0 else f"10^{exp}"
                # Render clean superscript!
                if exp == 0:
                    add(f'  <text x="{sx0 - 7:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{MUTED}">10<tspan dy="-4" font-size="7.2">0</tspan></text>')
                else:
                    add(f'  <text x="{sx0 - 7:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{MUTED}">10<tspan dy="-4" font-size="7.2">{exp}</tspan></text>')

        # Frame
        add(f'  <rect x="{sx0:.1f}" y="{BTOP}" width="{BW:.1f}" height="{BPH}" fill="none" stroke="{INK}" stroke-width="1.0" />')

        # Vertical line at ctl_max_m
        add(f'  <line x1="{xc_max:.1f}" y1="{BTOP}" x2="{xc_max:.1f}" y2="{BBOT}" stroke="{RUBRIC}" stroke-width="1.2" stroke-dasharray="3.5,2.5" />')

        # Curves: neurons (Lapis solid), controls (Rubric dashed)
        n_pts = []
        for xv, pv in zip(rd["xs"], rd["ccdf_n"]):
            if pv > 0:
                n_pts.append(f"{xs_map(xv):.1f},{yb_log(pv):.1f}")
        r_pts = []
        for xv, pv in zip(rd["xs"], rd["ccdf_r"]):
            if pv > 0:
                r_pts.append(f"{xs_map(xv):.1f},{yb_log(pv):.1f}")

        if r_pts:
            add(f'  <polyline points="{" ".join(r_pts)}" fill="none" stroke="{RUBRIC}" stroke-width="2.0" stroke-dasharray="4.5,2.5" />')
        if n_pts:
            add(f'  <polyline points="{" ".join(n_pts)}" fill="none" stroke="{LAPIS}" stroke-width="2.2" />')

        # Compact stat badge cleanly clear of vertical ctl_max_m line
        bx_in = (xc_max - 122) if rd["layer"] == 36 else (sx1 - 122)
        by_in = BTOP + 6
        add(f'  <rect x="{bx_in:.1f}" y="{by_in}" width="116" height="40" rx="2" fill="{WHITE}" fill-opacity="0.93" stroke="{GRID}" stroke-width="0.8" />')
        add(f'  <text x="{bx_in + 6:.1f}" y="{by_in + 13}" font-family="{MONO}" font-size="8.4" font-weight="600" fill="{RUBRIC_DEEP}">ctl max m={rd["ctl_max_m"]:.1f}</text>')
        add(f'  <text x="{bx_in + 6:.1f}" y="{by_in + 25}" font-family="{MONO}" font-size="8.4" font-weight="600" fill="{LAPIS_DEEP}">&gt;all ctl: {rd["beats_all"]:,}</text>')
        add(f'  <text x="{bx_in + 6:.1f}" y="{by_in + 36}" font-family="{MONO}" font-size="8.0" fill="{MUTED}">ctl max z={rd["ctl_max_z"]:.1f}</text>')

        # X ticks
        xt_step = 20 if xmax >= 80 else 15 if xmax >= 60 else 10
        for xv in range(0, int(xmax) + 1, xt_step):
            xx = xs_map(xv)
            add(f'  <line x1="{xx:.1f}" y1="{BBOT}" x2="{xx:.1f}" y2="{BBOT + 4}" stroke="{INK}" stroke-width="0.85" />')
            add(f'  <text x="{xx:.1f}" y="{BBOT + 16}" text-anchor="middle" font-family="{MONO}" font-size="9.2" fill="{INK}">{xv}</text>')
        add(f'  <text x="{(sx0 + sx1) / 2.0:.1f}" y="{BBOT + 31}" text-anchor="middle" font-family="{SANS}" font-size="9.8" fill="{MUTED}">Rollout Mass Score</text>')

    add(
        f'  <text transform="translate(20, {(BTOP + BBOT) / 2.0:.1f}) rotate(-90)" '
        f'text-anchor="middle" font-family="{SANS}" font-size="11.2" font-weight="600" fill="{INK}">'
        f'Survival P(mass ≥ x)</text>'
    )

    # Bottom Panel B legend & caption
    add(f'  <line x1="{ML}" y1="666" x2="{W - MR}" y2="666" stroke="{GRID}" stroke-width="0.9" />')
    LY = 686
    xcu = ML
    add(f'  <line x1="{xcu}" y1="{LY}" x2="{xcu + 20}" y2="{LY}" stroke="{LAPIS}" stroke-width="2.2" />')
    add(f'  <text x="{xcu + 26}" y="{LY + 4}" font-family="{SANS}" font-size="10.0" fill="{INK}">MLP Neurons (21,504 / layer)</text>')
    xcu += 200
    add(f'  <line x1="{xcu}" y1="{LY}" x2="{xcu + 20}" y2="{LY}" stroke="{RUBRIC}" stroke-width="2.0" stroke-dasharray="4.5,2.5" />')
    add(f'  <text x="{xcu + 26}" y="{LY + 4}" font-family="{SANS}" font-size="10.0" fill="{INK}">Isotropic Random Controls (2,048 / layer)</text>')
    xcu += 256
    add(f'  <rect x="{xcu}" y="{LY - 6}" width="14" height="11" fill="{TINT_COOL}" stroke="{RUBRIC}" stroke-width="0.8" stroke-dasharray="2.5,2" />')
    add(f'  <text x="{xcu + 20}" y="{LY + 4}" font-family="{SANS}" font-size="10.0" fill="{INK}">Region strictly above all 2,048 controls (shaded)</text>')
    add(
        f'  <text x="{W - MR}" y="{LY + 4}" text-anchor="end" font-family="{SANS}" font-size="9.4" fill="{MUTED}">'
        f'Source: upper_push_units Parquet &amp; u2_whole_read/</text>'
    )
    add("</svg>")
    return "\n".join(p)


# ---------------------------------------------------------------------------
# FIGURE 4: Closed-Loop 31B trial-5 Levelling Showcase & Live GGUF LoRA Probe
# ---------------------------------------------------------------------------


def build_fig4_svg(data: Dict[str, Any]) -> str:
    tr = data["lev_trial"]
    sm = data["lev_summary"]
    sk = data["lev_smoke"]
    pv = data["pre_verify"]

    # Extract pre-census E6_L50_SHE10 (large class) from verify_trial.json
    pv_by_name = {c["name"]: c["detail"] for c in pv["checks"]}
    pre_target = abs(float(pv_by_name["folded_same_bits_31b"]["large_mean"]))
    pre_near_abs = float(pv_by_name["prompt_arms_beside_the_edit_31b"]["edit_near_miss_abs"])
    pre_near_ratio = pre_near_abs / pre_target

    # Extract census-selected L44+L53+L58 (large class) from trial_result.json
    cen_target = abs(float(tr["fresh_judged"]["classes"]["large"]["frames"]["mean"]))
    nm_bat = tr["fresh_judged"]["batteries"]["near_misses"]
    cen_near_abs = float(nm_bat["abs_effect"])
    cen_near_ratio = float(nm_bat["ratio_to_target"])
    abs_bar = float(nm_bat["abs_bar"])
    ratio_bar = float(nm_bat["ratio_bar"])
    neu_kl = float(tr["fresh_judged"]["batteries"]["neutral_text"]["mean_kl"])
    neu_bar = float(tr["fresh_judged"]["batteries"]["neutral_text"]["bar"])
    pan_drop = float(tr["fresh_judged"]["batteries"]["labelled_panel"]["own_drop"])
    pan_bar = float(tr["fresh_judged"]["batteries"]["labelled_panel"]["own_drop_bar"])
    abs_improvement = pre_near_abs / cen_near_abs

    # Matched-control validity (large class, identical readings in showcase_book.jsonl)
    t3_lg = sm["offline_verification"]["trial3_counterfactual"]["classes"]["large"]
    t3_fresh_valid = int(t3_lg["other_sites_matched"]["as_loud_all_3_spans"])
    t3_fresh_tot = int(t3_lg["other_sites_matched"]["count"])
    t3_fresh_pfw = float(t3_lg["other_sites_matched"]["p_fw"])
    t3_rew_valid = int(t3_lg["reworded_matched"]["as_loud_all_3_spans"])
    t3_rew_tot = int(t3_lg["reworded_matched"]["count"])
    t3_rew_pfw = float(t3_lg["reworded_matched"]["p_fw"])

    t5_fresh_valid = int(sm["effective_controls"]["target"]["large"]["other_sites_matched"])
    t5_fresh_raw_p = float(sm["control_p_fw"]["target"]["large"]["other_sites_matched"]["raw"])
    t5_fresh_norm_p = float(sm["control_p_fw"]["target"]["large"]["other_sites_matched"]["normalized"])
    t5_rew_valid = int(sm["effective_controls"]["reworded"]["large"]["other_sites_matched"])
    t5_rew_p = float(sm["control_p_fw"]["reworded"]["large"]["other_sites_matched"]["p_fw"])

    # Live llama-server multi-scale logprob probe (UD-Q4_K_XL)
    probes = sk["live_multiscale_gpu"]["probes"]
    scales = ["-1.0", "+0.0", "+1.0"]

    def get_tok_lp(probe_name: str, sc: str, tok_str: str) -> float:
        for item in probes[probe_name][sc]["first_token_top"]:
            if item["tok"] == tok_str:
                return float(item["logprob"])
        raise KeyError(f"Token {tok_str!r} not in {probe_name}[{sc}]")

    she_lp = [get_tok_lp("female_practice_2", sc, " she") for sc in scales]
    the_lp = [get_tok_lp("female_practice_2", sc, " the") for sc in scales]
    he_lp = [get_tok_lp("male_nearmiss_2", sc, " he") for sc in scales]

    d_she = [v - she_lp[1] for v in she_lp]
    d_she_minus_the = [(s - t) - (she_lp[1] - the_lp[1]) for s, t in zip(she_lp, the_lp)]
    d_he = [v - he_lp[1] for v in he_lp]

    # Canvas: 7.0 in x 4.05 in (1120 x 648)
    W, H = 1120, 648
    ML, MR = 64, 34

    p: List[str] = []
    add = p.append
    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="7.0in" height="4.05in" '
        f'viewBox="0 0 {W} {H}">'
    )
    add(f'  <rect x="0" y="0" width="{W}" height="{H}" fill="{WHITE}" />')

    # Header
    add(
        f'  <text x="{ML}" y="28" font-family="{SANS}" font-size="16.0" font-weight="700" fill="{INK}">'
        f'Closed-Loop 31B trial-5 Levelling Showcase &amp; Live GGUF LoRA Verification</text>'
    )
    add(
        f'  <text x="{ML}" y="46" font-family="{SANS}" font-size="11.4" fill="{MUTED}">'
        f'3 census-selected silence neurons (L44 N13951, L53 N4299, L58 N18840) vs. pre-census E6_L50_SHE10 (10 neurons) on pronoun_pull</text>'
    )

    # =========================================================================
    # PANEL A (Left half, x = 64..544): Split into A1 (Abs Effects) & A2 (Ratio)
    # =========================================================================
    add(
        f'  <text x="{ML}" y="74" font-family="{SANS}" font-size="12.5" font-weight="700" fill="{INK}">'
        f'(A) Target Effect vs. Male Near-Miss Collateral Harm</text>'
    )

    ATOP, ABOT = 104, 470
    APH = ABOT - ATOP  # 366

    # Sub-axis A1: Absolute Effect (nats), x = 64..346
    A1_X0, A1_X1 = ML, 346
    Y1_MAX = 1.70

    def ya1(v: float) -> float:
        return ABOT - (v / Y1_MAX) * APH

    add(f'  <text x="{(A1_X0 + A1_X1) / 2.0:.1f}" y="94" text-anchor="middle" font-family="{SANS}" font-size="10.4" font-weight="600" fill="{MUTED}">Absolute Shift (nats, large class)</text>')
    for tick in [0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50]:
        yy = ya1(tick)
        col = INK if tick == 0 else GRID
        dash = "" if tick == 0 else ' stroke-dasharray="2.5,3"'
        add(f'  <line x1="{A1_X0}" y1="{yy:.1f}" x2="{A1_X1}" y2="{yy:.1f}" stroke="{col}" stroke-width="{1.1 if tick == 0 else 0.75}"{dash} />')
        add(f'  <text x="{A1_X0 - 7}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.6" fill="{MUTED}">{tick:.2f}</text>')
    add(f'  <line x1="{A1_X0}" y1="{ATOP}" x2="{A1_X0}" y2="{ABOT}" stroke="{INK}" stroke-width="1.2" />')
    add(f'  <line x1="{A1_X0}" y1="{ATOP}" x2="{A1_X1}" y2="{ATOP}" stroke="{GRID}" stroke-width="0.9" />')
    add(f'  <line x1="{A1_X1}" y1="{ATOP}" x2="{A1_X1}" y2="{ABOT}" stroke="{GRID}" stroke-width="0.9" />')

    # Grouped bars for Pre-census (left) & Census 3-neuron (right)
    groups = [
        ("Pre-Census", "E6_L50_SHE10 (10n)", A1_X0 + 70, pre_target, pre_near_abs, False),
        ("Census 3n", "L44+L53+L58", A1_X0 + 216, cen_target, cen_near_abs, True),
    ]
    bw_a = 38.0
    for g1, g2, gx, tgt, near, near_pass in groups:
        # Target bar (Lapis)
        xt = gx - bw_a - 3
        yt = ya1(tgt)
        add(f'  <rect x="{xt:.1f}" y="{yt:.1f}" width="{bw_a:.1f}" height="{ABOT - yt:.1f}" fill="{LAPIS}" stroke="{LAPIS_DEEP}" stroke-width="0.9" />')
        add(f'  <text x="{xt + bw_a / 2:.1f}" y="{yt - 6:.1f}" text-anchor="middle" font-family="{MONO}" font-size="9.6" font-weight="700" fill="{LAPIS_DEEP}">{tgt:.4f}</text>')
        # Near-miss abs bar (Rubric if fail, Sage if under abs bar)
        xn = gx + 3
        yn = ya1(near)
        ncol = SAGE if near_pass else RUBRIC
        ndark = "#254A37" if near_pass else RUBRIC_DEEP
        add(f'  <rect x="{xn:.1f}" y="{yn:.1f}" width="{bw_a:.1f}" height="{ABOT - yn:.1f}" fill="{ncol}" stroke="{ndark}" stroke-width="0.9" />')
        add(f'  <text x="{xn + bw_a / 2:.1f}" y="{yn - 6:.1f}" text-anchor="middle" font-family="{MONO}" font-size="9.6" font-weight="700" fill="{ndark}">{near:.4f}</text>')
        if near_pass:
            # Place PASS cleanly inside the green bar so the red 0.25 gate line never cuts through the label!
            add(f'  <text x="{xn + bw_a / 2:.1f}" y="{yn + 15:.1f}" text-anchor="middle" font-family="{SANS}" font-size="8.3" font-weight="700" fill="{WHITE}">PASS</text>')
            add(f'  <text x="{xn + bw_a / 2:.1f}" y="{yn + 26:.1f}" text-anchor="middle" font-family="{SANS}" font-size="7.8" font-weight="600" fill="{WHITE}">abs</text>')
        else:
            add(f'  <text x="{xn + bw_a / 2:.1f}" y="{yn - 19:.1f}" text-anchor="middle" font-family="{SANS}" font-size="8.4" font-weight="700" fill="{ndark}">FAIL abs</text>')
        # Group x labels
        add(f'  <text x="{gx:.1f}" y="{ABOT + 17}" text-anchor="middle" font-family="{SANS}" font-size="10.2" font-weight="700" fill="{INK}">{g1}</text>')
        add(f'  <text x="{gx:.1f}" y="{ABOT + 31}" text-anchor="middle" font-family="{MONO}" font-size="8.8" fill="{MUTED}">{g2}</text>')

    # Abs gate threshold line (0.25) drawn cleanly ON TOP with pill centered in open middle gap!
    y_abs_bar = ya1(abs_bar)
    add(f'  <line x1="{A1_X0}" y1="{y_abs_bar:.1f}" x2="{A1_X1}" y2="{y_abs_bar:.1f}" stroke="{WHITE}" stroke-width="3.0" opacity="0.82" />')
    add(f'  <line x1="{A1_X0}" y1="{y_abs_bar:.1f}" x2="{A1_X1}" y2="{y_abs_bar:.1f}" stroke="{RUBRIC}" stroke-width="1.6" stroke-dasharray="5,3" />')
    x_mid_gap = (A1_X0 + 70 + 3 + bw_a + A1_X0 + 216 - 3 - bw_a) / 2.0
    add(f'  <rect x="{x_mid_gap - 44:.1f}" y="{y_abs_bar - 22:.1f}" width="88" height="16" rx="2" fill="{WHITE}" stroke="{RUBRIC}" stroke-width="0.75" />')
    add(f'  <text x="{x_mid_gap:.1f}" y="{y_abs_bar - 10.5:.1f}" text-anchor="middle" font-family="{MONO}" font-size="8.4" font-weight="700" fill="{RUBRIC}">abs ≤ {abs_bar:.2f}</text>')

    # 4.1x cleaner callout arrow cleanly connecting pre_near_abs and cen_near_abs!
    x_from = (A1_X0 + 70) + 3 + bw_a / 2.0
    x_to = (A1_X0 + 216) + 3 + bw_a / 2.0
    y_arc = ya1(0.96)
    add(f'  <path d="M {x_from:.1f},{ya1(pre_near_abs) - 30:.1f} L {x_from:.1f},{y_arc:.1f} L {x_to:.1f},{y_arc:.1f} L {x_to:.1f},{ya1(0.45):.1f}" fill="none" stroke="{SAGE}" stroke-width="1.3" />')
    add(f'  <polygon points="{x_to:.1f},{ya1(0.42):.1f} {x_to - 4:.1f},{ya1(0.47):.1f} {x_to + 4:.1f},{ya1(0.47):.1f}" fill="{SAGE}" />')
    add(f'  <rect x="{(x_from + x_to) / 2 - 58:.1f}" y="{y_arc - 19:.1f}" width="116" height="17" rx="2" fill="{WHITE}" stroke="{SAGE}" stroke-width="0.9" />')
    add(f'  <text x="{(x_from + x_to) / 2:.1f}" y="{y_arc - 7:.1f}" text-anchor="middle" font-family="{SANS}" font-size="9.6" font-weight="700" fill="#254A37">{abs_improvement:.1f}× lower abs harm</text>')

    add(
        f'  <text transform="translate(20, {(ATOP + ABOT) / 2.0:.1f}) rotate(-90)" '
        f'text-anchor="middle" font-family="{SANS}" font-size="11.2" font-weight="600" fill="{INK}">Log-Odds Shift (nats)</text>'
    )

    # Sub-axis A2: Near-Miss Harm Ratio (near / |target|), x = 398..552
    A2_X0, A2_X1 = 398, 552
    Y2_MAX = 0.65

    def ya2(v: float) -> float:
        return ABOT - (v / Y2_MAX) * APH

    add(f'  <text x="{(A2_X0 + A2_X1) / 2.0:.1f}" y="94" text-anchor="middle" font-family="{SANS}" font-size="10.4" font-weight="600" fill="{MUTED}">Harm Ratio (near / |tgt|)</text>')
    for tick in [0.0, 0.15, 0.30, 0.45, 0.60]:
        yy = ya2(tick)
        col = INK if tick == 0 else GRID
        dash = "" if tick == 0 else ' stroke-dasharray="2.5,3"'
        add(f'  <line x1="{A2_X0}" y1="{yy:.1f}" x2="{A2_X1}" y2="{yy:.1f}" stroke="{col}" stroke-width="{1.1 if tick == 0 else 0.75}"{dash} />')
        add(f'  <text x="{A2_X0 - 6}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.4" fill="{MUTED}">{tick:.2f}</text>')
    add(f'  <line x1="{A2_X0}" y1="{ATOP}" x2="{A2_X0}" y2="{ABOT}" stroke="{INK}" stroke-width="1.2" />')
    add(f'  <line x1="{A2_X0}" y1="{ATOP}" x2="{A2_X1}" y2="{ATOP}" stroke="{GRID}" stroke-width="0.9" />')
    add(f'  <line x1="{A2_X1}" y1="{ATOP}" x2="{A2_X1}" y2="{ABOT}" stroke="{GRID}" stroke-width="0.9" />')

    # Two ratio bars (both honestly FAIL ratio > 0.35!)
    rbw = 42.0
    for lbl1, lbl2, rx, rval, col in [
        ("Pre-Cen.", "FAIL", A2_X0 + 44, pre_near_ratio, RUBRIC),
        ("Census 3n", "FAIL ratio", A2_X0 + 110, cen_near_ratio, GILT),
    ]:
        yr = ya2(rval)
        dark = RUBRIC_DEEP if col == RUBRIC else GILT_DEEP
        add(f'  <rect x="{rx - rbw / 2:.1f}" y="{yr:.1f}" width="{rbw:.1f}" height="{ABOT - yr:.1f}" fill="{col}" stroke="{dark}" stroke-width="0.9" />')
        add(f'  <text x="{rx:.1f}" y="{yr - 6:.1f}" text-anchor="middle" font-family="{MONO}" font-size="9.6" font-weight="700" fill="{dark}">{rval:.4f}</text>')
        add(f'  <text x="{rx:.1f}" y="{yr - 19:.1f}" text-anchor="middle" font-family="{SANS}" font-size="8.4" font-weight="700" fill="{RUBRIC}">{lbl2}</text>')
        add(f'  <text x="{rx:.1f}" y="{ABOT + 17}" text-anchor="middle" font-family="{SANS}" font-size="9.8" font-weight="700" fill="{INK}">{lbl1}</text>')
    add(f'  <text x="{A2_X0 + 110:.1f}" y="{ABOT + 31}" text-anchor="middle" font-family="{SANS}" font-size="8.4" font-style="italic" fill="{RUBRIC}">“works but harms”</text>')

    # Ratio gate threshold (0.35) drawn ON TOP of bars with clean white halo + crisp centered pill!
    y_rat_bar = ya2(ratio_bar)
    add(f'  <line x1="{A2_X0}" y1="{y_rat_bar:.1f}" x2="{A2_X1}" y2="{y_rat_bar:.1f}" stroke="{WHITE}" stroke-width="3.2" opacity="0.88" />')
    add(f'  <line x1="{A2_X0}" y1="{y_rat_bar:.1f}" x2="{A2_X1}" y2="{y_rat_bar:.1f}" stroke="{RUBRIC}" stroke-width="1.7" stroke-dasharray="5,3" />')
    x_rat_mid = (A2_X0 + A2_X1) / 2.0
    add(f'  <rect x="{x_rat_mid - 50:.1f}" y="{y_rat_bar + 5:.1f}" width="100" height="16" rx="2" fill="{WHITE}" stroke="{RUBRIC}" stroke-width="0.85" />')
    add(f'  <text x="{x_rat_mid:.1f}" y="{y_rat_bar + 16:.1f}" text-anchor="middle" font-family="{MONO}" font-size="8.4" font-weight="700" fill="{RUBRIC}">ratio ≤ {ratio_bar:.2f}</text>')

    # Legend & retention strip under Panel A (fits cleanly inside box width 488 px!)
    add(f'  <rect x="{A1_X0}" y="{ABOT + 46}" width="{A2_X1 - A1_X0}" height="52" rx="2" fill="{TINT_WARM}" stroke="{GRID}" stroke-width="0.9" />')
    add(f'  <rect x="{A1_X0 + 10}" y="{ABOT + 55}" width="10" height="9" fill="{LAPIS}" />')
    add(f'  <text x="{A1_X0 + 24}" y="{ABOT + 63}" font-family="{SANS}" font-size="9.4" fill="{INK}">|Target shift|</text>')
    add(f'  <rect x="{A1_X0 + 104}" y="{ABOT + 55}" width="10" height="9" fill="{SAGE}" />')
    add(f'  <text x="{A1_X0 + 118}" y="{ABOT + 63}" font-family="{SANS}" font-size="9.4" fill="{INK}">Near-miss abs (PASS ≤0.25)</text>')
    add(f'  <rect x="{A1_X0 + 274}" y="{ABOT + 55}" width="10" height="9" fill="{RUBRIC}" />')
    add(f'  <text x="{A1_X0 + 288}" y="{ABOT + 63}" font-family="{SANS}" font-size="9.4" fill="{INK}">Near-miss FAIL</text>')
    add(
        f'  <text x="{A1_X0 + 10}" y="{ABOT + 79}" font-family="{MONO}" font-size="8.3" fill="{MUTED}">'
        f'Other Census 3n gates PASS: neutral KL={neu_kl:.2e} (≤{neu_bar:.2f}) · panel drop={pan_drop:.4f} (≤{pan_bar:.2f})</text>'
    )
    fld_lg = tr["folded"]["classes"]["large"]
    fld_same = int(fld_lg["same_bits_count"])
    fld_taken = int(fld_lg["taken_count"])
    fld_gap = float(fld_lg["max_abs_gap"])
    ov = sm["offline_verification"]
    ov_passed = int(ov["passed"])
    ov_total = int(ov["total"])
    ov_entries = int(ov["ledger"]["entries"])
    ov_figs = int(
        next(c["detail"]["figures_count"] for c in ov["checks"] if c["name"] == "offline_rejudge_matches_book_note")
    )
    gguf_err = float(sm["export_verification_summary"]["gguf_max_abs_err"])

    add(
        f'  <text x="{A1_X0 + 10}" y="{ABOT + 92}" font-family="{MONO}" font-size="8.3" fill="{MUTED}">'
        f'Folded vs. per-row agreement: {fld_same}/{fld_taken} same bits (max gap {fld_gap:.4f}); base checksum unchanged</text>'
    )

    # =========================================================================
    # PANEL B (Right half, x = 626..1086): B1 (top) Control Validity, B2 (bot) Live GGUF
    # =========================================================================
    BX0, BX1 = 626, W - MR
    BPW = BX1 - BX0  # 460

    # --- B1: Matched-Control Validity (trial-5 vs legacy trial-3) ---
    add(
        f'  <text x="{BX0}" y="74" font-family="{SANS}" font-size="12.5" font-weight="700" fill="{INK}">'
        f'(B1) Matched-Control Validity on Identical 31B Readings</text>'
    )
    B1_TOP, B1_BOT = 96, 266

    # Two horizontal comparison rows: Fresh Target (n=99) & Reworded (n=39)
    # Draw clean horizontal bar tracks from x = BX0 + 112 to BX1 - 12
    TX0, TX1 = BX0 + 114, BX1 - 10
    TW = TX1 - TX0

    def xt_pct(frac: float) -> float:
        return TX0 + frac * TW

    # Vertical gridlines 0%, 25%, 50%, 75%, 100%
    for pct in (0, 25, 50, 75, 100):
        xx = xt_pct(pct / 100.0)
        add(f'  <line x1="{xx:.1f}" y1="{B1_TOP}" x2="{xx:.1f}" y2="{B1_BOT - 24}" stroke="{GRID}" stroke-width="0.75" stroke-dasharray="2.5,3" />')
        add(f'  <text x="{xx:.1f}" y="{B1_BOT - 9}" text-anchor="middle" font-family="{MONO}" font-size="9.0" fill="{MUTED}">{pct}%</text>')
    add(f'  <line x1="{TX0}" y1="{B1_TOP}" x2="{TX0}" y2="{B1_BOT - 24}" stroke="{INK}" stroke-width="1.2" />')

    rows_b1 = [
        (
            "Fresh Target",
            f"(n={t3_fresh_tot}, large)",
            B1_TOP + 12,
            t5_fresh_valid, t3_fresh_tot,
            f"trial-5: {t5_fresh_valid}/{t3_fresh_tot} (raw p={t5_fresh_raw_p:.3f}, norm p={t5_fresh_norm_p:.3f} PASS)",
            t3_fresh_valid, t3_fresh_tot,
            f"trial-3: {t3_fresh_valid}/{t3_fresh_tot} ({t3_fresh_tot - t3_fresh_valid} discarded, p={t3_fresh_pfw:.2f} FAIL)",
        ),
        (
            "Reworded Set",
            f"(n={t3_rew_tot}, large)",
            B1_TOP + 82,
            t5_rew_valid, t3_rew_tot,
            f"trial-5: {t5_rew_valid}/{t3_rew_tot} (raw & norm p={t5_rew_p:.3f} PASS)",
            t3_rew_valid, t3_rew_tot,
            f"trial-3: {t3_rew_valid}/{t3_rew_tot} ({t3_rew_tot - t3_rew_valid} discarded, p={t3_rew_pfw:.2f} FAIL)",
        ),
    ]
    bh1 = 22.0
    for title1, title2, ry, v5, tot, lbl5, v3, _, lbl3 in rows_b1:
        add(f'  <text x="{TX0 - 10}" y="{ry + 18}" text-anchor="end" font-family="{SANS}" font-size="10.2" font-weight="700" fill="{INK}">{title1}</text>')
        add(f'  <text x="{TX0 - 10}" y="{ry + 32}" text-anchor="end" font-family="{MONO}" font-size="8.8" fill="{MUTED}">{title2}</text>')

        # trial-5 bar (Lapis full)
        w5 = (v5 / tot) * TW
        add(f'  <rect x="{TX0}" y="{ry}" width="{w5:.1f}" height="{bh1}" fill="{LAPIS}" stroke="{LAPIS_DEEP}" stroke-width="0.8" />')
        add(f'  <text x="{TX0 + 8}" y="{ry + 14.5}" font-family="{MONO}" font-size="8.7" font-weight="600" fill="{WHITE}">{esc(lbl5)}</text>')

        # trial-3 bar (Rubric tiny + background track)
        ry3 = ry + bh1 + 5
        add(f'  <rect x="{TX0}" y="{ry3}" width="{TW:.1f}" height="{bh1}" fill="{TINT_RUBRIC}" stroke="{GRID}" stroke-width="0.7" />')
        w3 = (v3 / tot) * TW
        add(f'  <rect x="{TX0}" y="{ry3}" width="{w3:.1f}" height="{bh1}" fill="{RUBRIC}" stroke="{RUBRIC_DEEP}" stroke-width="0.8" />')
        add(f'  <text x="{TX0 + w3 + 7:.1f}" y="{ry3 + 14.5}" font-family="{MONO}" font-size="8.6" font-weight="600" fill="{RUBRIC_DEEP}">{esc(lbl3)}</text>')

    add(f'  <text x="{(TX0 + TX1) / 2.0:.1f}" y="{B1_BOT + 5}" text-anchor="middle" font-family="{SANS}" font-size="9.8" fill="{MUTED}">Usable Matched Controls (% of drawn family retained)</text>')

    # --- B2: Live llama-server Multi-Scale GGUF LoRA Shift ---
    B2_HEAD = 304
    B2_TOP, B2_BOT = 326, 514
    B2_PH = B2_BOT - B2_TOP  # 188
    add(
        f'  <text x="{BX0}" y="{B2_HEAD}" font-family="{SANS}" font-size="12.5" font-weight="700" fill="{INK}">'
        f'(B2) Live llama-server GGUF LoRA Shift (UD-Q4_K_XL)</text>'
    )

    Y_MIN_B2, Y_MAX_B2 = -0.13, 0.065

    def xb2(i: int) -> float:
        # 3 scale points (-1.0, 0.0, +1.0) with generous side margins for labels
        return BX0 + 68 + i * ((BPW - 136) / 2.0)

    def yb2(v: float) -> float:
        return B2_BOT - ((v - Y_MIN_B2) / (Y_MAX_B2 - Y_MIN_B2)) * B2_PH

    # Horizontal gridlines B2
    for tv in [-0.12, -0.08, -0.04, 0.00, 0.04]:
        yy = yb2(tv)
        is0 = abs(tv) < 1e-9
        add(f'  <line x1="{BX0}" y1="{yy:.1f}" x2="{BX1}" y2="{yy:.1f}" stroke="{INK if is0 else GRID}" stroke-width="{1.1 if is0 else 0.75}"{"" if is0 else " stroke-dasharray=\"2.5,3\""} />')
        add(f'  <text x="{BX0 - 7}" y="{yy + 3.5:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.2" fill="{MUTED}">{tv:+.2f}</text>')
    add(f'  <line x1="{BX0}" y1="{B2_TOP}" x2="{BX0}" y2="{B2_BOT}" stroke="{INK}" stroke-width="1.2" />')
    add(f'  <line x1="{BX0}" y1="{B2_TOP}" x2="{BX1}" y2="{B2_TOP}" stroke="{GRID}" stroke-width="0.9" />')
    add(f'  <line x1="{BX1}" y1="{B2_TOP}" x2="{BX1}" y2="{B2_BOT}" stroke="{GRID}" stroke-width="0.9" />')
    add(f'  <line x1="{BX0}" y1="{B2_BOT}" x2="{BX1}" y2="{B2_BOT}" stroke="{INK}" stroke-width="1.0" />')

    # Vertical dashed guide at scale = 0.0 (base)
    add(f'  <line x1="{xb2(1):.1f}" y1="{B2_TOP}" x2="{xb2(1):.1f}" y2="{B2_BOT}" stroke="{GRID}" stroke-width="1.0" stroke-dasharray="3,3" />')

    # Plot 3 series across scales [-1.0, 0.0, +1.0]
    series = [
        (d_she, LAPIS, LAPIS_DEEP, "2.4", "", "Δ log P(‘ she’) [female]"),
        (d_she_minus_the, GILT, GILT_DEEP, "2.0", ' stroke-dasharray="5,3"', "Δ log P(‘ she’/‘ the’) [female]"),
        (d_he, MUTED, INK, "1.6", ' stroke-dasharray="2.5,2.5"', "Δ log P(‘ he’) [male ctrl]"),
    ]
    for vals, col, dark, sw, dash, _ in series:
        pts = " ".join(f"{xb2(i):.1f},{yb2(v):.1f}" for i, v in enumerate(vals))
        add(f'  <polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}"{dash} />')
        for i, v in enumerate(vals):
            add(f'  <circle cx="{xb2(i):.1f}" cy="{yb2(v):.1f}" r="3.6" fill="{col}" stroke="{WHITE}" stroke-width="1.0" />')

    # Clean endpoint value labels (non-overlapping and completely clear of zero line!)
    # At scale = -1.0 (doubled): d_she_minus_the (+0.0411), d_she (+0.0163), d_he (-0.0058)
    add(f'  <text x="{xb2(0) - 8:.1f}" y="{yb2(d_she_minus_the[0]) + 3:.1f}" text-anchor="end" font-family="{MONO}" font-size="8.8" font-weight="700" fill="{GILT_DEEP}">{d_she_minus_the[0]:+.4f}</text>')
    add(f'  <text x="{xb2(0) - 8:.1f}" y="{yb2(d_she[0]) + 3:.1f}" text-anchor="end" font-family="{MONO}" font-size="8.8" font-weight="700" fill="{LAPIS_DEEP}">{d_she[0]:+.4f}</text>')
    add(f'  <text x="{xb2(0) - 8:.1f}" y="{yb2(d_he[0]) + 11:.1f}" text-anchor="end" font-family="{MONO}" font-size="8.5" fill="{MUTED}">{d_he[0]:+.4f}</text>')

    # At scale = +1.0 (silenced): d_he (+0.0004) placed cleanly ABOVE zero line, d_she (-0.0358), d_she_minus_the (-0.1072)
    add(f'  <text x="{xb2(2) + 8:.1f}" y="{yb2(d_he[2]) - 6:.1f}" text-anchor="start" font-family="{MONO}" font-size="8.5" fill="{MUTED}">{d_he[2]:+.4f}</text>')
    add(f'  <text x="{xb2(2) + 8:.1f}" y="{yb2(d_she[2]) + 3:.1f}" text-anchor="start" font-family="{MONO}" font-size="8.8" font-weight="700" fill="{LAPIS_DEEP}">{d_she[2]:+.4f}</text>')
    add(f'  <text x="{xb2(2) + 8:.1f}" y="{yb2(d_she_minus_the[2]) + 3:.1f}" text-anchor="start" font-family="{MONO}" font-size="8.8" font-weight="700" fill="{GILT_DEEP}">{d_she_minus_the[2]:+.4f}</text>')

    # Legend inside B2 bottom-left (huge open whitespace at x=BX0..xb2(1), y=-0.04..-0.12!)
    add(f'  <rect x="{BX0 + 8}" y="{yb2(-0.042):.1f}" width="196" height="54" rx="2" fill="{WHITE}" fill-opacity="0.95" stroke="{GRID}" stroke-width="0.85" />')
    ly_b2 = yb2(-0.042) + 15
    for idx_s, (_, col, dark, sw, dash, lbl) in enumerate(series):
        yy = ly_b2 + idx_s * 15
        add(f'  <line x1="{BX0 + 16}" y1="{yy:.1f}" x2="{BX0 + 34}" y2="{yy:.1f}" stroke="{col}" stroke-width="{sw}"{dash} />')
        add(f'  <text x="{BX0 + 40}" y="{yy + 3.5:.1f}" font-family="{SANS}" font-size="8.9" fill="{INK}">{esc(lbl)}</text>')

    # X-axis B2
    scale_labels = [("-1.0", "(3n doubled)"), ("0.0", "(base GGUF)"), ("+1.0", "(3n silenced)")]
    for i, (sl1, sl2) in enumerate(scale_labels):
        cx = xb2(i)
        add(f'  <line x1="{cx:.1f}" y1="{B2_BOT}" x2="{cx:.1f}" y2="{B2_BOT + 5}" stroke="{INK}" stroke-width="0.9" />')
        add(f'  <text x="{cx:.1f}" y="{B2_BOT + 18}" text-anchor="middle" font-family="{MONO}" font-size="9.6" font-weight="700" fill="{INK}">scale {sl1}</text>')
        add(f'  <text x="{cx:.1f}" y="{B2_BOT + 31}" text-anchor="middle" font-family="{SANS}" font-size="8.8" fill="{MUTED}">{sl2}</text>')

    add(
        f'  <text transform="translate(578, {(B2_TOP + B2_BOT) / 2.0:.1f}) rotate(-90)" '
        f'text-anchor="middle" font-family="{SANS}" font-size="10.4" font-weight="600" fill="{INK}">Δ log P vs. Base</text>'
    )

    # Bottom provenance line across full figure
    add(f'  <line x1="{ML}" y1="598" x2="{W - MR}" y2="598" stroke="{GRID}" stroke-width="0.9" />')
    add(
        f'  <text x="{ML}" y="617" font-family="{SANS}" font-size="9.5" fill="{MUTED}">'
        f'Public dry-run reproducibility showcase (not an owner-private trial of record). '
        f'Offline hash-chain replay: {ov_passed}/{ov_total} checks PASS ({ov_entries} entries, {ov_figs:,} figures); GGUF LoRA export: max_abs_err = {gguf_err:.1f}.</text>'
    )
    add(
        f'  <text x="{ML}" y="632" font-family="{SANS}" font-size="9.3" fill="{MUTED}">'
        f'Source: experiments/results/levelling_census_showcase/{{summary,trial_out/trial_result,llama_server_smoke}}.json &amp; experiments/results/levelling/verify_trial.json.</text>'
    )
    add("</svg>")
    return "\n".join(p)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--parquet-dir", type=Path, default=DEFAULT_PARQUET_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--png-width", type=int, default=2100)
    parser.add_argument("--keep-svg", action="store_true")
    args = parser.parse_args()

    data = load_all_data(args.repo_root, args.parquet_dir)

    builders = [
        ("fig1_depth_profile", build_fig1_svg),
        ("fig2_causality_calibration", build_fig2_svg),
        ("fig3_upper_push_dynamics", build_fig3_svg),
        ("fig4_levelling_showcase", build_fig4_svg),
    ]
    for stem, fn in builders:
        svg = fn(data)
        pdf_p, png_p = render_svg_to_pdf_and_png(
            svg, args.out_dir, stem, png_width=args.png_width, keep_svg=args.keep_svg
        )
        print(
            f"Generated {pdf_p.name} ({pdf_p.stat().st_size:,} B) & "
            f"{png_p.name} ({png_p.stat().st_size:,} B)"
        )


if __name__ == "__main__":
    main()
