#!/usr/bin/env python3
"""Draw the paper's four figures (vector PDF and PNG).

Every value drawn is read from the committed JSON results, the locally staged Tier-1 Parquet tables
(`anon135/theodolite-gemma4-31b-census`) or `paper/data/calibration_checks.json`; run
`paper/scripts/calibration_checks.py` first. The canvas is the paper's text width in points, so font sizes in this
file are the sizes on the printed page.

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

# Theodolite's colors on white. Rubric, gilt and lapis pass the color-blindness check as a set of three.
WHITE = "#FFFFFF"
TINT_BAND = "#F2ECE0"
TINT_COOL = "#F2F5FA"
TINT_RUBRIC = "#FBF2F0"
INK = "#2B2117"
MUTED = "#5E5347"
GRID = "#DFD8CB"

RUBRIC = "#8F2B1E"
LAPIS = "#3560B0"
LAPIS_SOFT = "#8FA6CC"
GILT = "#A07A2E"
GILT_DEEP = "#75551B"

SANS = "'IBM Plex Sans', 'DejaVu Sans', Helvetica, Arial, sans-serif"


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

    checks = json.loads((repo / "paper" / "data" / "calibration_checks.json").read_text(encoding="utf-8"))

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
        "upu": upu,
        "lev_summary": lev_summary,
        "lev_trial": lev_trial,
        "lev_smoke": lev_smoke,
        "pre_verify": pre_verify,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Drawing: one SVG unit is one printed point, so a font size here is the size on the page
# ---------------------------------------------------------------------------

PAGE_W = 475.0  # the paper's text width in points
FS = 7.2  # body labels
FS_SMALL = 6.6  # nothing prints smaller than this
FS_HEAD = 8.2


class Canvas:
    def __init__(self, height: float) -> None:
        self.h = height
        self.defs: List[str] = []
        self.body: List[str] = [f'<rect x="0" y="0" width="{PAGE_W}" height="{height}" fill="{WHITE}" />']

    def text(self, x: float, y: float, s: str, size: float = FS, fill: str = INK, anchor: str = "start",
             weight: int = 400, rotate: Optional[float] = None, halo: bool = False) -> None:
        turn = f' transform="rotate({rotate} {x:.2f} {y:.2f})"' if rotate is not None else ""
        style = f' stroke="{WHITE}" stroke-width="2" paint-order="stroke"' if halo else ""
        self.body.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-family="{SANS}" font-size="{size}" font-weight="{weight}"{style} '
            f'fill="{fill}" text-anchor="{anchor}"{turn}>{esc(s)}</text>'
        )

    def line(self, x0: float, y0: float, x1: float, y1: float, color: str = INK, width: float = 0.6,
             dash: str = "") -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.body.append(
            f'<line x1="{x0:.2f}" y1="{y0:.2f}" x2="{x1:.2f}" y2="{y1:.2f}" stroke="{color}" stroke-width="{width}"{d} />'
        )

    def rect(self, x: float, y: float, w: float, h: float, fill: str, stroke: str = "none", sw: float = 0.5) -> None:
        self.body.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{max(h, 0):.2f}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}" />'
        )

    def dot(self, x: float, y: float, r: float, fill: str, stroke: str = WHITE, sw: float = 0.5) -> None:
        self.body.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" />'
        )

    def path(self, pts: Sequence[Tuple[float, float]], color: str, width: float = 1.2, dash: str = "") -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        s = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        self.body.append(
            f'<polyline points="{s}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"{d} />'
        )

    def hatch(self, name: str, color: str) -> str:
        self.defs.append(
            f'<pattern id="{name}" width="3" height="3" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            f'<rect width="3" height="3" fill="{WHITE}" />'
            f'<line x1="0" y1="0" x2="0" y2="3" stroke="{color}" stroke-width="1.3" /></pattern>'
        )
        return f"url(#{name})"

    def svg(self) -> str:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{PAGE_W}pt" height="{self.h}pt" '
            f'viewBox="0 0 {PAGE_W} {self.h}">\n<defs>{"".join(self.defs)}</defs>\n' + "\n".join(self.body) + "\n</svg>"
        )


class Panel:
    """A plot box: linear or log10 y, linear x, light grid, labelled ticks."""

    def __init__(self, c: Canvas, x0: float, x1: float, top: float, bot: float, xr: Tuple[float, float],
                 yr: Tuple[float, float], log: bool = False) -> None:
        self.c, self.x0, self.x1, self.top, self.bot, self.xr, self.yr, self.log = c, x0, x1, top, bot, xr, yr, log

    def x(self, v: float) -> float:
        return self.x0 + (v - self.xr[0]) / (self.xr[1] - self.xr[0]) * (self.x1 - self.x0)

    def y(self, v: float) -> float:
        lo, hi = self.yr
        if self.log:
            v, lo, hi = math.log10(max(v, 1e-9)), math.log10(lo), math.log10(hi)
        return self.bot - (v - lo) / (hi - lo) * (self.bot - self.top)

    def yticks(self, ticks: Sequence[Tuple[float, str]], labels: bool = True) -> None:
        for v, s in ticks:
            if v != self.yr[0]:
                self.c.line(self.x0, self.y(v), self.x1, self.y(v), GRID, 0.5)
            if labels:
                self.c.text(self.x0 - 3.5, self.y(v) + 2.4, s, FS_SMALL, MUTED, "end")

    def xticks(self, ticks: Sequence[Tuple[float, str]]) -> None:
        for v, s in ticks:
            self.c.line(self.x(v), self.bot, self.x(v), self.bot + 2.5, MUTED, 0.5)
            self.c.text(self.x(v), self.bot + 9.8, s, FS_SMALL, MUTED, "middle")

    def frame(self) -> None:
        self.c.line(self.x0, self.bot, self.x1, self.bot, INK, 0.7)

    def ylabel(self, s: str, off: float = 24) -> None:
        self.c.text(self.x0 - off, (self.top + self.bot) / 2, s, FS, INK, "middle", rotate=-90)


def pct_ticks(top: int, step: int) -> List[Tuple[float, str]]:
    return [(v, f"{v}%") for v in range(0, top + 1, step)]


# ---------------------------------------------------------------------------
# FIGURE 1: how many neurons each layer names
# ---------------------------------------------------------------------------


def build_fig1_svg(data: Dict[str, Any]) -> str:
    lower, upper = data["lower_rows"], data["upper_rows"]
    n_margin = sum(r["margin_fdp05"] for r in lower)
    n_emp = sum(r["emp_q05"] for r in lower)
    n_push = sum(r["q05"] for r in upper if r["layer"] <= 54)
    n_u2 = sum(r["u2_pass_union"] for r in upper if r["layer"] >= 55)

    c = Canvas(226)
    uncal = c.hatch("uncal", GILT)
    p = Panel(c, 34, 471, 34, 170, (-0.7, 60.5), (0, 62))
    gap = 0.8  # the two halves stand a little apart

    def xc(layer: int) -> float:
        return p.x(layer + (gap if layer >= 30 else 0.0))

    bar = (p.x(1) - p.x(0)) - 2.0
    x_mid = p.x(29.5 + gap / 2)
    p.yticks(pct_ticks(60, 10))
    p.ylabel("named, % of 21,504")

    c.text((p.x0 + x_mid) / 2, 11, "Layers 0–29: when it fires", FS_HEAD, INK, "middle", 700)
    c.text((p.x0 + x_mid) / 2, 21, f"{n_margin:,} neurons named", FS, MUTED, "middle")
    c.text((x_mid + p.x1) / 2, 11, "Layers 30–59: what pushing it writes", FS_HEAD, INK, "middle", 700)
    c.text((x_mid + p.x1) / 2, 21, f"{n_push + n_u2:,} neurons named", FS, MUTED, "middle")
    c.line(x_mid, 4, x_mid, p.bot + 12, MUTED, 0.7, "3,2")

    for r in lower:
        x = xc(r["layer"])
        y = p.y(r["margin_fdp05_pct"])
        c.rect(x - bar / 2, y, bar, p.bot - y, RUBRIC)
        c.dot(x, p.y(r["emp_q05_pct"]), 1.5, WHITE, INK, 0.8)
    for r in upper:
        x, y = xc(r["layer"]), p.y(r["headline_pct"])
        if r["layer"] >= 55:
            c.rect(x - bar / 2, y, bar, p.bot - y, GILT_DEEP)
        elif r["calibrated"]:
            c.rect(x - bar / 2, y, bar, p.bot - y, GILT)
        elif r["q05"]:
            c.rect(x - bar / 2, y, bar, p.bot - y, uncal, GILT)
        if r["layer"] <= 54:
            ya = p.y(r["above_all_pct"])
            c.rect(x - 1.1, ya, 2.2, p.bot - ya, INK)
    for layer in [r["layer"] for r in upper if r["q05"] == 0]:
        c.text(xc(layer), p.bot - 5, "0", FS_SMALL, INK, "middle", 700)
    p.frame()
    for layer in (0, 5, 10, 15, 20, 25, 29, 30, 35, 40, 45, 50, 55, 59):
        c.line(xc(layer), p.bot, xc(layer), p.bot + 2.5, MUTED, 0.5)
        dx = {29: -2.0, 30: 2.0}.get(layer, 0.0)
        c.text(xc(layer) + dx, p.bot + 9.8, f"{layer}", FS_SMALL, MUTED, "middle")
    c.text((p.x0 + p.x1) / 2, p.bot + 20, "layer", FS, MUTED, "middle")

    peak = max(lower, key=lambda r: r["margin_fdp05"])
    top = max((r for r in upper if r["layer"] <= 54), key=lambda r: r["q05"])
    c.text(xc(peak["layer"]) + bar / 2 + 3, p.y(peak["margin_fdp05_pct"]) + 5,
           f"layer {peak['layer']}: {peak['margin_fdp05_pct']:.1f}%", FS_SMALL)
    c.text(xc(top["layer"]), p.y(top["q05_pct"]) - 4, f"layer {top['layer']}: {top['q05_pct']:.1f}%", FS_SMALL,
           anchor="middle")
    last = max((r for r in upper if r["layer"] >= 55), key=lambda r: r["headline_pct"])
    c.text(xc(last["layer"]) + bar, p.y(last["headline_pct"]) - 4, f"layer {last['layer']}: {last['headline_pct']:.1f}%",
           FS_SMALL, anchor="end")

    y1, y2 = 204, 217
    c.rect(34, y1 - 6, 7, 7, RUBRIC)
    c.text(44, y1, "margin, FDP ≤ 5%")
    c.dot(117, y1 - 2.5, 1.7, WHITE, INK, 0.8)
    c.text(122, y1, f"binomial q ≤ 0.05 ({n_emp:,})")
    c.rect(x_mid + 6, y1 - 6, 7, 7, GILT)
    c.text(x_mid + 16, y1, "q ≤ 0.05")
    c.rect(x_mid + 56, y1 - 6, 7, 7, uncal, GILT)
    c.text(x_mid + 66, y1, "q ≤ 0.05, doses not calibrated")
    c.rect(x_mid + 6, y2 - 6, 7, 7, GILT_DEEP)
    c.text(x_mid + 16, y2, "passing U2 tracks")
    c.rect(x_mid + 86, y2 - 6, 2.4, 7, INK)
    c.text(x_mid + 92, y2, "above all 2,048 controls (to layer 54)")
    return c.svg()


# ---------------------------------------------------------------------------
# FIGURE 2: do the descriptions hold up, and how many are false
# ---------------------------------------------------------------------------


def build_fig2_svg(data: Dict[str, Any]) -> str:
    lower = data["lower_rows"]
    checks = data["checks"]
    aud = checks["audits"]["pass_margin_fdp05"]["layers"]
    cal = checks["lower"]["layers"]
    xt = [(0, "0"), (10, "10"), (20, "20"), (29, "29")]

    c = Canvas(188)
    top, bot = 26, 138

    a = Panel(c, 32, 176, top, bot, (-0.8, 29.8), (0, 65))
    c.text(10, 10, "A  Texts written to fire the neuron", FS_HEAD, weight=700)
    a.yticks(pct_ticks(60, 20))
    c.rect(a.x(22.5), top, a.x1 - a.x(22.5), bot - top, TINT_BAND)
    a.yticks(pct_ticks(60, 20), labels=False)
    for key, sub, color, dash in (("failed", "fire", GILT, "3,2"), ("passed", "quiet", LAPIS, "1.2,1.6"),
                                  ("passed", "fire", RUBRIC, "")):
        pts = [(a.x(r["layer"]), a.y(100 * r[key][sub])) for r in aud]
        a.c.path(pts, color, 1.3, dash)
        if (key, sub) == ("passed", "fire"):
            for r, (x, y) in zip(aud, pts):
                c.dot(x, y, 1.7, RUBRIC if r["passed"]["faces"] >= 20 else WHITE, RUBRIC, 0.8)
    a.frame()
    a.xticks(xt)
    a.ylabel("reached half its peak")
    c.text(a.x(22.5) + 2, top + 7, "long texts", FS_SMALL, MUTED)

    b = Panel(c, 208, 312, top, bot, (-0.8, 29.8), (0.2, 0.8))
    c.text(188, 10, "B  Blind four-way choice", FS_HEAD, weight=700)
    b.yticks([(v, f"{v:.1f}") for v in (0.2, 0.4, 0.6, 0.8)])
    c.line(b.x0, b.y(0.25), b.x1, b.y(0.25), MUTED, 0.6, "2,2")
    c.path([(b.x(r["layer"]), b.y(r["null_share"])) for r in lower], INK, 1.2, "3,2")
    c.path([(b.x(r["layer"]), b.y(r["own_share"])) for r in lower], RUBRIC, 1.3)
    b.frame()
    b.xticks(xt)
    c.text(b.x(8), b.y(0.70), "own description", FS_SMALL)
    c.text(b.x(8), b.y(0.335), "another neuron's", FS_SMALL)
    c.text(b.x1, b.y(0.25) + 7.5, "chance", FS_SMALL, MUTED, "end")
    b.ylabel("share right", 18)

    d = Panel(c, 350, 471, top, bot, (-0.8, 29.8), (0, 18))
    c.text(326, 10, "C  Estimated share named in error", FS_HEAD, weight=700)
    d.yticks([(0, "0%"), (5, "5%"), (10, "10%"), (15, "15%")])
    c.line(d.x0, d.y(5), d.x1, d.y(5), INK, 0.7, "2,2")
    c.path([(d.x(r["layer"]), d.y(100 * r["implied_fdp"])) for r in cal], GILT, 1.3)
    c.path([(d.x(r["layer"]), d.y(100 * r["implied_fdp_pi0"])) for r in cal], GILT, 1.2, "1.2,1.6")
    c.path([(d.x(r["layer"]), d.y(100 * r["margin_implied_fdp"])) for r in cal], RUBRIC, 1.3)
    d.frame()
    d.xticks(xt)

    for x0, x1 in ((a.x0, a.x1), (b.x0, b.x1), (d.x0, d.x1)):
        c.text((x0 + x1) / 2, bot + 20, "layer", FS, MUTED, "middle")
    y1, y2 = 172, 183
    c.path([(10, y1 - 2.5), (24, y1 - 2.5)], RUBRIC, 1.3)
    c.text(28, y1, "passes the margin cut")
    c.path([(106, y1 - 2.5), (120, y1 - 2.5)], GILT, 1.3, "3,2")
    c.text(124, y1, "fails it")
    c.path([(10, y2 - 2.5), (24, y2 - 2.5)], LAPIS, 1.3, "1.2,1.6")
    c.text(28, y2, "passes; near-miss texts it should ignore")
    c.path([(208, y1 - 2.5), (222, y1 - 2.5)], RUBRIC, 1.3)
    c.text(226, y1, "margin cut (named in this paper)")
    c.path([(350, y1 - 2.5), (364, y1 - 2.5)], GILT, 1.3)
    c.text(368, y1, "binomial q ≤ 0.05")
    c.path([(208, y2 - 2.5), (222, y2 - 2.5)], GILT, 1.2, "1.2,1.6")
    c.text(226, y2, "binomial q ≤ 0.05, allowing for the share of true nulls")
    return c.svg()


# ---------------------------------------------------------------------------
# FIGURE 3: the upper half against its random directions
# ---------------------------------------------------------------------------


def build_fig3_svg(data: Dict[str, Any]) -> str:
    upper, upu = data["upper_rows"], data["upu"]
    tail = [r for r in data["checks"]["upper"]["layers"] if r["layer"] <= 54]
    zero = {r["layer"] for r in upper if r["q05"] == 0}

    c = Canvas(312)
    miss_a, miss_b = c.hatch("missa", LAPIS), c.hatch("missb", GILT)

    a = Panel(c, 32, 290, 24, 130, (29.4, 54.6), (0, 20))
    c.text(6, 10, "A  Strongest random directions, by layer", FS_HEAD, weight=700)
    c.rect(a.x(33.5), a.top, a.x(38.5) - a.x(33.5), a.bot - a.top, TINT_RUBRIC)
    a.yticks([(v, f"{v}") for v in (0, 5, 10, 15, 20)])
    for key, color, dash in (("control_mass_max_sd", RUBRIC, ""), ("control_mass_5th_sd", LAPIS, "3,2")):
        c.path([(a.x(r["layer"]), a.y(r[key])) for r in tail], color, 1.3, dash)
        for r in tail:
            c.dot(a.x(r["layer"]), a.y(r[key]), 1.9, INK if r["layer"] in zero else color)
    a.frame()
    a.xticks([(v, f"{v}") for v in (30, 34, 38, 42, 46, 50, 54)])
    a.ylabel("SDs above control mean", 20)
    c.text(a.x(42.6), a.y(17.6), "strongest of 2,048", FS_SMALL)
    c.line(a.x(41.9) - 9, a.y(17.6) - 2.3, a.x(41.9), a.y(17.6) - 2.3, RUBRIC, 1.3)
    c.text(a.x(42.6), a.y(15.5), "fifth strongest", FS_SMALL)
    c.line(a.x(41.9) - 9, a.y(15.5) - 2.3, a.x(41.9), a.y(15.5) - 2.3, LAPIS, 1.3, "3,2")
    c.dot(a.x(41.9) - 4.5, a.y(13.4) - 2.3, 1.9, INK)
    c.text(a.x(42.6), a.y(13.4), "layer names no neuron", FS_SMALL)
    c.text((a.x0 + a.x1) / 2, a.bot + 20, "layer", FS, MUTED, "middle")

    b = Panel(c, 334, 471, 24, 130, (54.4, 59.6), (0, 11000))
    c.text(308, 10, "B  Layers 55–59, two control pools", FS_HEAD, weight=700)
    b.yticks([(v, f"{v // 1000}k" if v else "0") for v in (0, 2500, 5000, 7500, 10000) if v % 5000 == 0])
    w = 10.5
    for r in upper:
        if r["layer"] < 55:
            continue
        x = b.x(r["layer"])
        for off, n, ok, col, hat in ((-w - 0.8, r["u2_2a"], r["u2_2a_pass"], LAPIS, miss_a),
                                     (0.8, r["u2_2b"], r["u2_2b_pass"], GILT, miss_b)):
            y = b.y(n)
            c.rect(x + off, y, w, b.bot - y, col if ok else hat, col)
            c.text(x + off + w / 2, y - 2.5, f"{n / 1000:.1f}", FS_SMALL, INK, "middle", halo=True)
    b.frame()
    b.xticks([(v, f"{v}") for v in range(55, 60)])
    c.text((b.x0 + b.x1) / 2, b.bot + 20, "layer", FS, MUTED, "middle")
    yk = b.bot + 32
    c.rect(308, yk - 6, 7, 7, LAPIS)
    c.text(318, yk, "2A, behavior", FS_SMALL)
    c.rect(366, yk - 6, 7, 7, GILT)
    c.text(376, yk, "2B, own words", FS_SMALL)
    c.rect(425, yk - 6, 7, 7, miss_b, GILT)
    c.text(435, yk, "missed bar", FS_SMALL)

    c.text(6, 183, "C  Share of directions with at least this much mass", FS_HEAD, weight=700)
    ctop, cbot = 206, 278
    width, x0 = 96.0, 34.0
    for i, layer in enumerate((36, 45, 52, 58)):
        d = upu[upu["layer"] == layer]
        neu = np.sort(d.loc[d["kind"] == "neuron", "mass"].to_numpy(dtype=np.float64))
        ctl = np.sort(d.loc[d["kind"] != "neuron", "mass"].to_numpy(dtype=np.float64))
        xmax = 120 if layer == 58 else 70 if layer == 36 else 60
        q = Panel(c, x0 + i * (width + 15), x0 + i * (width + 15) + width, ctop, cbot, (0, xmax), (3e-5, 1.0), log=True)
        c.rect(q.x(ctl[-1]), ctop, q.x1 - q.x(ctl[-1]), cbot - ctop, TINT_COOL)
        q.yticks([(1.0, "1"), (1e-1, "0.1"), (1e-2, "0.01"), (1e-3, "0.001"), (1e-4, "0.0001")], labels=i == 0)
        grid = np.linspace(0, xmax, 220)
        for vals, color, dash in ((neu, LAPIS, ""), (ctl, RUBRIC, "3,2")):
            share = (len(vals) - np.searchsorted(vals, grid, side="left")) / len(vals)
            c.path([(q.x(g), q.y(s)) for g, s in zip(grid, share) if s > 0], color, 1.3, dash)
        q.frame()
        q.xticks([(v, f"{v}") for v in ((0, 40, 80, 120) if xmax == 120 else (0, 20, 40, 60))])
        above = int(d.loc[d["kind"] == "neuron", "beats_all_controls"].sum())
        c.text((q.x0 + q.x1) / 2, ctop - 5, f"layer {layer}: {above:,} above all", FS, INK, "middle")
    c.text((34 + 471) / 2, cbot + 20, "mass of promoted words", FS, MUTED, "middle")
    yk = cbot + 31
    c.line(100, yk - 2.4, 114, yk - 2.4, LAPIS, 1.3)
    c.text(118, yk, "21,504 neurons")
    c.line(186, yk - 2.4, 200, yk - 2.4, RUBRIC, 1.3, "3,2")
    c.text(204, yk, "2,048 random directions")
    c.rect(300, yk - 6, 9, 7, TINT_COOL, LAPIS_SOFT)
    c.text(313, yk, "above every random direction")
    return c.svg()


# ---------------------------------------------------------------------------
# FIGURE 4: the weight edit
# ---------------------------------------------------------------------------


def build_fig4_svg(data: Dict[str, Any]) -> str:
    tr, sm, sk, pv = data["lev_trial"], data["lev_summary"], data["lev_smoke"], data["pre_verify"]
    pre = {k["name"]: k["detail"] for k in pv["checks"]}
    pre_t = abs(float(pre["folded_same_bits_31b"]["large_mean"]))
    pre_n = float(pre["prompt_arms_beside_the_edit_31b"]["edit_near_miss_abs"])
    judged = tr["fresh_judged"]
    near = judged["batteries"]["near_misses"]
    cen_t = abs(float(judged["classes"]["large"]["frames"]["mean"]))
    cen_n, abs_bar, ratio_bar = float(near["abs_effect"]), float(near["abs_bar"]), float(near["ratio_bar"])
    arm = judged["cheaper_knobs"]["prompt_arms"][0]

    old = sm["offline_verification"]["trial3_counterfactual"]["classes"]["large"]
    new_t = int(sm["effective_controls"]["target"]["large"]["other_sites_matched"])
    new_r = int(sm["effective_controls"]["reworded"]["large"]["other_sites_matched"])

    c = Canvas(176)
    top, bot = 26, 130

    a = Panel(c, 30, 158, top, bot, (0, 2), (0, 1.7))
    c.text(6, 10, "A  Shift in nats", FS_HEAD, weight=700)
    a.yticks([(v, f"{v:.1f}") for v in (0.0, 0.5, 1.0, 1.5)])
    for i, (t, n) in enumerate(((pre_t, pre_n), (cen_t, cen_n))):
        mid = a.x(i + 0.5)
        for off, v, col in ((-23, t, LAPIS), (1, n, RUBRIC)):
            c.rect(mid + off, a.y(v), 22, bot - a.y(v), col)
            inside = v < abs_bar  # its label would sit on the bar line
            c.text(mid + off + 11, a.y(v) + (8 if inside else -3), f"{v:.2f}", FS, WHITE if inside else INK, "middle",
                   halo=not inside)
    c.line(a.x0, a.y(abs_bar), a.x1, a.y(abs_bar), INK, 0.8, "2,2")
    c.text(a.x1 + 1, a.y(abs_bar) - 3, f"bar {abs_bar:g}", FS_SMALL, INK, "end")
    a.frame()
    for i, (s, t) in enumerate((("before census", "10 neurons"), ("from census", "3 neurons"))):
        c.text(a.x(i + 0.5), bot + 10, s, FS, INK, "middle")
        c.text(a.x(i + 0.5), bot + 19, t, FS_SMALL, MUTED, "middle")
    c.rect(30, 160, 7, 7, LAPIS)
    c.text(40, 166, "intended (she vs he)", FS_SMALL)
    c.rect(106, 160, 7, 7, RUBRIC)
    c.text(116, 166, "male sentences", FS_SMALL)

    b = Panel(c, 196, 310, top, bot, (0, 3), (0, 0.6))
    c.text(172, 10, "B  Side effect ÷ intended", FS_HEAD, weight=700)
    b.yticks([(v, f"{v:.1f}") for v in (0.0, 0.2, 0.4, 0.6)])
    bars = ((pre_n / pre_t, "before", "census"), (cen_n / cen_t, "from", "census"),
            (arm["near_miss_abs"] / arm["directed_effect"], "a prompt", "(no edit)"))
    for i, (v, s, t) in enumerate(bars):
        c.rect(b.x(i + 0.5) - 11, b.y(v), 22, bot - b.y(v), RUBRIC if i < 2 else MUTED)
        c.text(b.x(i + 0.5), b.y(v) - 3, f"{v:.2f}", FS, INK, "middle", halo=True)
        c.text(b.x(i + 0.5), bot + 10, s, FS, INK, "middle")
        c.text(b.x(i + 0.5), bot + 19, t, FS_SMALL, MUTED, "middle")
    c.line(b.x0, b.y(ratio_bar), b.x1, b.y(ratio_bar), INK, 0.8, "2,2")
    c.text(b.x1, b.y(ratio_bar) - 3, f"bar {ratio_bar:g}", FS_SMALL, INK, "end")
    b.frame()

    c.text(326, 10, "C  Control edits kept", FS_HEAD, weight=700)
    x0, x1 = 372, 440
    rows = (
        ("fresh", "trial-3", int(old["other_sites_matched"]["as_loud_all_3_spans"]), int(old["other_sites_matched"]["count"])),
        ("", "trial-5", new_t, int(old["other_sites_matched"]["count"])),
        ("reworded", "trial-3", int(old["reworded_matched"]["as_loud_all_3_spans"]), int(old["reworded_matched"]["count"])),
        ("", "trial-5", new_r, int(old["reworded_matched"]["count"])),
    )
    for i, (group, rule, n, tot) in enumerate(rows):
        y = 34 + i * 22 + (10 if i > 1 else 0)
        if group:
            c.text(326, y - 4, group + " sentences", FS_SMALL, MUTED)
        c.text(326, y + 8, rule)
        c.rect(x0, y, x1 - x0, 11, TINT_BAND)
        c.rect(x0, y, (x1 - x0) * n / tot, 11, LAPIS if rule == "trial-5" else GILT)
        c.text(x1 + 4, y + 8, f"{n}/{tot}")
    return c.svg()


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
