#!/usr/bin/env python3
"""Calibration figures quoted in the paper, recomputed from the Tier-1 Parquet release (CPU only).

Writes ``paper/data/calibration_checks.json``:

  lower   For each of L0-L29: how many deranged null descriptions pass at the p-value cut the census's own
          ``emp_q <= 0.05`` list ends at, and the share of that list this implies is false. Also the same for the
          ``margin_fdp05`` list and for the union of the two.
  audits  The counterfactual audits split by each gate, over all layers and by audit design.
  items   How many of the blind 4-choice items had same-token distractors, over all faces and the named ones.
  upper   How far out the strongest random directions of L30-L59 sit, in standard deviations of the controls'
          own ``mass``, and what L34-L36 would name with the five strongest set aside.

About ``null_q05_rate``. The whole-layer summaries carry a figure of that name, 0.05-2.93% (median 0.84%). It comes
from a Benjamini-Hochberg run over the null descriptions by themselves, against p0 = 0.25. The threshold such a run
settles on is far stricter than the one the census's list ends at, so the figure is not a false-discovery rate of that
list. ``null_pass_at_cut`` below is the share of null descriptions that clear the list's own cut, and ``implied_fdp``
is that share, times the faces tested, over the faces named (every tested face taken as possibly null, pi0 = 1).
``implied_fdp_pi0`` multiplies it by an estimate of the null share: the ratio of own to null faces with p > 0.5.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARQUET_DIR = Path(
    os.environ.get(
        "THEODOLITE_HF_CENSUS_DIR",
        "/home/eric/bin/ai/theodolite2/atlas_data/exports/hf_census/data",
    )
)
N_LAYER = 21504
MIN_ITEMS = 8
EPS = 1e-12


def table(parquet_dir: Path, name: str, columns: List[str]) -> pd.DataFrame:
    return pd.read_parquet(parquet_dir / name / "train-00000-of-00001.parquet", columns=columns)


def tail_table(p0: float, n_max: int = 64) -> Dict[int, np.ndarray]:
    """P(X >= k) for X ~ Binomial(n, p0), for every n up to n_max."""
    out = {}
    for n in range(1, n_max + 1):
        pmf = np.array([math.comb(n, k) * p0**k * (1 - p0) ** (n - k) for k in range(n + 1)])
        out[n] = np.minimum(1.0, pmf[::-1].cumsum()[::-1])
    return out


def bh(p: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    order = np.argsort(p, kind="stable")
    ok = np.nonzero(p[order] <= alpha * np.arange(1, len(p) + 1) / len(p))[0]
    sel = np.zeros(len(p), dtype=bool)
    if len(ok):
        sel[order[: ok.max() + 1]] = True
    return sel


def lower_half(own: pd.DataFrame, nul: pd.DataFrame) -> Dict[str, Any]:
    rows, false_named, false_adj, false_union = [], 0.0, 0.0, 0.0
    for layer in range(30):
        a = own[(own.layer == layer) & (own.n_items >= MIN_ITEMS)]
        every = nul[nul.layer == layer]
        b = every[every.n_items >= MIN_ITEMS]
        p0 = max(0.25, every.oth_right.sum() / every.n_items.sum())
        tail = tail_table(p0)
        p_own = np.array([tail[n][k] for n, k in zip(a.n_items, a.own_right)])
        p_nul = np.array([tail[n][k] for n, k in zip(b.n_items, b.oth_right)])
        named = bh(p_own)
        published = a.pass_emp_q05.to_numpy()
        if (named != published).any():
            raise SystemExit(f"L{layer}: this script's BH list is not the published pass_emp_q05 list")
        cut = p_own[named].max()
        passes = p_nul <= cut + EPS
        fdp = passes.mean() * len(a) / named.sum()
        pi0 = min(1.0, (p_own > 0.5).mean() / (p_nul > 0.5).mean())
        margin = a.pass_margin_fdp05.to_numpy()
        m_cut = float(a.own_margin[margin].min())
        m_pass = b.oth_margin.to_numpy() >= m_cut
        union = a.pass_named_union.to_numpy()
        u_fdp = (passes | m_pass).mean() * len(a) / union.sum()
        z = (b.oth_right - b.n_items * p0) / np.sqrt(b.n_items * p0 * (1 - p0))
        false_named += fdp * named.sum()
        false_adj += fdp * pi0 * named.sum()
        false_union += u_fdp * union.sum()
        rows.append(
            {
                "layer": layer,
                "tested": int(len(a)),
                "p0_emp": round(float(p0), 4),
                "emp_q05": int(named.sum()),
                "p_cut": float(f"{cut:.4g}"),
                "null_pass_at_cut": round(float(passes.mean()), 5),
                "implied_fdp": round(float(fdp), 6),
                "pi0_est": round(float(pi0), 3),
                "implied_fdp_pi0": round(float(fdp * pi0), 6),
                "margin_fdp05": int(margin.sum()),
                "margin_null_pass": round(float(m_pass.mean()), 5),
                "margin_implied_fdp": round(float(m_pass.mean() * len(a) / margin.sum()), 4),
                "acc_fdp05": int(a.pass_acc_fdp05.sum()),
                "union": int(union.sum()),
                "union_implied_fdp": round(float(u_fdp), 4),
                "null_variance_over_binomial": round(float(z.var()), 3),
            }
        )
    d = pd.DataFrame(rows)
    q, m, u = int(d.emp_q05.sum()), int(d.margin_fdp05.sum()), int(d.union.sum())
    return {
        "layers": rows,
        "totals": {
            "emp_q05": q,
            "margin_fdp05": m,
            "acc_fdp05": int(d.acc_fdp05.sum()),
            "acc_fdp05_zero_layers": [int(x) for x in d.layer[d.acc_fdp05 == 0]],
            "union": u,
            "null_pass_at_cut_median": round(float(d.null_pass_at_cut.median()), 4),
            "null_pass_at_cut_range": [float(d.null_pass_at_cut.min()), float(d.null_pass_at_cut.max())],
            "implied_fdp": round(false_named / q, 6),
            "implied_fdp_range": [float(d.implied_fdp.min()), float(d.implied_fdp.max())],
            "layers_implied_fdp_over_5pct": int((d.implied_fdp > 0.05).sum()),
            "implied_fdp_pi0": round(false_adj / q, 6),
            "layers_implied_fdp_pi0_over_5pct": [int(x) for x in d.layer[d.implied_fdp_pi0 > 0.05]],
            "union_implied_fdp": round(false_union / u, 6),
            "margin_implied_fdp_max": float(d.margin_implied_fdp.max()),
            "null_variance_over_binomial_range": [
                float(d.null_variance_over_binomial.min()),
                float(d.null_variance_over_binomial.max()),
            ],
        },
    }


def audit_split(aud: pd.DataFrame, gate: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    bands = {"all": (0, 29), "behind_3ctx_L0_L22": (0, 22), "written_long_L23_L29": (23, 29)}
    for name, (lo, hi) in bands.items():
        band = aud[aud.layer.between(lo, hi)]
        out[name] = {}
        for label, g in (("passed", band[band[gate]]), ("failed", band[~band[gate]])):
            out[name][label] = {
                "faces": int(len(g)),
                "fire": round(float((g.fire_hits_ge05 / g.n_fire).mean()), 6),
                "quiet": round(float((g.quiet_hits_ge05 / g.n_quiet.clip(lower=1)).mean()), 6),
                "mean_fire": round(float(g.mean_fire_rel.mean()), 6),
                "mean_quiet": round(float(g.mean_quiet_rel.mean()), 6),
                "pair_win": round(float((g.pair_wins / g.pair_total.clip(lower=1)).mean()), 6),
                "never_fired": round(float((g.fire_hits_ge05 == 0).mean()), 6),
            }
    per_layer = []
    for layer, g in aud.groupby("layer"):
        rate = {}
        for label, h in (("passed", g[g[gate]]), ("failed", g[~g[gate]])):
            rate[label] = {
                "faces": int(len(h)),
                "fire": round(float((h.fire_hits_ge05 / h.n_fire).mean()), 6),
                "quiet": round(float((h.quiet_hits_ge05 / h.n_quiet.clip(lower=1)).mean()), 6),
            }
        per_layer.append({"layer": int(layer), **rate})
    out["layers"] = per_layer
    return out


def upper_half(units: pd.DataFrame) -> Dict[str, Any]:
    rows = []
    for layer in range(30, 60):
        u = units[units.layer == layer]
        ctl = np.sort(u.mass[u.kind != "neuron"].to_numpy(dtype=np.float64))[::-1]
        neu = u.mass[u.kind == "neuron"].to_numpy(dtype=np.float64)
        sd = (ctl - ctl.mean()) / ctl.std(ddof=1)
        row = {
            "layer": layer,
            "control_mass_max_sd": round(float(sd[0]), 2),
            "control_mass_5th_sd": round(float(sd[4]), 2),
            "above_all": int((neu > ctl[0]).sum()),
        }
        if layer in (34, 35, 36):
            rest = np.sort(ctl[5:])
            ge = len(rest) - np.searchsorted(rest, neu, side="left")
            row["q05_without_5_strongest"] = int(bh((1.0 + ge) / (len(rest) + 1.0)).sum())
        rows.append(row)
    return {"layers": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet-dir", type=Path, default=DEFAULT_PARQUET_DIR)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "paper" / "data" / "calibration_checks.json")
    args = ap.parse_args()

    own = table(
        args.parquet_dir,
        "lower_natural_firing",
        ["layer", "idx", "n_items", "own_right", "own_margin", "n_strict", "strict_right", "pass_emp_q05",
         "pass_margin_fdp05", "pass_acc_fdp05", "pass_named_union"],
    )
    nul = table(
        args.parquet_dir,
        "lower_deranged_nulls",
        ["layer", "n_items", "oth_right", "oth_margin", "n_strict", "strict_right"],
    )
    aud = table(
        args.parquet_dir,
        "lower_causal_audits",
        ["layer", "idx", "pass_emp_q05", "pass_margin_fdp05", "n_fire", "n_quiet", "fire_hits_ge05",
         "quiet_hits_ge05", "mean_fire_rel", "mean_quiet_rel", "pair_wins", "pair_total"],
    ).merge(own[["layer", "idx", "n_items"]], on=["layer", "idx"], how="left")
    aud = aud[aud.n_items >= MIN_ITEMS]
    units = table(args.parquet_dir, "upper_push_units", ["layer", "kind", "mass"])

    a, b = own.groupby("layer").sum(numeric_only=True), nul.groupby("layer").sum(numeric_only=True)
    strict = a.strict_right / a.n_strict - b.strict_right / b.n_strict
    named = own[own.pass_margin_fdp05]
    out = {
        "what": "Recomputed from the Tier-1 Parquet release by paper/scripts/calibration_checks.py (CPU only).",
        "lower": lower_half(own, nul),
        "audits": {g: audit_split(aud, g) for g in ("pass_margin_fdp05", "pass_emp_q05")},
        "items": {
            "same_token_share": round(float(own.n_strict.sum() / own.n_items.sum()), 4),
            "margin_named_without_same_token_items": int((named.n_strict == 0).sum()),
            "margin_named": int(len(named)),
            "strict_lead_layer_mean": round(float(strict.mean()), 4),
            "strict_lead_layer_median": round(float(strict.median()), 4),
            "strict_lead_range": [round(float(strict.min()), 4), round(float(strict.max()), 4)],
        },
        "upper": upper_half(units),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("items",)} | {"totals": out["lower"]["totals"]}, indent=1))
    for g, s in out["audits"].items():
        print(g, json.dumps({k: v for k, v in s.items() if k != "layers"}, indent=1))
    print([(r["layer"], r["control_mass_max_sd"], r["control_mass_5th_sd"], r.get("q05_without_5_strongest"))
           for r in out["upper"]["layers"]])


if __name__ == "__main__":
    main()
