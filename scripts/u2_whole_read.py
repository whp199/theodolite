#!/usr/bin/env python3
"""A whole layer of the census read the way its dual-control U2 trial was read (layers 55 to 59, kit 8).

Registered on 29 November 2026, before any whole layer was read with it: the rules are in
experiments/results/u2_whole_read/prereg/RULES.md, and the hashes beside them name this file.

The trial's reader (scripts/u2_rollout_read.py) reads 1,022 neurons written with 1,024 columns controls, beside 1,024
isotropic controls written alone. A whole layer comes the other way round: every neuron written with 2,048 isotropic
controls (the kit's run), beside columns controls written alone. This reader takes the two runs in either order, by
the kind of controls each meta names, and scores them with the trial reader's own functions:

  Track 2A  backend/census_fdr.py (StreamedRun, eval_pair, out_of_sample_3way) and the trial reader's
            _build_subsets, _write_cross_pool_run and evaluate_track_2a, as they are.
  Track 2B  the trial reader's statistic (a unit's answers scored on its own ten weight-lens words each way), counted
            a unit at a time instead of through its units-by-words tables, which a whole layer does not fit in memory
            (25,600 units by about 100,000 words, ten times over). The per-word sums are kept in float32 in the
            order the trial reader adds them; a unit's few words are then summed exactly.

A bar the trial set as a count of its 1,022 neurons is kept as the same share of the neurons read (RULES.md), so on
the trial's own files this reader gives the trial's gates: `--dry` reads any two runs without the registration's
hashes, into a folder of the caller's, and that is how it is checked against the five trial verdicts.

Run it with PYTHONHASHSEED=0 (read.sh does): backend/census_fdr.py numbers its words in the order Python's sets give
them, so with the hash seed left random the same files read twice differ in the fourth decimal of some figures.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend import atlas_index as ai  # noqa: E402
from backend import census as cz  # noqa: E402
from backend import census_fdr as cf  # noqa: E402
from backend import gap_provenance as gp  # noqa: E402
from backend.gap_stats import mannwhitney_greater  # noqa: E402

_spec = importlib.util.spec_from_file_location("u2_rollout_read", REPO_ROOT / "scripts" / "u2_rollout_read.py")
tr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tr)  # the trial's registered reader: its functions are used, its main is not

TRIAL_NEURONS = 1022  # the trial's sample: its count bars are shares of this
# the tracks each layer's own trial passed (experiments/results/u2_rollout_trial, u2_rollout_L58_L59): a whole layer
# passes on one of these, and the other track is reported
TRACKS_PASSED_AT_TRIAL = {55: ("2a", "2b"), 56: ("2a", "2b"), 57: ("2a", "2b"), 58: ("2b",), 59: ("2a",)}
SUBSETS_2B = ("whole", "half A", "half B", "lower", "upper")


def bars_for(n: int) -> Dict[str, int]:
    """The trial's count bars as the same share of `n` neurons (at 1,022 they are the trial's: 82, 50, 40, 103)."""
    return {
        "dual05_n3": max(1, int(math.ceil(0.08 * n))),  # the trial reader's own formula
        "boot_p10": max(1, int(math.ceil(50 * n / TRIAL_NEURONS))),
        "c4_fit_named": max(1, int(math.ceil(40 * n / TRIAL_NEURONS))),
        "ww_dual": max(1, int(math.ceil(0.10 * n))),  # the trial reader's own formula
    }


def gates_2a(t2a: Dict[str, Any], bars: Dict[str, int]) -> Dict[str, bool]:
    """Track 2A's four gates from the trial reader's own record (`evaluate_track_2a`), its two count bars inside
    G-Yield and G-C4 taken from `bars`. G-CrossPool and G-Sanity are rates and checks, and are the trial reader's."""
    n3_c, n3_i = t2a["vs_col"]["n3_covered"], t2a["vs_iso"]["n3_covered"]
    bc = n3_c.get("bootstrap_fdp05") or {"p10": 0, "frac_zero": 1.0}
    bi = n3_i.get("bootstrap_fdp05") or {"p10": 0, "frac_zero": 1.0}
    c4 = t2a["c4_vs_col"]
    g_yield = (
        n3_c["share_covered"] >= 0.50
        and n3_i["share_covered"] >= 0.50
        and t2a["dual05_n3_count"] >= bars["dual05_n3"]
        and bc["p10"] >= bars["boot_p10"]
        and bc["frac_zero"] == 0.0
        and bi["p10"] >= bars["boot_p10"]
        and bi["frac_zero"] == 0.0
    )
    g_c4 = (
        int(c4.get("fit_named") or 0) >= bars["c4_fit_named"]
        and float(c4.get("frac_p05_on_C4") or 0.0) >= 0.80
        and float(c4.get("c4_auc_vs_paired_ctl") or 0.0) >= 0.85
    )
    return {"G_Yield": bool(g_yield), "G_CrossPool": bool(t2a["gates"]["G_CrossPool"]), "G_C4": bool(g_c4),
            "G_Sanity": bool(t2a["gates"]["G_Sanity"])}


class _OwnWords:
    """One pool's units, each scored on word sets fixed before reading: per (subset, sign) the float32 sum, a word at a
    time, of the share of an answer's word-pieces that are that word, and the count of answers."""

    def __init__(self, ids: Sequence[int], sets: Dict[int, List[Dict[str, int]]]):
        self.ids = list(ids)
        self.row = {n: i for i, n in enumerate(self.ids)}
        self.sets = sets  # sign -> per unit {word: slot}
        k = max([len(d) for s in (1, -1) for d in sets[s]] or [1])
        self.acc = {(nm, s): np.zeros((len(self.ids), max(k, 1)), dtype=np.float32) for nm in SUBSETS_2B for s in (1, -1)}
        self.cnt = {(nm, s): np.zeros(len(self.ids), dtype=np.float32) for nm in SUBSETS_2B for s in (1, -1)}

    def add(self, n: int, s: int, names: Sequence[str], words: Sequence[str], n_ids: int, count_row: bool = True) -> None:
        i = self.row[n]
        slots = self.sets[s][i]
        hits: Dict[int, int] = {}
        for w in words:
            j = slots.get(w)
            if j is not None:
                hits[j] = hits.get(j, 0) + 1
        den = np.float32(max(n_ids, 1))
        for nm in names:
            if count_row:
                self.cnt[(nm, s)][i] += 1.0
            if hits:
                a = self.acc[(nm, s)]
                for j, c in hits.items():
                    a[i, j] += np.float32(c) / den

    def scores(self, nm: str, cnt_from: Optional["_OwnWords"] = None) -> np.ndarray:
        cnt = (cnt_from or self).cnt
        out = np.zeros(len(self.ids), dtype=np.float32)
        for s in (1, -1):
            f = self.acc[(nm, s)] / np.maximum(cnt[(nm, s)], 1.0)[:, None]  # float32, a word at a time, as the trial's
            out += f.astype(np.float64).sum(axis=1).astype(np.float32)  # a unit's few words summed exactly
        return (np.float32(0.5) * out).astype(np.float32)


def _word_sets(eyes: Sequence[Sequence[int]], VN: Sequence[str]) -> List[Dict[str, int]]:
    out = []
    for ids in eyes:
        d: Dict[str, int] = {}
        for t in list(ids)[:10]:
            w = tr._norm_word(VN[int(t)])
            if w and w not in d:
                d[w] = len(d)
        out.append(d)
    return out


def weight_word_metrics(
    *,
    neuron_file: Path,
    col_file: Path,
    iso_file: Path,
    VN: Sequence[str],
    neu_eye_pos: Dict[int, List[int]],
    neu_eye_neg: Dict[int, List[int]],
    col_eyes: Tuple[List[List[int]], List[List[int]]],
    iso_eyes: Tuple[List[List[int]], List[List[int]]],
    doses: Sequence[float],
) -> Dict[str, Any]:
    """Track 2B as `u2_rollout_read.compute_weight_word_metrics` scores it, a unit at a time. `neuron_file` gives the
    neurons' answers; `col_file` and `iso_file` give each pool's (their rows of kind "random"); either may be the
    neurons' own file."""
    neurons = sorted(neu_eye_pos)
    nn = len(neurons)
    n_col, n_iso = len(col_eyes[0]), len(iso_eyes[0])
    neu = _OwnWords(neurons, {1: _word_sets([neu_eye_pos[n] for n in neurons], VN),
                              -1: _word_sets([neu_eye_neg[n] for n in neurons], VN)})
    # the trial reader's shuffle, as it draws it (at 1,022 and at 21,504 the second seed has no fixed point)
    perm = np.random.default_rng(20261126).permutation(nn)
    if np.any(perm == np.arange(nn)):
        perm = np.random.default_rng(20261127).permutation(nn)
    if np.any(perm == np.arange(nn)):
        raise RuntimeError(f"The trial reader's shuffle has no draw without a fixed point at {nn} neurons.")
    shuf = _OwnWords(neurons, {s: [neu.sets[s][int(perm[i])] for i in range(nn)] for s in (1, -1)})
    col = _OwnWords(range(n_col), {1: _word_sets(col_eyes[0], VN), -1: _word_sets(col_eyes[1], VN)})
    iso = _OwnWords(range(n_iso), {1: _word_sets(iso_eyes[0], VN), -1: _word_sets(iso_eyes[1], VN)})

    VN2 = [tr._norm_word(v) for v in VN]  # an answer's word-pieces as the trial reader names them
    mags = sorted({abs(float(d)) for d in doses})
    half_a, half_b = set(tr.HALVES[0]), set(tr.HALVES[1])

    def names_of(q: str, d: float) -> List[str]:
        out = ["whole"]
        if q in half_a:
            out.append("half A")
        if q in half_b:
            out.append("half B")
        if abs(d) == mags[0]:
            out.append("lower")
        if abs(d) == mags[-1]:
            out.append("upper")
        return out

    seen = {"neuron": set(), "col": set(), "iso": set()}
    files = {Path(neuron_file).resolve(), Path(col_file).resolve(), Path(iso_file).resolve()}
    for path in sorted(files):
        take_neu = path == Path(neuron_file).resolve()
        pool = col if path == Path(col_file).resolve() else iso if path == Path(iso_file).resolve() else None
        pool_name = "col" if pool is col else "iso"
        for r in cz.read_rows(path):
            kind = r["kind"]
            if kind == "baseline" or (kind == "neuron" and not take_neu) or (kind == "random" and pool is None):
                continue
            n, d = int(r["neuron"]), float(r["dose"])
            ids = r.get("token_ids") or []
            words = [VN2[int(t)] for t in ids]
            s = 1 if d > 0 else -1
            nms = names_of(str(r["prompt"]), d)
            if kind == "neuron":
                neu.add(n, s, nms, words, len(ids))
                shuf.add(n, s, nms, words, len(ids), count_row=False)
                seen["neuron"].add(n)
            else:
                pool.add(n, s, nms, words, len(ids))
                seen[pool_name].add(n)
    if sorted(seen["neuron"]) != neurons or sorted(seen["col"]) != list(range(n_col)) or sorted(seen["iso"]) != list(range(n_iso)):
        raise RuntimeError("The runs' units are not the units the word sets were made for.")

    def vs_pool(obs: np.ndarray, null_vals: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray, int]:
        auc_v, _ = mannwhitney_greater(obs, null_vals)
        s_null = np.sort(null_vals)
        ge = len(s_null) - np.searchsorted(s_null, obs, side="left")
        ps = (1.0 + ge) / (1.0 + len(s_null))
        return float(auc_v), ps, tr._bh(ps), int(np.sum(obs > float(s_null[-1])))

    sub_out: Dict[str, Any] = {}
    by_sub: Dict[str, np.ndarray] = {}
    q_whole: Tuple[Optional[np.ndarray], Optional[np.ndarray]] = (None, None)
    for nm in SUBSETS_2B:
        own_n, shuf_n, own_c, own_i = neu.scores(nm), shuf.scores(nm, cnt_from=neu), col.scores(nm), iso.scores(nm)
        by_sub[nm] = own_n
        auc_col, _, q_col, max_col = vs_pool(own_n, own_c)
        auc_iso, _, q_iso, max_iso = vs_pool(own_n, own_i)
        auc_shuf_col, _, _, _ = vs_pool(shuf_n, own_c)
        auc_shuf_iso, _, _, _ = vs_pool(shuf_n, own_i)
        res = {
            "auc_vs_col": round(auc_col, 4),
            "q05_vs_col": int(np.sum(q_col <= 0.05)),
            "above_max_col": max_col,
            "auc_vs_iso": round(auc_iso, 4),
            "q05_vs_iso": int(np.sum(q_iso <= 0.05)),
            "above_max_iso": max_iso,
            "dual_q05": int(np.sum((q_col <= 0.05) & (q_iso <= 0.05))),
            "shuf_auc_vs_col": round(auc_shuf_col, 4),
            "shuf_auc_vs_iso": round(auc_shuf_iso, 4),  # reported: the trial's gate reads the columns' alone
            "mean_own_n": round(float(own_n.mean()), 5),
            "mean_own_col": round(float(own_c.mean()), 5),
            "mean_own_iso": round(float(own_i.mean()), 5),
        }
        if nm == "whole":
            q_whole = (q_col, q_iso)
            _, _, q_i2c, _ = vs_pool(own_i, own_c)
            _, _, q_c2i, _ = vs_pool(own_c, own_i)
            res["cross_pool"] = {
                "iso_false_q05_vs_col": int(np.sum(q_i2c <= 0.05)),
                "iso_false_frac": round(float(np.mean(q_i2c <= 0.05)), 4),
                "col_false_q05_vs_iso": int(np.sum(q_c2i <= 0.05)),
                "col_false_frac": round(float(np.mean(q_c2i <= 0.05)), 4),
            }
        sub_out[nm] = res

    rho_ab = tr._rank_corr(by_sub["half A"], by_sub["half B"])
    w, ha, hb = sub_out["whole"], sub_out["half A"], sub_out["half B"]
    g_lead = (
        all(x[k] >= 0.60 for x in (w, ha, hb) for k in ("auc_vs_col", "auc_vs_iso"))
        and 0.47 <= w["shuf_auc_vs_col"] <= 0.53
        and rho_ab >= 0.50
    )
    bar = bars_for(nn)["ww_dual"]
    xp = w["cross_pool"]
    g_yield = w["dual_q05"] >= bar and xp["iso_false_frac"] <= 0.02 and xp["col_false_frac"] <= 0.02
    return {
        "neurons": nn,
        "c_col": n_col,
        "c_iso": n_iso,
        "rho_AB_neurons": round(rho_ab, 4),
        "dual_q05_min_bar": bar,
        "subsets": sub_out,
        "gates": {"G_WW_Lead": bool(g_lead), "G_WW_Yield": bool(g_yield)},
        "pass": bool(g_lead and g_yield),
        "_dual_named_neurons": [int(neurons[i]) for i in range(nn) if q_whole[0][i] <= 0.05 and q_whole[1][i] <= 0.05],
    }


def _trial_sample(layer: int) -> List[int]:
    """The neurons the layer's U2 trial read (its registered list), for one reported line; [] where there is none."""
    for d in ("u2_rollout_trial", "u2_rollout_L58_L59"):
        p = REPO_ROOT / "experiments/results" / d / "prereg" / f"neurons_L{layer}.txt"
        if p.is_file():
            return cz.parse_neurons(p.read_text(encoding="utf-8").strip(), 10 ** 9)
    return []


def main() -> None:
    ap = argparse.ArgumentParser(description="A whole census layer read as its dual-control U2 trial was")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--prereg-dir", default="experiments/results/u2_whole_read/prereg")
    ap.add_argument("--main", default=None, help="the run holding the neurons and one kind of controls "
                    "(default: <atlas>/census/runs/L<layer>-match_things.jsonl)")
    ap.add_argument("--extra", default=None, help="the run of the other kind of controls, written alone "
                    "(default: <work>/L<layer>-match_things-whole-cols.jsonl)")
    ap.add_argument("--work-dir", default=None, help="where the joined run is written (default: <atlas>/census/trials/u2_whole)")
    ap.add_argument("--out-dir", default="experiments/results/u2_whole_read")
    ap.add_argument("--dry", action="store_true", help="read without the registration's hashes: for checking this "
                    "reader on runs already read (the trials'); the record says so, and --out-dir must be given")
    args = ap.parse_args()

    # census_fdr numbers its words in the order Python's sets give them, which moves with the string hash seed: the
    # same files read twice differ in the fourth decimal of some figures (seen on the trials' files, 29 November). A
    # registered read fixes the seed, so its verdict can be made again exactly.
    if sys.flags.hash_randomization and not args.dry:
        raise SystemExit("a registered read runs with PYTHONHASHSEED=0 (read.sh sets it; python -I would ignore it)")
    t0 = time.time()
    layer = int(args.layer)
    atlas = ai.atlas_dir()
    work = Path(args.work_dir) if args.work_dir else atlas / "census/trials/u2_whole"
    main_run = Path(args.main) if args.main else atlas / "census/runs" / f"L{layer}-match_things.jsonl"
    extra_run = Path(args.extra) if args.extra else work / f"L{layer}-match_things-whole-cols.jsonl"
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else REPO_ROOT / args.out_dir
    if args.dry and (args.out_dir == ap.get_default("out_dir") or not args.work_dir):
        raise SystemExit("--dry writes into folders of the caller's: give --out-dir and --work-dir")
    prereg_dir = Path(args.prereg_dir) if Path(args.prereg_dir).is_absolute() else REPO_ROOT / args.prereg_dir
    prereg_info = {"dry": True} if args.dry else tr.verify_prereg_integrity(prereg_dir, REPO_ROOT)
    work.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    v_path = out_dir / f"L{layer}_verdict.json"
    if v_path.exists() and not args.dry:
        raise SystemExit(f"{v_path} is there: layer {layer} was read already")
    for p in (main_run, extra_run):
        if not p.is_file():
            raise SystemExit(f"no run at {p}")

    m_main = json.loads(cz.meta_path_of(main_run).read_text(encoding="utf-8"))
    m_extra = json.loads(cz.meta_path_of(extra_run).read_text(encoding="utf-8"))
    if int(m_main["layer"]) != layer or int(m_extra["layer"]) != layer:
        raise SystemExit("the runs are not this layer's")
    kinds = (str(m_main.get("control_kind")), str(m_extra.get("control_kind")))
    if sorted(kinds) != ["columns", "isotropic"]:
        raise SystemExit(f"one run's controls must be columns and the other's isotropic, not {kinds}")
    main_is_col = kinds[0] == "columns"

    # the neurons beside the other kind of controls: the census's own join, which refuses two runs whose unpushed
    # answers are not the same bit for bit (written on another card, batch or checkpoint) or whose settings differ
    joined = work / f"L{layer}-match_things-whole-vs-{'iso' if main_is_col else 'cols'}.jsonl"
    if not cz.collapse_path_of(main_run).is_file() or not cz.units_path_of(main_run).is_file():
        raise SystemExit(f"{main_run.name} is not ranked (census_tools.py rank): its collapse words are read from that")
    join_info = cz.join_controls(main_run, extra_run, joined)
    cz.write_units(joined)

    questions = list(cz.DESIGN_QUESTIONS["match_things"])
    doses = [float(d) for _, d in m_main["design"]]
    subsets = tr._build_subsets(questions, doses)
    run_main = cf.StreamedRun(main_run, subsets, max_new=48, load_collapse=True)
    run_join = cf.StreamedRun(joined, subsets, max_new=48, load_collapse=True)
    run_vs_col, run_vs_iso = (run_main, run_join) if main_is_col else (run_join, run_main)
    file_vs_col, file_vs_iso = (main_run, joined) if main_is_col else (joined, main_run)
    col_file, iso_file = (main_run, extra_run) if main_is_col else (extra_run, main_run)
    m_col, m_iso = (m_main, m_extra) if main_is_col else (m_extra, m_main)

    per_unit = len(m_main["design"])
    base_ok = len(run_vs_col.baseline_words) > 0 and set(run_vs_col.baseline_words) == set(run_vs_iso.baseline_words)
    complete_ok = (
        len(run_main.neurons) > 0
        and run_main.neurons == run_join.neurons
        and len(run_vs_col.controls) == int(m_col["random_controls"])
        and len(run_vs_iso.controls) == int(m_iso["random_controls"])
        and int(join_info["rows"]) == (len(run_join.neurons) + len(run_join.controls)) * per_unit + len(questions)
    )

    res_col = cf.eval_pair(run_vs_col, "A", "B", "all", strip_thought=True, strip_collapse=True, alpha=0.05, run_null_splits=50, n_boot=200, seed=layer)
    res_iso = cf.eval_pair(run_vs_iso, "A", "B", "all", strip_thought=True, strip_collapse=True, alpha=0.05, run_null_splits=50, n_boot=200, seed=layer + 100)
    c4_col = cf.out_of_sample_3way(run_vs_col, strip_thought=True, strip_collapse=True, alpha=0.05)
    c4_iso = cf.out_of_sample_3way(run_vs_iso, strip_thought=True, strip_collapse=True, alpha=0.05)

    with tempfile.TemporaryDirectory() as tmpd:  # one pool read as neurons against the other, each way
        td = Path(tmpd)
        p_i2c, p_c2i = td / f"L{layer}_i2c.jsonl", td / f"L{layer}_c2i.jsonl"
        tr._write_cross_pool_run(fake_neu_path=iso_file, fake_neu_collapse=cz.collapse_path_of(file_vs_iso),
                                 ctl_path=col_file, ctl_collapse=cz.collapse_path_of(file_vs_col), out_jsonl=p_i2c)
        tr._write_cross_pool_run(fake_neu_path=col_file, fake_neu_collapse=cz.collapse_path_of(file_vs_col),
                                 ctl_path=iso_file, ctl_collapse=cz.collapse_path_of(file_vs_iso), out_jsonl=p_c2i)
        r_i2c = cf.StreamedRun(p_i2c, subsets, max_new=48, load_collapse=True)
        r_c2i = cf.StreamedRun(p_c2i, subsets, max_new=48, load_collapse=True)
        res_i2c = cf.eval_pair(r_i2c, "A", "B", "all", strip_thought=True, strip_collapse=True, alpha=0.05, run_null_splits=0, n_boot=0, seed=layer)
        res_c2i = cf.eval_pair(r_c2i, "A", "B", "all", strip_thought=True, strip_collapse=True, alpha=0.05, run_null_splits=0, n_boot=0, seed=layer)

    c_cov = {r["neuron"] for r in res_col["_named_records"] if r["covered"]}
    i_cov = {r["neuron"] for r in res_iso["_named_records"] if r["covered"]}
    named_2a = sorted(int(n) for n in c_cov & i_cov)
    track_2a = tr.evaluate_track_2a(res_col=res_col, res_iso=res_iso, c4_col=c4_col, c4_iso=c4_iso, iso_vs_col_res=res_i2c,
                                    col_vs_iso_res=res_c2i, baseline_match_ok=base_ok, complete_ok=complete_ok)
    n_neu = len(run_main.neurons)
    bars = bars_for(n_neu)
    track_2a["gates_at_trial_counts"] = dict(track_2a["gates"])  # the trial reader's, with its bars of 50 and 40 as counts
    track_2a["gates"] = gates_2a(track_2a, bars)
    track_2a["pass"] = bool(all(track_2a["gates"].values()))
    track_2a["dual05_n3_min_bar"] = bars["dual05_n3"]
    track_2a["boot_p10_min_bar"] = bars["boot_p10"]
    track_2a["c4_fit_named_min_bar"] = bars["c4_fit_named"]
    del run_main, run_join, run_vs_col, run_vs_iso, r_i2c, r_c2i

    # Track 2B
    vocab_list = json.loads((atlas / "index/vocab.json").read_text(encoding="utf-8"))["vocab"]
    VN = [tr._norm_word(t) for t in vocab_list]
    lens_npz = np.load(atlas / "index/lens.npz")
    eye_pos_all, eye_neg_all = lens_npz["eye_pos"], lens_npz["eye_neg"]
    col_eyes, iso_eyes, ov_20 = tr._compute_gpu_control_eyes(
        layer, int(m_col["random_controls"]), int(m_col["seed"]), int(m_iso["random_controls"]), int(m_iso["seed"]))
    neu_list = cz.parse_neurons(m_main["neuron_ids"], int(m_main["d_ff"]))
    track_2b = weight_word_metrics(
        neuron_file=main_run, col_file=col_file, iso_file=iso_file, VN=VN,
        neu_eye_pos={n: [int(x) for x in eye_pos_all[layer, n, :10]] for n in neu_list},
        neu_eye_neg={n: [int(x) for x in eye_neg_all[layer, n, :10]] for n in neu_list},
        col_eyes=col_eyes, iso_eyes=iso_eyes, doses=doses)
    track_2b["lens_overlap_pos_20"] = ov_20
    named_2b = [int(n) for n in track_2b.pop("_dual_named_neurons")]
    track_2b["dual_q05_top20"] = named_2b[:20]

    # reported: the neurons the trial read, beside the rest of the layer
    sample = set(_trial_sample(layer)) & set(neu_list)
    rest = n_neu - len(sample)
    reported = {
        "trial_sample_neurons": len(sample),
        "2a_named_in_trial_sample": sum(1 for n in named_2a if n in sample),
        "2a_named_in_the_rest": sum(1 for n in named_2a if n not in sample),
        "2a_share_in_the_rest": round(sum(1 for n in named_2a if n not in sample) / rest, 4) if rest else None,
        "2b_named_in_trial_sample": sum(1 for n in named_2b if n in sample),
        "2b_named_in_the_rest": sum(1 for n in named_2b if n not in sample),
        "2b_share_in_the_rest": round(sum(1 for n in named_2b if n not in sample) / rest, 4) if rest else None,
    }

    passed = {"2a": bool(track_2a["pass"]), "2b": bool(track_2b["pass"])}
    tracks = TRACKS_PASSED_AT_TRIAL.get(layer, ())
    verdict = {
        "layer": layer,
        "reader": "u2_whole_read (registered 29 November 2026)",
        "dry": bool(args.dry),
        "hash_randomization": int(sys.flags.hash_randomization),
        "main_run": main_run.name,
        "extra_run": extra_run.name,
        "main_controls": kinds[0],
        "extra_controls": kinds[1],
        "runtime_main": (m_main.get("runtime") or {}).get("device"),
        "runtime_extra": (m_extra.get("runtime") or {}).get("device"),
        "code_sha256": gp.build_provenance(REPO_ROOT, [__file__, REPO_ROOT / "scripts/u2_rollout_read.py", REPO_ROOT / "backend/census_fdr.py"],
                                           started_at=gp.utc_iso(t0), finished_at=gp.utc_iso(time.time()))["code_sha256"],
        "prereg": prereg_info,
        "elapsed_s": round(time.time() - t0, 2),
        "join_rows": int(join_info["rows"]),
        "neurons": n_neu,
        "bars": bars,
        "pass_track_2a": passed["2a"],
        "pass_track_2b": passed["2b"],
        "pass_either": bool(passed["2a"] or passed["2b"]),
        "tracks_passed_at_trial": list(tracks),
        "pass_whole": bool(any(passed[t] for t in tracks)),
        "reported": reported,
        "track_2a_u2_tdec": track_2a,
        "track_2b_u2_weight_words": track_2b,
    }
    v_path.write_text(json.dumps(verdict, indent=1) + "\n", encoding="utf-8")
    (out_dir / f"L{layer}_named.json").write_text(json.dumps({"layer": layer, "track_2a_dual05_n3": named_2a, "track_2b_dual_q05": named_2b}) + "\n", encoding="utf-8")
    print(
        f"L{layer} whole U2 ({verdict['elapsed_s']}s, {n_neu:,} neurons): 2A={passed['2a']} "
        f"({track_2a['dual05_n3_count']:,} named, bar {bars['dual05_n3']:,}; {track_2a['gates']}) | 2B={passed['2b']} "
        f"({track_2b['subsets']['whole']['dual_q05']:,} named, bar {bars['ww_dual']:,}; {track_2b['gates']}) | "
        f"whole layer {'PASSES' if verdict['pass_whole'] else 'does not pass'} on {'/'.join(tracks) or 'no track'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
