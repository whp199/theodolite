"""Read-only readers for the Lower-Layer Input-Side Natural-Firing Census (`natural_firing_4c`, L0–L29).

Cleanly separated from:
- `backend/census.py` (L30–L59 Output-Side Push census rollouts)
- `backend/lower_census.py` (GPU execution engine for building L0–L29 shards/nulls/audits)
- `backend/atlas_gap_views.py` (earlier exploratory supplementary regimes `forced_odd` & `input_census`)

Zero GPU / torch imports. Primary data lives in committed repository results:
  `experiments/results/lower_whole_pilot/L{0..29}_whole_summary.json`
  `experiments/results/lower_whole_pilot/L{0..29}_named.jsonl`

Optional deeper per-layer provenance and causal audit files under
  `<atlas_dir>/census/natural_firing/L{0..29}/{provenance.json,audit.json}`
are read opportunistically when present and fall back gracefully when absent so the
application works from `experiments/results/lower_whole_pilot/` alone in fresh git clones
and CPU stand-in mode.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from backend import atlas_index as ai

REPO_ROOT = Path(__file__).resolve().parents[1]

TRACK_NF = "natural_firing_4c"
TRACK_PUSH = "push"
NF_RESULTS_ENV = "THEODOLITE_NF_RESULTS_DIR"
NF_ATLAS_ENV = "THEODOLITE_NF_ATLAS_DIR"
NF_STAND_IN_ENV = "THEODOLITE_NF_ALLOW_STAND_IN"

NF_TRACK_LABEL = (
    "Input-Side Natural-Firing (natural_firing_4c, L0–L29): blind 4-choice judged descriptions "
    "of what input context makes each neuron fire on corpus text, with counterfactual causality "
    "audits — not an output-side push census"
)
NF_SEARCH_SAYS = (
    "a match says a neuron's blind-judged Input-Side Natural-Firing pattern description "
    "(natural_firing_4c, L0–L29) matched your query: this describes what input context makes "
    "the neuron fire on corpus text, NOT what pushing the neuron writes at the output"
)
NF_STALE = (
    "the lower-layer natural-firing census was read from stored corpus activations before the "
    "earlier-layer vault edits in force: patterns, blind-judging q-values, and causal audits "
    "reflect the model as it was"
)

VALID_FILTERS = ("all", "emp_q05", "margin_fdp05", "both", "acc_fdp05")
VALID_FACES = ("both", "pos", "neg", "+", "-")
VALID_SORTS = ("q_emp", "margin", "accuracy", "neuron")
MAX_REGEX_LEN = 200

_SUMMARY_RE = re.compile(r"^L(\d+)_whole_summary\.json$")
_LOCK = threading.RLock()
_CACHE: Dict[Tuple[str, str], Tuple[Tuple[Any, ...], Any]] = {}


def results_dir() -> Path:
    """Canonical directory containing `L{0..29}_whole_summary.json` and `L{0..29}_named.jsonl`."""
    override = os.environ.get(NF_RESULTS_ENV)
    if override:
        return Path(override).expanduser()
    return REPO_ROOT / "experiments" / "results" / "lower_whole_pilot"


def atlas_nf_dir() -> Path:
    """Optional deeper natural-firing shard/audit/provenance directory (may be absent)."""
    override = os.environ.get(NF_ATLAS_ENV)
    if override:
        return Path(override).expanduser()
    return ai.atlas_dir() / "census" / "natural_firing"


def is_enabled(rt: Any, n_layers: Optional[int] = None, d_ff: Optional[int] = None) -> bool:
    """Whether L0–L29 Gemma-4-31B Natural-Firing census data should be served for this runtime.

    Enabled automatically on the real Gemma-4-31B runtime (not stand-in, with >=30 layers),
    when `THEODOLITE_NF_RESULTS_DIR` is explicitly configured, or when stand-in serving opts in
    (`rt.serve_31b_census = True` or `THEODOLITE_NF_ALLOW_STAND_IN=1`). Disabled by default on
    the 6-layer unit-test stand-in so existing stand-in unit tests remain isolated.
    """
    if os.environ.get(NF_RESULTS_ENV):
        return True
    if getattr(rt, "serve_31b_census", False):
        return True
    if os.environ.get(NF_STAND_IN_ENV, "").strip().lower() in ("1", "true", "yes"):
        return True
    if not getattr(rt, "atlas_stand_in", False):
        if n_layers is not None and int(n_layers) < 30:
            return False
        if d_ff is not None and int(d_ff) < 1024:
            return False
        return True
    return False


def nf_stale(edited_units: Iterable[Any], *, layer: Optional[int] = None) -> Dict[str, str]:
    """Return layer-aware stale notice while vault edits are in force, else `{}`.

    Editing layer `el`'s `down_proj` can alter activations at layers strictly deeper than `el`
    (`el < layer`), but cannot alter what fires at `el` itself or earlier layers.
    """
    edited = sorted({int(x[0] if isinstance(x, (tuple, list)) else x) for x in edited_units})
    if not edited:
        return {}
    if layer is not None:
        if not any(el < int(layer) for el in edited):
            return {}
        return {"stale": NF_STALE}
    if not any(el < 29 for el in edited):
        return {}
    return {"stale": NF_STALE}


def _stamp(path: Path) -> Tuple[str, int, int, int]:
    st = path.stat()
    return (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size), int(getattr(st, "st_ino", 0)))


def _cached_json(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    try:
        st = _stamp(path)
    except OSError:
        return None
    ck = ("json", st[0])
    with _LOCK:
        hit = _CACHE.get(ck)
        if hit is not None and hit[0] == st:
            return hit[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    with _LOCK:
        _CACHE[ck] = (st, data)
    return data


def clear_cache() -> None:
    """Clear in-memory caches (for tests)."""
    with _LOCK:
        _CACHE.clear()


def _face_sign(face: str) -> str:
    return "+" if face in ("pos", "+") else "-"


def _norm_face_filter(face: str) -> str:
    f = (face or "both").strip().lower()
    if f not in VALID_FACES:
        raise ValueError(f'face must be one of {list(VALID_FACES)}, not {face!r}.')
    if f == "+":
        return "pos"
    if f == "-":
        return "neg"
    return f


def _norm_filter_mode(filter_mode: str) -> str:
    fm = (filter_mode or "all").strip().lower()
    if fm not in VALID_FILTERS:
        raise ValueError(f"filter must be one of {list(VALID_FILTERS)}, not {filter_mode!r}.")
    return fm


def _norm_sort(sort: str) -> str:
    s = (sort or "q_emp").strip().lower()
    if s not in VALID_SORTS:
        raise ValueError(f"sort must be one of {list(VALID_SORTS)}, not {sort!r}.")
    return s


def _compile_matcher(q: str, regex: bool) -> Tuple[Optional[re.Pattern[str]], List[str]]:
    raw = (q or "").strip()
    if not raw:
        return None, []
    if regex:
        if len(raw) > MAX_REGEX_LEN:
            raise ValueError(f"Regex pattern is too long ({len(raw)} chars; max {MAX_REGEX_LEN}).")
        try:
            return re.compile(raw, re.IGNORECASE), []
        except re.error as exc:
            raise ValueError(f"Invalid regular expression {raw!r}: {exc}") from exc
    try:
        parts = [p.strip().lower() for p in shlex.split(raw) if p.strip()]
    except ValueError:
        parts = [p.strip().lower() for p in raw.split() if p.strip()]
    return None, parts


def _note_name(notes: Optional[Dict[str, Any]], layer: int, neuron: int) -> str:
    if not notes:
        return ""
    return str((notes.get(f"{int(layer)}:{int(neuron)}") or {}).get("name") or "")


def available_layers(root: Optional[Path] = None) -> List[int]:
    """Sorted 0-indexed layer numbers that have a readable `L<l>_whole_summary.json`."""
    r = root if root is not None else results_dir()
    if not r.is_dir():
        return []
    layers: List[int] = []
    try:
        for p in r.iterdir():
            if not p.is_file():
                continue
            m = _SUMMARY_RE.match(p.name)
            if m:
                layers.append(int(m.group(1)))
    except OSError:
        return []
    return sorted(set(layers))


def _load_provenance(layer: int, atlas_nf_root: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    ar = atlas_nf_root if atlas_nf_root is not None else atlas_nf_dir()
    p = ar / f"L{int(layer)}" / "provenance.json"
    raw = _cached_json(p)
    if not isinstance(raw, dict):
        return None
    verdict = raw.get("verdict") if isinstance(raw.get("verdict"), dict) else {}
    return {
        "card": raw.get("card") or verdict.get("card"),
        "kit": raw.get("kit_version") or raw.get("kit"),
        "accepted": verdict.get("accepted"),
        "exact_match": verdict.get("exact_match"),
        "spot_faces": verdict.get("spot_faces"),
        "accepted_at": raw.get("accepted_at"),
    }


def _load_audit_index(layer: int, atlas_nf_root: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Numeric-only per-face counterfactual audit metrics from optional `audit.json` (never raw text)."""
    ar = atlas_nf_root if atlas_nf_root is not None else atlas_nf_dir()
    p = ar / f"L{int(layer)}" / "audit.json"
    if not p.is_file():
        return {}
    try:
        st = _stamp(p)
    except OSError:
        return {}
    ck = ("audit_idx", st[0])
    with _LOCK:
        hit = _CACHE.get(ck)
        if hit is not None and hit[0] == st:
            return hit[1]
    raw = _cached_json(p)
    idx: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw, dict) and isinstance(raw.get("per_face"), list):
        for entry in raw["per_face"]:
            if not isinstance(entry, dict) or not entry.get("key"):
                continue
            key = str(entry["key"])
            fire_rels = [round(float(x["rel"]), 4) for x in (entry.get("fire") or []) if isinstance(x, dict) and x.get("rel") is not None]
            quiet_rels = [round(float(x["rel"]), 4) for x in (entry.get("quiet") or []) if isinstance(x, dict) and x.get("rel") is not None]
            other_rels = [round(float(x["rel"]), 4) for x in (entry.get("other_fire") or []) if isinstance(x, dict) and x.get("rel") is not None]
            idx[key] = {
                "fire_rels": fire_rels,
                "quiet_rels": quiet_rels,
                "other_rels": other_rels,
                "n_fire": len(fire_rels),
                "n_quiet": len(quiet_rels),
                "n_other": len(other_rels),
                "fire_ge_half": sum(1 for v in fire_rels if v >= 0.5),
                "quiet_ge_half": sum(1 for v in quiet_rels if v >= 0.5),
                "mean_fire_rel": round(sum(fire_rels) / len(fire_rels), 4) if fire_rels else None,
                "mean_quiet_rel": round(sum(quiet_rels) / len(quiet_rels), 4) if quiet_rels else None,
                "mean_other_rel": round(sum(other_rels) / len(other_rels), 4) if other_rels else None,
            }
    with _LOCK:
        _CACHE[ck] = (st, idx)
    return idx


def layer_summary(
    layer: int,
    root: Optional[Path] = None,
    atlas_nf_root: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Normalized summary dict for one L0–L29 Natural-Firing layer, or `None` if absent."""
    r = root if root is not None else results_dir()
    p = r / f"L{int(layer)}_whole_summary.json"
    raw = _cached_json(p)
    if not isinstance(raw, dict):
        return None
    prov = _load_provenance(int(layer), atlas_nf_root)
    return {
        "layer": int(raw.get("layer", layer)),
        "track": str(raw.get("track") or TRACK_NF),
        "side": "input",
        "kit_version": raw.get("kit_version"),
        "judge_prefix": raw.get("judge_prefix"),
        "read_at": raw.get("read_at"),
        "total_neurons": int(raw.get("total_neurons") or 21504),
        "eligible_faces": raw.get("eligible_faces"),
        "faces_ge8": raw.get("faces_ge8"),
        "n_shards": raw.get("n_shards"),
        "canary_sha256": raw.get("canary_sha256"),
        "config": raw.get("config") or {},
        "yield_whole": raw.get("yield_whole") or {},
        "judge_whole": raw.get("judge_whole") or {},
        "causality_audit": raw.get("causality_audit") or {},
        "causality_cond_whole_q05": raw.get("causality_cond_whole_q05") or {},
        "provenance": prov,
    }


def arch_map(root: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Compact `{str(layer): {...}}` manifest for `GET /api/atlas/arch`."""
    r = root if root is not None else results_dir()
    out: Dict[str, Dict[str, Any]] = {}
    for l in available_layers(r):
        s = layer_summary(l, root=r, atlas_nf_root=Path("/nonexistent"))  # fast: avoid extra stat calls in /arch
        if s is None:
            continue
        yw = s.get("yield_whole") or {}
        cfg = s.get("config") or {}
        out[str(l)] = {
            "track": s["track"],
            "side": "input",
            "emp_q05": int(yw.get("emp_q05_count") or 0),
            "margin_fdp05": int(yw.get("margin_fdp05_count") or 0),
            "named_union": int(yw.get("named_union_count") or 0),
            "regime": cfg.get("regime"),
            "causal_mode": cfg.get("causal_mode"),
        }
    return out


def census_layer_rows(
    root: Optional[Path] = None,
    atlas_nf_root: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Per-layer rows for unified `GET /api/atlas/census/layers` (all 60 layers)."""
    r = root if root is not None else results_dir()
    rows: List[Dict[str, Any]] = []
    for l in available_layers(r):
        s = layer_summary(l, root=r, atlas_nf_root=atlas_nf_root)
        if s is None:
            continue
        yw = s.get("yield_whole") or {}
        jw = s.get("judge_whole") or {}
        cfg = s.get("config") or {}
        rows.append({
            "layer": int(l),
            "track": s["track"],
            "side": "input",
            "ranked": True,
            "kit_version": s.get("kit_version"),
            "regime": cfg.get("regime"),
            "causal_mode": cfg.get("causal_mode"),
            "neurons": int(s["total_neurons"]),
            "total_neurons": int(s["total_neurons"]),
            "eligible_faces": s.get("eligible_faces"),
            "faces_ge8": s.get("faces_ge8"),
            "q05_neurons": int(yw.get("emp_q05_count") or 0),
            "emp_q05_count": int(yw.get("emp_q05_count") or 0),
            "emp_q05_of_layer": yw.get("emp_q05_of_layer"),
            "margin_fdp05_count": int(yw.get("margin_fdp05_count") or 0),
            "margin_fdp05_of_layer": yw.get("margin_fdp05_of_layer"),
            "acc_fdp05_count": int(yw.get("acc_fdp05_count") or 0),
            "named_union_count": int(yw.get("named_union_count") or 0),
            "named_union_of_layer": yw.get("named_union_of_layer"),
            "null_faces": jw.get("null_faces"),
            "p0_emp": yw.get("p0_emp"),
            "own_share": jw.get("own_share"),
            "null_share": jw.get("null_share"),
            "margin_auc": jw.get("margin_auc"),
            "causality_audit": s.get("causality_audit") or {},
            "causality_cond_whole_q05": s.get("causality_cond_whole_q05") or {},
        })
    return rows


def layer_summaries(
    root: Optional[Path] = None,
    atlas_nf_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Full Natural-Firing summary list and aggregate totals across all available layers."""
    r = root if root is not None else results_dir()
    ar = atlas_nf_root if atlas_nf_root is not None else atlas_nf_dir()
    layers: List[Dict[str, Any]] = []
    tot_q05 = tot_margin = tot_union = tot_acc = 0
    for l in available_layers(r):
        s = layer_summary(l, root=r, atlas_nf_root=ar)
        if s is None:
            continue
        yw = s.get("yield_whole") or {}
        tot_q05 += int(yw.get("emp_q05_count") or 0)
        tot_margin += int(yw.get("margin_fdp05_count") or 0)
        tot_union += int(yw.get("named_union_count") or 0)
        tot_acc += int(yw.get("acc_fdp05_count") or 0)
        layers.append(s)
    return {
        "track": TRACK_NF,
        "side": "input",
        "label": NF_TRACK_LABEL,
        "available": bool(layers),
        "n_layers": len(layers),
        "total_emp_q05": tot_q05,
        "total_margin_fdp05": tot_margin,
        "total_named_union": tot_union,
        "total_acc_fdp05": tot_acc,
        "has_deeper_atlas_data": ar.is_dir(),
        "layers": layers,
    }


class _LayerTable:
    __slots__ = ("layer", "rows", "patterns_lower", "by_neuron")

    def __init__(self, layer: int, rows: List[Dict[str, Any]]) -> None:
        self.layer = layer
        self.rows = rows
        self.patterns_lower = [str(r["pattern"]).lower() for r in rows]
        by_n: Dict[int, List[Dict[str, Any]]] = {}
        for r in rows:
            by_n.setdefault(int(r["neuron"]), []).append(r)
        self.by_neuron = by_n


def _load_layer_table(layer: int, root: Optional[Path] = None) -> Optional[_LayerTable]:
    r = root if root is not None else results_dir()
    p = r / f"L{int(layer)}_named.jsonl"
    if not p.is_file():
        return None
    try:
        st = _stamp(p)
    except OSError:
        return None
    ck = ("nf_table", st[0])
    with _LOCK:
        hit = _CACHE.get(ck)
        if hit is not None and hit[0] == st:
            return hit[1]

    raw_rows: List[Dict[str, Any]] = []
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if not isinstance(d, dict):
            continue
        n = int(d["neuron"])
        face = str(d.get("face") or "pos")
        n_items = int(d.get("n_items") or 0)
        own_right = int(d.get("own_right") or 0)
        acc = round(own_right / n_items, 4) if n_items > 0 else None
        q_emp = float(d.get("q_emp") if d.get("q_emp") is not None else 1.0)
        q_nom = float(d.get("q_nom") if d.get("q_nom") is not None else 1.0)
        own_margin = float(d.get("own_margin") if d.get("own_margin") is not None else 0.0)
        raw_rows.append({
            "layer": int(d.get("layer", layer)),
            "neuron": n,
            "n": n,
            "face": face,
            "sign": _face_sign(face),
            "key": str(d.get("key") or f"L{layer}-n{n}{'p' if face == 'pos' else 'm'}"),
            "track": str(d.get("track") or TRACK_NF),
            "side": "input",
            "pattern": str(d.get("pattern") or ""),
            "n_items": n_items,
            "own_right": own_right,
            "accuracy": acc,
            "own_margin": round(own_margin, 4),
            "n_strict": int(d.get("n_strict") or 0),
            "strict_right": int(d.get("strict_right") or 0),
            "q_emp": q_emp,
            "q_nom": q_nom,
            "pass_emp_q05": bool(d.get("pass_emp_q05")),
            "pass_emp_q10": bool(d.get("pass_emp_q10")),
            "pass_margin_fdp05": bool(d.get("pass_margin_fdp05")),
            "pass_acc_fdp05": bool(d.get("pass_acc_fdp05")),
        })

    # Canonical layer rank: empirical q <= 0.05 first, lowest q_emp, highest margin, highest accuracy, lowest neuron.
    raw_rows.sort(
        key=lambda x: (
            not x["pass_emp_q05"],
            x["q_emp"],
            -x["own_margin"],
            -(x["accuracy"] if x["accuracy"] is not None else -1.0),
            x["neuron"],
            x["face"],
        )
    )
    for idx, row in enumerate(raw_rows, 1):
        row["rank"] = idx

    tbl = _LayerTable(int(layer), raw_rows)
    with _LOCK:
        _CACHE[ck] = (st, tbl)
    return tbl


def _passes_flags(
    r: Dict[str, Any],
    filter_mode: str,
    pass_emp_q05: Optional[bool],
    pass_margin_fdp05: Optional[bool],
    face_norm: str,
) -> bool:
    if face_norm != "both" and r["face"] != face_norm:
        return False
    if filter_mode == "emp_q05" and not r["pass_emp_q05"]:
        return False
    elif filter_mode == "margin_fdp05" and not r["pass_margin_fdp05"]:
        return False
    elif filter_mode == "both" and not (r["pass_emp_q05"] and r["pass_margin_fdp05"]):
        return False
    elif filter_mode == "acc_fdp05" and not r["pass_acc_fdp05"]:
        return False
    if pass_emp_q05 is not None and bool(r["pass_emp_q05"]) != bool(pass_emp_q05):
        return False
    if pass_margin_fdp05 is not None and bool(r["pass_margin_fdp05"]) != bool(pass_margin_fdp05):
        return False
    return True


def _row_matches_query(
    r: Dict[str, Any],
    pat_lower: str,
    rx: Optional[re.Pattern[str]],
    terms: List[str],
    note_name: str,
) -> bool:
    if rx is not None:
        return bool(rx.search(r["pattern"]) or (note_name and rx.search(note_name)))
    if not terms:
        return True
    # Allow direct lookup by neuron number, "N123", or key "L0-n2m" when single term.
    if len(terms) == 1:
        t0 = terms[0]
        if t0 == r["key"].lower():
            return True
        num_str = t0[1:] if t0.startswith("n") and t0[1:].isdigit() else (t0 if t0.isdigit() else "")
        if num_str and int(num_str) == r["neuron"]:
            return True
    haystack = pat_lower if not note_name else f"{pat_lower} {note_name.lower()}"
    return all(t in haystack for t in terms)


def list_units(
    layer: int,
    *,
    notes: Optional[Dict[str, Any]] = None,
    q: str = "",
    regex: bool = False,
    filter_mode: str = "all",
    pass_emp_q05: Optional[bool] = None,
    pass_margin_fdp05: Optional[bool] = None,
    face: str = "both",
    sort: str = "q_emp",
    offset: int = 0,
    limit: int = 100,
    root: Optional[Path] = None,
    atlas_nf_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Paginated, searchable, filterable L0–L29 Natural-Firing table for one layer."""
    fm = _norm_filter_mode(filter_mode)
    fc = _norm_face_filter(face)
    so = _norm_sort(sort)
    rx, terms = _compile_matcher(q, regex)
    off = max(0, int(offset))
    lim = max(1, min(int(limit), 2000))

    summary = layer_summary(layer, root=root, atlas_nf_root=atlas_nf_root)
    tbl = _load_layer_table(layer, root=root)
    if tbl is None or summary is None:
        return {
            "layer": int(layer),
            "track": TRACK_NF,
            "side": "input",
            "label": NF_TRACK_LABEL,
            "available": False,
            "summary": summary,
            "filter": fm,
            "face": fc,
            "sort": so,
            "query": (q or "").strip(),
            "regex": bool(regex),
            "total": 0,
            "matched": 0,
            "offset": off,
            "limit": lim,
            "has_more": False,
            "rows": [],
        }

    matched_rows: List[Dict[str, Any]] = []
    has_query = rx is not None or bool(terms)
    for r, pl in zip(tbl.rows, tbl.patterns_lower):
        if not _passes_flags(r, fm, pass_emp_q05, pass_margin_fdp05, fc):
            continue
        nm = _note_name(notes, layer, r["neuron"]) if notes else ""
        if has_query and not _row_matches_query(r, pl, rx, terms, nm):
            continue
        matched_rows.append(r if not nm else {**r, "name": nm})

    if so == "margin":
        matched_rows.sort(key=lambda x: (-x["own_margin"], x["q_emp"], x["neuron"], x["face"]))
    elif so == "accuracy":
        matched_rows.sort(key=lambda x: (-(x["accuracy"] if x["accuracy"] is not None else -1.0), -x["own_margin"], x["q_emp"], x["neuron"]))
    elif so == "neuron":
        matched_rows.sort(key=lambda x: (x["neuron"], x["face"]))
    # Default "q_emp" already matches tbl.rows canonical rank order!

    page = matched_rows[off : off + lim]
    if not notes:
        out_rows = [{**r, "name": ""} for r in page]
    else:
        out_rows = [r if "name" in r else {**r, "name": ""} for r in page]

    return {
        "layer": int(layer),
        "track": TRACK_NF,
        "side": "input",
        "label": NF_TRACK_LABEL,
        "available": True,
        "summary": summary,
        "filter": fm,
        "face": fc,
        "sort": so,
        "query": (q or "").strip(),
        "regex": bool(regex),
        "total": len(tbl.rows),
        "matched": len(matched_rows),
        "offset": off,
        "limit": lim,
        "has_more": (off + len(out_rows)) < len(matched_rows),
        "rows": out_rows,
    }


def neuron_view(
    layer: int,
    n: int,
    *,
    notes: Optional[Dict[str, Any]] = None,
    root: Optional[Path] = None,
    atlas_nf_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Single neuron's L0–L29 Natural-Firing record(s) (pos/neg if present) + layer causal audit summary."""
    summary = layer_summary(layer, root=root, atlas_nf_root=atlas_nf_root)
    tbl = _load_layer_table(layer, root=root)
    nm = _note_name(notes, layer, n)
    if tbl is None or summary is None:
        return {
            "layer": int(layer),
            "n": int(n),
            "neuron": int(n),
            "track": TRACK_NF,
            "side": "input",
            "label": NF_TRACK_LABEL,
            "available": False,
            "name": nm,
            "faces": [],
            "by_face": {"pos": None, "neg": None},
            "n_named_faces": 0,
            "n_layer_named": 0,
            "layer_summary": summary,
        }

    audit_idx = _load_audit_index(layer, atlas_nf_root=atlas_nf_root)
    raw_faces = tbl.by_neuron.get(int(n), [])
    faces_out: List[Dict[str, Any]] = []
    by_face: Dict[str, Optional[Dict[str, Any]]] = {"pos": None, "neg": None}
    for r in raw_faces:
        rec = {**r, "name": nm, "causal_audit_sample": audit_idx.get(r["key"])}
        faces_out.append(rec)
        if r["face"] in by_face:
            by_face[r["face"]] = rec

    return {
        "layer": int(layer),
        "n": int(n),
        "neuron": int(n),
        "track": TRACK_NF,
        "side": "input",
        "label": NF_TRACK_LABEL,
        "available": True,
        "name": nm,
        "faces": faces_out,
        "by_face": by_face,
        "n_named_faces": len(faces_out),
        "n_layer_named": len(tbl.rows),
        "layer_summary": summary,
    }


def hover_summary(layer: int, n: int, *, root: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Compact O(1) tooltip record for an L0–L29 neuron, or `None` if not named in natural-firing."""
    tbl = _load_layer_table(layer, root=root)
    if tbl is None:
        return None
    raw_faces = tbl.by_neuron.get(int(n))
    if not raw_faces:
        return None
    return {
        "track": TRACK_NF,
        "side": "input",
        "faces": [
            {
                "face": r["face"],
                "sign": r["sign"],
                "rank": r["rank"],
                "pattern": r["pattern"],
                "own_right": r["own_right"],
                "n_items": r["n_items"],
                "own_margin": r["own_margin"],
                "q_emp": r["q_emp"],
                "pass_emp_q05": r["pass_emp_q05"],
                "pass_margin_fdp05": r["pass_margin_fdp05"],
            }
            for r in raw_faces
        ],
    }


def search_patterns(
    *,
    q: str,
    notes: Optional[Dict[str, Any]] = None,
    regex: bool = False,
    filter_mode: str = "all",
    pass_emp_q05: Optional[bool] = None,
    pass_margin_fdp05: Optional[bool] = None,
    face: str = "both",
    lo: int = 0,
    hi: int = 29,
    offset: int = 0,
    limit: int = 200,
    root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Search Natural-Firing pattern descriptions across L0–L29 simultaneously."""
    fm = _norm_filter_mode(filter_mode)
    fc = _norm_face_filter(face)
    rx, terms = _compile_matcher(q, regex)
    off = max(0, int(offset))
    lim = max(1, min(int(limit), 2000))
    lo_i = max(0, int(lo))
    hi_i = max(lo_i, min(29, int(hi)))

    raw_q = (q or "").strip()
    if not raw_q:
        return {
            "track": TRACK_NF,
            "side": "input",
            "label": NF_TRACK_LABEL,
            "query": "",
            "regex": bool(regex),
            "filter": fm,
            "face": fc,
            "lo": lo_i,
            "hi": hi_i,
            "total": 0,
            "offset": off,
            "limit": lim,
            "has_more": False,
            "says": NF_SEARCH_SAYS,
            "layers": [],
            "results": [],
        }

    r = root if root is not None else results_dir()
    avail = [l for l in available_layers(r) if lo_i <= l <= hi_i]
    hits: List[Dict[str, Any]] = []
    layer_counts: List[Dict[str, Any]] = []

    for l in avail:
        tbl = _load_layer_table(l, root=r)
        if tbl is None:
            continue
        l_matched = 0
        l_q05 = 0
        for row, pl in zip(tbl.rows, tbl.patterns_lower):
            if not _passes_flags(row, fm, pass_emp_q05, pass_margin_fdp05, fc):
                continue
            nm = _note_name(notes, l, row["neuron"]) if notes else ""
            if not _row_matches_query(row, pl, rx, terms, nm):
                continue
            l_matched += 1
            if row["pass_emp_q05"]:
                l_q05 += 1
            hits.append(row if not nm else {**row, "name": nm})
        layer_counts.append({
            "layer": int(l),
            "track": TRACK_NF,
            "side": "input",
            "matched": l_matched,
            "emp_q05_matched": l_q05,
            "total_named": len(tbl.rows),
        })

    hits.sort(
        key=lambda x: (
            not x["pass_emp_q05"],
            x["q_emp"],
            -x["own_margin"],
            -(x["accuracy"] if x["accuracy"] is not None else -1.0),
            x["layer"],
            x["neuron"],
            x["face"],
        )
    )
    page = hits[off : off + lim]
    out_rows = [row if "name" in row else {**row, "name": ""} for row in page]
    return {
        "track": TRACK_NF,
        "side": "input",
        "label": NF_TRACK_LABEL,
        "query": raw_q,
        "regex": bool(regex),
        "filter": fm,
        "face": fc,
        "lo": lo_i,
        "hi": hi_i,
        "total": len(hits),
        "offset": off,
        "limit": lim,
        "has_more": (off + len(out_rows)) < len(hits),
        "says": NF_SEARCH_SAYS,
        "layers": layer_counts,
        "results": out_rows,
    }


def layer_levels(layer: int, n_neurons: int, *, root: Optional[Path] = None) -> Optional[bytes]:
    """One byte per neuron for 3D map inking: 0 not named, 2..255 named (scaled by own_margin & emp_q05)."""
    tbl = _load_layer_table(layer, root=root)
    if tbl is None:
        return None
    buf = bytearray(int(n_neurons))
    for r in tbl.rows:
        ni = int(r["neuron"])
        if not (0 <= ni < int(n_neurons)):
            continue
        m = max(0.0, float(r["own_margin"]))
        frac = min(1.0, m / 16.0)
        if r["pass_emp_q05"]:
            lv = 60 + round(195 * frac)
        else:
            lv = 2 + round(120 * frac)
        if lv > buf[ni]:
            buf[ni] = lv
    return bytes(buf)
