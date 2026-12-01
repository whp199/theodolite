#!/usr/bin/env python3
"""Volunteer board for the Lower-Layer Input-Side Natural-Firing Census (`natural_firing_4c`, L0–L29).

Cleanly separated from `scripts/census_board.py` and `volunteers/board.json` (which own the
L30–L59 Output-Side Push census). Uses `CENSUS-NF ...` lines so posts can never collide with
Push-census `CENSUS ...` lines even if posted in the same GitHub issue or thread.

    nf_board.py                                   # show the lower-layer board
    nf_board.py init                              # initialize volunteers/nf_board.json for L0-L29
    nf_board.py add 'CENSUS-NF RESERVE L20 claim=3f9a1c2e card="NVIDIA GeForce RTX 5090 32 GB" name=anon kit=nf-2'
    nf_board.py sync                              # ingest CENSUS-NF lines from configured GitHub issue
    nf_board.py expire                            # lapse claims past their hold
    nf_board.py set 3f9a1c2e accepted --note "..."
    nf_board.py layer 14 done --by "home card" --card "NVIDIA GeForce RTX 5090 32 GB" --note "..."
    nf_board.py render                            # volunteers/NF_BOARD.md, nf_board.txt, nf_board.png
    nf_board.py publish                           # preview issue body (--yes to update issue)
"""
from __future__ import annotations

import argparse
import calendar
import hashlib
import html
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend import census as cz  # noqa: E402
from scripts.in_use_4c_trial import layer_config  # noqa: E402

NF_BOARD = ROOT_DIR / "volunteers" / "nf_board.json"
NF_KIT_FILE = ROOT_DIR / "volunteers" / "nf_kit.env"

HOLD_RESERVED = 36
HOLD_STARTED = 48
HOLD_GRACE = 24
HOLD_MAX_DAYS = 10
LIVE = ("reserved", "running", "submitted", "checking")
ENDED = ("accepted", "rejected", "released", "lapsed")
LAYER_STATES = ("open", "done", "closed", "waiting", "stopped")
STATE_WORDS = {
    "open": "OPEN",
    "reserved": "reserved",
    "running": "running",
    "submitted": "sent home",
    "checking": "checking",
    "done": "done",
    "closed": "closed",
    "waiting": "pilot next",
    "stopped": "not taken",
}
NOTE_MARKS = ";'%()/=<"
CHROME = ("google-chrome-stable", "google-chrome", "chromium", "chromium-browser")

_POSTED_AT: Optional[float] = None


def now() -> float:
    if _POSTED_AT is not None:
        return _POSTED_AT
    return float(os.environ.get("THEODOLITE_NF_BOARD_NOW") or time.time())


def iso(t: Optional[float]) -> Optional[str]:
    return None if t is None else time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(t))


def parse_iso(s: Optional[str]) -> Optional[float]:
    if not s:
        return None
    for fmt in ("%Y-%m-%dT%H:%MZ", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            return float(calendar.timegm(time.strptime(s, fmt)))
        except ValueError:
            pass
    return None


def claim_code(secret: str) -> str:
    return hashlib.sha256(str(secret).encode("utf-8")).hexdigest()[:8]


def read_nf_kit(path: Optional[Path] = None) -> Dict[str, Any]:
    p = path or Path(os.environ.get("THEODOLITE_NF_KIT_FILE") or NF_KIT_FILE)
    kit: Dict[str, Any] = {}
    if not p.exists():
        return {"NF_KIT": "nf-1", "NF_KIT_TAG": "census-nf-1", "NF_LAYERS": list(range(30))}
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        kit[k.strip()] = shlex.split(v)[0] if v.strip() else ""
    kit["layers"] = [int(x) for x in str(kit.get("NF_LAYERS", "")).split() if x.strip().isdigit()]
    return kit


def clean(s: Any, n: int = 40, keep: str = "") -> str:
    s = re.sub(r"[^\w .,:/+%()@#" + re.escape(keep) + r"-]", "", str(s or ""), flags=re.ASCII)
    return s[:n]


def parse_nf_line(raw: str) -> Optional[Dict[str, Any]]:
    """Parse one `CENSUS-NF <VERB> L<layer> k=v ...` line."""
    s = str(raw or "").strip().replace("“", '"').replace("”", '"')
    if not s.startswith("CENSUS-NF "):
        return None
    try:
        toks = shlex.split(s)
    except ValueError:
        toks = s.split()
    if len(toks) < 3 or toks[0] != "CENSUS-NF":
        return None
    verb = toks[1].upper()
    if verb not in ("RESERVE", "START", "PROGRESS", "DONE", "RELEASE"):
        return None
    m = re.fullmatch(r"L?(\d{1,2})", toks[2], flags=re.IGNORECASE)
    if not m:
        return None
    layer = int(m.group(1))
    if not (0 <= layer <= 29):
        return None
    out: Dict[str, Any] = {"verb": verb, "layer": layer}
    for tok in toks[3:]:
        if "=" in tok:
            k, _, v = tok.partition("=")
            out[k.strip().lower()] = v.strip()
    return out


def format_nf_line(verb: str, layer: int, **fields: Any) -> str:
    parts = ["CENSUS-NF", verb.upper(), f"L{int(layer)}"]
    for k, v in fields.items():
        if v is None or v == "":
            continue
        sv = str(v)
        if any(ch.isspace() for ch in sv):
            parts.append(f'{k}="{sv}"')
        else:
            parts.append(f"{k}={sv}")
    return " ".join(parts)


def nf_lines(text: str, wrap: int = 2) -> List[Dict[str, Any]]:
    rows = str(text or "").replace("“", '"').replace("”", '"').splitlines()
    out, i = [], 0
    while i < len(rows):
        raw, i = rows[i], i + 1
        if not raw.strip().startswith("CENSUS-NF "):
            continue
        joined = 0
        while raw.count('"') % 2 and joined < wrap and i < len(rows) and not rows[i].strip().startswith("CENSUS-NF "):
            raw, i, joined = f"{raw} {rows[i].strip()}", i + 1, joined + 1
        parsed = parse_nf_line(raw)
        if parsed is not None:
            out.append(parsed)
    return out


def default_layer_entry(layer: int) -> Dict[str, Any]:
    cfg = layer_config(layer)
    tag = f"{cfg['regime']} (ctx={cfg['ctx_before']}, r={cfg['min_rel']}, {cfg['causal_mode']})"
    if layer == 14:
        return {
            "state": "done",
            "by": "home card",
            "card": "NVIDIA GeForce RTX 5090 32 GB",
            "note": (
                "1 Dec 2026, whole pilot (nf-1, 14.7 h); 6,397 (29.8%) emp_q<=0.05, "
                "7,149 (33.2%) margin_fdp05, audit wilP=8.2e-17"
            ),
        }
    if layer == 29:
        return {
            "state": "closed",
            "by": "home card",
            "card": "NVIDIA GeForce RTX 5090 32 GB",
            "note": f"in_use_4c_trial PASS (30 Nov 2026); home whole-layer pilot (nf-2) running; {tag}",
        }
    if layer == 2:
        return {
            "state": "open",
            "note": f"G1 cleared under nf-2 Answer: prefix (pooled_mass=0.956, 1 Dec 2026); {tag}",
        }
    if layer in (10, 20):
        return {
            "state": "open",
            "note": f"in_use_4c_trial PASS (30 Nov 2026); {tag}",
        }
    return {
        "state": "waiting",
        "note": f"opens as pilot regimes verify; {tag}",
    }


def make_initial_board(kit: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    k = kit or read_nf_kit()
    return {
        "track": "natural_firing_4c",
        "kit": str(k.get("NF_KIT", "nf-1")),
        "repo": "whp199/theodolite",
        "issue": None,
        "push_board_issue": 1,
        "seen_comments": [],
        "claims": [],
        "layers": {str(l): default_layer_entry(l) for l in range(30)},
        "updated_at": iso(now()),
    }


def load(path: Path) -> Dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return make_initial_board()


def save(board: Dict[str, Any], path: Path) -> None:
    board["updated_at"] = iso(now())
    cz.write_json_atomic(path, board)


def holds_until(c: Dict[str, Any]) -> Optional[float]:
    if c["state"] in ("submitted", "checking"):
        return None
    t0 = parse_iso(c["at"]) or 0.0
    cap = t0 + HOLD_MAX_DAYS * 86400
    if c["state"] == "reserved":
        return min(t0 + HOLD_RESERVED * 3600, cap)
    eta = parse_iso(c.get("eta"))
    if eta is not None:
        return min(eta + HOLD_GRACE * 3600, cap)
    return min((parse_iso(c.get("started_at")) or t0) + HOLD_STARTED * 3600, cap)


def lapse(board: Dict[str, Any]) -> List[str]:
    out = []
    for c in board["claims"]:
        h = holds_until(c) if c["state"] in LIVE else None
        if h is not None and now() > h:
            c["state"] = "lapsed"
            c.setdefault("events", []).append({"at": iso(now()), "what": f"lapsed (held until {iso(h)})"})
            out.append(f"L{c['layer']} {c['code']} lapsed: held until {iso(h)}")
    return out


def live_claim(board: Dict[str, Any], layer: int) -> Optional[Dict[str, Any]]:
    return next((c for c in board["claims"] if c["layer"] == layer and c["state"] in LIVE), None)


def find(board: Dict[str, Any], code: str) -> Optional[Dict[str, Any]]:
    cs = [c for c in board["claims"] if c["code"] == code]
    return cs[-1] if cs else None


def apply(board: Dict[str, Any], line: Dict[str, Any], via: str, who: Optional[str] = None) -> str:
    lapse(board)
    verb, layer, code = line["verb"], int(line["layer"]), clean(line.get("claim"), 8).lower()
    if not re.fullmatch(r"[0-9a-f]{8}", code):
        return f"refused: {verb} L{layer} names no claim code (claim=<8 hex>)"
    t = iso(now())
    ev = {"at": t, "via": via, "what": " ".join(f"{k}={v}" for k, v in line.items() if k not in ("verb", "layer"))}
    c = find(board, code)
    if verb == "RESERVE":
        if line.get("kit") is not None and str(line["kit"]) != str(board.get("kit")):
            return f"refused: line is kit {clean(line['kit'], 12)} and board is {board.get('kit')}"
        st = board["layers"].get(str(layer), {}).get("state")
        if st != "open":
            return f"refused: layer {layer} is not open ({STATE_WORDS.get(st, st) if st else 'not in L0-L29'})"
        held = live_claim(board, layer)
        if held and held["code"] != code:
            return f"refused: layer {layer} is held by {held['code']} ({held['state']}) until {iso(holds_until(held)) or 'judged'}"
        if held:
            return f"L{layer} {code} holds it already"
        mine = [x for x in board["claims"] if x["code"] == code and x["state"] in LIVE]
        if mine:
            return f"refused: claim {code} holds layer {mine[0]['layer']} already: one layer a claim"
        board["claims"].append({
            "code": code,
            "layer": layer,
            "name": clean(line.get("name") or who or "anon", 24),
            "card": clean(line.get("card"), 64),
            "kit": line.get("kit"),
            "via": via,
            "at": t,
            "state": "reserved",
            "events": [{**ev, "verb": verb}],
        })
        return f"L{layer} reserved by {code} ({clean(line.get('name') or who or 'anon', 24)}, {clean(line.get('card'), 48)})"
    if c is None or c["layer"] != layer:
        return f"refused: no claim {code} on layer {layer} (RESERVE first)"
    if verb == "RELEASE":
        if claim_code(str(line.get("secret") or "")) != code:
            return f"refused: RELEASE L{layer} {code} without the claim's secret"
        if c["state"] not in LIVE:
            return f"L{layer} {code} is {c['state']} already"
        c["state"] = "released"
        c["events"].append({**ev, "what": "released (secret verified)", "verb": verb})
        return f"L{layer} released by {code}: open again"
    if c["state"] not in LIVE:
        return f"refused: claim {code} is {c['state']}"
    c["events"].append({**ev, "verb": verb})
    if verb == "START":
        if c["state"] == "reserved":
            c["state"] = "running"
            c["started_at"] = t
        c["bits"] = clean(line.get("bits"), 8)
        if line.get("card"):
            c["card"] = clean(line["card"], 64)
        return f"L{layer} {code} running ({c['bits'] or '?'} bits) until at least {iso(holds_until(c))}"
    if verb == "PROGRESS":
        if c["state"] == "reserved":
            c["state"] = "running"
            c["started_at"] = t
        c["done"] = clean(line.get("done"), 12)
        if parse_iso(line.get("eta")):
            c["eta"] = line["eta"]
        return f"L{layer} {code} {c['done'] or '?'} done, held until {iso(holds_until(c))}"
    if verb == "DONE":
        c["state"] = "submitted"
        c["submitted_at"] = t
        c["bundle_sha256"] = clean(line.get("sha256"), 64)
        c["size"] = clean(line.get("size"), 12)
        link = str(line.get("link") or "")
        c["link"] = link if re.fullmatch(r"https?://[^\s<>\"']{4,2000}", link) else None
        return f"L{layer} {code} submitted ({c['size'] or '?'}, link {'given' if c['link'] else 'missing'})"
    return f"refused: {verb}"


def layer_rows(board: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for key in sorted(board["layers"], key=int):
        L = int(key)
        info = board["layers"][key]
        cfg = layer_config(L)
        c = live_claim(board, L)
        row = {
            "layer": L,
            "page": L + 1,
            "regime": f"{cfg['regime']} (c{cfg['ctx_before']}/r{cfg['min_rel']})",
            "state": info["state"],
            "who": "",
            "card": "",
            "when": "",
            "note": info.get("note", ""),
        }
        if info["state"] == "open" and c:
            row.update({"state": c["state"], "who": f"{c['name']} {c['code']}", "card": c.get("card", ""), "note": ""})
            if c["state"] == "running":
                row["when"] = f"{c.get('done') or '?'}" + (f", ends ~{c['eta']}" if c.get("eta") else "")
            elif c["state"] == "reserved":
                row["when"] = f"start by {iso(holds_until(c))}"
            else:
                row["when"] = c.get("submitted_at") or ""
        elif info["state"] in ("done", "closed"):
            row.update({"who": info.get("by", ""), "card": info.get("card", "")})
        rows.append(row)
    return rows


def grouped(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in rows:
        last = out[-1] if out else None
        if (
            r["state"] in ("waiting", "stopped")
            and last is not None
            and last["state"] == r["state"]
            and last["regime"] == r["regime"]
            and last["note"] == r["note"]
            and last["_to"] + 1 == r["layer"]
        ):
            last["_to"] = r["layer"]
            last["layer"] = f"{last['_from']}–{r['layer']}"
            last["page"] = f"{last['_from'] + 1}–{r['layer'] + 1}"
            continue
        out.append({**r, "_from": r["layer"], "_to": r["layer"]})
    return out


def render_md(board: Dict[str, Any]) -> str:
    kit = read_nf_kit()
    rows = layer_rows(board)
    guide = f"[VOLUNTEERS_LOWER.md](https://github.com/{board['repo']}/blob/main/VOLUNTEERS_LOWER.md)"
    push_board = f"[BOARD.md](https://github.com/{board['repo']}/blob/main/volunteers/BOARD.md)"
    n_done = sum(1 for r in rows if r["state"] == "done")
    n_open = sum(1 for r in rows if r["state"] == "open")
    intro = (
        f"Kit `{board.get('kit', kit.get('NF_KIT', 'nf-1'))}` (`natural_firing_4c`, **Input-Side Natural-Firing: "
        f"\"when a neuron fires\"** — separate from `L30–L59`'s Output-Side Push census in {push_board}). "
        f"Guide: {guide}. Post `CENSUS-NF ...` lines; bundles are `< 5 MB` compressed and contain **zero raw corpus text**. "
        f"Layers count from 0 (page = layer + 1). Progress: **{n_done}/30 done**, **{n_open} open**."
    )
    lines = [
        "# Natural-Firing Census (L0–L29): Which Layer Is Whose",
        "",
        intro,
        "",
        "| Layer | Page | Regime | State | Who | Card | When | Note |",
        "|---:|---:|---|---|---|---|---|---|",
    ]
    for r in grouped(rows):
        lines.append(
            f"| {r['layer']} | {r['page']} | {r['regime']} | {STATE_WORDS.get(r['state'], r['state'])} | "
            f"{r['who']} | {r['card']} | {r['when']} | {clean(r['note'], 140, keep=NOTE_MARKS)} |"
        )
    ended = [c for c in board["claims"] if c["state"] in ("accepted", "rejected")]
    if ended:
        lines += ["", "Judged:", ""] + [
            f"- L{c['layer']} {c['name']} {c['code']}: {c['state']}"
            + (f" ({clean(c.get('note'), 140, keep=NOTE_MARKS)})" if c.get("note") else "")
            for c in ended
        ]
    lines += [
        "",
        f"Holds: {HOLD_RESERVED} h after RESERVE to START; then ETA + {HOLD_GRACE} h; max {HOLD_MAX_DAYS} days. "
        f"Updated {board.get('updated_at') or iso(now())}.",
        "",
    ]
    return "\n".join(lines)


def render_txt(board: Dict[str, Any]) -> str:
    rows = layer_rows(board)
    out = [f"NATURAL-FIRING CENSUS BOARD (L0-L29, kit {board.get('kit')}; separate from L30-L59 Push)"]
    for r in grouped(rows):
        s = STATE_WORDS.get(r["state"], r["state"])
        if r["state"] == "done":
            out.append(f"L{r['layer']} done ({r['who']})")
        else:
            bits = [f"L{r['layer']}", s] + [x for x in (r["who"], r["card"], r["when"]) if x]
            out.append(" ".join(bits))
    n_open = sum(1 for r in rows if r["state"] == "open")
    out += [
        "",
        f"{n_open} open. Guide: https://github.com/{board['repo']}/blob/main/VOLUNTEERS_LOWER.md",
        "reply with the CENSUS-NF line nf_census.sh prints",
    ]
    text = "\n".join(out)
    return text if len(text) <= 2000 else text[:1990] + "\n(cut)"


def render_html(board: Dict[str, Any]) -> str:
    rows = layer_rows(board)
    tr = []
    for r in grouped(rows):
        st = r["state"]
        tr.append(
            f"<tr class='{html.escape(st)}'><td class='n'>{r['layer']}</td><td class='n'>{r['page']}</td>"
            f"<td class='reg'>{html.escape(r['regime'])}</td>"
            f"<td class='st'>{html.escape(STATE_WORDS.get(st, st))}</td><td>{html.escape(r['who'])}</td>"
            f"<td>{html.escape(r['card'])}</td><td>{html.escape(r['when'])}</td><td>{html.escape(r['note'])}</td></tr>"
        )
    n_done = sum(1 for r in rows if r["state"] == "done")
    n_open = sum(1 for r in rows if r["state"] == "open")
    sub = f"{n_done}/30 done, {n_open} open. Input-Side Natural-Firing track (L0–L29), separate from L30–L59 Push."
    return f"""<!doctype html><html><head><meta charset="utf-8">
<style>
:root {{ --vellum:#F6F0E3; --ink:#2B2117; --muted:#6B5D4D; --rubric:#8F2B1E; --gilt:#A07A2E; --gilt-text:#7A5C28; }}
html,body {{ margin:0; background:var(--vellum); color:var(--ink); }}
body {{ font-family:Georgia, serif; font-size:19px; padding:30px 36px; width:1020px; }}
h1 {{ font-weight:600; font-size:30px; margin:0 0 4px; }}
.sub {{ color:var(--rubric); font-style:italic; margin:0 0 16px; }}
table {{ border-collapse:collapse; width:100%; }}
th {{ font-variant:small-caps; letter-spacing:.05em; font-weight:600; color:var(--gilt-text); text-align:left;
      border-bottom:1px solid var(--gilt); padding:4px 8px; }}
td {{ border-bottom:1px solid rgba(160,122,46,.35); padding:5px 8px; vertical-align:top; }}
td.n {{ font-variant-numeric:tabular-nums; text-align:right; width:44px; white-space:nowrap; }}
td.st {{ font-variant:small-caps; white-space:nowrap; }}
td.reg {{ font-family:monospace; font-size:14px; white-space:nowrap; }}
tr.open td.st {{ color:var(--rubric); font-weight:600; }}
tr.done td, tr.closed td, tr.waiting td, tr.stopped td {{ color:var(--muted); }}
.foot {{ margin-top:14px; color:var(--muted); font-size:16px; }}
</style></head><body>
<h1>Natural-Firing Census (L0–L29): Which Layer Is Whose</h1>
<p class="sub">{html.escape(sub)}</p>
<table><tr><th>layer</th><th>page</th><th>regime</th><th>state</th><th>who</th><th>card</th><th>when</th><th>note</th></tr>
{''.join(tr)}</table>
<p class="foot">Guide: <code>VOLUNTEERS_LOWER.md</code> · Updated {html.escape(board.get('updated_at') or iso(now()) or '')}.</p>
</body></html>"""


def _gh(*args: str) -> str:
    got = subprocess.run(["gh", *args], capture_output=True, text=True, timeout=120)
    if got.returncode != 0:
        raise SystemExit(f"gh {' '.join(args[:3])}... failed: {got.stderr.strip()[:400]}")
    return got.stdout


def replay(board: Dict[str, Any], comments: List[List[Any]]) -> List[str]:
    global _POSTED_AT
    seen = set(board.get("seen_comments") or [])
    said = []
    try:
        for cid, login, body, *rest in comments:
            if cid in seen:
                continue
            seen.add(cid)
            _POSTED_AT = parse_iso(rest[0]) if rest and rest[0] else None
            for line in nf_lines(body or ""):
                said.append(f"{login}: " + apply(board, line, "github", who=login))
    finally:
        _POSTED_AT = None
    board["seen_comments"] = sorted(seen)
    return said + lapse(board)


def cmd_render(board: Dict[str, Any], a: argparse.Namespace) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "NF_BOARD.md").write_text(render_md(board), encoding="utf-8")
    txt = render_txt(board)
    (out / "nf_board.txt").write_text(txt + "\n", encoding="utf-8")
    print(f"-> {out / 'NF_BOARD.md'}, {out / 'nf_board.txt'} ({len(txt)} chars)")
    if not a.no_png:
        from scripts.census_board import html_to_png
        if html_to_png(render_html(board), out / "nf_board.png", 1100):
            print(f"-> {out / 'nf_board.png'}")


def show(board: Dict[str, Any]) -> None:
    for r in grouped(layer_rows(board)):
        print(
            f"L{str(r['layer']):<5} p{str(r['page']):<5} {r['regime']:<24} "
            f"{STATE_WORDS.get(r['state'], r['state']):<11} {r['who']:<20} {r['when']}"
            + (f"  {r['note']}" if r["note"] else "")
        )


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Lower-layer Natural-Firing volunteer board (L0-L29)")
    ap.add_argument("--board", default=str(NF_BOARD))
    sub = ap.add_subparsers(dest="cmd")
    init_p = sub.add_parser("init")
    init_p.add_argument("--force", action="store_true")
    p = sub.add_parser("add")
    p.add_argument("text", nargs="+")
    p.add_argument("--via", default="thread")
    p.add_argument("--who", default=None)
    sub.add_parser("sync")
    sub.add_parser("expire")
    s = sub.add_parser("set")
    s.add_argument("code")
    s.add_argument("state", choices=["checking", "accepted", "rejected", "submitted", "lapsed", "released"])
    s.add_argument("--note", default="")
    lp = sub.add_parser("layer")
    lp.add_argument("layer", type=int)
    lp.add_argument("state", choices=list(LAYER_STATES))
    lp.add_argument("--by", default="")
    lp.add_argument("--card", default="")
    lp.add_argument("--note", default="")
    r = sub.add_parser("render")
    r.add_argument("--out", default=str(ROOT_DIR / "volunteers"))
    r.add_argument("--no-png", action="store_true")
    pub = sub.add_parser("publish")
    pub.add_argument("--yes", action="store_true")
    a = ap.parse_args(argv)

    path = Path(a.board)
    if a.cmd == "init":
        if path.exists() and not a.force:
            raise SystemExit(f"{path} already exists (pass --force to reinitialize)")
        board = make_initial_board()
        save(board, path)
        show(board)
        return 0

    board = load(path)
    said = lapse(board) if a.cmd != "sync" else []
    if a.cmd == "add":
        texts = [sys.stdin.read()] if a.text == ["-"] else a.text
        found = 0
        for t in texts:
            for line in nf_lines(t):
                found += 1
                said.append(apply(board, line, a.via, a.who))
        if not found:
            said.append("no CENSUS-NF line in input")
    elif a.cmd == "sync":
        issue = board.get("issue") or board.get("push_board_issue")
        if not issue:
            raise SystemExit("No GitHub issue configured on nf_board.json")
        raw = _gh("api", "--paginate", f"repos/{board['repo']}/issues/{issue}/comments",
                  "--jq", ".[] | [.id, .user.login, .body, .created_at] | @json")
        said += replay(board, [json.loads(ln) for ln in raw.splitlines() if ln.strip()])
    elif a.cmd == "set":
        c = find(board, a.code)
        if c is None:
            raise SystemExit(f"No claim {a.code} on the lower-layer board.")
        c["state"] = a.state
        if a.note:
            c["note"] = a.note
        c.setdefault("events", []).append({"at": iso(now()), "what": f"set {a.state}" + (f": {a.note}" if a.note else "")})
        if a.state == "accepted":
            board["layers"][str(c["layer"])] = {
                "state": "done",
                "by": f"{c['name']} {c['code']}",
                "card": c.get("card", ""),
                "note": a.note,
            }
        said.append(f"L{c['layer']} {c['code']} {a.state}")
    elif a.cmd == "layer":
        if not (0 <= a.layer <= 29):
            raise SystemExit("nf_board manages layers 0-29 only")
        held = live_claim(board, a.layer)
        if held and a.state != "open":
            raise SystemExit(f"Layer {a.layer} is held by {held['code']} ({held['state']})")
        board["layers"][str(a.layer)] = {
            "state": a.state,
            **{k: v for k, v in (("by", a.by), ("card", a.card), ("note", a.note)) if v},
        }
        said.append(f"L{a.layer} {a.state}")

    for s_ in said:
        print(s_)
    if a.cmd in ("add", "sync", "expire", "set", "layer") or (said and a.cmd is None):
        save(board, path)
    if a.cmd == "render":
        save(board, path)
        cmd_render(board, a)
    elif a.cmd == "publish":
        body = render_md(board)
        if not board.get("issue"):
            print("No dedicated GitHub issue set in nf_board.json yet; preview:\n")
            print(body)
        elif not a.yes:
            print(f"Would update {board['repo']}#{board['issue']}:\n\n{body}\n(pass --yes to send)")
        else:
            with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as f:
                f.write(body)
            _gh("issue", "edit", str(board["issue"]), "--repo", board["repo"], "--body-file", f.name)
            os.unlink(f.name)
            print(f"-> {board['repo']}#{board['issue']} updated")
    else:
        show(board)
    return 1 if any(s_.startswith("refused") for s_ in said) else 0


if __name__ == "__main__":
    sys.exit(main())
