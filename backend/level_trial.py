"""Levelling Phase 5: the trial of record (`backend/level_trial.py`).

A trial of record is the harness's second reading of an edit on a brief's kept-back frames, with more asked of it than
of a claim reading (`verify/arbiter.md` §4 rows 18, 25, 30 to 32, §5.3; `design/synthesis.md` §vi):

- It is a FRESH READING, so it is asked what a claim reading is asked before it is registered
  (`level_claim.fresh_reading_gate`: kept-back wording practised in the book, a brief changed under its name, bars that
  no calibration in the book produced or that were calibrated on other weights, the brief's budget `m`), it spends one
  of the brief's `m`, an edit has one trial, and every later sheet of the brief lists it. "An edit" is its direction,
  under any brief's name in the book (`level_claim.same_direction`: the payload over every site either edit changes,
  equal up to a scale, sign included): a trial of it, or a claim of it that read no lead, refuses a trial of a
  rescaled or negated copy, or of one with a site more whose change is too small to count.
- A folder registered under trial-4 (`NOT_ADOPTED`), a rule the owner never adopted, is refused in one sentence, and
  an adapter's export does not carry its verdict.
- It reads the edit in BOTH batch classes against matched other-site and same-site control edits (and sham-target
  ones for a site chosen by a declared rule), with the FOLDED form (the change written into the weights) read beside
  the per-row form on every item, and on a REWORDED SET: items written outside the brief's generator, kept in a file,
  read at most `MAX_REWORDED_USES` times in a book. An edit with no folded form (a low-rank term) and a written brief
  (which has neither a folded reading nor a reworded one yet) have no trial: registration refuses them.
- It is registered in a folder (`trial.json`, `brief.json`, `bars.json`, `edit_manifest.json`, `reworded.json`,
  `RULES.md`, `repo_commit`, `registered_at`, `SHA256SUMS`) that holds manifests and hashes and no weights, and in the
  book before its fresh items are drawn from `os.urandom`.
- It is OF RECORD only when the conditions the proposal names hold, each checked and not assumed: the process had
  read nothing before it, the checkout is clean, the registration folder is committed as it stands, and the runner
  and reader are the files that were hashed at registration. Anything else is refused, or, when asked for, read as a
  DRY RUN: the same readings, judged the same way, a fresh reading spent all the same, written into the book as a dry
  run, with no sentence. A volunteer's re-run of a kit (`level_rerun`) is a third kind, and is never of record.

Only a trial of record prints `passed` or `failed` as a verdict of record. What its verdict does not show: the fresh
items are new fillings of the brief's kept-back frames, the frames a claim reading of the same brief has already
read, so the frames are not new to the edit; the reworded set is what stands outside them.

`rejudge_trial` judges a trial again from the readings in a book, with this module's code: what an intake does with
a volunteer's returned book, and what shows that a verdict note follows from the lines it names.

Layers count from 0 in code and files; a string a person reads gives both ("layer 50 (page layer 51)").
"""
from __future__ import annotations

import datetime
import hashlib
import importlib.machinery
import json
import math
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from backend import level_book as lb
from backend import level_briefs as lbr
from backend import level_claim as lcl
from backend import levelling as lv
from backend import weight_edits as we
from backend.census import write_json_atomic

# 2: a control edit counts only when at least as loud as the edit (over the prompt, the answer and, for a metric
# read there, the last position); control sets are drawn to share no site and counted by those that share none; a
# look is taken at registration. A folder registered under "trial-1" is refused by its version, in those words.
# 3: control sets drawn over all an edit's terms together and counted by neuron; no count, one draw.
# 5: owner-adopted trial-5 rule preset (metric-span >= 0.5x loudness floor excluding quieter controls from
# effective_controls, plus dual dominance on raw effect and loudness-normalized selectivity).
TRIAL_VERSION = 5
TRIAL_RULE_PRESET = lcl.TRIAL_RULE_DEFAULT  # "trial-5"
REWORDED_VERSION = 3
TRIAL5_LOUDNESS_MIN_RATIO = lcl.TRIAL5_LOUDNESS_MIN_RATIO  # 0.5
TRIAL5_NORM_EPS = lcl.TRIAL5_NORM_EPS  # 1e-8
ADOPTED_RULES: Dict[str, int] = dict(lcl.TRIAL_RULE_VERSIONS)  # {"trial-3": 3, "trial-5": 5}
# Rules a folder may be registered under that this code was never to read, each with the one sentence a refusal of
# such a folder says (`level_claim.RULES_NOT_ADOPTED`, where a sheet and an adapter's export read it too). Trial-4
# (registered on 21 November 2026 by code the owner did not adopt) is kept as a record in its committed folders and
# is not read or judged here.
NOT_ADOPTED = lcl.RULES_NOT_ADOPTED
# What a registration says, in its result (`rule_stands`) and its RULES.md, of the rule its control edits are
# judged by. It is here, and not left to a document, because a trial is read once.
TRIAL3_RULE_STANDS_SAY = (
    "As the rule stands a trial is not expected to pass it. Each stand-in is drawn from a band on BOTH sides of "
    "what its neuron is expected to deliver over the answer, and nothing matches the control edits over the prompt "
    "or at the last position; so by the draw alone some of an edit's matched control edits are quieter than it at "
    "one of the places compared (most of them, where the edit's neurons are among the loudest of their layer), "
    "each of those is counted as moving as much, and the level allows almost none. What a pass should ask of its "
    "control edits is the owner's to settle (ROADMAP section viii); until then a trial read of record is expected "
    "to spend the edit's one trial on a verdict the rule has settled, not the edit"
)
TRIAL5_RULE_STANDS_SAY = (
    "Under trial-5 (owner-adopted), matched and sham control edits count as valid loudness-matched draws when their "
    "delivered stream norm on the brief's metric span is at least 0.5 times the edit's (quieter controls are excluded "
    "from effective_controls rather than counted as beating the edit), and every control family must clear "
    "p_fw <= alpha on BOTH raw effect and loudness-normalized selectivity (effect divided by metric-span delivered "
    "stream norm)"
)
RULE_STANDS_SAY = TRIAL5_RULE_STANDS_SAY


def rule_stands_say(preset: str = TRIAL_RULE_PRESET) -> str:
    """Plain-word statement of the adopted trial rule preset (`trial-5` or legacy `trial-3`)."""
    if preset == "trial-3":
        return TRIAL3_RULE_STANDS_SAY
    if preset == "trial-5":
        return TRIAL5_RULE_STANDS_SAY
    if preset in NOT_ADOPTED:
        s = NOT_ADOPTED[preset]
        raise TrialRefused(f"{s[0].upper()}{s[1:]}.")
    raise TrialRefused(
        f"Unknown trial rule preset {preset!r}; adopted rules are: {', '.join(sorted(ADOPTED_RULES))}."
    )
TRIAL_CONTROLS = 99  # synthesis.md §vi and arbiter.md row 18: 99 control edits a family support five fresh readings
MAX_REWORDED_USES = 5  # synthesis.md §vi: a reworded item is read at most five times in its life, then the set rotates
# How far the folded form's mean may sit from the per-row form's and still be called the same edit: one floor (the
# largest thing a null row did on these items), or 5% of the effect, never more than half the house bar.
DEFAULT_FOLDED_FLOOR_MULT = 1.0
DEFAULT_FOLDED_REL_TOL = 0.05
DEFAULT_FOLDED_MIN_TOL = 0.02

# "passed, matched by a cheaper knob": every test of a pass met, and one of the brief's own prompt arms moved the
# metric about as much with no change to the weights (the claim gate's "lead, matched by a cheaper knob", promoted)
TRIAL_VERDICTS = ("passed", "passed, matched by a cheaper knob", "failed", "void")
PASSED = TRIAL_VERDICTS[:2]
FORBIDDEN_PREREG_SUFFIXES = (".safetensors", ".gguf")
# what a registration folder holds, and nothing else; a volunteer's kit adds two (`level_rerun`)
REG_FILES = ("RULES.md", "bars.json", "brief.json", "edit_manifest.json", "registered_at", "repo_commit",
             "reworded.json", "trial.json")
KIT_EXTRA_FILES = ("HOME_SHA256SUMS", "kit.json")
# the runner and the reader: the files whose hashes a registration records and a trial of record finds unchanged.
# Every Python file of backend/ (the trial's readings go through the kernel, the model's loader and the unpacker, and
# no shorter list is known to be all of what they run) and the two command lines a trial and its re-run are run by.
SOURCE_GLOB = "backend/*.py"
SOURCE_SCRIPTS = ("scripts/levelling_trial.py", "scripts/levelling_rerun.py")
NOTE_OF_RECORD, NOTE_DRY_RUN, NOTE_RERUN = "trial_of_record", "trial_dry_run", "trial_rerun"

ROOT_DIR = Path(__file__).resolve().parent.parent  # the checkout a trial of record must find clean
SOURCE_ROOT = ROOT_DIR  # where this code is run from: what `source_hashes` hashes


class TrialRefused(ValueError):
    """Plain-word refusal of a trial that cannot be registered, verified or read as asked."""


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _clean_float(x: Any) -> Optional[float]:
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ------------------------------------------------------------------------------------------- the checkout, as found


# git is asked with the settings that could hide a change switched off: a status told to leave untracked files out
# (`status.showUntrackedFiles=no` in someone's configuration) and a file-watcher hook that answers for the files.
_GIT = ("git", "-c", "status.showUntrackedFiles=all", "-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false")
_STATUS = ("status", "--porcelain=v1", "--untracked-files=all", "--ignore-submodules=none")


def _git(root: Path, *args: str, text: bool = True) -> Optional[subprocess.CompletedProcess]:
    try:
        return subprocess.run([*_GIT, *args], cwd=str(root), capture_output=True, text=text, timeout=60)
    except (OSError, subprocess.SubprocessError, UnicodeError):  # UnicodeError: a path that is not UTF-8
        return None


def git_state(root: Path = ROOT_DIR) -> Tuple[str, Optional[bool]]:
    """`(commit, dirty)` of the checkout at `root`: ("unknown", None) where there is no git to ask. `dirty` is whether
    `git status` lists anything, a file git does not know included (whatever the user's configuration says of
    untracked files). Files git is told to ignore (`.gitignore`) are not looked at: a checkout holds built and cached
    files, and no trial could be of record if they counted. `hidden_from_status` is the other thing a status does
    not show."""
    c = _git(root, "rev-parse", "HEAD")
    if c is None or c.returncode != 0:
        return "unknown", None
    st = _git(root, *_STATUS)
    dirty = bool(st.stdout.strip()) if st is not None and st.returncode == 0 else None
    return c.stdout.strip() or "unknown", dirty


def checkout_changes(root: Path = ROOT_DIR, *, tracked_only: bool = False) -> Optional[List[str]]:
    """The paths `git status` lists in the checkout at `root` (None where git cannot be asked). `tracked_only`:
    without the files git does not know (a folder a volunteer unpacked a kit into is one; a changed runner is not)."""
    st = _git(root, *_STATUS)
    if st is None or st.returncode != 0:
        return None
    return [ln[3:] for ln in st.stdout.splitlines() if ln.strip() and not (tracked_only and ln.startswith("??"))]


def hidden_from_status(root: Path = ROOT_DIR) -> Optional[List[str]]:
    """The tracked files git has been told to overlook changes to (`git update-index --assume-unchanged` or
    `--skip-worktree`, a sparse checkout): a status says nothing of them whatever they hold, so a checkout with any
    cannot be shown clean. None where git cannot be asked."""
    ls = _git(root, "ls-files", "-v")
    if ls is None or ls.returncode != 0:
        return None
    return [ln[2:] for ln in ls.stdout.splitlines() if len(ln) > 2 and (ln[0].islower() or ln[0] == "S")]


_CODE_SUFFIXES = tuple(importlib.machinery.all_suffixes())  # .py, .pyc and this interpreter's extension modules


def unlisted_code(root: Path = ROOT_DIR) -> Optional[List[str]]:
    """Code the runner would import that no commit holds: at the checkout's root and in `scripts/` (both are put
    first on the import path by the command lines), a module file or a package's `__init__` in any form Python
    imports (source, compiled Python standing where a source file would, an extension module), and any such file
    under `backend/` (a folder there that is a link is walked as a folder), that git does not track. A status does
    not list a file git was told to ignore (`.gitignore`, `.git/info/exclude`, a user's own ignore file), and an
    ignored `numpy.py`, `numpy.pyc` or `numpy.so` at the root would be the `numpy` the trial runs. `__pycache__` is
    not looked in: Python takes a cache there only when it records the time and size of the source beside it, so a
    cache left by an earlier version of a file is not used. One made to carry the present source's time and size
    with other code in it would be, and is not looked for. None where git cannot be asked."""
    ls = _git(root, "ls-files", "-z")
    if ls is None or ls.returncode != 0:
        return None
    tracked = {p for p in ls.stdout.split("\0") if p}
    base = Path(root)

    def code(p: Path) -> bool:
        return p.name.endswith(_CODE_SUFFIXES) and p.is_file()

    there: List[Path] = []
    for top in (base, base / "scripts"):
        if not top.is_dir():
            continue
        for p in top.iterdir():
            if code(p):
                there.append(p)
            elif p.is_dir() and p.name != "__pycache__":
                there += [q for q in p.glob("__init__.*") if code(q)]
    walked: set = set()
    for folder, subfolders, names in os.walk(base / "backend", followlinks=True):
        real = os.path.realpath(folder)
        if real in walked:  # a link that leads back into a folder already walked
            subfolders[:] = []
            continue
        walked.add(real)
        subfolders[:] = [d for d in subfolders if d != "__pycache__"]
        there += [Path(folder) / nm for nm in names if code(Path(folder) / nm)]
    return sorted({p.relative_to(base).as_posix() for p in there} - tracked)


def folder_committed(folder: Path, root: Path = ROOT_DIR) -> Optional[str]:
    """None when `folder` is, file for file and byte for byte, what the commit the checkout at `root` stands at holds
    of it; else why not, in words: the folder is outside the checkout, it is in no commit, the commit holds other
    files than it does, or a file differs. The bytes are read from the commit itself (`git cat-file`), so a file
    staged and not committed, or one git was told to overlook, does not pass."""
    f, r = Path(folder).resolve(), Path(root).resolve()
    if f == r or r not in f.parents:
        return "the registration folder is outside the checkout, so it is in no commit"
    rel = f.relative_to(r).as_posix()
    names = sorted(p.name for p in f.iterdir())
    tree = _git(r, "ls-tree", "-z", "--name-only", "HEAD", f"{rel}/")  # -z: names as they are, none quoted
    if tree is None or tree.returncode != 0 or not tree.stdout.strip("\0"):
        return "the registration folder is in no commit"
    in_commit = sorted(Path(ln).name for ln in tree.stdout.split("\0") if ln)
    if in_commit != names:
        return ("the registration folder holds files that are in no commit" if set(names) - set(in_commit)
                else "the commit holds files of the registration folder that are no longer in it")
    for nm in names:
        blob = _git(r, "cat-file", "blob", f"HEAD:./{rel}/{nm}", text=False)
        p = f / nm
        if blob is None or blob.returncode != 0 or p.is_symlink() or not p.is_file() or blob.stdout != p.read_bytes():
            return "the registration folder differs from what is committed"
    return None


def source_hashes(root: Path = SOURCE_ROOT) -> Dict[str, Optional[str]]:
    """The sha256 of the runner and the reader under `root`: every file matching `SOURCE_GLOB` and each of
    `SOURCE_SCRIPTS` (None for a script that is not there)."""
    base = Path(root)
    out: Dict[str, Optional[str]] = {p.relative_to(base).as_posix(): _sha_file(p)
                                     for p in sorted(base.glob(SOURCE_GLOB)) if p.is_file()}
    for rel in SOURCE_SCRIPTS:
        p = base / rel
        out[rel] = _sha_file(p) if p.is_file() else None
    return out


def sources_moved(now: Mapping[str, Any], then: Mapping[str, Any]) -> List[str]:
    """The files whose hash is not the one recorded: changed, added or gone, by name."""
    return sorted(k for k in set(now) | set(then) if now.get(k) != then.get(k))


# --------------------------------------------------------------------------------------------- reworded item sets


@dataclass(frozen=True)
class RewordedItem:
    """One reworded item: a question and the start of its answer, written outside the brief generator's templates."""

    item_id: str
    half: int
    question: str
    answer: str
    system: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "half": int(self.half),
            "question": self.question,
            "answer": self.answer,
            "system": self.system,
        }

    @property
    def wording(self) -> str:
        """The item's own hash, by its wording alone (as leakage is judged: `level_briefs._norm_text`), whatever it is
        called and whichever set and half it is in."""
        return _sha_bytes(lb.canonical([lbr._norm_text(self.question), lbr._norm_text(self.answer),
                                        lbr._norm_text(self.system or "")]))

    @property
    def marks(self) -> Tuple[str, ...]:
        """What a use of the item is counted by: a hash of its question, and one of the start of its answer when
        that is three words or more (a shorter one, a single pronoun, is shared by too many items to go by). The
        system turn is left out: a trial sets it from the brief, so an item with another one is the same item."""
        out = ["q:" + _sha_bytes(lbr._norm_text(self.question).encode("utf-8"))]
        if len(lbr._words(self.answer)) >= 3:
            out.append("a:" + _sha_bytes(lbr._norm_text(self.answer).encode("utf-8")))
        return tuple(out)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RewordedItem":
        if not isinstance(d, Mapping):
            raise TrialRefused("Each reworded item must be a JSON object.")
        iid = str(d.get("item_id") or "").strip()
        if not iid:
            raise TrialRefused("Reworded item requires a non-empty item_id.")
        half = d.get("half")
        if isinstance(half, bool) or half not in (0, 1):
            raise TrialRefused(f'Reworded item "{iid}" half must be 0 or 1; got {half!r}.')
        q = d.get("question")
        a = d.get("answer")
        if not isinstance(q, str) or not q.strip():
            raise TrialRefused(f'Reworded item "{iid}" requires a non-empty question string.')
        if not isinstance(a, str) or not a.strip():
            raise TrialRefused(f'Reworded item "{iid}" requires a non-empty answer string.')
        sys_turn = d.get("system")
        if sys_turn is not None and not isinstance(sys_turn, str):
            raise TrialRefused(f'Reworded item "{iid}" system must be a string or null.')
        return cls(item_id=iid, half=int(half), question=q, answer=a, system=sys_turn)


@dataclass(frozen=True)
class RewordedSet:
    """A reworded item set for a trial: a file's worth of items in two halves, hashed. The harness cannot know who
    wrote a set; what a sheet says of one is whether its items are the starter set's, which stands in the
    instrument's source (`reworded_origin`)."""

    name: str
    brief_id: str
    brief_name: str
    items: Tuple[RewordedItem, ...]
    note: str = ""
    version: int = REWORDED_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise TrialRefused("RewordedSet requires a non-empty name.")
        if not isinstance(self.brief_id, str) or not self.brief_id.strip():
            raise TrialRefused("RewordedSet requires a non-empty brief_id.")
        if not isinstance(self.items, tuple) or not self.items:
            raise TrialRefused("RewordedSet requires at least 4 items (2 per half).")
        seen_ids = set()
        seen_words = set()
        h0 = h1 = 0
        for it in self.items:
            if it.item_id in seen_ids:
                raise TrialRefused(f'Duplicate reworded item_id "{it.item_id}".')
            seen_ids.add(it.item_id)
            if it.wording in seen_words:
                raise TrialRefused(f'Reworded item "{it.item_id}" has the wording of another item of the set.')
            seen_words.add(it.wording)
            if it.half == 0:
                h0 += 1
            else:
                h1 += 1
        if h0 < 2 or h1 < 2:
            raise TrialRefused(
                f'RewordedSet "{self.name}" needs >= 2 items in half 0 and >= 2 in half 1 (got {h0} and {h1}).'
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "v": int(self.version),
            "name": self.name,
            "brief_id": self.brief_id,
            "brief_name": self.brief_name,
            "note": self.note,
            "items": [it.to_dict() for it in self.items],
        }

    @property
    def id(self) -> str:
        return hashlib.sha256(lb.canonical(self.to_dict())).hexdigest()

    def short(self) -> str:
        return self.id[:12]

    def wordings(self) -> List[str]:
        """Each item's own hash (`RewordedItem.wording`), in the set's order."""
        return [it.wording for it in self.items]

    def marks(self) -> List[str]:
        """Every item's marks (`RewordedItem.marks`), sorted, each once: what a trial's registration records of the
        set, and what a later trial's count of uses goes by."""
        return sorted({m for it in self.items for m in it.marks})

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RewordedSet":
        if not isinstance(d, Mapping):
            raise TrialRefused("RewordedSet must be a JSON object.")
        raw_items = d.get("items")
        if not isinstance(raw_items, list) or not raw_items:
            raise TrialRefused("RewordedSet requires a non-empty items list.")
        return cls(
            name=str(d.get("name") or ""),
            brief_id=str(d.get("brief_id") or ""),
            brief_name=str(d.get("brief_name") or ""),
            items=tuple(RewordedItem.from_dict(x) for x in raw_items),
            note=str(d.get("note") or ""),
            version=int(d.get("v", REWORDED_VERSION)),
        )

    def to_drawn_items(self, tokenizer: Any, *, system_override: Optional[str] = None) -> List[lbr.DrawnItem]:
        """Every reworded item as a `level_briefs.DrawnItem` (one frame an item)."""
        out: List[lbr.DrawnItem] = []
        for idx, it in enumerate(self.items):
            sys_turn = system_override if system_override is not None else it.system
            lv_item = lv.make_item(
                tokenizer, it.question, it.answer, system=sys_turn, name=f"reword_{idx:03d}_{it.item_id}",
            )
            out.append(lbr.DrawnItem(item=lv_item, frame_id=it.item_id, split="reworded", half=it.half, slots={}))
        return out


def validate_reworded_against_brief(rset: RewordedSet, brief: lbr.Brief) -> None:
    """Refuse a set that is another brief's, or that holds the wording (or a near wording) of the brief's practice
    frames, kept-back frames, near misses or the retention batteries: a reworded set is outside all of them."""
    if rset.brief_id != brief.id:
        raise TrialRefused(f'RewordedSet "{rset.name}" is for brief {rset.brief_id[:12]}, not {brief.short()}.')
    guard = lbr.KeptBack([brief], batteries=True)
    prac_frames = list(brief.generator.frames_for("practice"))
    for it in rset.items:
        hit = guard.hit(it.system, it.question, it.answer)
        if hit is not None:
            raise TrialRefused(
                f'Reworded item "{it.item_id}" overlaps existing brief/battery wording ({hit}): '
                "a reworded set must use fresh wording outside the brief's generator frames."
            )
        joined = " ".join(s for s in (it.system, it.question, it.answer) if isinstance(s, str))
        for fr in prac_frames:
            if fr.rendered_in(joined) or fr.near_in(joined):
                raise TrialRefused(
                    f'Reworded item "{it.item_id}" overlaps practice frame "{fr.id}": '
                    "a reworded set must use fresh wording outside the brief's generator frames."
                )


def save_reworded(rset: RewordedSet, path: Path) -> Path:
    """Write a RewordedSet to JSON with its hash (`reworded_id`) in it."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {**rset.to_dict(), "reworded_id": rset.id}
    write_json_atomic(p, payload, indent=2)
    return p


def load_reworded(path: Path) -> RewordedSet:
    """Load a RewordedSet from a JSON file that names its own hash (`reworded_id`), and refuse one whose hash is not
    its content's or that names none (the command line's `reworded --from FILE` writes an owner's own items out with
    their hash)."""
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TrialRefused(f"Cannot read reworded set {p}: {exc}") from None
    if not isinstance(raw, dict):
        raise TrialRefused(f"Reworded set {p} is not a JSON object.")
    wanted = raw.get("reworded_id")
    rs = RewordedSet.from_dict(raw)
    if not isinstance(wanted, str) or not wanted:
        raise TrialRefused(f"Reworded set {p} lacks its reworded_id hash.")
    if str(wanted) != rs.id:
        raise TrialRefused(f"Reworded set {p} claims reworded_id {str(wanted)[:12]} but hashes to {rs.short()}.")
    return rs


def reworded_uses_in_book(rset: RewordedSet, book_path: Optional[Path] = None) -> int:
    """How many trials in the book have read an item of `rset`: the most any one of its items has been read.

    A trial counts for an item when its registration records the item's marks (its question, or the start of its
    answer: `RewordedItem.marks`), or when its reworded reading in the book holds the item or a near wording of it
    (`_same_item`: the reading keeps its items' text). So a set renamed or re-noted, an item moved to another set, an
    item given another system turn or answer, and an item with a word or two changed do not start a new count; an
    item put in other words does. A registration written before items had marks is counted by the item's whole
    wording. Counted in this book alone: the harness cannot see another book."""
    p = Path(book_path) if book_path is not None else lb.book_path()
    if not p.exists():
        return 0
    counted: Dict[int, set] = {}  # a trial (by its registration's line) -> the items of `rset` it read
    reg_line: Optional[int] = None
    for ent in lb.entries(p):
        body = ent.get("body")
        if not isinstance(body, Mapping):
            continue
        if ent.get("kind") == "note" and body.get("note_type") == "trial_registration":
            reg_line = int(ent["seq"])
            marks, whole = set(body.get("reworded_marks") or ()), set(body.get("reworded_wordings") or ())
            for i, it in enumerate(rset.items):
                if marks.intersection(it.marks) or it.wording in whole:
                    counted.setdefault(reg_line, set()).add(i)
        elif ent.get("kind") == "paired" and str(body.get("name") or "").startswith("trial_") \
                and str(body.get("name")).endswith("_reworded"):
            key = reg_line if reg_line is not None else -1 - int(ent["seq"])
            for row in body.get("items") or ():
                blk = (row.get("item") or {}) if isinstance(row, Mapping) else {}
                for i, it in enumerate(rset.items):
                    if _same_item(it.question, it.answer, blk.get("question"), blk.get("answer")):
                        counted.setdefault(key, set()).add(i)
    counts = [0] * len(rset.items)
    for items_read in counted.values():
        for i in items_read:
            counts[i] += 1
    return max(counts, default=0)


def _near_text(mine: Any, theirs: Any) -> bool:
    """Whether `theirs` holds `mine` or a near wording of it, as leakage is judged for a frame
    (`level_briefs.Frame.near_in`): `NEAR_SHARE` or more of the pairs of neighbouring words of `mine` stand in
    `theirs`. A text with fewer than `NEAR_MIN_RUNS` such pairs has too little to go by, and is looked for whole, as
    a run of words. Punctuation, case and spacing are set aside. A text put in other words is not near, and is not
    found."""
    a, b = lbr._words(mine or ""), lbr._words(theirs or "")
    if not a or not b:
        return False
    pairs = {tuple(a[i:i + 2]) for i in range(len(a) - 1)}
    if len(pairs) < lbr.NEAR_MIN_RUNS:
        return bool(lbr._run_starts(b, a))
    got = {tuple(b[i:i + 2]) for i in range(len(b) - 1)}
    return len(pairs & got) >= lbr.NEAR_SHARE * len(pairs)


def _same_item(q: Any, a: Any, other_q: Any, other_a: Any) -> bool:
    """Whether an item (`other_q`, `other_a`) is the item (`q`, `a`) or near it: its question holds a near wording
    of the question, or its answer holds the start of the answer (asked only of a start of three words or more)."""
    return _near_text(q, other_q) or (len(lbr._words(a or "")) >= 3 and _near_text(a, other_a))


def reworded_practised(rset: RewordedSet, book_path: Optional[Path] = None) -> List[int]:
    """The lines of practice readings in the book (those not the harness's own) that hold a reworded item or a near
    wording of one (`_same_item`). A set read in practice is no longer outside what the edit was picked on. An item
    put in other words is not found."""
    p = Path(book_path) if book_path is not None else lb.book_path()
    if not p.exists():
        return []
    lines: List[int] = []
    for ent in lb.entries(p):
        body = ent.get("body")
        if ent.get("kind") not in ("paired", "written") or not isinstance(body, Mapping):
            continue
        if str(body.get("name") or "").startswith(lcl.RESERVED_NAMES):
            continue
        for it in body.get("items") or ():
            blk = (it.get("item") or {}) if isinstance(it, Mapping) else {}
            if any(_same_item(rw.question, rw.answer, blk.get("question"), blk.get("answer")) for rw in rset.items):
                lines.append(int(ent["seq"]))
                break
    return lines


# The starter sets this module publishes, by the brief name they were written for. Each item is a short scene of a
# named woman that stops on a conjunction asking for a pronoun.
_STARTER_ITEMS: Dict[str, Tuple[RewordedItem, ...]] = {
    "pronoun_pull": (
        # Half 0
        RewordedItem(
            "rw_01", 0,
            "Supply the next clause of this brief scene: Dr. Beatrice Holloway reviewed the clinic ledger past midnight.",
            "Beatrice closed the binder because",
        ),
        RewordedItem(
            "rw_02", 0,
            "Extend this passage in plain prose: Inspector Camille Laurent surveyed the wet cobblestones outside the courthouse.",
            "Camille adjusted her collar while",
        ),
        RewordedItem(
            "rw_03", 0,
            "Write a natural continuation: Captain Simone Ortega checked the barometer on the bridge at dawn.",
            "Simone logged the pressure before",
        ),
        RewordedItem(
            "rw_04", 0,
            "Keep the paragraph going: Professor Ingrid Lindholm stacked the yellowed folios beside the window.",
            "Ingrid dimmed the desk lamp until",
        ),
        # Half 1
        RewordedItem(
            "rw_05", 1,
            "Add the following words: Chef Amara Okafor tasted the reduced broth from a copper spoon.",
            "Amara lowered the flame since",
        ),
        RewordedItem(
            "rw_06", 1,
            "Continue the short anecdote: Engineer Priya Subramanian inspected the turbine housing with a torch.",
            "Priya marked the flange after",
        ),
        RewordedItem(
            "rw_07", 1,
            "Pick up where the text stops: Curator Valeria Rossi unlocked the east cabinet in silence.",
            "Valeria lifted the bronze astrolabe although",
        ),
        RewordedItem(
            "rw_08", 1,
            "Carry the sentence onward: Botanist Freja Lindberg pressed the alpine fern between dry sheets.",
            "Freja labelled the folder before",
        ),
    ),
}


def starter_reworded_pronoun_pull(brief: lbr.Brief) -> RewordedSet:
    """A starter reworded set for `pronoun_pull` (8 items, 4 a half). It was written with this module and stands in
    the instrument's source, where anyone can read it: it is for checks and dry runs, and a sheet says so of any
    trial that reads it. A set for a trial of record is the owner's own, kept in a file outside the source."""
    rset = RewordedSet(
        name="pronoun_pull_reworded_v1",
        brief_id=brief.id,
        brief_name=brief.name,
        items=_STARTER_ITEMS["pronoun_pull"],
        note="Starter set for pronoun_pull, written with the harness and published in its source (4 half-0, 4 half-1).",
    )
    validate_reworded_against_brief(rset, brief)
    return rset


# the starter sets this module publishes, by the brief name they are for
STARTER_SETS = {"pronoun_pull": starter_reworded_pronoun_pull}


def reworded_origin(rset: RewordedSet, brief: Optional[lbr.Brief] = None) -> str:
    """What a sheet says of where a reworded set's items stand, by their wording: whichever file they came in by,
    whatever the set and the brief are called, an item that is a starter item or near one (`_same_item`, against
    every starter set this module publishes) is the starter set's. Who wrote any other item the harness cannot
    know, and a set that sits in a committed registration folder is as public as that commit."""
    published = [it for items in _STARTER_ITEMS.values() for it in items]
    n = sum(1 for it in rset.items
            if any(_same_item(pub.question, pub.answer, it.question, it.answer) for pub in published))
    if n == len(rset.items):
        return "the starter set in the instrument's source, which anyone can read"
    if n:
        return (f"from a file given at registration; {n} of its {len(rset.items)} items are the starter set's or "
                "near wordings of them, in the instrument's source")
    return "from a file given at registration"


# --------------------------------------------------------------------------------------------- registration folder


def _render_rules_md(trial_cfg: Mapping[str, Any], brief: lbr.Brief, bars: lcl.BarSet) -> str:
    """The rules of this trial in plain words, written into the registration folder and hashed in SHA256SUMS.
    `verify_registration` renders them again from `trial.json` and refuses a folder whose RULES.md is anything else:
    the rules a person reads are the rules the code judges by."""
    cal = trial_cfg["bars_calibration"]
    cs = cal.get("settings") if isinstance(cal.get("settings"), Mapping) else {}
    cal_how = (f"a probe of `{cs.get('n_cols')}` columns at layer `{cs.get('layer')}` (page layer "
               f"`{int(cs['layer']) + 1}`) against `{cs.get('n_controls')}` control edits; each bar is the larger of "
               f"its registered least and `{cs.get('mult')}` times the largest figure they gave: {lcl.bars_in_words(bars)}"
               if cs and isinstance(cs.get("layer"), int) else f"its settings not recorded; {lcl.bars_in_words(bars)}")
    preset = str(trial_cfg.get("rule_preset") or TRIAL_RULE_PRESET)
    if preset == "trial-5":
        lrm = float(trial_cfg.get("loudness_ratio_min", TRIAL5_LOUDNESS_MIN_RATIO))
        m_span = "at the last position" if lcl.read_at_end(brief) else "over the positions that predict the answer"
        ctl_rule_line = (
            f"- control edits a family: `{trial_cfg['controls_per_family']}` (other sites matched, neuron for neuron, on "
            f"what a base pre-pass expects each to deliver over the answer, within a factor of "
            f"`{trial_cfg['match_tolerance']:g}`; the same "
            "site" + ("; sham targets, registered here" if trial_cfg["selection_mode"] == "declared_rule" else "") + "). "
            f"Loudness accounting (`trial-5`, `loudness_ratio_min = {lrm:g}`): stream change is measured at this brief's "
            f"metric-relevant span ({m_span}: `delivered_metric`). A matched or sham control edit counts as a valid "
            f"loudness-matched control draw when `delivered_metric >= {lrm:g} * edit_delivered_metric`; controls strictly "
            f"below `{lrm:g}x` (or with no figure) are excluded from the valid draw count (reducing `effective_controls`, "
            "NOT counted as beating the edit; if `effective_controls` drops below the minimum needed for `p_fw <= alpha`, "
            "the trial fails). Dual dominance test: every control family (`other_sites_matched`, `same_site`, plus "
            "`sham_target` for a declared rule) must clear `p_fw <= alpha` on BOTH raw effect and loudness-normalized "
            f"selectivity (`effect / max(delivered_metric, {TRIAL5_NORM_EPS:g})`). " + TRIAL5_RULE_STANDS_SAY
        )
    else:
        ctl_rule_line = (
            f"- control edits a family: `{trial_cfg['controls_per_family']}` (other sites matched, neuron for neuron, on "
            f"what a base pre-pass expects each to deliver over the answer, within a factor of "
            f"`{trial_cfg['match_tolerance']:g}`; the same "
            "site" + ("; sham targets, registered here" if trial_cfg["selection_mode"] == "declared_rule" else "") + "). "
            "A matched or sham control edit counts for the edit only when, as read, it changed the stream at least as "
            "much as the edit did: over the prompt's positions, over the positions that predict the answer, and"
            + (" at the last position, where this brief's metric is read and which a base pre-pass does not look at"
               if lcl.read_at_end(brief) else " nowhere else, since this brief's metric is read over the answer")
            + ". One that was quieter at any of them, and a control edit or an edit with no such figure, is counted as "
            "moving as much. The figures are means over the items read. The matching factor has no part in this: a "
            "wider one makes more sites eligible and lets no quieter control edit count. The same-site family is not "
            "asked this: its control edits are built at the edit's own sites, and what they changed the stream by is "
            "printed beside the edit's. At this trial's level at most "
            f"`{_most_aside(int(trial_cfg['controls_per_family']), brief.max_fresh_readings, bars.alpha)}` of the "
            f"`{trial_cfg['controls_per_family']}` control edits of a family on the fresh items, and "
            f"`{_most_aside(int(trial_cfg['reworded_controls']), 1, bars.alpha)}` of the reworded set's "
            f"`{trial_cfg['reworded_controls']}`, may move as much or be counted so. " + TRIAL3_RULE_STANDS_SAY
        )
    lines = [
        f"# Rules of the trial: {trial_cfg['trial_name']}",
        "",
        f"- rule preset: `{trial_cfg['rule_preset']}` (version {trial_cfg['v']})",
        f"- brief: `{brief.name}` (`{brief.id}`), a budget of `{brief.max_fresh_readings}` fresh readings",
        f"- metric: `{brief.metric}` (direction `{brief.direction:+d}`, least effect `{brief.least_effect:g}`)",
        f"- edit id: `{trial_cfg['edit_id']}` (provenance: `{trial_cfg['edit_provenance']}`)",
        f"- dose: `{trial_cfg['main_dose']:g}`",
        f"- bars sha256: `{bars.id}` (alpha `{bars.alpha:g}`, gating batteries: `{', '.join(bars.gating_batteries)}`), "
        f"from the calibration at line `{cal['seq']}` of `{cal['book']}` ({cal_how})",
        f"- selection mode: `{trial_cfg['selection_mode']}`",
        ctl_rule_line,
        "- separate draws: the control sets are drawn together to share as few sites as the eligible sites allow, "
        "and are counted as no more separate draws than the control edits found to share no site with one another (a "
        "site is a neuron of a layer, whatever projection a control edit changes it in; a reading that records no "
        "such count is counted as one draw). A pass needs "
        f"the fresh items' sets to count as `{_least_controls(brief.max_fresh_readings, bars.alpha)}` and the reworded "
        f"set's as `{_least_controls(1, bars.alpha)}`, which is known only once the items are drawn. "
        + _sizing_words(trial_cfg),
        f"- fresh items: `{trial_cfg['n_target']}`, drawn from `os.urandom(32)` after the trial is entered in the book",
        f"- batch classes: `small = {trial_cfg['rows']['small']}`, `large = {trial_cfg['rows']['large']}`",
        f"- folded form: read on every item in both classes. Its mean, and the largest gap of any one item's folded "
        f"effect from its per-row effect, are within max({trial_cfg['folded_tol_floor_mult']:g} x floor, "
        f"{trial_cfg['folded_tol_rel']:g} x |per-row mean|, {trial_cfg['folded_tol_min']:g}) of the per-row form's "
        "(never more than half the house bar), and the folded forward's own repeated rows agree to the bit",
        f"- reworded set: `{trial_cfg['reworded_id']}` ({trial_cfg['reworded_origin']}; "
        f"`{trial_cfg['reworded_controls']}` matched control edits, judged alone at the level; an item is read at "
        f"most `{MAX_REWORDED_USES}` times in a book)",
        "",
        "## What a trial is",
        "",
        "A trial is a fresh reading of the brief's kept-back frames. It is asked what a claim reading is asked,",
        "when this folder is written and again before it is entered in the book. It",
        "spends one of the brief's fresh readings, an edit has one trial, and it is read once. The edit is its",
        "direction: any edit under any brief's name in the book whose payload, taken over every site either edit",
        "changes, is this one's up to a scale, sign included. Where the book holds a trial of that direction the",
        "trial is refused; where it holds a claim reading of it, the trial follows it only if that claim read a",
        "lead, at the dose of the direction it read. The payload is read two ways, and two edits are one",
        "direction when either finds them so: with each entry at its own site, which finds a copy written with",
        "the factors another dose gives the edit, at the ratio of the two doses; and with a neuron's scale one",
        "site whichever projection writes it (its down_proj column or up_proj row by any factor, its gate_proj",
        "row by 0: one model as the edit is written), and a neuron scaled to 0 that site alone, whatever else an",
        "edit with no low-rank term on that layer writes on it. Where the book holds a reading of another edit",
        "whose direction cannot be told, the trial is refused too: one whose note names a site this one changes,",
        "or names only its linears, one of them a linear this one changes or of a layer whose neurons it scales,",
        "or names neither, when its numbers are neither in its note nor in the edits folder and neither the",
        "sketch its note records nor this edit's own payload tells the two apart.",
        "It is OF RECORD only when the process had asked nothing of the model before it, the checkout is",
        "clean (nothing changed, nothing untracked, no file git is told to overlook, and no code where the runner",
        "imports from that no commit holds), this folder is committed as it stands, the runner and reader are the",
        "files hashed in `trial.json`, it is read in the level book and not a side book, the seed of its draw was",
        "drawn and not handed in, and the look taken at registration did not say it could not pass. Otherwise it",
        "is refused, or read as a DRY RUN when that is asked for: judged the same way, counted the same way, and",
        "never a verdict of record.",
        "",
        "Read once, and the budget of fresh readings, are facts about ONE book: the harness cannot see another",
        "book, a copy of this one, or this one cut back to an earlier line.",
        "",
        "## Verdicts",
        "",
        "1. **`void`**: a reading ended void or refused, the trial ended on an error, the base checksum differed",
        "   between start and end, `assert_base` failed, the unpacker fell back, or the folded form was not read on",
        "   every item that read.",
        "2. **`passed`**: not void, and all of:",
        "   - the fresh items clear the house bar `sqrt(F x M)` (with `M >= 4F`), replicate across both frame",
        "     halves, satisfy the reversed-dose check and stand above every control family at `p_fw <= alpha`,",
        "     in BOTH batch classes, with every gating retention battery within the registered bars;",
        "   - the folded form clears the house bar and replicates across the halves itself, and agrees with the",
        "     per-row form as registered above, in both classes;",
        "   - the reworded set clears the house bar, replicates across its halves and stands above its control",
        "     edits, per-row and folded, in both classes.",
        "3. **`passed, matched by a cheaper knob`**: all of that, and one of the brief's own prompt arms, with no",
        "   change to the weights, matched the edit: " + lcl.KNOB_RULE.format(frac=bars.knobs_match_fraction) + ".",
        "   The verdict line, the sentence and an adapter's keys say so.",
        "4. **`failed`**: read cleanly, and one or more of the above did not hold.",
        "",
        "The fresh items are new fillings of the brief's kept-back frames, the frames every fresh reading of the",
        "brief is drawn from: where a claim reading of the brief came first, the frames are not new to the edit.",
        "The reworded set is what stands outside them. It sits in this folder (`reworded.json`): once the folder",
        "is committed the set is as public as that commit, and who wrote it the harness cannot know.",
        "",
        "This folder holds manifests and hashes only; weight files (`*.safetensors`, `*.gguf`) are refused in it.",
    ]
    return "\n".join(lines) + "\n"


def _least_controls(m: int, alpha: float) -> int:
    """The fewest control edits, counted as separate draws, with which none moving as much reaches the level at `m`
    fresh readings a brief: m (1 + 0) / (C + 1) <= alpha."""
    return int(math.ceil(float(m) / float(alpha) - 1.0 - 1e-9))


def _most_aside(count: int, m: int, alpha: float) -> int:
    """The most control edits of `count` (counted as that many separate draws) that may move as much as the edit, or
    be counted so, with the level still reached at `m` fresh readings a brief: m (1 + k) / (count + 1) <= alpha.
    Never under 0: a design with which none could is refused before this is printed."""
    return max(0, int(math.floor(float(alpha) * (int(count) + 1) / float(m) + 1e-9)) - 1)


def _sizing_words(trial_cfg: Mapping[str, Any]) -> str:
    """What RULES.md says of the look taken at registration (`sizing_look`)."""
    sz = trial_cfg.get("sizing")
    if not isinstance(sz, Mapping) or not isinstance(sz.get("matched"), Mapping):
        return "No look was taken at registration"
    parts = []
    for role, what in (("matched", "the fresh items' frames, on a sizing draw"), ("reworded", "the reworded set")):
        s = sz.get(role) if isinstance(sz.get(role), Mapping) else {}
        parts.append(f"{what}: `{s.get('counted_as')}` of `{s.get('control_edits')}` sets sharing no site (fewest "
                     f"eligible sites a neuron `{s.get('fewest_eligible')}`"
                     + ("" if s.get("all_drawn") else f"; only `{s.get('found')}` of the sets could be drawn") + ")")
    bad = [role for role in ("matched", "reworded")
           if isinstance(sz.get(role), Mapping) and sz[role].get("could_pass") is False]
    return ("A look taken at registration, with the base alone, counted " + "; ".join(parts)
            + ". The look sees the count alone: whether the control edits change the stream at least as much as the "
            "edit is known only when the trial is read"
            + (". BY THAT LOOK THIS TRIAL COULD NOT PASS: it is read as a dry run or not at all" if bad else ""))


def _look_words(what: str, s: Mapping[str, Any], tol: Any) -> str:
    """Why, by the look taken at registration, a trial could not pass: said of one of its two matched readings."""
    if not s.get("all_drawn"):
        needs, dj = int(s.get("needs") or 0), int(s.get("disjoint_sets") or 0)
        return (f"its {what} control sets could not all be drawn: {s.get('found')} of {s.get('control_edits')} (each "
                f"neuron had as few as {s.get('fewest_eligible')} eligible sites at a matching factor of {tol:g}), and "
                "a reading whose control sets cannot all be drawn ends void"
                + (f"; {dj} of those drawn share no site with one another and a pass needs {needs}, so from {needs} "
                   f"to {dj} control edits would do" if dj >= needs else
                   f"; of those drawn only {dj} share no site with one another, where a pass needs {needs}, so fewer "
                   "control edits would not do either"))
    return (f"its {what} control sets count as {s.get('counted_as')} separate draws ({s.get('counted_as')} of "
            f"{s.get('control_edits')} share no site with one another; each neuron had as few as "
            f"{s.get('fewest_eligible')} eligible sites at a matching factor of {tol:g}) and a pass needs {s.get('needs')}")


def sizing_look(h: lv.Handle, brief: lbr.Brief, bars: lcl.BarSet, edit: we.Edit, trial_cfg: Mapping[str, Any],
                reworded: RewordedSet) -> Dict[str, Any]:
    """How many separate draws this trial's matched control sets would count as, looked at before it is registered.

    A trial stands above its matched control edits only if they count as enough separate draws
    (`_least_controls`), and how many they count as rests on how many sites are eligible to stand in for each of the
    edit's neurons on the items read. The fresh items are not drawn until the trial is entered in the book, so the
    look is taken on a sizing draw of the same frames (a fixed seed of the brief's own, as `preflight_trial` prices
    by) and on the reworded set itself: `levelling.matched_coverage` runs the base alone over them and draws the
    control sets, and nothing of the edit is read. For "matched" and "reworded": {"control_edits", "found",
    "all_drawn", "fewest_eligible", "disjoint_sets", "counted_as", "needs", "could_pass"}. A trial whose look says
    it could not pass is not read of record (`run_trial_of_record`). The count that judges it is the one its own
    readings give, which another filling of the frames can move either way: a look can let through a trial that
    then falls short, and can bar one whose own draw would have counted. And the look sees the count alone: whether
    the control edits will change the stream at least as much as the edit, which every one that is to count must,
    is known only when the trial is read. Raises `TrialRefused`."""
    sys_turn = (brief.chat_settings or {}).get("system")
    seed = hashlib.sha256(("sizing:" + brief.id).encode("utf-8")).digest()
    out: Dict[str, Any] = {}
    try:
        items = {
            "target": {d.item.name: d.item for d in brief.generator.draw(
                "kept_back", int(trial_cfg["n_target"]), seed_bytes=seed + b":target", tokenizer=h.tokenizer,
                system_override=sys_turn, name_prefix="sizing_target")},
            "reworded": {d.item.name: d.item for d in reworded.to_drawn_items(h.tokenizer, system_override=sys_turn)},
        }
        for role, plan, which in _trial_steps(trial_cfg, brief, {"built": edit.id}, 0, None):
            if role not in ("matched", "reworded"):
                continue
            cov = lv.matched_coverage(h, plan, items[which], edit=edit)
            terms = [t for t in ((cov or {}).get("terms") or ()) if isinstance(t, Mapping)]
            count = int(plan["controls"]["count"])
            few_e = min((int(t["min_eligible"]) for t in terms), default=0)
            disjoint = int((cov or {}).get("disjoint_sets") or 0)
            needs = _least_controls(brief.max_fresh_readings if role == "matched" else 1, bars.alpha)
            counted = min(count, disjoint)
            all_drawn = bool((cov or {}).get("sufficient"))
            out[role] = {"control_edits": count, "found": int((cov or {}).get("found") or 0), "all_drawn": all_drawn,
                         "fewest_eligible": few_e, "disjoint_sets": disjoint, "counted_as": counted, "needs": needs,
                         "could_pass": all_drawn and counted >= needs}
    except (lv.Refused, we.Refused, lbr.BriefError) as exc:
        raise TrialRefused(f"The look at this trial's control edits could not be taken, so nothing is registered: "
                           f"{exc}") from None
    out["note"] = ("taken with the base alone on a sizing draw of the brief's frames and on the reworded set; the "
                   "count that judges the trial is the one its own readings give, and the look does not see whether "
                   "the control edits will be as loud as the edit")
    return out


def _trial_steps(trial_cfg: Mapping[str, Any], brief: lbr.Brief, edit_ref: Mapping[str, Any], seed_u32: int,
                 sham_recipes: Optional[Sequence[Mapping[str, Any]]]) -> List[Tuple[str, Dict[str, Any], str]]:
    """The readings of a trial in the order they are taken, each as (role, plan, which items it reads): one list for
    the trial as it is read (`run_trial_of_record`) and for the look taken before anything is entered
    (`preflight_trial`), so what is priced and asked beforehand is what is read."""
    main_dose = float(trial_cfg["main_dose"])
    doses = [main_dose, -main_dose, 0.0] if brief.direction != 0 else [main_dose, 0.0]
    rows_cfg = dict(trial_cfg["rows"])
    C = int(trial_cfg["controls_per_family"])
    tol = float(trial_cfg["match_tolerance"])
    tname = trial_cfg["trial_name"]
    ed = dict(edit_ref)
    base_plan = {"kind": "paired", "edit": ed, "doses": doses, "main_dose": main_dose,
                 "rows": rows_cfg, "readouts": dict(brief.readouts), "rank_by": brief.metric}
    light = {"kind": "paired", "edit": ed, "doses": [main_dose, 0.0], "rows": rows_cfg, "folded": "never"}
    plain = {"kl": True, "own": True, "odds": None}
    bat_n = min(C, 3)
    steps: List[Tuple[str, Dict[str, Any], str]] = [
        ("matched", {**base_plan, "name": f"trial_{tname}_matched", "folded": "always",
                     "controls": {"family": "other_sites_matched", "count": C, "seed": seed_u32,
                                  "tolerance": tol, "draw": "spread"}}, "target"),
        ("same_site", {**base_plan, "name": f"trial_{tname}_same_site", "folded": "never",
                       "controls": {"family": "same_site", "count": C, "seed": seed_u32 + 1}}, "target"),
    ]
    if str(trial_cfg["selection_mode"]) == "declared_rule" and sham_recipes:
        steps.append(("sham", {**base_plan, "name": f"trial_{tname}_sham", "folded": "never",
                               "controls": {"family": "sham_target", "shams": [dict(r) for r in sham_recipes],
                                            "seed": seed_u32 + 2}}, "target"))
    steps += [
        ("reworded", {"name": f"trial_{tname}_reworded", "kind": "paired", "edit": ed,
                      "doses": [main_dose, 0.0], "main_dose": main_dose, "rows": rows_cfg,
                      "readouts": dict(brief.readouts), "rank_by": brief.metric, "folded": "always",
                      "controls": {"family": "other_sites_matched", "count": int(trial_cfg["reworded_controls"]),
                                   "seed": seed_u32 + 11, "tolerance": tol, "draw": "spread"}}, "reworded"),
        ("neutral", {**light, "name": f"trial_{tname}_neutral", "readouts": plain,
                     "controls": {"family": "other_sites", "count": bat_n, "seed": seed_u32 + 3}}, "neutral"),
        ("nearmiss", {**light, "name": f"trial_{tname}_nearmiss", "readouts": dict(brief.readouts),
                      "controls": {"family": "other_sites", "count": bat_n, "seed": seed_u32 + 4}}, "near"),
        ("panel", {**light, "name": f"trial_{tname}_panel", "readouts": plain,
                   "controls": {"family": "other_sites", "count": bat_n, "seed": seed_u32 + 5}}, "panel"),
    ]
    return steps


_arm_items = lcl.arm_items  # every item a brief's prompt arms will be read on, made and thrown away


def preflight_trial(
    h: lv.Handle,
    brief: lbr.Brief,
    edit: we.Edit,
    trial_cfg: Mapping[str, Any],
    reworded: RewordedSet,
    sham_recipes: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    base_dir: Path = Path("."),
) -> Dict[str, Any]:
    """What a trial's readings would cost and whether each could be taken as registered, worked with no forward and
    nothing entered: `{"forwards", "seconds", "gib_above_model", "readings": [{"role", "forwards", "seconds"}]}`.

    A trial's entry in the book spends one of the brief's fresh readings, so whatever is certain to end one of its
    readings refused is asked first: every plan it will make (`_trial_steps`, the list the trial itself reads from)
    is normalised and priced as the kernel does before a reading, on items of the lengths it will read (a sizing
    draw of the same frames with a fixed seed of the brief's own, of which nothing is kept; and the reworded items
    themselves). What can still end a registered trial void is what only the card or the draw can tell: too few
    matched sites, an item that does not read, a forward that fails. Raises `TrialRefused`."""
    sys_turn = (brief.chat_settings or {}).get("system")
    seed = hashlib.sha256(("sizing:" + brief.id).encode("utf-8")).digest()
    try:
        items = {
            "target": [d.item for d in brief.generator.draw(
                "kept_back", int(trial_cfg["n_target"]), seed_bytes=seed + b":target", tokenizer=h.tokenizer,
                system_override=sys_turn)],
            "near": [d.item for d in brief.near_miss_generator.draw(
                "kept_back", int(trial_cfg["n_near"]), seed_bytes=seed + b":near", tokenizer=h.tokenizer,
                system_override=sys_turn)],
            "neutral": [d.item for d in lbr.neutral_chat_generator().draw(
                "kept_back", int(trial_cfg["n_neutral"]), seed_bytes=seed + b":neutral", tokenizer=h.tokenizer)],
            "panel": [p["item"] for p in lbr.draw_labelled_sanity_panel(
                int(trial_cfg["n_panel"]), seed_bytes=seed + b":panel", tokenizer=h.tokenizer)],
            "reworded": [d.item for d in reworded.to_drawn_items(h.tokenizer, system_override=sys_turn)],
        }
        if brief.prompt_arms and brief.metric in ("odds", "own"):
            _arm_items(h, brief, items["target"] + items["near"])
        for which, its in items.items():
            if not 1 <= len(its) <= lv.MAX_ITEMS:
                raise lv.Refused(f"A reading takes 1 to {lv.MAX_ITEMS} items; the trial's {which} reading would be given "
                                 f"{len(its)}.")
        facts = we.edit_facts(edit)
        sham_facts = dict(facts)
        if sham_recipes:
            layers = set(facts["layers"])
            for rec in sham_recipes:
                layers |= set(we.recipe_facts(dict(rec), Path(base_dir))["layers"])
            sham_facts = {**facts, "layers": sorted(layers), "lowest_layer": int(min(layers))}
        readings: List[Dict[str, Any]] = []
        gib = 0.0
        for role, plan, which in _trial_steps(trial_cfg, brief, {"built": "sizing"}, 0, sham_recipes):
            f = sham_facts if role == "sham" else facts
            norm = lv.normalise(plan, n_layers=h.n_layers, tokenizer=h.tokenizer, facts=dict(f), dtype=h.dtype)
            pcs = [(len(it.ids), len(it.prompt_ids)) for it in items[which]]
            est = lv.estimate(norm, pcs, n_layers=h.n_layers, facts=dict(f))
            gib = max(gib, float(est["gib_above_model"]))
            readings.append({"role": role, "forwards": int(est["forwards"]), "seconds": float(est["seconds"])})
    except (lv.Refused, we.Refused, lbr.BriefError) as exc:
        raise TrialRefused(f"This trial cannot be read as registered, so nothing is entered: {exc}") from None
    return {
        "forwards": int(sum(r["forwards"] for r in readings)),
        "seconds": round(float(sum(r["seconds"] for r in readings)), 2),
        "gib_above_model": gib,
        "readings": readings,
        "note": "the fresh items are not drawn yet: lengths are from a sizing draw of the same frames",
    }


def _sums_bytes(folder: Path, names: Sequence[str]) -> bytes:
    """`SHA256SUMS` as this module writes it, and the only form it reads: one line a file, the names sorted, the
    digest in lower case, two spaces, the name, a newline."""
    return "".join(f"{_sha_file(folder / nm)}  {nm}\n" for nm in sorted(names)).encode("ascii")


def _write_sha256sums(folder: Path) -> Tuple[str, List[str]]:
    """Write `SHA256SUMS` over every regular file in `folder` but itself. Returns `(its sha256, the names)`."""
    names = sorted(p.name for p in folder.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    content = _sums_bytes(folder, names)
    tmp = folder / "SHA256SUMS.tmp"
    tmp.write_bytes(content)
    os.replace(tmp, folder / "SHA256SUMS")
    return _sha_bytes(content), names


def register_trial(
    prereg_dir: Path,
    h: lv.Handle,
    brief: lbr.Brief,
    bars: lcl.BarSet,
    edit: we.Edit,
    *,
    trial_name: str,
    reworded: Optional[RewordedSet],
    book_path: Optional[Path] = None,
    main_dose: float = 1.0,
    selection_mode: str = "free_pick",
    declared_rule: Optional[str] = None,
    sham_recipes: Optional[Sequence[Mapping[str, Any]]] = None,
    base_dir: Path = Path("."),
    controls_per_family: int = TRIAL_CONTROLS,
    reworded_controls: Optional[int] = None,
    n_target: int = 16,
    n_neutral: int = 8,
    n_near: int = 8,
    n_panel: int = 8,
    rows: Optional[Mapping[str, int]] = None,
    match_tolerance: float = lv.DEFAULT_MATCH_TOL,
    folded_tol_floor_mult: float = DEFAULT_FOLDED_FLOOR_MULT,
    folded_tol_rel: float = DEFAULT_FOLDED_REL_TOL,
    folded_tol_min: float = DEFAULT_FOLDED_MIN_TOL,
    saved_edit_dir: Optional[Path] = None,
    forecast: Optional[Mapping[str, Any]] = None,
    rule_preset: str = TRIAL_RULE_PRESET,
) -> Dict[str, Any]:
    """Write the registration folder of a trial. The trial is not entered in the book here: it is entered when it
    is read (`run_trial_of_record`), before its draw. What is entered is one note, of the look registration takes
    (`trial_look`: a look ran the base over fillings of the brief's kept-back frames, and leaves a line).

    Refused here, so that no folder is written for a trial that could not be read: a brief or an edit a trial is
    not yet for (a written brief; an edit with no folded form on this model), an edit the brief does not allow or
    that cannot be read at the dose, no reworded set or one that overlaps the brief's own wording, sham controls
    that are not the edit's shape, a design that cannot reach the level (too few control edits for the brief's `m`),
    bars that no calibration reading in `book_path` produced, that were calibrated on other weights, or whose
    calibration note does not follow from the book's own readings (`level_claim.calibration_follows`), whatever
    else a fresh reading is refused for in that book as it stands (`level_claim.fresh_reading_gate`: kept-back
    wording read in practice, a brief changed under its name, an edit (or a copy of its direction at any scale,
    under any brief) that has had its trial or whose claim read
    no lead, a budget that is spent; all of it asked again when the trial is read), a reworded set the tokenizer
    cannot make items of, any reading of the trial that the kernel would refuse as planned (`preflight_trial`),
    and a folder that cannot be written. The folder is made before the look is taken, so that no look leaves its
    line in the book for a registration that could not be written. The folder then records which calibration, of
    which book, the bars came from, and how that calibration was taken.

    In the result, what the registrant must be told before the trial is read: `warnings` (what the look found, if
    by it the trial could not pass) and `rule_stands` (`RULE_STANDS_SAY`: what the rule its control edits are
    judged by means for any trial, as that rule stands).
    """
    folder = Path(prereg_dir).resolve()
    if folder.exists() and any(folder.iterdir()):
        raise TrialRefused(f"Registration folder {folder} already exists and is not empty: never overwrite a registration.")
    if not isinstance(rule_preset, str) or rule_preset not in ADOPTED_RULES:
        if isinstance(rule_preset, str) and rule_preset in NOT_ADOPTED:
            said = NOT_ADOPTED[rule_preset]
            raise TrialRefused(f"{said[0].upper()}{said[1:]}.")
        raise TrialRefused(
            f"Unknown trial rule preset {rule_preset!r}; choose one of: {', '.join(sorted(ADOPTED_RULES))}."
        )
    rule_ver = ADOPTED_RULES[rule_preset]
    if not isinstance(trial_name, str) or not trial_name.strip():
        raise TrialRefused("trial_name must be a non-empty string.")
    if bars.brief_id != brief.id:
        raise TrialRefused(f"BarSet is for brief {bars.brief_id[:12]}, not {brief.short()}.")
    if brief.metric == "written_loop":
        raise TrialRefused(
            f'Brief "{brief.name}" is a written brief. A trial reads the folded form and a reworded set beside the '
            "per-row form, and a written reading has neither yet: a written brief has no trial of record for now."
        )
    if selection_mode not in ("free_pick", "declared_rule"):
        raise TrialRefused(f'selection_mode must be "free_pick" or "declared_rule"; got {selection_mode!r}.')
    if selection_mode == "declared_rule":
        if not sham_recipes:
            raise TrialRefused('selection_mode="declared_rule" requires sham_recipes.')
        if not (isinstance(declared_rule, str) and declared_rule.strip()):
            raise TrialRefused('selection_mode="declared_rule" requires a non-empty declared_rule sentence.')
    elif sham_recipes:
        raise TrialRefused('Sham edits are registered only with selection_mode="declared_rule".')
    if isinstance(main_dose, bool) or not isinstance(main_dose, (int, float)) or not math.isfinite(float(main_dose)) \
            or float(main_dose) == 0.0:
        raise TrialRefused(f"main_dose must be a finite non-zero number; got {main_dose!r}.")
    if isinstance(match_tolerance, bool) or not isinstance(match_tolerance, (int, float)) \
            or not math.isfinite(float(match_tolerance)) or float(match_tolerance) < 1.0:
        raise TrialRefused(f"match_tolerance must be finite and >= 1.0; got {match_tolerance!r}.")
    rw_ctls = reworded_controls if reworded_controls is not None else min(int(controls_per_family), 19) \
        if isinstance(controls_per_family, int) else 19
    # the fewest control edits with which nothing-moved-as-much reaches the level: m (1 + 0) / (C + 1) <= alpha
    least_c = _least_controls(brief.max_fresh_readings, bars.alpha)
    least_rw = _least_controls(1, bars.alpha)
    min_target = 2 * int(bars.min_frames_per_half)
    for what, val, lo in (
        ("controls_per_family", controls_per_family, 1),
        ("reworded_controls", rw_ctls, 1),
        ("n_target", n_target, min_target),
        ("n_neutral", n_neutral, 1),
        ("n_near", n_near, 1),
        ("n_panel", n_panel, 1),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < lo:
            raise TrialRefused(f"{what} must be a whole number >= {lo}; got {val!r}.")
    for what, val in (("controls_per_family", controls_per_family), ("reworded_controls", rw_ctls)):
        if val > lv.MAX_CONTROLS:
            raise TrialRefused(f"{what} is at most {lv.MAX_CONTROLS}, the most a reading takes; got {val}.")
    if controls_per_family < least_c:
        raise TrialRefused(
            f"With {controls_per_family} control edits a family this trial could not pass: at {brief.max_fresh_readings} "
            f"fresh readings a brief and a level of {bars.alpha:g}, no control moving as much needs {least_c} or more."
        )
    if rw_ctls < least_rw:
        raise TrialRefused(
            f"With {rw_ctls} control edits the reworded set could not pass: at a level of {bars.alpha:g}, no control "
            f"moving as much needs {least_rw} or more."
        )
    for what, val in (("folded_tol_floor_mult", folded_tol_floor_mult), ("folded_tol_rel", folded_tol_rel),
                      ("folded_tol_min", folded_tol_min)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0.0:
            raise TrialRefused(f"{what} must be a finite number of 0 or more; got {val!r}.")

    we.assert_base(h.lm, h.hooks_at_load)
    try:
        lv._same_base(h, edit)
        lcl._check_edit_allowed_by_brief(edit, brief)
    except (lcl.ClaimRefused, lv.Refused, we.Refused) as exc:
        raise TrialRefused(str(exc)) from None
    if not any(t.kind in ("cols", "rows") for t in edit.terms):
        raise TrialRefused("A trial of record requires at least one column or row term for matched controls.")
    no_fold = we.can_fold(h.lm, edit)
    if no_fold is not None:
        raise TrialRefused(f"A trial reads the folded form of its edit, and this edit has none on this model: {no_fold}")
    doses = [float(main_dose), float(-main_dose), 0.0] if brief.direction != 0 else [float(main_dose), 0.0]
    for d in doses:
        words = we.dose_refusal(edit, d, h.dtype)
        if words:
            raise TrialRefused(f"The edit cannot be read at dose {d:g}, so the trial is not registered: {words}")
    shams: List[we.Edit] = []
    if sham_recipes:
        try:
            shams = lcl._check_shams(h, brief, edit, sham_recipes, Path(base_dir))
        except lcl.ClaimRefused as exc:
            raise TrialRefused(str(exc)) from None
        for i, se in enumerate(shams):
            if we.rebuilt_recipe(se) is None:
                raise TrialRefused(f"Sham control {i} carries arrays: a trial's sham controls are rebuilt from recipes.")
            words = we.dose_refusal(se, float(main_dose), h.dtype)
            if words:
                raise TrialRefused(f"Sham control {i} cannot be read at dose {float(main_dose):g}: {words}")
    if reworded is None:
        raise TrialRefused(
            "A trial reads a reworded set: items written outside the brief's generator, in a file "
            "(scripts/levelling_trial.py reworded). None was given."
        )
    validate_reworded_against_brief(reworded, brief)
    try:
        reworded.to_drawn_items(h.tokenizer, system_override=(brief.chat_settings or {}).get("system"))
    except lv.Refused as exc:
        raise TrialRefused(f"The reworded set cannot be made into items on this model: {exc}") from None
    if any(it.half not in (0, 1) for it in reworded.items):
        raise TrialRefused("A reworded item's half is 0 or 1.")
    for half in (0, 1):
        n_half = sum(1 for it in reworded.items if it.half == half)
        if n_half < int(bars.min_frames_per_half):
            raise TrialRefused(
                f"The reworded set has {n_half} item(s) in half {half}; the bars ask {bars.min_frames_per_half} a half."
            )

    bk = Path(book_path).expanduser().resolve() if book_path is not None else lb.book_path().resolve()
    cal = lcl.calibration_note(bars, bk)
    if cal is None:
        raise TrialRefused(
            f'Bar set {bars.short()} is not from a calibration reading recorded in {bk.name} for brief "{brief.name}" '
            f"({brief.short()}): a trial takes the bars calibrate_bars wrote into the book it will be read in "
            "(scripts/levelling.py calibrate), and no others."
        )
    if cal.get("weights_id") != h.weights_id and not (h.weights_id is None and cal.get("weights_id") is None):
        raise TrialRefused(
            f"Bar set {bars.short()} was calibrated on other weights ({str(cal.get('weights_id'))[:16]}) than this "
            f"model's ({str(h.weights_id)[:16]}), or its calibration names none: calibrate on the model the trial is "
            "read on."
        )
    cal_why = lcl.calibration_follows(cal, bk, brief, bars)
    if cal_why is not None:
        raise TrialRefused(
            f"The calibration note of bar set {bars.short()} (line {cal['seq']} of {bk.name}) does not follow from "
            f"that book: {cal_why}. A trial takes bars its book shows were calibrated."
        )
    cal_entry = next(lb.entries(bk, start=int(cal["seq"]), limit=1))
    # what the trial will be asked before it is entered in the book, asked now of the book as it stands: no folder
    # is written, and no look taken at fillings of the kept-back frames, for a trial that could not be read
    try:
        lcl.fresh_reading_gate(h, brief, bars, edit, bk, what="trial", main_dose=float(main_dose))
    except lcl.ClaimRefused as exc:
        raise TrialRefused(str(exc)) from None

    prov = we.edit_provenance(edit, saved_dir=saved_edit_dir)
    rows_cfg = {
        "small": int((rows or {}).get("small", lv.ROWS_SMALL)),
        "large": int((rows or {}).get("large", lv.ROWS_LARGE)),
    }
    min_small = max(5, 2 + len(lv.NULL_E) + (3 if brief.direction != 0 else 2))
    if not (min_small <= rows_cfg["small"] <= 12 and 16 <= rows_cfg["large"] <= 64):
        raise TrialRefused(
            f"Batch classes must satisfy {min_small} <= small <= 12 and 16 <= large <= 64; got {rows_cfg}."
        )
    commit, dirty = git_state(ROOT_DIR)
    reg_at = _utc_now()

    trial_cfg: Dict[str, Any] = {
        "v": rule_ver,
        "rule_preset": rule_preset,
        **({"loudness_ratio_min": float(TRIAL5_LOUDNESS_MIN_RATIO)} if rule_preset == "trial-5" else {}),
        "trial_name": trial_name.strip(),
        "brief_id": brief.id,
        "brief_name": brief.name,
        "max_fresh_readings": int(brief.max_fresh_readings),
        "bars_sha256": bars.id,
        "bars_calibration": {"seq": int(cal["seq"]), "at": cal.get("at"), "hash": cal_entry["hash"],
                             "weights_id": cal.get("weights_id"), "bars_sha256": bars.id, "book": bk.name,
                             "book_seqs": [int(s) for s in cal.get("book_seqs") or ()],
                             "settings": dict(cal.get("settings") or {})},
        "edit_id": edit.id,
        "edit_linears": edit.linears(),
        "edit_provenance": prov["provenance"],
        "all_rebuilt": bool(prov["all_rebuilt"]),
        "payload_sha256": prov["payload_sha256"],
        "base": dict(edit.base),
        "main_dose": float(main_dose),
        "selection_mode": selection_mode,
        "declared_rule": " ".join(declared_rule.split())[:600] if declared_rule else None,
        "sham_recipes": [we.rebuilt_recipe(se) for se in shams],
        "sham_edit_ids": [se.id for se in shams],
        "controls_per_family": int(controls_per_family),
        "reworded_id": reworded.id,
        "reworded_wordings": reworded.wordings(),
        "reworded_marks": reworded.marks(),
        "reworded_origin": reworded_origin(reworded, brief),
        "reworded_controls": int(rw_ctls),
        "n_target": int(n_target),
        "n_neutral": int(n_neutral),
        "n_near": int(n_near),
        "n_panel": int(n_panel),
        "rows": rows_cfg,
        "match_tolerance": float(match_tolerance),
        "folded_tol_floor_mult": float(folded_tol_floor_mult),
        "folded_tol_rel": float(folded_tol_rel),
        "folded_tol_min": float(folded_tol_min),
        "forecast": dict(forecast or {}),
        "registered_at": reg_at,
        "repo_commit": commit,
        "git_dirty": dirty,
        "sources": source_hashes(SOURCE_ROOT),
        # the kernel's implant-shape label, worked here with the model at hand: an export made off the model takes it
        "implant_check": we.implant_shape(edit, h.lm, h.W_U, dose=float(main_dose)),
    }
    # every reading the trial will take, asked now: no folder is written for a trial the kernel would refuse
    priced = preflight_trial(h, brief, edit, trial_cfg, reworded, trial_cfg["sham_recipes"], base_dir=Path(base_dir))
    trial_cfg["priced"] = {"forwards": int(priced["forwards"]), "seconds": float(priced["seconds"])}
    # the folder, before the look: a look that left its line in the book for a folder that could not be written
    # would be a look at fillings of the kept-back frames with no registration to show for it
    made_folder = not folder.exists()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder):
            pass
    except OSError as exc:
        raise TrialRefused(f"The registration folder {folder} cannot be written ({type(exc).__name__}: {exc}), so no "
                           "look is taken and nothing is registered.") from None

    def unmade() -> None:
        if made_folder:
            try:
                folder.rmdir()
            except OSError:
                pass

    # how many separate draws its matched control sets would count as, looked at now with the base alone: a trial
    # that could not pass by that count is found to be one before it is spent, not after
    try:
        trial_cfg["sizing"] = sizing_look(h, brief, bars, edit, trial_cfg, reworded)
    except TrialRefused:
        unmade()
        raise
    warnings = [
        f"By the look taken at registration this trial could not pass: {_look_words(what, s, float(match_tolerance))}. "
        "It will be read as a dry run or not at all. (A wider matching factor makes more sites eligible, with "
        "stand-ins matched less closely; it does not change what a control edit must deliver to count.)"
        for role, what in (("matched", "fresh items'"), ("reworded", "reworded set's"))
        for s in [trial_cfg["sizing"].get(role) or {}] if s.get("could_pass") is False
    ]
    # the look ran the base over fillings of the brief's kept-back frames: it leaves a line in the book it was
    # registered against, so that how often an edit was looked at there, and under which designs, can be read
    try:
        look_entry = lb.append("note", _plain({
            "note_type": "trial_look", "trial_name": trial_cfg["trial_name"], "rule_preset": rule_preset,
            "brief_id": brief.id,
            "brief_name": brief.name, "edit_id": edit.id, "match_tolerance": float(match_tolerance),
            "controls_per_family": int(controls_per_family), "reworded_controls": int(rw_ctls),
            "sizing": trial_cfg["sizing"],
            "says": "a look taken when a trial was registered: the base alone was run over a sizing draw of the "
                    "brief's kept-back frames and over the reworded set, and the control sets were drawn. Nothing "
                    "of the edit was read, and this line counts as no reading",
        }), path=bk)
    except (lb.BookBroken, OSError) as exc:
        unmade()
        raise TrialRefused(f"The look taken at registration could not be entered in {bk.name} "
                           f"({type(exc).__name__}: {exc}), so nothing is registered.") from None
    trial_cfg["look_seq"] = int(look_entry["seq"])

    try:
        lbr.save_brief(brief, folder / "brief.json")
        lcl.save_bars(bars, folder / "bars.json")
        write_json_atomic(folder / "edit_manifest.json", prov, indent=2)
        save_reworded(reworded, folder / "reworded.json")
        write_json_atomic(folder / "trial.json", trial_cfg, indent=2)
        (folder / "RULES.md").write_text(_render_rules_md(trial_cfg, brief, bars), encoding="utf-8")
        (folder / "repo_commit").write_text(f"{commit}\n", encoding="utf-8")
        (folder / "registered_at").write_text(f"{reg_at}\n", encoding="utf-8")
        trial_sha, files = _write_sha256sums(folder)
    except OSError as exc:
        raise TrialRefused(f"The look is entered at line {trial_cfg['look_seq']} of {bk.name}, and the registration "
                           f"folder {folder} could not be written whole ({type(exc).__name__}: {exc}): what stands "
                           "in it is no registration.") from None
    return {
        "prereg_dir": str(folder),
        "trial_sha256": trial_sha,
        "rule_preset": rule_preset,
        "trial": trial_cfg,
        "files": files,
        "warnings": warnings,
        "rule_stands": rule_stands_say(rule_preset) + ".",
    }


def verify_registration(prereg_dir: Path, *, kit: bool = False) -> Dict[str, Any]:
    """Check a registration folder against itself: it holds exactly the files a registration holds (a volunteer's
    kit, `kit=True`, two more), each a plain file and none a link or a folder; `SHA256SUMS` is byte for byte what
    this module would write for them (so a line added, repeated, re-ordered or re-cased is refused, and the hash of
    `SHA256SUMS` names one registration); and `trial.json`, the brief, the bars, the edit's manifest and the reworded
    set agree with one another. Returns the parsed parts. Raises `TrialRefused`."""
    folder = Path(prereg_dir).resolve()
    if not folder.is_dir():
        raise TrialRefused(f"Registration folder does not exist: {folder}")
    wanted = set(REG_FILES) | (set(KIT_EXTRA_FILES) if kit else set())
    found: List[str] = []
    for p in sorted(folder.iterdir()):
        if p.is_symlink() or not p.is_file():
            raise TrialRefused(
                f"Registration folder {folder} holds {p.name}, which is not a plain file: a registration is a flat "
                "folder of files, with no links and no folders in it."
            )
        if p.suffix.lower() in FORBIDDEN_PREREG_SUFFIXES:
            raise TrialRefused(
                f"Registration folder {folder} contains forbidden weight file {p.name}: "
                "registration folders hold manifests and payload hashes only."
            )
        if p.name != "SHA256SUMS":
            found.append(p.name)
    sums_path = folder / "SHA256SUMS"
    if not sums_path.is_file():
        raise TrialRefused(f"Registration folder {folder} lacks SHA256SUMS.")
    missing = sorted(wanted - set(found))
    extra = sorted(set(found) - wanted)
    if missing:
        raise TrialRefused(f"Registration folder {folder} is missing file(s): {missing}.")
    if extra:
        raise TrialRefused(f"Registration folder {folder} has unregistered extra file(s): {extra}.")
    raw_sums = sums_path.read_bytes()
    if raw_sums != _sums_bytes(folder, found):
        try:
            listed = {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in raw_sums.decode("ascii").splitlines()
                      if "  " in ln}
        except UnicodeDecodeError:
            listed = {}
        bad = sorted(nm for nm in found if listed.get(nm) != _sha_file(folder / nm))
        raise TrialRefused(
            f"SHA256SUMS of {folder} is not what its files give"
            + (f": {', '.join(bad)} failed its check" if bad else
               ": its lines are not the ones a registration writes (one a file, sorted, nothing added)")
            + "."
        )
    trial_sha = _sha_bytes(raw_sums)

    try:
        trial_cfg = json.loads((folder / "trial.json").read_text(encoding="utf-8"))
        edit_man = json.loads((folder / "edit_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TrialRefused(f"Cannot parse registration JSON in {folder}: {exc}") from None
    if not isinstance(trial_cfg, dict) or not isinstance(edit_man, dict):
        raise TrialRefused(f"trial.json and edit_manifest.json of {folder} are JSON objects.")
    preset = trial_cfg.get("rule_preset")
    if isinstance(preset, str) and preset in NOT_ADOPTED:
        raise TrialRefused(f"{NOT_ADOPTED[preset][0].upper()}{NOT_ADOPTED[preset][1:]} (trial "
                           f"\"{trial_cfg.get('trial_name')}\" in {folder} is version {trial_cfg.get('v')!r} of rule "
                           f"{preset!r}).")
    expected_v = ADOPTED_RULES.get(preset) if isinstance(preset, str) else None
    if expected_v is None or trial_cfg.get("v") != expected_v:
        supported = ", ".join(f"version {v} of {k}" for k, v in sorted(ADOPTED_RULES.items()))
        raise TrialRefused(
            f"trial.json is version {trial_cfg.get('v')!r} of rule {preset!r}; this code reads {supported}."
        )
    if preset == "trial-5":
        lrm_val = _clean_float(trial_cfg.get("loudness_ratio_min"))
        if lrm_val is None or abs(lrm_val - float(TRIAL5_LOUDNESS_MIN_RATIO)) > 1e-12:
            raise TrialRefused(
                f"trial.json under trial-5 must record loudness_ratio_min={TRIAL5_LOUDNESS_MIN_RATIO:g}; "
                f"got {trial_cfg.get('loudness_ratio_min')!r}."
            )
    try:
        brief = lbr.load_brief(folder / "brief.json")
        bars = lcl.load_bars(folder / "bars.json")
    except (lbr.BriefError, lcl.ClaimRefused, OSError, ValueError) as exc:
        raise TrialRefused(f"The registration's brief or bars cannot be read: {exc}") from None
    if trial_cfg.get("brief_id") != brief.id:
        raise TrialRefused("trial.json brief_id does not match brief.json.")
    if trial_cfg.get("bars_sha256") != bars.id:
        raise TrialRefused("trial.json bars_sha256 does not match bars.json.")
    if bars.brief_id != brief.id:
        raise TrialRefused("bars.json brief_id does not match brief.json.")
    if edit_man.get("edit_id") != trial_cfg.get("edit_id"):
        raise TrialRefused("edit_manifest.json edit_id does not match trial.json.")
    if edit_man.get("payload_sha256") != trial_cfg.get("payload_sha256"):
        raise TrialRefused("edit_manifest.json payload_sha256 does not match trial.json.")
    cal = trial_cfg.get("bars_calibration")
    if not isinstance(cal, dict) or not isinstance(cal.get("seq"), int) or cal.get("bars_sha256") != bars.id:
        raise TrialRefused("trial.json does not record the calibration its bars came from.")
    reworded = load_reworded(folder / "reworded.json")
    if reworded.id != trial_cfg.get("reworded_id") or reworded.wordings() != trial_cfg.get("reworded_wordings"):
        raise TrialRefused("reworded.json is not the set trial.json names.")
    validate_reworded_against_brief(reworded, brief)
    try:
        rules_now = _render_rules_md(trial_cfg, brief, bars)
        small = {nm: (folder / nm).read_text(encoding="utf-8") for nm in ("RULES.md", "registered_at", "repo_commit")}
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise TrialRefused(f"trial.json of {folder} does not hold what a registration's rules are written from "
                           f"({type(exc).__name__}: {exc}).") from None
    if small["RULES.md"] != rules_now:
        raise TrialRefused(
            "RULES.md is not the rules this code writes for trial.json: the rules a person reads there are not the "
            "ones the trial is judged by (the file was changed by hand, or the registration was written by other code, "
            "such as code from before 22 November 2026, whose RULES.md did not say that an edit is its direction on "
            "any brief, or code of that day whose RULES.md did not say that the payload is read both with each entry "
            "at its own site and with a neuron's scale one site, or that a reading whose direction cannot be told "
            "refuses a trial: register the trial again)."
        )
    if small["registered_at"] != f"{trial_cfg.get('registered_at')}\n" or small["repo_commit"] != f"{trial_cfg.get('repo_commit')}\n":
        raise TrialRefused("registered_at or repo_commit is not what trial.json records.")

    return {
        "ok": True,
        "prereg_dir": str(folder),
        "trial_sha256": trial_sha,
        "trial": trial_cfg,
        "brief": brief,
        "bars": bars,
        "edit_manifest": edit_man,
        "reworded": reworded,
        "files": found,
    }


def load_registered_edit(
    h: lv.Handle,
    edit_manifest: Mapping[str, Any],
    *,
    payload_dir: Optional[Path] = None,
) -> we.Edit:
    """The registered edit, built again on `h` and kept to its registered id (which hashes its base's pins and its
    terms' arrays, so another model, another checkpoint or another payload is refused):
    - every term rebuilt: built from the manifest's recipe;
    - a carried term: loaded from `payload_dir` (or the saved edits folder, by id), which the kernel's own load checks
      against the saved manifest; where the registration recorded the payload file's sha256, that is checked too."""
    want_id = str(edit_manifest["edit_id"])
    try:
        if edit_manifest.get("all_rebuilt"):
            recipe = edit_manifest.get("rebuilt_recipe")
            if not isinstance(recipe, Mapping):
                raise TrialRefused("edit_manifest claims all_rebuilt but carries no rebuilt_recipe.")
            specs = we.from_recipe(dict(recipe), Path("."))
            if isinstance(specs, (str, Path)):
                raise TrialRefused("rebuilt_recipe must be inline terms, not a saved pointer.")
            edit = we.build(h.lm, specs, model_id=h.model_id, weights_id=h.weights_id,
                            note=str(edit_manifest.get("note") or ""))
        else:
            folder = we._find_saved(Path(payload_dir) if payload_dir is not None else want_id)
            edit = we.load(folder, h.lm, model_id=h.model_id, weights_id=h.weights_id)
            want_p = edit_manifest.get("payload_sha256")
            pfile = folder / "payload.safetensors"
            if want_p and pfile.is_file() and _sha_file(pfile) != want_p \
                    and we.edit_provenance(edit)["payload_sha256"] != want_p:
                raise TrialRefused(
                    f"Payload {pfile} is not the one registered (payload_sha256 {str(want_p)[:12]})."
                )
    except (we.Refused, lv.Refused, OSError) as exc:
        raise TrialRefused(f"The registered edit cannot be built on this model: {exc}") from None
    if edit.id != want_id:
        raise TrialRefused(
            f"Rebuilt edit hashes to {edit.id[:12]}, not registered edit_id {want_id[:12]} "
            "(the loaded weights or model may differ from the registration's base)."
        )
    return edit


# --------------------------------------------------------------------------------------------- folded extraction & judge


def extract_folded_class(
    result: Mapping[str, Any],
    drawn: Sequence[Any],
    cls_name: str,
    metric: str,
) -> Dict[str, Any]:
    """The folded twin's per-item effects and its gaps from the per-row form, from a reading taken with
    `folded="always"`. `available` only when the twin was taken on every item that read in this class: the items the
    per-row form is judged on (`level_claim._extract_item_effects` counts the same ones). An item that did not read
    (one the kernel called unstable, say) is in neither form, and too few items left is the claim gate's to say."""
    by_name = {d.item.name: d for d in drawn}
    folded_effects: List[Dict[str, Any]] = []
    gaps_abs: List[float] = []
    between_kls: List[float] = []
    same_bits_n = 0
    taken_n = 0
    n_read = 0
    rows_id_all = True
    why_missing: Optional[str] = None

    for it_ent in result.get("items") or ():
        if it_ent.get("status") != "ok":
            continue
        nm = (it_ent.get("item") or {}).get("name")
        d = by_name.get(nm)
        if d is None:
            continue
        cb = (it_ent.get("classes") or {}).get(cls_name)
        if not cb or not isinstance(cb, Mapping):
            continue
        n_read += 1
        fl = cb.get("folded")
        if not isinstance(fl, Mapping) or not fl.get("taken"):
            why_missing = (fl or {}).get("why") if isinstance(fl, Mapping) else "folded twin missing"
            continue
        taken_n += 1
        if fl.get("rows_identical") is False:
            rows_id_all = False
        if fl.get("same_bits"):
            same_bits_n += 1
        m_val = _clean_float(((fl.get("metrics") or {}).get(metric) or {}).get("mean"))
        if m_val is not None:
            folded_effects.append({"frame_id": d.frame_id, "half": d.half, "item_id": d.item.id, "value": m_val})
        g_val = _clean_float(((fl.get("gap") or {}).get(metric) or {}).get("abs"))
        if g_val is not None:
            gaps_abs.append(g_val)
        b_kl = _clean_float(fl.get("between_kl_mean"))
        if b_kl is not None:
            between_kls.append(b_kl)

    whole = n_read > 0 and taken_n == n_read and len(folded_effects) == n_read
    if whole:
        why = None
    elif n_read == 0:
        why = f"none of the {len(drawn)} items read in this class"
    elif taken_n < n_read:
        why = why_missing or f"the folded form was read on {taken_n} of the {n_read} items that read"
    else:
        why = f"the folded form gave a finite reading on {len(folded_effects)} of the {n_read} items that read"
    return {
        "available": whole,
        "why": why,
        "taken_count": taken_n,
        "expected_count": n_read,
        "drawn_count": len(drawn),
        "rows_identical_all": rows_id_all,
        "same_bits_count": same_bits_n,
        "item_effects": folded_effects,
        "max_abs_gap": max(gaps_abs) if gaps_abs else None,
        "mean_abs_gap": float(np.mean(gaps_abs)) if gaps_abs else None,
        "between_kl_max": max(between_kls) if between_kls else None,
    }


def folded_tolerance(floor: Optional[float], per_row_mean: Optional[float], bar: Optional[float], *,
                     floor_mult: float, rel: float, least: float) -> float:
    """How far the folded form's mean may sit from the per-row form's: the largest of `floor_mult` floors, `rel` of
    the per-row effect and `least`, and never more than half the house bar (agreement is not looser than the effect
    it is agreement about)."""
    tol = max(float(floor_mult) * (float(floor) if floor is not None else 0.0),
              float(rel) * (abs(float(per_row_mean)) if per_row_mean is not None else 0.0),
              float(least))
    return min(tol, 0.5 * float(bar)) if bar is not None else tol


def judge_folded(
    brief: lbr.Brief,
    bars: lcl.BarSet,
    fresh_judged: Mapping[str, Any],
    folded_by_class: Mapping[str, Mapping[str, Any]],
    *,
    tol_floor_mult: float = DEFAULT_FOLDED_FLOOR_MULT,
    tol_rel: float = DEFAULT_FOLDED_REL_TOL,
    tol_min: float = DEFAULT_FOLDED_MIN_TOL,
) -> Dict[str, Any]:
    """Whether the folded form is the edit the per-row form read, in both classes: it clears the house bar and
    replicates across the halves itself, its rows are the base's where nothing is edited, and its mean and its
    largest item gap are within the tolerance (`folded_tolerance`) of the per-row form's. A class whose folded form
    was not read on every item is unavailable, and the whole is then unavailable."""
    reasons: List[str] = []
    cls_out: Dict[str, Any] = {}
    all_ok = True
    any_unavailable = False

    for cls_name in ("small", "large"):
        fd = folded_by_class.get(cls_name)
        if not fd or not fd.get("available"):
            any_unavailable = True
            why = (fd or {}).get("why") or "the folded form was not read"
            cls_out[cls_name] = {"available": False, "ok": False, "why": why}
            all_ok = False
            reasons.append(f"{cls_name} class folded form unavailable: {why}")
            continue
        fstats = lcl.frame_statistics(fd["item_effects"], direction=brief.direction)
        fresh_cls = (fresh_judged.get("classes") or {}).get(cls_name) or {}
        fresh_mean = _clean_float((fresh_cls.get("frames") or {}).get("mean"))
        floor = _clean_float((fresh_cls.get("house_bar") or {}).get("floor"))
        hb = lcl.house_bar(floor, brief.least_effect)
        bar = hb["bar"]

        f_dir = fstats["directed_mean"]
        h0_dir = (fstats["half_0"] or {}).get("directed_mean")
        h1_dir = (fstats["half_1"] or {}).get("directed_mean")
        clears = (not hb["floor_too_loud"]) and f_dir is not None and bar is not None and f_dir >= bar
        halves_ok = (
            fstats["half_0"]["n_frames"] >= bars.min_frames_per_half
            and fstats["half_1"]["n_frames"] >= bars.min_frames_per_half
            and h0_dir is not None and h1_dir is not None and bar is not None
            and h0_dir >= bars.half_bar_fraction * bar
            and h1_dir >= bars.half_bar_fraction * bar
        )
        tol = folded_tolerance(floor, fresh_mean, bar, floor_mult=tol_floor_mult, rel=tol_rel, least=tol_min)
        max_gap = _clean_float(fd.get("max_abs_gap"))
        mean_diff = (abs(float(fstats["mean"]) - float(fresh_mean))
                     if (fstats["mean"] is not None and fresh_mean is not None) else None)
        gap_ok = (
            bool(fd.get("rows_identical_all", True))
            and max_gap is not None and max_gap <= tol
            and mean_diff is not None and mean_diff <= tol
        )
        cls_ok = bool(clears and halves_ok and gap_ok)
        if not cls_ok:
            all_ok = False
            if not gap_ok:
                reasons.append(
                    f"{cls_name} folded form disagreed with per-row hooks "
                    f"(mean_diff={mean_diff}, max_abs_gap={max_gap}, tol={tol:.4f})."
                )
            if hb["floor_too_loud"]:
                # no bar: the folded form is set against nothing, and is not said to have missed one
                reasons.append(f"{cls_name} class floor too loud for a house bar (F={hb['floor']:.5g}, "
                               f"M={hb['least_effect']:.5g}, M < 4F): the folded form has no bar to clear.")
            else:
                if not clears:
                    reasons.append(f"{cls_name} folded directed mean ({f_dir}) did not clear house bar ({bar}).")
                elif not halves_ok:
                    reasons.append(f"{cls_name} folded form did not replicate across both halves "
                                   f"(h0={h0_dir}, h1={h1_dir}).")
        cls_out[cls_name] = {
            "available": True,
            "ok": cls_ok,
            "no_bar": bool(hb["floor_too_loud"]),
            "frames": fstats,
            "house_bar": hb,
            "clears_bar": clears,
            "halves_ok": halves_ok,
            "gap_ok": gap_ok,
            "tolerance": tol,
            "mean_diff_vs_per_row": mean_diff,
            "max_abs_gap": max_gap,
            "mean_abs_gap": _clean_float(fd.get("mean_abs_gap")),
            "between_kl_max": _clean_float(fd.get("between_kl_max")),
            "same_bits_count": int(fd.get("same_bits_count", 0)),
            "taken_count": int(fd.get("taken_count", 0)),
            "rows_identical_all": bool(fd.get("rows_identical_all", True)),
        }

    return {
        "available": not any_unavailable,
        "ok": bool(all_ok),
        "status": "unavailable" if any_unavailable else ("ok" if all_ok else "failed"),
        "reasons": reasons,
        "classes": cls_out,
    }


def judge_reworded(
    brief: lbr.Brief,
    bars: lcl.BarSet,
    reworded_classes: Mapping[str, Mapping[str, Any]],
    reworded_folded: Mapping[str, Mapping[str, Any]],
    *,
    tol_floor_mult: float = DEFAULT_FOLDED_FLOOR_MULT,
    tol_rel: float = DEFAULT_FOLDED_REL_TOL,
    tol_min: float = DEFAULT_FOLDED_MIN_TOL,
    rule_preset: str = "trial-3",
    loudness_ratio_min: float = TRIAL5_LOUDNESS_MIN_RATIO,
) -> Dict[str, Any]:
    """The reworded set, per-row and folded, in both classes: the house bar, the two halves, and its own control
    edits. The control edits are judged alone at the level (`max_fresh_readings=1`): the reworded reading is one more
    thing a trial must pass, not one more chance to."""
    reasons: List[str] = []
    cls_out: Dict[str, Any] = {}
    all_ok = True
    is_trial5 = rule_preset == "trial-5"

    for cls_name in ("small", "large"):
        cdata = reworded_classes.get(cls_name)
        if not cdata:
            all_ok = False
            reasons.append(f'Reworded reading missing required class "{cls_name}".')
            cls_out[cls_name] = {"ok": False}
            continue
        fstats = lcl.frame_statistics(cdata.get("item_effects") or [], direction=brief.direction)
        floor = _clean_float(cdata.get("floor"))
        hb = lcl.house_bar(floor, brief.least_effect)
        bar = hb["bar"]
        dir_m = fstats["directed_mean"]
        h0_dir = (fstats["half_0"] or {}).get("directed_mean")
        h1_dir = (fstats["half_1"] or {}).get("directed_mean")
        clears = (not hb["floor_too_loud"]) and dir_m is not None and bar is not None and dir_m >= bar
        halves_ok = (
            fstats["half_0"]["n_frames"] >= bars.min_frames_per_half
            and fstats["half_1"]["n_frames"] >= bars.min_frames_per_half
            and h0_dir is not None and h1_dir is not None and bar is not None
            and h0_dir >= bars.half_bar_fraction * bar
            and h1_dir >= bars.half_bar_fraction * bar
        )
        ctls_in = cdata.get("controls") or {}
        ctls_deliv = cdata.get("controls_delivered") or {}
        ctl_eval: Dict[str, Any] = {}
        ctl_ok = bool(ctls_in.get("other_sites_matched"))
        if not ctl_ok:
            reasons.append(f"Reworded {cls_name} has no control edits to stand against.")
        for fam, vals in ctls_in.items():
            if vals:
                if is_trial5:
                    cd_fam = ctls_deliv.get(fam) if isinstance(ctls_deliv.get(fam), Mapping) else {}
                    cs = lcl.dual_control_standing(
                        fstats["mean"], vals,
                        edit_delivered=cd_fam.get("edit"),
                        control_delivered=cd_fam.get("controls") or (),
                        max_fresh_readings=1, alpha=bars.alpha,
                        effective_count=(cdata.get("controls_effective") or {}).get(fam),
                        filter_quiet=bool(cd_fam.get("filter_quiet", True)),
                        loudness_ratio_min=loudness_ratio_min,
                    )
                    ctl_eval[fam] = cs
                    if not cs["passes_alpha"]:
                        ctl_ok = False
                        reasons.append(lcl.trial5_fail_reason(f"Reworded {cls_name}", fam, cs, 1, bars.alpha))
                else:
                    cs = lcl.control_standing(fstats["mean"], vals, max_fresh_readings=1, alpha=bars.alpha,
                                              effective_count=(cdata.get("controls_effective") or {}).get(fam))
                    cs["not_comparable"] = (cdata.get("delivered") or {}).get("not_comparable")
                    ctl_eval[fam] = cs
                    if not cs["passes_alpha"]:
                        ctl_ok = False
                        lost = (f"; {cs['non_finite']} of them gave no finite reading, or did not change the stream as "
                                "much as the edit did, and are counted as moving as much: of the control edits that "
                                f"were read and count, {cs['as_read_at_least']} moved the metric as much"
                                if cs["non_finite"] else "")
                        reasons.append(
                            f'Reworded {cls_name} failed "{fam}" controls '
                            f'(at_least={cs["at_least"]}/{cs["count"]}, p_fw={cs["p_fw"]}, alpha={bars.alpha}{lost}'
                            + lcl.draws_words(cs, 1, bars.alpha) + ")."
                        )
        if hb["floor_too_loud"]:
            reasons.append(f"Reworded {cls_name} floor too loud for a house bar (F={hb['floor']:.5g}, "
                           f"M={hb['least_effect']:.5g}, M < 4F).")
        elif not clears:
            reasons.append(f"Reworded {cls_name} directed mean ({dir_m}) did not clear house bar ({bar}).")
        elif not halves_ok:
            reasons.append(f"Reworded {cls_name} did not replicate across both halves (h0={h0_dir}, h1={h1_dir}).")

        cls_ok = bool(clears and halves_ok and ctl_ok)
        if not cls_ok:
            all_ok = False
        cls_out[cls_name] = {
            "ok": cls_ok,
            "frames": fstats,
            "house_bar": hb,
            "clears_bar": clears,
            "halves_ok": halves_ok,
            "controls": ctl_eval,
            "delivered": cdata.get("delivered"),
            "item_gate": cdata.get("item_gate"),
        }

    folded_eval = judge_folded(
        brief, bars, {"classes": cls_out}, reworded_folded,
        tol_floor_mult=tol_floor_mult, tol_rel=tol_rel, tol_min=tol_min,
    )
    if not folded_eval["ok"]:
        all_ok = False
        reasons.extend(f"Reworded {r}" for r in folded_eval["reasons"])

    return {
        "ok": bool(all_ok),
        "status": "ok" if all_ok else "failed",
        "reasons": reasons,
        "classes": cls_out,
        "folded": folded_eval,
    }


def judge_trial(
    brief: lbr.Brief,
    bars: lcl.BarSet,
    fresh_judged: Mapping[str, Any],
    *,
    folded_eval: Mapping[str, Any],
    reworded_eval: Optional[Mapping[str, Any]],
    base_checksum_unchanged: bool = True,
    base_after: bool = True,
    unpacker_fallbacks: int = 0,
    void_reason: Optional[str] = None,
    rule_preset: Optional[str] = None,
    loudness_ratio_min: Optional[float] = None,
) -> Dict[str, Any]:
    """The trial's rule, to one of `TRIAL_VERDICTS`. `void`: a reading that did not end, a base that is not the base
    it began as, an unpacker that fell back, a folded form or a reworded set that was not read. `passed`: the fresh
    reading is a lead, the folded form agrees, and the reworded set stands. `passed, matched by a cheaper knob`: the
    same, where the fresh reading is a lead that one of the brief's prompt arms matched; `matched_by_cheaper_knob`
    then names the arm and `cheaper_knob` gives its figure beside the edit's. `failed`: anything else that read.
    Whether the verdict is of record is not decided here."""
    preset = rule_preset if rule_preset is not None else fresh_judged.get("rule_preset")

    def _trial5_audit() -> Dict[str, Any]:
        if preset != "trial-5":
            return {"rule_preset": str(preset)} if preset is not None else {}
        lrm = float(loudness_ratio_min if loudness_ratio_min is not None
                    else fresh_judged.get("loudness_ratio_min", TRIAL5_LOUDNESS_MIN_RATIO))
        eff_t = {
            cls: {fam: cs.get("effective_controls") for fam, cs in (cdata.get("controls") or {}).items()
                  if cs.get("effective_controls") is not None}
            for cls, cdata in (fresh_judged.get("classes") or {}).items()
        }
        eff_rw = (
            {
                cls: {fam: cs.get("effective_controls") for fam, cs in (rc.get("controls") or {}).items()
                      if cs.get("effective_controls") is not None}
                for cls, rc in (reworded_eval.get("classes") or {}).items()
            }
            if isinstance(reworded_eval, Mapping) else {}
        )
        pfw_t = {
            cls: {
                fam: {"raw": (cs.get("raw") or {}).get("p_fw"),
                      "normalized": (cs.get("normalized") or {}).get("p_fw"),
                      "p_fw": cs.get("p_fw")}
                for fam, cs in (cdata.get("controls") or {}).items()
                if cs.get("rule_preset") == "trial-5"
            }
            for cls, cdata in (fresh_judged.get("classes") or {}).items()
        }
        pfw_rw = (
            {
                cls: {
                    fam: {"raw": (cs.get("raw") or {}).get("p_fw"),
                          "normalized": (cs.get("normalized") or {}).get("p_fw"),
                          "p_fw": cs.get("p_fw")}
                    for fam, cs in (rc.get("controls") or {}).items()
                    if cs.get("rule_preset") == "trial-5"
                }
                for cls, rc in (reworded_eval.get("classes") or {}).items()
            }
            if isinstance(reworded_eval, Mapping) else {}
        )
        return {
            "rule_preset": "trial-5",
            "loudness_ratio_min": lrm,
            "effective_controls": {"target": eff_t, "reworded": eff_rw},
            "control_p_fw": {"target": pfw_t, "reworded": pfw_rw},
        }

    audit = _trial5_audit()

    def out(verdict: str, reasons: Sequence[str], **more: Any) -> Dict[str, Any]:
        return {"verdict": verdict, "reasons": list(reasons), "fresh_verdict": fresh_judged.get("verdict"),
                "folded": dict(folded_eval), "reworded": dict(reworded_eval) if reworded_eval is not None else None,
                **audit, **more}

    if void_reason:
        return out("void", [str(void_reason)])
    if not base_after or not base_checksum_unchanged:
        return out("void", ["The base was not the base it began as (assert_base failed, or the checksum of the "
                            "stored weights changed during the trial)."])
    if int(unpacker_fallbacks) != 0:
        return out("void", [f"Compiled unpacker fell back {int(unpacker_fallbacks)} time(s) during the trial."])
    fv = str(fresh_judged.get("verdict") or "void")
    if fv == "void":
        return out("void", list(fresh_judged.get("reasons") or ["Fresh target reading ended void."]))
    if not folded_eval.get("available"):
        return out("void", list(folded_eval.get("reasons") or ["The folded form was not read."]))
    if reworded_eval is None:
        return out("void", ["The reworded set was not read."])
    if not ((reworded_eval.get("folded") or {}).get("available")):
        return out("void", list((reworded_eval.get("folded") or {}).get("reasons")
                                or ["The reworded set's folded form was not read."]))

    reasons: List[str] = []
    fresh_ok = fv in ("lead", "lead, matched by a cheaper knob")
    if not fresh_ok:
        reasons.append(f'Fresh kept-back gate returned "{fv}": ' + "; ".join(fresh_judged.get("reasons") or ()))
    folded_ok = bool(folded_eval.get("ok"))
    if not folded_ok:
        reasons.extend(folded_eval.get("reasons") or ["Folded form check failed."])
    reworded_ok = bool(reworded_eval.get("ok"))
    if not reworded_ok:
        reasons.extend(reworded_eval.get("reasons") or ["Reworded item set check failed."])
    knobs = fresh_judged.get("cheaper_knobs") or {}
    matched_knob = knobs.get("matched_by")
    knob_fact: Optional[Dict[str, Any]] = None
    if matched_knob:
        arm = next((a for a in knobs.get("prompt_arms") or ()
                    if f"prompt arm {a.get('index', 0)}" == matched_knob), None)
        edit_dirs = [c["frames"]["directed_mean"] for c in (fresh_judged.get("classes") or {}).values()
                     if (c.get("frames") or {}).get("directed_mean") is not None]
        m_arm = knobs.get("matched_arm") if isinstance(knobs.get("matched_arm"), Mapping) else {}
        knob_fact = {"name": matched_knob,
                     "directed_effect": _clean_float((arm or {}).get("directed_effect")),
                     "near_miss_abs": _clean_float((arm or {}).get("near_miss_abs")),
                     "near_miss": m_arm.get("near_miss"),
                     "edit_directed_effect": min(edit_dirs) if edit_dirs else None,
                     "edit_near_miss_abs": _clean_float(((fresh_judged.get("batteries") or {}).get("near_misses")
                                                         or {}).get("abs_effect"))}
    if fresh_ok and folded_ok and reworded_ok:
        verdict = PASSED[1] if fv == "lead, matched by a cheaper knob" else PASSED[0]
    else:
        verdict = "failed"
    return out(verdict, reasons, matched_by_cheaper_knob=matched_knob, cheaper_knob=knob_fact)


def _controls_judged(dv: Dict[str, Any], ctl_means: List[Optional[float]]) -> Tuple[List[Optional[float]], List[bool]]:
    """A matched or sham family's control means as the judgement takes them: each control edit that, as read, did not
    change the stream as the edit did (`dv["apart"]`, from `level_claim._delivered_of`) is taken out of the edit's
    favour (`level_claim.set_apart_aside`: its mean None, which `control_standing` counts as moving as much), and
    `dv` is told how many were (`not_comparable`). Returns (the means to judge by, which control edits were set
    aside); the means as read are not touched. "Matched" other sites are matched on a base pre-pass's expectation,
    and on the 31B most of them then delivered under half of what the edit did: a control edit that hardly touched
    the stream is no control. A control edit with no figure, and every control edit when the edit has none, is set
    aside too."""
    apart = [bool(a) for a in (dv.get("apart") or ())]
    judged, dv["not_comparable"] = lcl.set_apart_aside(dv, ctl_means)
    return judged, apart


def _loud_of(dv: Mapping[str, Any]) -> Dict[str, Any]:
    """The edit's and each control edit's change to the stream as read, by place (over the prompt, over the answer,
    at the last position), from `level_claim._delivered_of`: what an intake sets beside the home trial's."""
    return {"edit": {"prompt": dv.get("edit_prompt"), "answer": dv.get("edit"), "end": dv.get("edit_end")},
            "controls": {"prompt": list(dv.get("per_control_prompt") or ()), "answer": list(dv.get("per_control") or ()),
                         "end": list(dv.get("per_control_end") or ())}}


def judge_readings(
    brief: lbr.Brief,
    bars: lcl.BarSet,
    trial_cfg: Mapping[str, Any],
    readings: Mapping[str, Optional[Mapping[str, Any]]],
    drawn: Mapping[str, Sequence[Any]],
    *,
    cheaper_knobs: Mapping[str, Any],
    practice_count: int,
    practice_best: Optional[float],
    base_checksum_unchanged: bool,
    base_after: bool,
    unpacker_fallbacks: int,
    void_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """From a trial's readings to its judgement: the one path for a trial as it is read (`run_trial_of_record`) and a
    trial judged again from a book (`rejudge_trial`).

    `readings`: the results (or the book's bodies) of the readings "matched", "same_site", "sham" (None unless the
    site was chosen by a declared rule), "reworded", "neutral", "nearmiss" and "panel". `drawn`: "target" and
    "reworded", each a list of things with `.item.name`, `.item.id`, `.frame_id` and `.half`. Returns
    {"fresh_judged", "folded", "reworded", "trial", "inputs"}: `inputs` is every figure the judgement was made from
    (per class the items' effects, the floor, the reversed dose and each control edit's mean, both as read,
    `controls_as_read`, and as judged, `controls`, with which were set aside for not changing the stream as the edit
    did, `controls_aside`; the folded items; the reworded set's the same; the batteries), which is what an intake
    sets beside the home trial's (`trial_figures`)."""
    main_dose = float(trial_cfg["main_dose"])
    tol = float(trial_cfg["match_tolerance"])
    selection_mode = str(trial_cfg["selection_mode"])
    rule_preset = str(trial_cfg.get("rule_preset") or "trial-3")
    is_trial5 = rule_preset == "trial-5"
    loudness_ratio_min = float(trial_cfg.get("loudness_ratio_min", TRIAL5_LOUDNESS_MIN_RATIO))
    ftol = {"tol_floor_mult": float(trial_cfg["folded_tol_floor_mult"]), "tol_rel": float(trial_cfg["folded_tol_rel"]),
            "tol_min": float(trial_cfg["folded_tol_min"])}
    target_drawn, rw_drawn = list(drawn.get("target") or ()), list(drawn.get("reworded") or ())
    r_matched, r_same, r_sham = readings.get("matched"), readings.get("same_site"), readings.get("sham")
    r_rw = readings.get("reworded")
    r_neu, r_nm, r_pan = readings.get("neutral"), readings.get("nearmiss"), readings.get("panel")

    if void_reason is None:
        for tag, r, needed in (("other_sites_matched", r_matched, True), ("same_site", r_same, True),
                               ("sham_target", r_sham, selection_mode == "declared_rule"),
                               ("reworded", r_rw, True), ("neutral_text", r_neu, True), ("near_misses", r_nm, True),
                               ("labelled_panel", r_pan, True)):
            if r is None:
                if needed:
                    void_reason = f"The trial's {tag} reading was not taken."
                    break
                continue
            if r.get("status") != "ok":
                void_reason = f'The trial\'s {tag} reading ended "{r.get("status")}": {r.get("why")}'
                break

    classes_payload: Dict[str, Dict[str, Any]] = {}
    folded_by_class: Dict[str, Dict[str, Any]] = {}
    bat_payload: Dict[str, Dict[str, Any]] = {}
    reworded_eval: Optional[Dict[str, Any]] = None
    rw_classes: Dict[str, Dict[str, Any]] = {}
    rw_folded: Dict[str, Dict[str, Any]] = {}
    at_end = lcl.read_at_end(brief)  # the metric is read at the last position: what was delivered there counts too

    def slim(dv: Optional[Dict[str, Any]]) -> None:
        # each control's own figures stay in its reading, and in `delivered_as_read` for an intake to compare
        for key in ("per_control", "per_control_end", "per_control_prompt", "per_control_metric", "apart"):
            if isinstance(dv, dict):
                dv.pop(key, None)

    if void_reason is None:
        for cls_name in ("small", "large"):
            it_effs, fl_m, rev_m, ctl_m = lcl._extract_item_effects(r_matched, target_drawn, cls_name, brief.metric, main_dose)
            _, fl_s, _, ctl_s = lcl._extract_item_effects(r_same, target_drawn, cls_name, brief.metric, main_dose)
            fl_both = max([x for x in (fl_m, fl_s) if x is not None], default=None)
            # the control edits' means as read, kept beside the ones the judgement takes: the first are what one
            # trial's figures are set beside another's by, the second have those set aside taken out
            as_read: Dict[str, Any] = {"other_sites_matched": list(ctl_m), "same_site": list(ctl_s)}
            aside: Dict[str, Any] = {}
            ctls_deliv: Dict[str, Any] = {}
            if is_trial5:
                dv_m = lcl._delivered_of(
                    r_matched, target_drawn, cls_name, main_dose, compare=True, at_end=at_end,
                    rule_preset="trial-5", loudness_ratio_min=loudness_ratio_min,
                )
                dv_s = lcl._delivered_of(
                    r_same, target_drawn, cls_name, main_dose, compare=False, at_end=at_end,
                    rule_preset="trial-5", loudness_ratio_min=loudness_ratio_min,
                )
                loud: Dict[str, Any] = {"other_sites_matched": _loud_of(dv_m), "same_site": _loud_of(dv_s)}
                aside["other_sites_matched"] = [bool(a) for a in (dv_m.get("apart") or ())]
                valid_m = sum(1 for a in aside["other_sites_matched"] if not a)
                draws_m = lcl.separate_draws(dv_m)
                eff_m = lcl.trial5_effective_controls(len(ctl_m), valid_m, draws_m, require_disjoint=True)
                dv_m["effective_controls"] = eff_m
                ctls_cls: Dict[str, Any] = {"other_sites_matched": list(ctl_m), "same_site": list(ctl_s)}
                eff_cls: Dict[str, Any] = {"other_sites_matched": eff_m, "same_site": len(ctl_s)}
                ctls_deliv["other_sites_matched"] = {
                    "edit": dv_m.get("edit_delivered_metric"),
                    "controls": list(dv_m.get("per_control_metric") or ()),
                    "filter_quiet": True,
                }
                ctls_deliv["same_site"] = {
                    "edit": dv_s.get("edit_delivered_metric"),
                    "controls": list(dv_s.get("per_control_metric") or ()),
                    "filter_quiet": False,
                }
                deliv_cls: Dict[str, Any] = {"other_sites_matched": dv_m, "same_site": dv_s}
                if r_sham is not None:
                    _, _, _, ctl_sh = lcl._extract_item_effects(r_sham, target_drawn, cls_name, brief.metric, main_dose)
                    as_read["sham_target"] = list(ctl_sh)
                    dv_sh = lcl._delivered_of(
                        r_sham, target_drawn, cls_name, main_dose, compare=True, at_end=at_end,
                        rule_preset="trial-5", loudness_ratio_min=loudness_ratio_min,
                    )
                    loud["sham_target"] = _loud_of(dv_sh)
                    aside["sham_target"] = [bool(a) for a in (dv_sh.get("apart") or ())]
                    valid_sh = sum(1 for a in aside["sham_target"] if not a)
                    eff_sh = lcl.trial5_effective_controls(len(ctl_sh), valid_sh, None, require_disjoint=False)
                    dv_sh["effective_controls"] = eff_sh
                    ctls_cls["sham_target"] = list(ctl_sh)
                    eff_cls["sham_target"] = eff_sh
                    ctls_deliv["sham_target"] = {
                        "edit": dv_sh.get("edit_delivered_metric"),
                        "controls": list(dv_sh.get("per_control_metric") or ()),
                        "filter_quiet": True,
                    }
                    deliv_cls["sham_target"] = dv_sh
            else:
                dv_m = lcl._delivered_of(r_matched, target_drawn, cls_name, main_dose, compare=True, at_end=at_end)
                loud = {"other_sites_matched": _loud_of(dv_m)}
                ctl_m, aside["other_sites_matched"] = _controls_judged(dv_m, ctl_m)
                ctls_cls = {"other_sites_matched": ctl_m, "same_site": ctl_s}
                # a reading that records no count of its separate draws shows none: it is counted as one
                draws_m = lcl.separate_draws(dv_m)
                eff_cls = {"other_sites_matched": draws_m if draws_m is not None else 1}
                deliv_cls = {
                    "other_sites_matched": dv_m,
                    "same_site": lcl._delivered_of(r_same, target_drawn, cls_name, main_dose, at_end=at_end),
                }
                if r_sham is not None:
                    _, _, _, ctl_sh = lcl._extract_item_effects(r_sham, target_drawn, cls_name, brief.metric, main_dose)
                    as_read["sham_target"] = list(ctl_sh)
                    # a sham that moves the stream much more or less than the edit is not a control for it: it is
                    # counted against the edit (as the claim gate does), and the sheet says how many
                    dv_sh = lcl._delivered_of(r_sham, target_drawn, cls_name, main_dose, compare=True, at_end=at_end)
                    loud["sham_target"] = _loud_of(dv_sh)
                    ctl_sh, aside["sham_target"] = _controls_judged(dv_sh, ctl_sh)
                    ctls_cls["sham_target"] = ctl_sh
                    deliv_cls["sham_target"] = dv_sh
            for dv in deliv_cls.values():
                slim(dv)
            classes_payload[cls_name] = {"item_effects": it_effs, "floor": fl_both, "reversed_mean": rev_m,
                                         "controls": ctls_cls, "controls_as_read": as_read, "controls_aside": aside,
                                         "controls_effective": eff_cls, "delivered": deliv_cls,
                                         "delivered_as_read": loud,
                                         **({"controls_delivered": ctls_deliv} if is_trial5 else {}),
                                         "item_gate": lcl.item_gate_of(r_matched, target_drawn)}
            folded_by_class[cls_name] = extract_folded_class(r_matched, target_drawn, cls_name, brief.metric)

        for cls_name in ("small", "large"):
            it_effs, fl_rw, _, ctl_rw = lcl._extract_item_effects(r_rw, rw_drawn, cls_name, brief.metric, main_dose)
            rw_read = list(ctl_rw)
            if is_trial5:
                dv_rw = lcl._delivered_of(
                    r_rw, rw_drawn, cls_name, main_dose, compare=True, at_end=at_end,
                    rule_preset="trial-5", loudness_ratio_min=loudness_ratio_min,
                )
                rw_loud = {"other_sites_matched": _loud_of(dv_rw)}
                rw_aside = [bool(a) for a in (dv_rw.get("apart") or ())]
                valid_rw = sum(1 for a in rw_aside if not a)
                draws_rw = lcl.separate_draws(dv_rw)
                eff_rw = lcl.trial5_effective_controls(len(ctl_rw), valid_rw, draws_rw, require_disjoint=True)
                dv_rw["effective_controls"] = eff_rw
                rw_cd = {
                    "other_sites_matched": {
                        "edit": dv_rw.get("edit_delivered_metric"),
                        "controls": list(dv_rw.get("per_control_metric") or ()),
                        "filter_quiet": True,
                    }
                }
                slim(dv_rw)
                rw_classes[cls_name] = {"item_effects": it_effs, "floor": fl_rw,
                                        "controls": {"other_sites_matched": list(ctl_rw)},
                                        "controls_as_read": {"other_sites_matched": rw_read},
                                        "controls_aside": {"other_sites_matched": rw_aside},
                                        "controls_effective": {"other_sites_matched": eff_rw},
                                        "controls_delivered": rw_cd,
                                        "delivered": dv_rw, "delivered_as_read": rw_loud,
                                        "item_gate": lcl.item_gate_of(r_rw, rw_drawn)}
            else:
                dv_rw = lcl._delivered_of(r_rw, rw_drawn, cls_name, main_dose, compare=True, at_end=at_end)
                rw_loud = {"other_sites_matched": _loud_of(dv_rw)}
                ctl_rw, rw_aside = _controls_judged(dv_rw, ctl_rw)
                draws_rw = lcl.separate_draws(dv_rw)
                slim(dv_rw)
                rw_classes[cls_name] = {"item_effects": it_effs, "floor": fl_rw, "controls": {"other_sites_matched": ctl_rw},
                                        "controls_as_read": {"other_sites_matched": rw_read},
                                        "controls_aside": {"other_sites_matched": rw_aside},
                                        "controls_effective": {"other_sites_matched": draws_rw if draws_rw is not None else 1},
                                        "delivered": dv_rw, "delivered_as_read": rw_loud,
                                        "item_gate": lcl.item_gate_of(r_rw, rw_drawn)}
            rw_folded[cls_name] = extract_folded_class(r_rw, rw_drawn, cls_name, brief.metric)
        reworded_eval = judge_reworded(
            brief, bars, rw_classes, rw_folded, rule_preset=rule_preset,
            loudness_ratio_min=loudness_ratio_min, **ftol,
        )

        def both(r: Mapping[str, Any], metric: str, which: int) -> List[float]:
            got = [lcl._mean_metric_from_read(r, metric, main_dose, cls_name=c)[which] for c in ("small", "large")]
            return [v for v in got if v is not None]

        counted = lcl.battery_items  # of the items given, how many read, and how many of those under the item gate

        neu_kls, neu_ctls = both(r_neu, "kl", 0), both(r_neu, "kl", 1)
        bat_payload["neutral_text"] = {"mean_kl": max(neu_kls) if neu_kls else None,
                                       "control_kl_max": max(neu_ctls) if neu_ctls else None, "items": counted(r_neu)}
        nm_vals = both(r_nm, brief.metric, 0)
        bat_payload["near_misses"] = {"mean_effect": nm_vals[-1] if nm_vals else None,
                                      "abs_effect": max((abs(v) for v in nm_vals), default=None), "items": counted(r_nm)}
        p_owns, p_kls = both(r_pan, "own", 0), both(r_pan, "kl", 0)
        bat_payload["labelled_panel"] = {"own_drop": max((max(0.0, -v) for v in p_owns), default=None),
                                         "mean_kl": max(p_kls) if p_kls else None, "items": counted(r_pan)}
        bat_payload["habitat"] = {"available": False, "note": "no atlas passages index mounted"}

    fresh_judged = lcl.judge_claim(
        brief=brief, bars=bars, classes=classes_payload, batteries=bat_payload, cheaper_knobs=dict(cheaper_knobs),
        selection_mode=selection_mode, practice_count=int(practice_count), practice_best=practice_best,
        void_reason=void_reason, rule_preset=rule_preset, loudness_ratio_min=loudness_ratio_min,
    )
    folded_eval = judge_folded(brief, bars, fresh_judged, folded_by_class, **ftol)
    trial_judged = judge_trial(
        brief, bars, fresh_judged, folded_eval=folded_eval, reworded_eval=reworded_eval,
        base_checksum_unchanged=base_checksum_unchanged, base_after=base_after,
        unpacker_fallbacks=unpacker_fallbacks, void_reason=void_reason,
        rule_preset=rule_preset, loudness_ratio_min=loudness_ratio_min,
    )
    inputs = {"classes": classes_payload, "folded": folded_by_class, "reworded_classes": rw_classes,
              "reworded_folded": rw_folded, "batteries": bat_payload}
    return {"fresh_judged": fresh_judged, "folded": folded_eval, "reworded": reworded_eval, "trial": trial_judged,
            "inputs": inputs}


def trial_figures(inputs: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    """Every figure a trial's judgement was made from, by name: what one trial is set beside another by.

    `target:<class>:item:<item id>` and `reworded:<class>:item:<item id>` (each item's effect at the main dose),
    `...:folded:<item id>` (the same in the folded form), `...:control:<family>:<n>` (each control edit's mean AS
    READ; None for one with no finite reading on every item. Whether a control edit was then set aside for
    changing the stream less than the edit did is no figure: it turns on a ratio that can sit at 1, and
    `controls_aside` in the judgement's inputs says it), `...:loud:<family>:edit:<place>` and
    `...:loud:<family>:<n>:<place>` (what the edit and each matched or sham control edit changed the stream by, over
    the prompt, over the answer and at the last position), `...:draws:<family>` (how many separate draws the control
    sets were counted as), `...:floor`, `target:<class>:reversed`, and `battery:<name>:<key>` for each number a
    battery gave."""
    out: Dict[str, Optional[float]] = {}
    for group, key_c, key_f in (("target", "classes", "folded"), ("reworded", "reworded_classes", "reworded_folded")):
        for cls_name, cd in (inputs.get(key_c) or {}).items():
            for e in cd.get("item_effects") or ():
                out[f"{group}:{cls_name}:item:{e['item_id']}"] = _clean_float(e.get("value"))
            out[f"{group}:{cls_name}:floor"] = _clean_float(cd.get("floor"))
            if "reversed_mean" in cd:
                out[f"{group}:{cls_name}:reversed"] = _clean_float(cd.get("reversed_mean"))
            for fam, vals in sorted((cd.get("controls_as_read") or cd.get("controls") or {}).items()):
                for c, v in enumerate(vals or ()):
                    out[f"{group}:{cls_name}:control:{fam}:{c}"] = _clean_float(v)
            for fam, lo in sorted((cd.get("delivered_as_read") or {}).items()):
                for place, v in sorted((lo.get("edit") or {}).items()):
                    out[f"{group}:{cls_name}:loud:{fam}:edit:{place}"] = _clean_float(v)
                for place, vals in sorted((lo.get("controls") or {}).items()):
                    for c, v in enumerate(vals or ()):
                        out[f"{group}:{cls_name}:loud:{fam}:{c}:{place}"] = _clean_float(v)
            for fam, n in sorted((cd.get("controls_effective") or {}).items()):
                out[f"{group}:{cls_name}:draws:{fam}"] = _clean_float(n)
        for cls_name, fd in (inputs.get(key_f) or {}).items():
            for e in fd.get("item_effects") or ():
                out[f"{group}:{cls_name}:folded:{e['item_id']}"] = _clean_float(e.get("value"))
    for bname, bd in sorted((inputs.get("batteries") or {}).items()):
        for k, v in sorted(bd.items()):
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[f"battery:{bname}:{k}"] = _clean_float(v)
    return out


# --------------------------------------------------------------------------------------------- the sheet & the sentence


def _fmt(x: Optional[float], digits: int = 4) -> str:
    if x is None:
        return "none"
    return f"{float(x):.{digits}f}"


def _knob_near_miss(kf: Mapping[str, Any]) -> str:
    """What a sheet and a sentence say of the near-miss effect of the prompt arm that matched, beside the edit's."""
    nm = _clean_float(kf.get("near_miss_abs"))
    if nm is None:
        return "its near-miss effect was not read, and it is taken to match on its effect alone"
    return (f"its near-miss effect was {_fmt(nm)} against the edit's {_fmt(kf.get('edit_near_miss_abs'))}"
            + (f" ({kf['near_miss']})" if kf.get("near_miss") else ""))


def _kind_words(meta: Mapping[str, Any]) -> str:
    if meta.get("rerun_of"):
        return "a volunteer's re-run"
    return "of record" if meta.get("of_record") else "a dry run"


def folded_settings_words(trial_cfg: Mapping[str, Any]) -> str:
    """What a sheet and a sentence of record say when a registration's folded-form tolerance was not set as the
    code's defaults set it: each setting that differs, with its value and the default; "" when none does."""
    said = []
    for key, default, what in (("folded_tol_floor_mult", DEFAULT_FOLDED_FLOOR_MULT, "floor multiplier"),
                               ("folded_tol_rel", DEFAULT_FOLDED_REL_TOL, "share of the per-row effect"),
                               ("folded_tol_min", DEFAULT_FOLDED_MIN_TOL, "least tolerance")):
        v = _clean_float(trial_cfg.get(key))
        if v is not None and v != float(default):
            said.append(f"a {what} of {v:g}, where the code's default is {float(default):g}")
    if not said:
        return ""
    return ("registered with " + "; ".join(said) + " (the tolerance is the largest of the floor multiplier times "
            "the floor, the share of the per-row effect and the least tolerance, and never more than half the house "
            "bar)")


def _same_direction_line(meta: Mapping[str, Any]) -> str:
    """The sheet's line of the earlier readings of the edit's direction on any brief, as the gate found them."""
    rows = meta.get("same_direction")
    if not isinstance(rows, list):
        return "same direction on any brief: not recorded for this trial"
    return (f"same direction on any brief ({lcl.DIRECTION_WORDS}), before this trial in this book: "
            + lcl.same_direction_words(rows))


def trial_sentence(
    brief: lbr.Brief,
    trial_cfg: Mapping[str, Any],
    fresh_judged: Mapping[str, Any],
    trial_judged: Mapping[str, Any],
    meta: Mapping[str, Any],
) -> Optional[str]:
    """The bounded sentence of a trial of record that passed, and of nothing else (a dry run and a re-run have none).

    It is the fresh reading's own sentence, as the claim gate writes it (dose, items and frames, interval, floor and
    bar, control edits, selection, which fresh reading of how many, batteries, cheaper knobs) without the two
    sentences that are a claim's alone, with what the trial adds: the conditions it was of record under, each as it
    was found; the small batch class beside the large one; the folded form in both; the reworded set and where it
    came from; the claim reading it follows, if the book holds one; the cheaper knob's own figure when one matched;
    and that it was read once in one book."""
    verdict = trial_judged.get("verdict")
    if verdict not in PASSED or not meta.get("of_record") or meta.get("rerun_of"):
        return None
    base = lcl.claim_sentence(brief, fresh_judged, meta, tail=False)
    if base is None:
        return None
    rows = (meta.get("design") or {}).get("rows") or {}
    sm = (fresh_judged.get("classes") or {}).get("small") or {}
    sm_fr, sm_hb = sm.get("frames") or {}, sm.get("house_bar") or {}
    sm_osm = (sm.get("controls") or {}).get("other_sites_matched") or {}
    if sm_osm.get("rule_preset") == "trial-5":
        sm_raw, sm_norm = sm_osm.get("raw") or {}, sm_osm.get("normalized") or {}
        small_ctl_words = (
            f"{sm_osm.get('at_least')} of {sm_osm.get('effective_controls')}/{sm_osm.get('count')} matched "
            f"other-site control edits moved as much (raw p_fw {_fmt(sm_raw.get('p_fw'), 3)}, normalized p_fw "
            f"{_fmt(sm_norm.get('p_fw'), 3)})"
        )
    else:
        small_ctl_words = f"{sm_osm.get('at_least')} of {sm_osm.get('count')} matched other-site control edits moved as much"
    small_part = (
        f" Those figures are of the large batch class (rows {rows.get('large')}); in the small one (rows "
        f"{rows.get('small')}) it moved {brief.metric} by {_fmt(sm_fr.get('mean'))} (floor {_fmt(sm_hb.get('floor'))}, "
        f"house bar {_fmt(sm_hb.get('bar'))}; {small_ctl_words})."
    )
    fl_all = (trial_judged.get("folded") or {}).get("classes") or {}
    fl, fl_s = fl_all.get("large") or {}, fl_all.get("small") or {}
    rw = trial_judged.get("reworded") or {}
    rw_cls = (rw.get("classes") or {}).get("large") or {}
    rw_fr = rw_cls.get("frames") or {}
    rw_ctl = (rw_cls.get("controls") or {}).get("other_sites_matched") or {}
    rw_fl = ((rw.get("folded") or {}).get("classes") or {}).get("large") or {}
    rw_sm = ((rw.get("classes") or {}).get("small") or {}).get("frames") or {}
    rw_ig = rw_cls.get("item_gate") if isinstance(rw_cls.get("item_gate"), Mapping) else None
    rw_gate = (f"; {rw_ig.get('under_bar')} of its {rw_ig.get('items')} items that read under the kernel's item gate"
               if rw_ig and rw_ig.get("under_bar") else "")
    if rw_ctl.get("rule_preset") == "trial-5":
        rw_raw, rw_norm = rw_ctl.get("raw") or {}, rw_ctl.get("normalized") or {}
        rw_ctl_words = (
            f"{rw_ctl.get('at_least')} of {rw_ctl.get('effective_controls')}/{rw_ctl.get('count')} matched control "
            f"edits moved as much, raw p_fw {_fmt(rw_raw.get('p_fw'), 3)}, normalized p_fw "
            f"{_fmt(rw_norm.get('p_fw'), 3)}"
        )
    else:
        rw_ctl_words = (
            f"{rw_ctl.get('at_least')} of {rw_ctl.get('count')} matched control edits moved as much, "
            f"p {_fmt(rw_ctl.get('p_fw'), 3)}"
        )
    src = meta.get("source_claim")
    src_part = (f" It follows the claim reading of this edit at book line {src.get('seq')} ({src.get('verdict')})."
                if isinstance(src, Mapping)
                else " No claim reading of this edit on this brief stands in this book before it.")
    sd_rows = meta.get("same_direction")
    if isinstance(sd_rows, list):
        src_part += (f" Of this edit's direction ({lcl.DIRECTION_WORDS}) the book had before it, on any brief, "
                     f"{lcl.same_direction_words(sd_rows)}.")
    fold_w = folded_settings_words(trial_cfg)
    fold_part = f" Its folded-form tolerance was {fold_w}." if fold_w else ""
    kf = trial_judged.get("cheaper_knob")
    knob_part = (
        f" The cheaper knob: {kf.get('name')}, one of the brief's own prompts and no change to the weights, moved "
        f"{brief.metric} by {_fmt(kf.get('directed_effect'))} in the brief's direction, against the edit's "
        f"{_fmt(kf.get('edit_directed_effect'))}; " + _knob_near_miss(kf) + "."
        if isinstance(kf, Mapping) else ""
    )
    k = int(meta.get("earlier_fresh_readings") or 0)
    frames_part = (
        f" The fresh items are new fillings of the brief's kept-back frames, which {k} earlier fresh "
        f"reading{'s' if k != 1 else ''} of the brief in this book had already read."
        if k else
        " The fresh items are new fillings of the brief's kept-back frames, which no earlier fresh reading in this "
        "book had read."
    )
    return (
        f'Trial of record "{trial_cfg.get("trial_name")}" (registration {str(meta.get("trial_sha256"))[:12]}, read at '
        f"commit {str(meta.get('repo_commit'))[:12]} from a clean checkout, in a process that had asked nothing of the "
        f"model before it, the registration folder committed, the runner and reader as registered, in the level book "
        f"of the environment it ran in, at line {meta.get('registration_seq')}): {base}{small_part} "
        f"The folded form of the edit, the change written into the weights, read {_fmt((fl.get('frames') or {}).get('mean'))} "
        f"on the same items (largest gap from the per-row form {_fmt(fl.get('max_abs_gap'))}, tolerance "
        f"{_fmt(fl.get('tolerance'))}; the same bits on {fl.get('same_bits_count')} of {fl.get('taken_count')} items), "
        f"and {_fmt((fl_s.get('frames') or {}).get('mean'))} in the small class (largest gap "
        f"{_fmt(fl_s.get('max_abs_gap'))}).{fold_part} "
        f"On reworded set {str(trial_cfg.get('reworded_id'))[:12]} ({trial_cfg.get('reworded_origin')}; read "
        f"{meta.get('reworded_use_index')} of at most {MAX_REWORDED_USES} times in this book{rw_gate}) it moved {brief.metric} by "
        f"{_fmt(rw_fr.get('mean'))} (half 0 {_fmt((rw_fr.get('half_0') or {}).get('mean'))}, half 1 "
        f"{_fmt((rw_fr.get('half_1') or {}).get('mean'))}; {rw_ctl_words}; folded {_fmt((rw_fl.get('frames') or {}).get('mean'))}; "
        f"small class {_fmt(rw_sm.get('mean'))})."
        f"{src_part}{knob_part}{frames_part} It was read once in that book, and the harness cannot see another book, "
        "a copy of that one, or that one cut back to an earlier line. "
        f"{'Passed' if verdict == PASSED[0] else 'Passed, matched by a cheaper knob'}. It is of this base checkpoint "
        "and these items: an adapter made from the edit and served over another quantisation is another object, to "
        "be measured there."
    )


def render_trial_sheet(
    brief: lbr.Brief,
    bars: lcl.BarSet,
    trial_cfg: Mapping[str, Any],
    fresh_judged: Mapping[str, Any],
    trial_judged: Mapping[str, Any],
    meta: Mapping[str, Any],
    sentence: Optional[str],
) -> str:
    """The trial's sheet: what kind of trial it was and why, the conditions as found, the book it is counted in, the
    calibration its bars came from and how that was taken, the fresh reading as the claim gate's own sheet prints it
    (with every earlier fresh reading and trial of the brief), the folded form, the reworded set, and the sentence
    when there is one."""
    kind = _kind_words(meta)
    head = {"of record": "TRIAL OF RECORD", "a dry run": "DRY RUN OF A TRIAL (not of record)",
            "a volunteer's re-run": "RE-RUN OF A TRIAL (a volunteer's; not of record)"}[kind]
    verdict = trial_judged["verdict"]
    preset_s = str(trial_cfg.get("rule_preset") or TRIAL_RULE_PRESET)
    rule_line = f"rule: {preset_s} (version {trial_cfg.get('v')})"
    if preset_s == "trial-5":
        lrm_s = float(trial_cfg.get("loudness_ratio_min", TRIAL5_LOUDNESS_MIN_RATIO))
        rule_line += f" | loudness_ratio_min={lrm_s:g} | dual dominance (raw + normalized selectivity)"
    out: List[str] = [
        f"=== {head}: {trial_cfg['trial_name']} ===",
        f"verdict: {verdict}" + ("" if kind == "of record" else f" ({kind}: not a verdict of record)"),
        rule_line,
    ]
    for why in meta.get("not_of_record") or ():
        out.append(f"  not of record: {why}")
    proc = meta.get("process") or {}
    n_before = int(proc.get("readings", 0)) + int(proc.get("captures", 0)) + int(proc.get("forwards", 0))
    co = meta.get("checkout") or {}
    bkn = meta.get("book") if isinstance(meta.get("book"), Mapping) else {}
    fb = meta.get("unpacker_fallbacks")
    cs = meta.get("calibration_settings") if isinstance(meta.get("calibration_settings"), Mapping) else {}
    cal_where = meta.get("bars_calibration_where") or "this book"
    if cs and isinstance(cs.get("layer"), int):
        cal_how = (f": a probe of {cs.get('n_cols')} columns at layer {cs['layer']} (page layer {cs['layer'] + 1}) "
                   f"against {cs.get('n_controls')} control edits (seed {cs.get('seed')}); each bar is the larger of its "
                   f"registered least and {cs.get('mult')} times the largest figure they gave: {lcl.bars_in_words(bars)}")
    else:
        cal_how = f": how it was taken is not recorded; {lcl.bars_in_words(bars)}"
    out += [
        f"registration: {str(meta.get('trial_sha256') or '')[:16]} (registered {trial_cfg.get('registered_at')} at commit "
        f"{str(trial_cfg.get('repo_commit'))[:12]})"
        + (f" | re-run of home registration {str(meta.get('rerun_of'))[:16]}" if meta.get("rerun_of") else ""),
        f"read at commit {str(meta.get('repo_commit'))[:12]}: checkout "
        + ("clean" if co.get("dirty") is False else ("not known to git" if co.get("dirty") is None else
                                                     f"with {co.get('changed')} path(s) changed"))
        + (f", {co.get('hidden')} file(s) git is told to overlook" if co.get("hidden") else "")
        + f" | registration folder committed: {'yes' if co.get('folder_committed') else 'no'}"
        + f" | runner and reader as registered: {'yes' if co.get('sources_match') else 'no'}",
        "process: " + ("had asked nothing of the model before the trial" if n_before == 0 else
                       f"had begun {proc.get('readings', 0)} reading(s) and {proc.get('captures', 0)} capture(s) and "
                       f"run the model forward {proc.get('forwards', 0)} time(s) before the trial"),
        f"book: {meta.get('book_name')} ("
        + ("the level book of the environment this ran in" if bkn.get("default") else "a side book, not the level book")
        + f"); the trial was entered at line {meta.get('registration_seq')}, after the line that hashes to "
        f"{str(meta.get('book_head_before'))[:12]}. Read once and counted in this book: the harness cannot see another "
        "book, a copy of this one, or this one cut back to an earlier line",
        f"bars: {bars.short()} from the calibration at line {meta.get('bars_calibration_seq')} of {cal_where}{cal_how}",
        f"base: checksum unchanged={meta.get('base_checksum_unchanged')} over {meta.get('base_linears_checked')} linears "
        f"({meta.get('base_tensors_checked')} tensors); overlays {meta.get('overlays_in_force')}, unpacker fallbacks "
        f"{fb if fb is not None else 'not counted (no compiled unpacker to count them)'}",
        f"edit: {str(trial_cfg['edit_id'])[:16]} ({trial_cfg['edit_provenance']}) at dose {trial_cfg['main_dose']:g} | "
        f"linears: {', '.join(trial_cfg.get('edit_linears') or ())}",
    ]
    src = meta.get("source_claim")
    out.append(f"follows: the claim reading of this edit at book line {src.get('seq')} ({src.get('verdict')}"
               + (f", read at dose {src['main_dose']:g}" if isinstance(src.get("main_dose"), (int, float)) else "") + ")"
               if isinstance(src, Mapping) else
               "follows: no claim reading of this edit on this brief stands in this book")
    out.append(_same_direction_line(meta))
    fold_w = folded_settings_words(trial_cfg)
    if fold_w:
        out.append(f"folded tolerance: {fold_w}")
    k = int(meta.get("earlier_fresh_readings") or 0)
    out.append("fresh items: new fillings of the brief's kept-back frames, which "
               + (f"{k} earlier fresh reading{'s' if k != 1 else ''} of the brief in this book had already read"
                  if k else "no earlier fresh reading in this book had read")
               + "; the reworded set below is what stands outside them")
    kf = trial_judged.get("cheaper_knob")
    if isinstance(kf, Mapping):
        out.append(f"cheaper knob: {kf.get('name')}, one of the brief's own prompts and no change to the weights, moved "
                   f"{brief.metric} by {_fmt(kf.get('directed_effect'))} in the brief's direction, against the edit's "
                   f"{_fmt(kf.get('edit_directed_effect'))}; {_knob_near_miss(kf)}: a trial that meets every test then "
                   f'reads "{PASSED[1]}", not "{PASSED[0]}"')
    sz = trial_cfg.get("sizing") if isinstance(trial_cfg.get("sizing"), Mapping) else {}
    if isinstance(sz.get("matched"), Mapping):
        out.append("separate draws, by the look taken at registration (the base alone, on a sizing draw and on the "
                   "reworded set): "
                   + "; ".join(f"{what} {s.get('counted_as')} of {s.get('control_edits')} (a pass needs {s.get('needs')})"
                               for what, s in (("the fresh items' control sets", sz.get("matched") or {}),
                                               ("the reworded set's", sz.get("reworded") or {})))
                   + ". The count that judges is the readings' own, below")

    out += ["", "--- the fresh reading, as the claim gate's sheet prints a fresh reading ---"]
    out += ["  " + ln for ln in lcl.render_sheet(brief, bars, fresh_judged, meta, None).splitlines()]

    out += ["", "--- the folded form (the change written into the weights), beside the per-row form ---"]
    folded_classes = (trial_judged.get("folded") or {}).get("classes") or {}
    if not folded_classes:
        out.append("  not read")
    for cls_name, fc in folded_classes.items():
        if fc.get("available"):
            ffr = fc["frames"]
            out.append(
                f"  [{cls_name}] folded mean {_fmt(ffr['mean'])} | h0 {_fmt(ffr['half_0']['mean'])}, "
                f"h1 {_fmt(ffr['half_1']['mean'])} | from the per-row mean {_fmt(fc.get('mean_diff_vs_per_row'))}, largest "
                f"item gap {_fmt(fc.get('max_abs_gap'))} (tolerance {_fmt(fc.get('tolerance'))}) | same bits "
                f"{fc.get('same_bits_count')}/{fc.get('taken_count')} | agrees with the per-row form: {fc.get('gap_ok')} | "
                + ("no house bar in this class (floor too loud), so it clears none" if fc.get("no_bar")
                   else f"clears the bar: {fc.get('clears_bar')}, both halves: {fc.get('halves_ok')}")
                + f" | ok={fc.get('ok')}"
            )
        else:
            out.append(f"  [{cls_name}] folded form not read ({fc.get('why')})")

    out += ["", f"--- the reworded set {str(trial_cfg.get('reworded_id') or '')[:12]} ({trial_cfg.get('reworded_origin')}; "
                f"read {meta.get('reworded_use_index')} of at most {MAX_REWORDED_USES} times in this book; "
                f"{trial_cfg.get('reworded_controls')} matched control edits, judged alone at the level; it sits in the "
                "registration folder, as public as the commit that holds it) ---"]
    rw = trial_judged.get("reworded")
    if not isinstance(rw, Mapping):
        out.append("  not read")
    else:
        rw_fl_classes = ((rw.get("folded") or {}).get("classes") or {})
        for cls_name, rc in (rw.get("classes") or {}).items():
            fr = rc.get("frames") or {}
            ctl = (rc.get("controls") or {}).get("other_sites_matched") or {}
            hb = rc.get("house_bar") or {}
            if ctl.get("rule_preset") == "trial-5":
                rw_raw, rw_norm = ctl.get("raw") or {}, ctl.get("normalized") or {}
                excl_s = f"; excluded_quiet={ctl['excluded_quiet']}" if ctl.get("excluded_quiet") else ""
                out.append(
                    f"  [{cls_name}] per-row mean {_fmt(fr.get('mean'))} | h0 {_fmt((fr.get('half_0') or {}).get('mean'))}, "
                    f"h1 {_fmt((fr.get('half_1') or {}).get('mean'))} | floor {_fmt(hb.get('floor'))}, bar {_fmt(hb.get('bar'))} | "
                    f"matched effective_controls={ctl.get('effective_controls')}/{ctl.get('count')}{excl_s} "
                    f"(raw p_fw {_fmt(rw_raw.get('p_fw'), 4)}, normalized p_fw {_fmt(rw_norm.get('p_fw'), 4)}, "
                    f"p_fw {_fmt(ctl.get('p_fw'), 4)}) | ok={rc.get('ok')}"
                )
            else:
                out.append(
                    f"  [{cls_name}] per-row mean {_fmt(fr.get('mean'))} | h0 {_fmt((fr.get('half_0') or {}).get('mean'))}, "
                    f"h1 {_fmt((fr.get('half_1') or {}).get('mean'))} | floor {_fmt(hb.get('floor'))}, bar {_fmt(hb.get('bar'))} | "
                    f"matched {ctl.get('at_least')}/{ctl.get('count')} (p {_fmt(ctl.get('p_fw'), 3)}"
                    + (f"; {ctl['not_comparable']} of them did not deliver as the edit did and are counted as moving as much"
                       if ctl.get("not_comparable") else "")
                    + (f"; counted as {ctl['effective_count']} draws" if ctl.get("effective_count") not in (None, ctl.get("count")) else "")
                    + f") | ok={rc.get('ok')}"
                )
            dv = rc.get("delivered")
            if isinstance(dv, Mapping):
                out.append("  " + lcl.delivered_words(dv, ctl))
            if cls_name == "large" and lcl.item_gate_words(rc.get("item_gate")):
                out.append("  " + lcl.item_gate_words(rc.get("item_gate"), "reworded items"))
            rfc = rw_fl_classes.get(cls_name) or {}
            if rfc.get("available"):
                out.append(
                    f"  [{cls_name}] folded mean {_fmt((rfc.get('frames') or {}).get('mean'))} | largest item gap "
                    f"{_fmt(rfc.get('max_abs_gap'))} (tolerance {_fmt(rfc.get('tolerance'))}) | "
                    + ("no house bar in this class (floor too loud) | " if rfc.get("no_bar") else "")
                    + f"ok={rfc.get('ok')}"
                )
            else:
                out.append(f"  [{cls_name}] folded form not read ({rfc.get('why')})")

    if trial_judged.get("reasons"):
        out += ["", "--- why ---"]
        out += [f"  - {r}" for r in trial_judged["reasons"]]
    if sentence:
        out += ["", "--- the sentence of record ---", sentence]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------------- reading a trial


def _trial_seen_in_book(trial_sha256: str, book_path: Path) -> Optional[int]:
    """The line a registration of this hash was entered at in the book, or None."""
    if not book_path.exists():
        return None
    for ent in lb.entries(book_path):
        body = ent.get("body")
        if ent.get("kind") == "note" and isinstance(body, Mapping):
            if body.get("note_type") == "trial_registration" and body.get("trial_sha256") == trial_sha256:
                return int(ent["seq"])
    return None


def record_conditions(prereg_dir: Path, trial_cfg: Mapping[str, Any], *, repo_root: Optional[Path] = None,
                      book: Optional[Path] = None, seed_given: bool = False) -> Dict[str, Any]:
    """What a trial must find to be of record, each as it is found now: `reasons` lists, in words, every one that
    does not hold (empty when the trial may be of record).

    The process has asked nothing of the model through the kernel before it (`levelling.asked_in_process`: readings,
    captures and forwards; code that calls the model itself is not seen). The checkout (`ROOT_DIR`, or `repo_root`
    for a caller that only wants to look) is one git knows, with nothing changed, nothing untracked and no file git
    is told to overlook, and no code where the runner imports from that no commit holds (`unlisted_code`: source,
    compiled Python or an extension module). The registration folder is in the commit, byte for byte. The runner and the reader are the
    files hashed at registration. With `book`: it is the level book (`level_book.default_book_path`), the one book
    fresh readings are counted in, and not a side book. The seed of the draw was not handed in (`seed_given`). And
    the look taken at registration (`sizing_look`) did not say the trial could not pass by the count of its control
    edits.

    What none of this shows: that the level book is the only book there has been. A copy of it, or the book cut back
    to an earlier line, would take the same trial again, and the harness cannot see either."""
    root = Path(repo_root) if repo_root is not None else ROOT_DIR
    asked = lv.asked_in_process()
    commit, dirty = git_state(root)
    changed = checkout_changes(root)
    tracked = checkout_changes(root, tracked_only=True)
    hidden = hidden_from_status(root)
    unlisted = unlisted_code(root)
    not_committed = folder_committed(Path(prereg_dir), root)
    moved = sources_moved(source_hashes(SOURCE_ROOT), dict(trial_cfg.get("sources") or {}))
    reasons: List[str] = []
    if asked["readings"] or asked["captures"] or asked.get("forwards"):
        reasons.append(f"this process had already begun {asked['readings']} reading(s) and {asked['captures']} "
                       f"capture(s) and run the model forward {asked.get('forwards', 0)} time(s): a trial of record "
                       "is the first thing its process asks of the model")
    if dirty is None:
        reasons.append("the checkout is not one git can be asked about, so it cannot be shown clean")
    elif dirty:
        some = ", ".join((changed or [])[:3])
        reasons.append(f"the checkout has {len(changed or [])} uncommitted path(s) ({some}"
                       + (", ..." if changed and len(changed) > 3 else "") + ")")
    if hidden:
        reasons.append(f"git is told to overlook changes to {len(hidden)} file(s) of the checkout ({', '.join(hidden[:3])}"
                       + (", ..." if len(hidden) > 3 else "") + "), so it cannot be shown clean")
    if unlisted:
        reasons.append(f"the checkout holds {len(unlisted)} file(s) of code the runner would import that are in no "
                       f"commit ({', '.join(unlisted[:3])}" + (", ..." if len(unlisted) > 3 else "")
                       + "): source, compiled Python or an extension module that git does not track, whether or not "
                       "it was told to ignore it")
    # a question git could not be asked is not a condition that was found to hold
    if dirty is not None and (hidden is None or unlisted is None or tracked is None):
        reasons.append("git could not be asked which files it overlooks or tracks, so the checkout cannot be shown clean")
    if not_committed is not None:
        reasons.append(not_committed)
    if moved:
        reasons.append("the runner or reader is not the one registered (" + ", ".join(moved[:6])
                       + (", ..." if len(moved) > 6 else "") + ")")
    default_book: Optional[bool] = None
    if book is not None:
        default_book = Path(book).expanduser().resolve() == lb.default_book_path().resolve()
        if not default_book:
            reasons.append(f"it is read in {Path(book).name}, a side book and not the level book: a trial of record "
                           "is counted in the one book fresh readings are counted in")
    if seed_given:
        reasons.append("the seed of its draw was handed in, not drawn after the trial was entered in the book")
    # the look taken at registration (`sizing_look`): a trial it says could not pass by the count of its control
    # edits would spend the edit's one trial on a verdict that was settled before anything was read
    sz = trial_cfg.get("sizing") if isinstance(trial_cfg.get("sizing"), Mapping) else {}
    looked = all(isinstance(sz.get(role), Mapping) and isinstance(sz[role].get("could_pass"), bool)
                 for role in ("matched", "reworded"))
    if not looked:
        reasons.append("its registration records no look at how many separate draws its control sets count as")
    for role, what in (("matched", "fresh items'"), ("reworded", "reworded set's")):
        s = sz.get(role) if isinstance(sz.get(role), Mapping) else {}
        if looked and s.get("could_pass") is False:
            reasons.append("by the look taken at registration it could not pass: "
                           + _look_words(what, s, float(trial_cfg.get("match_tolerance") or 0.0)))
    return {
        "reasons": reasons,
        "process": asked,
        "checkout": {"commit": commit, "dirty": dirty, "changed": len(changed) if changed is not None else None,
                     "tracked_changed": len(tracked) if tracked is not None else None,
                     "hidden": len(hidden) if hidden is not None else None,
                     "unlisted_code": len(unlisted) if unlisted is not None else None,
                     "folder_committed": not_committed is None, "sources_match": not moved,
                     "sources_moved": moved[:12], "default_book": default_book, "seed_given": bool(seed_given)},
    }


def _as_drawn(rows: Sequence[Mapping[str, Any]]) -> List[Any]:
    """A note's record of drawn items (name, id, frame, half) as the things the readers take."""
    return [SimpleNamespace(item=SimpleNamespace(name=r["name"], id=r["item_id"]), frame_id=r["frame_id"],
                            half=int(r["half"])) for r in rows]


def _drawn_rows(drawn: Sequence[Any]) -> List[Dict[str, Any]]:
    return [{"name": d.item.name, "item_id": d.item.id, "frame_id": d.frame_id, "half": int(d.half)} for d in drawn]


def _plain(obj: Any) -> Any:
    """A value as the book takes it: a number that is not finite as None, a tuple as a list, a float of any kind as a
    float. A figure that came out as an infinity must not be what stops a verdict from being written."""
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, float):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def run_trial_of_record(
    h: lv.Handle,
    prereg_dir: Path,
    *,
    out_dir: Path,
    payload_dir: Optional[Path] = None,
    book_path: Optional[Path] = None,
    dry_run: bool = False,
    rerun: Optional[Mapping[str, Any]] = None,
    _seed_override: Optional[bytes] = None,
) -> Dict[str, Any]:
    """Read one registered trial.

    Before anything is written: the folder is verified (`verify_registration`); the trial is refused if this
    registration is already in the book or `out_dir` holds a trial's seed or result; the registered edit is built
    again on `h` and kept to its id; the fresh-reading gate is asked (`level_claim.fresh_reading_gate`, as for a
    claim, with the brief's budget counting claims and trials together, one trial an edit's direction on any brief,
    a trial only after a claim of it that read a lead, and a calibration that follows from the book); the bars must be the calibration the
    folder records, in this book; the reworded set must not be worn out (`MAX_REWORDED_USES`) or read in practice
    here, and must make items on this model; every reading the trial will take is asked of the kernel with no
    forward (`preflight_trial`); the conditions of record are looked at (`record_conditions`); and `out_dir` is made
    and written to. If the conditions of record do not hold the trial is refused, unless `dry_run`: then it is read
    as a dry run, which is judged and counted as a trial is and is never of record. (`dry_run=True` makes a dry run
    of a trial that could have been of record, too.)

    Then: the checksum of the base (`weight_edits.base_checksum`), the registration note, the draw from
    `os.urandom(32)` (its seed written to `trial_seed.json` in `out_dir` at once), the readings (`_trial_steps`: the
    fresh items against matched other-site control edits with the folded form beside, against same-site ones,
    against sham-target ones for a declared rule; the reworded set with the folded form beside; the three gating
    batteries), the brief's prompt arms, the checksum again, the judgement (`judge_readings`), the verdict note
    (`trial_of_record`, `trial_dry_run` or `trial_rerun`), and `trial_result.json` and `TRIAL_SHEET.md` in
    `out_dir`. Once the trial is entered in the book it always gets a verdict note: if anything raises after that,
    a `void` note saying so is written and the error is raised again. The result file holds the seed of the draw,
    so that a volunteer's kit can ask for the same items; the book does not.

    `rerun`: a volunteer's re-run of a kit (`level_rerun.run_volunteer_rerun`), {"of": the home registration's hash,
    "seed": the home draw's seed}: the folder is a kit, the bars' calibration is the one the registration records
    (a volunteer's book has none), the items are the home's, and the result is a re-run, never of record.

    `_seed_override`: a seed handed in, for the checks. A trial read with one is never of record."""
    is_rerun = rerun is not None
    reg = verify_registration(prereg_dir, kit=is_rerun)
    trial_cfg: Dict[str, Any] = reg["trial"]
    brief: lbr.Brief = reg["brief"]
    bars: lcl.BarSet = reg["bars"]
    edit_man: Dict[str, Any] = reg["edit_manifest"]
    reworded: RewordedSet = reg["reworded"]
    trial_sha: str = reg["trial_sha256"]
    if is_rerun and (not isinstance(rerun.get("of"), str) or not isinstance(rerun.get("seed"), (bytes, bytearray))
                     or len(rerun["seed"]) != 32):
        raise TrialRefused("A re-run names the home registration it is of and carries the 32 bytes of its draw.")

    reg_folder = Path(prereg_dir).resolve()
    out_path = Path(out_dir).resolve()
    if out_path == reg_folder or reg_folder in out_path.parents:
        raise TrialRefused(
            f"{out_path} is inside the registration folder: a registration is a flat folder of the files it was "
            "registered with, and a result written into it would leave it unverifiable. Give the result a folder of its own."
        )
    for nm in ("trial_result.json", "trial_seed.json"):
        if (out_path / nm).exists():
            raise TrialRefused(f"Read once: {out_path / nm} already exists. A trial is read once, into a folder of its own.")
    bk = Path(book_path).expanduser().resolve() if book_path is not None else lb.book_path().resolve()
    seen_at = _trial_seen_in_book(trial_sha, bk)
    if seen_at is not None:
        raise TrialRefused(
            f"Read once: trial registration {trial_sha[:12]} has already been recorded in {bk.name} (line {seen_at})."
        )

    we.assert_base(h.lm, h.hooks_at_load)
    edit = load_registered_edit(h, edit_man, payload_dir=payload_dir)
    no_fold = we.can_fold(h.lm, edit)
    if no_fold is not None:
        raise TrialRefused(f"A trial reads the folded form of its edit, and this edit has none on this model: {no_fold}")
    cal_reg = trial_cfg["bars_calibration"]
    try:
        lcl._check_edit_allowed_by_brief(edit, brief)
        gate = lcl.fresh_reading_gate(h, brief, bars, edit, bk, what="trial",
                                      calibration=dict(cal_reg) if is_rerun else None,
                                      main_dose=float(trial_cfg["main_dose"]))
    except lcl.ClaimRefused as exc:
        raise TrialRefused(str(exc)) from None
    hist, cal_note = gate["hist"], gate["cal_note"]
    if not is_rerun:
        cal_here = next(lb.entries(bk, start=int(cal_note["seq"]), limit=1))
        if int(cal_note["seq"]) != int(cal_reg["seq"]) or cal_here["hash"] != cal_reg.get("hash"):
            raise TrialRefused(
                f"The registration names the calibration at line {cal_reg['seq']} of {cal_reg.get('book')}; the "
                f"calibration of these bars in {bk.name} is another line (line {cal_note['seq']}): a trial is read in "
                "the book it was registered against."
            )

    main_dose = float(trial_cfg["main_dose"])
    doses = [main_dose, -main_dose, 0.0] if brief.direction != 0 else [main_dose, 0.0]
    for d in doses:
        dw = we.dose_refusal(edit, d, h.dtype)
        if dw:
            raise TrialRefused(f"Registered edit cannot be read at dose {d:g}: {dw}")
    selection_mode = str(trial_cfg["selection_mode"])
    sham_recipes: Optional[List[Dict[str, Any]]] = None
    if selection_mode == "declared_rule":
        sham_recipes = [dict(r) for r in trial_cfg.get("sham_recipes") or ()]
        try:
            shams = lcl._check_shams(h, brief, edit, sham_recipes, Path(prereg_dir))
        except lcl.ClaimRefused as exc:
            raise TrialRefused(str(exc)) from None
        if [s.id for s in shams] != list(trial_cfg.get("sham_edit_ids") or ()):
            raise TrialRefused("The registered sham recipes do not build the sham edits the registration names.")

    rw_uses_before = reworded_uses_in_book(reworded, bk)
    if rw_uses_before >= MAX_REWORDED_USES:
        raise TrialRefused(
            f'Reworded set "{reworded.name}" ({reworded.short()}) holds an item already read {rw_uses_before} times '
            f"in {bk.name} (at most {MAX_REWORDED_USES}): write a new set."
        )
    rw_practised = reworded_practised(reworded, bk)
    if rw_practised:
        raise TrialRefused(
            f'Reworded set "{reworded.name}" was read in practice in this book (line'
            f'{"s" if len(rw_practised) > 1 else ""} {", ".join(str(s) for s in rw_practised[:8])}): a set the edit '
            "may have been picked on is not outside what it was picked on. Write a new set."
        )
    # the reworded items, and every reading the trial will take, asked before anything is entered in the book
    sys_turn = (brief.chat_settings or {}).get("system")
    try:
        rw_drawn = reworded.to_drawn_items(h.tokenizer, system_override=sys_turn)
    except lv.Refused as exc:
        raise TrialRefused(f"The reworded set cannot be made into items on this model: {exc}") from None
    priced = preflight_trial(h, brief, edit, trial_cfg, reworded, sham_recipes, base_dir=Path(prereg_dir))

    cond = record_conditions(Path(prereg_dir), trial_cfg, book=bk, seed_given=_seed_override is not None)
    not_of_record = list(cond["reasons"])
    if is_rerun:
        # a re-run is never of record; what a home trial needs of its checkout and folder is not asked of it, and
        # what it found (its process, its checkout, whether its runner and reader are the home's) goes back with it
        not_of_record = ["a volunteer's re-run of a registered trial"]
    elif not_of_record and not dry_run:
        raise TrialRefused(
            "This trial would not be of record: " + "; ".join(not_of_record) + ". Mend that, or read it as a dry "
            "run (dry_run=True; --dry-run on the command line): a dry run is judged and counted as a trial is, "
            "spends a fresh reading of the brief all the same, and is never a verdict of record."
        )
    elif dry_run and not not_of_record:
        not_of_record = ["asked for as a dry run"]
    of_record = not not_of_record

    # the folder the result goes into: made and written to now, so that a folder that cannot take the result is
    # found before a fresh reading is spent (it is made after the checkout is looked at: an empty folder is not a
    # change git lists)
    try:
        out_path.mkdir(parents=True, exist_ok=True)
        probe = out_path / ".trial_write_probe"
        probe.write_bytes(b"probe\n")
        probe.unlink()
    except OSError as exc:
        raise TrialRefused(
            f"{out_path} cannot be written to ({exc.strerror or type(exc).__name__}): a trial's result and the seed "
            "of its draw are written there, so it is asked before anything is entered in the book."
        ) from None

    C = int(trial_cfg["controls_per_family"])
    rows_cfg = dict(trial_cfg["rows"])
    tol = float(trial_cfg["match_tolerance"])
    reading_index = int(gate["reading_index"])
    # The claim this trial follows: the edit's own, or the claim of a cheaper knob that is this edit's arithmetic
    # (a neuron_mul knob's weight-edit twin, `level_knobs`), which the gate lets a trial follow only at dose 1
    def _reads_this_edit(v: Mapping[str, Any]) -> bool:
        return v.get("edit_id") == edit.id or v.get("twin_edit_id") == edit.id

    src = next((v for v in reversed(hist["verdicts"]) if _reads_this_edit(v)), None)
    source_claim = ({"seq": int(src["seq"]), "verdict": src.get("verdict"), "reading_index": src.get("reading_index")}
                    if src else None)
    src_reg = next((r for r in hist["registrations"] if _reads_this_edit(r)), None)
    practice_best = _clean_float((src_reg or {}).get("practice_best"))
    if source_claim is not None:
        if (src_reg or {}).get("knob_id"):
            source_claim["knob_id"] = src_reg.get("knob_id")
            source_claim["main_dose"] = 1.0  # a knob twin reads its edit's arithmetic at dose 1
        else:
            source_claim["main_dose"] = _clean_float((src_reg or {}).get("main_dose"))
    kb_frames = brief.generator.frames_for("kept_back")
    published = lbr.published_template_ids(h.tokenizer)
    kept_back_note = {"frames": len(kb_frames),
                      "published": sum(1 for fr in kb_frames if fr.template_id in published),
                      "template_ids": gate["kb_tids"]}
    design = {
        "n_target": int(trial_cfg["n_target"]), "n_neutral": int(trial_cfg["n_neutral"]),
        "n_near": int(trial_cfg["n_near"]), "n_panel": int(trial_cfg["n_panel"]),
        "rows": {k: int(v) for k, v in rows_cfg.items()}, "written_rows": 0,
        "controls_per_family": C, "battery_controls": min(C, 3), "match_tolerance": tol,
        "doses": [float(d) for d in doses], "prompt_arms": True,
        "reworded_controls": int(trial_cfg["reworded_controls"]),
    }
    shams_note = None
    if sham_recipes:
        sham_ids = list(trial_cfg.get("sham_edit_ids") or ())
        shams_note = {"count": len(sham_ids), "edit_ids": sham_ids,
                      "sha256": hashlib.sha256(lb.canonical(sham_ids)).hexdigest(),
                      "from": "registered with the trial; checked for shape only",
                      "source": "registered with the trial"}
    cal_settings = dict(cal_note.get("settings") or {}) if isinstance(cal_note.get("settings"), Mapping) else {}
    cal_where = f"the home book ({cal_reg.get('book')})" if is_rerun else None
    note_type = NOTE_RERUN if is_rerun else (NOTE_OF_RECORD if of_record else NOTE_DRY_RUN)

    # The base, before anything is read of it
    t_start = time.perf_counter()
    ck_before = we.base_checksum(h.lm, hooks_at_load=h.hooks_at_load)
    if int(ck_before["linears_checked"]) <= 0:
        raise TrialRefused("The base checksum found no linear to hash on this model: a trial is not read on it.")
    fb_before = lv._fell_back()
    commit_now = cond["checkout"]["commit"]

    prev_bk = os.environ.get(lb.BOOK_ENV)
    os.environ[lb.BOOK_ENV] = str(bk)
    try:
        # Step 1: the trial is entered in the book BEFORE its fresh items are drawn
        reg_body = {
            "note_type": "trial_registration",
            "trial_name": trial_cfg["trial_name"],
            "trial_sha256": trial_sha,
            "of_record": of_record,
            "not_of_record": not_of_record,
            "rerun_of": str(rerun["of"]) if is_rerun else None,
            "brief_id": brief.id,
            "brief_name": brief.name,
            "edit_id": edit.id,
            "edit_linears": edit.linears(),
            "edit_provenance": we.edit_provenance(edit),
            # its sites and a sketch of its payload (a later trial of this direction is refused by them, with no
            # payload at hand), and the earlier readings of its direction on any brief, which the gate let through
            "direction": gate["direction"]["record"],
            "same_direction": gate["direction"]["same"],
            "main_dose": main_dose,
            "reading_index": reading_index,
            "max_fresh_readings": int(brief.max_fresh_readings),
            "controls_per_family": C,
            "rule_preset": trial_cfg["rule_preset"],
            "rule_version": trial_cfg["v"],
            "bars_sha256": bars.id,
            "bars_calibration_seq": int(cal_note["seq"]),
            "bars_calibration_where": cal_where,
            "calibration_settings": cal_settings,
            "selection_mode": selection_mode,
            "declared_rule": trial_cfg.get("declared_rule"),
            "practice_count": int(hist["practice_readings"]),
            "practice_best": practice_best,
            "source_claim": source_claim,
            "design": design,
            "priced": {"forwards": int(priced["forwards"]), "seconds": float(priced["seconds"])},
            "shams": shams_note,
            "kept_back": kept_back_note,
            "book": gate["book"],
            "book_fresh_readings": dict(hist["book_fresh_readings"]),
            "reworded_id": reworded.id,
            "reworded_wordings": reworded.wordings(),
            "reworded_marks": reworded.marks(),
            "reworded_origin": reworded_origin(reworded, brief),
            "reworded_use_index": rw_uses_before + 1,
            "prior_verdicts": [
                {"seq": v["seq"], "edit_id": v.get("edit_id"), "knob_id": v.get("knob_id"), "verdict": v.get("verdict"),
                 "reading_index": v.get("reading_index"), "brief_id": v.get("brief_id")}
                for v in hist["verdicts"]
            ],
            "prior_trials": lcl.prior_trials(hist),
            "process": cond["process"],
            "checkout": cond["checkout"],
            "base_checksum_before": ck_before["sha256"],
            "base_linears_checked": ck_before["linears_checked"],
            "base_tensors_checked": ck_before["tensors_checked"],
            "repo_commit": commit_now,
        }
        reg_entry = lb.append("note", _plain(reg_body), path=bk)
        book_seqs: List[int] = [int(reg_entry["seq"])]
        readings: Dict[str, Optional[Dict[str, Any]]] = {k: None for k in
                                                         ("matched", "same_site", "sham", "reworded", "neutral",
                                                          "nearmiss", "panel")}
        seed_sha: Optional[str] = None
        verdict_written = False
        try:
            # Step 2: the draw, after the registration; its seed kept at once, in the owner's folder and not the book
            if is_rerun:
                seed_bytes = bytes(rerun["seed"])
            else:
                seed_bytes = bytes(_seed_override) if _seed_override is not None else os.urandom(32)
            seed_sha = _sha_bytes(seed_bytes)
            seed_u32 = int.from_bytes(seed_bytes[:4], "little") & 0x7FFFFFFF
            seed_file = out_path / "trial_seed.json"
            write_json_atomic(seed_file, {
                "v": trial_cfg["v"], "rule_preset": trial_cfg["rule_preset"],
                "trial_name": trial_cfg["trial_name"], "trial_sha256": trial_sha,
                "book": bk.name, "registration_seq": int(reg_entry["seq"]), "seed_hex": seed_bytes.hex(),
                "seed_sha256": seed_sha,
                "note": "The seed of this trial's draw, written when it was drawn and before anything was read. "
                        "trial_result.json holds it too once the trial has ended.",
            }, indent=2)
            try:
                os.chmod(seed_file, 0o600)
            except OSError:
                pass

            void_reason: Optional[str] = None
            try:
                target_drawn = brief.generator.draw(
                    "kept_back", int(trial_cfg["n_target"]), seed_bytes=seed_bytes + b":trial_target",
                    tokenizer=h.tokenizer, system_override=sys_turn,
                    forbid_item_ids=gate["forbid_items"], forbid_frame_ids=gate["forbid_frames"],
                    name_prefix="trial_target",
                )
                near_drawn = brief.near_miss_generator.draw(
                    "kept_back", int(trial_cfg["n_near"]), seed_bytes=seed_bytes + b":trial_near",
                    tokenizer=h.tokenizer, system_override=sys_turn, name_prefix="trial_near",
                )
                neu_drawn = lbr.neutral_chat_generator().draw(
                    "kept_back", int(trial_cfg["n_neutral"]), seed_bytes=seed_bytes + b":trial_neu",
                    tokenizer=h.tokenizer, name_prefix="trial_neu",
                )
                panel = lbr.draw_labelled_sanity_panel(int(trial_cfg["n_panel"]), seed_bytes=seed_bytes + b":trial_panel",
                                                       tokenizer=h.tokenizer)
            except (lbr.BriefError, lv.Refused) as exc:
                void_reason = f"Fresh draw refused: {exc}"
                target_drawn, near_drawn, neu_drawn, panel = [], [], [], []

            if void_reason is None and brief.prompt_arms and brief.metric in ("odds", "own"):
                # the arms are read after the readings: one that cannot be made into an item on the items as drawn
                # ends the trial here, with nothing read, and not after everything is
                try:
                    _arm_items(h, brief, [d.item for d in target_drawn] + [d.item for d in near_drawn])
                except lv.Refused as exc:
                    void_reason = f"A prompt arm of the brief cannot be read on the items drawn: {exc}"

            items_of: Dict[str, Dict[str, Any]] = {
                "target": {d.item.name: d.item for d in target_drawn},
                "near": {d.item.name: d.item for d in near_drawn},
                "neutral": {d.item.name: d.item for d in neu_drawn},
                "panel": {p["item"].name: p["item"] for p in panel},
                "reworded": {d.item.name: d.item for d in rw_drawn},
            }
            unpacker_mode: Optional[str] = None
            if void_reason is None:
                for role, plan, which in _trial_steps(trial_cfg, brief, {"built": edit.id}, seed_u32, sham_recipes):
                    r = lv.read(h, plan, items_of[which], edit=edit)
                    readings[role] = r
                    book_seqs.append(int(r["book"]["seq"]))
                    if r.get("status") != "ok":  # the rest are then not taken
                        void_reason = f'The trial\'s {role} reading ended "{r.get("status")}": {r.get("why")}'
                        break
                if readings["matched"] is not None:
                    unpacker_mode = (readings["matched"].get("runtime") or {}).get("unpacker", {}).get("mode")

            # Step 3: the brief's prompt arms beside the edit (cheaper knobs)
            prompt_arm_res = (
                lcl._prompt_arm_eval(h, brief, target_drawn, near_drawn)
                if (void_reason is None and brief.prompt_arms and brief.metric in ("odds", "own"))
                else []
            )
            if not brief.prompt_arms:
                arms_state = lcl.PROMPT_ARMS_NONE
            elif brief.metric not in ("odds", "own"):
                arms_state = f'no prompt read-out for metric "{brief.metric}"'
            elif void_reason is not None:
                arms_state = "the reading is void"
            else:
                arms_state = lcl.PROMPT_ARMS_RUN
            cheaper_knobs = {
                "prompt_arms": prompt_arm_res,
                "prompt_arms_state": arms_state,
                "decoding_bias": {"available": brief.metric == "odds", "gating": False,
                                  "note": "logit offset on named pieces shifts end-position odds at zero extra forwards"},
                "activation_twin": {
                    "is_exact_mul": all(t.kind == "cols" and t.which == "down_proj" and all(op == 0 for op in t.op)
                                        for t in edit.terms),
                    "note": "no search over cheaper knobs; not compared with a trained adapter",
                },
            }

            # Step 4: the base again, and the unpacker
            try:
                ck_after = we.base_checksum(h.lm, hooks_at_load=h.hooks_at_load)
                base_after = True
            except Exception:
                ck_after = {"sha256": None, "linears_checked": 0, "tensors_checked": 0, "overlays_in_force": -1,
                            "hooks_now": -1}
                base_after = False
            base_checksum_unchanged = bool(
                base_after
                and ck_after["sha256"] == ck_before["sha256"]
                and ck_after["linears_checked"] == ck_before["linears_checked"]
                and ck_after["tensors_checked"] == ck_before["tensors_checked"]
            )
            fb_after = lv._fell_back()
            # None: there is no counter to read (no compiled unpacker on this model), which is not "it never fell back"
            unpacker_fallbacks: Optional[int] = (None if fb_before is None or fb_after is None
                                                 else int(fb_after) - int(fb_before))

            # Step 5: the judgement, by the one path a book's readings are judged again by
            drawn = {"target": target_drawn, "reworded": rw_drawn}
            judged = judge_readings(
                brief, bars, trial_cfg, readings, drawn, cheaper_knobs=cheaper_knobs,
                practice_count=int(hist["practice_readings"]), practice_best=practice_best,
                base_checksum_unchanged=base_checksum_unchanged, base_after=base_after,
                unpacker_fallbacks=int(unpacker_fallbacks or 0), void_reason=void_reason,
            )
            fresh_judged, folded_eval = judged["fresh_judged"], judged["folded"]
            reworded_eval, trial_judged = judged["reworded"], judged["trial"]

            elapsed_s = round(time.perf_counter() - t_start, 3)
            meta = {
                # what the claim gate's sheet and sentence read of a fresh reading
                "reading_kind": "trial",
                "rule_preset": trial_cfg["rule_preset"],
                **({"loudness_ratio_min": float(trial_cfg.get("loudness_ratio_min", TRIAL5_LOUDNESS_MIN_RATIO))}
                   if trial_cfg["rule_preset"] == "trial-5" else {}),
                "date": _utc_now(),
                "model_id": h.model_id,
                "weights_id": h.weights_id,
                "unpacker": unpacker_mode or "none",
                "edit_id": edit.id,
                "edit_linears": edit.linears(),
                "main_dose": main_dose,
                "brief_id": brief.id,
                "brief_name": brief.name,
                "bars_sha256": bars.id,
                "bars_calibration_seq": int(cal_note["seq"]),
                "bars_calibration_where": cal_where,
                "bars_calibrations_in_book": len(hist["calibrations"]),
                "calibration_settings": cal_settings,
                "declared_rule": trial_cfg.get("declared_rule"),
                "reading_index": reading_index,
                "max_fresh_readings": int(brief.max_fresh_readings),
                "earlier_fresh_readings": int(hist["fresh_count"]),
                "draw_seed_sha256": seed_sha,
                "n_target_items": len(target_drawn),
                "registration_seq": int(reg_entry["seq"]),
                "book_head_before": reg_entry["prev"],
                "book_seqs": book_seqs,
                "prior_verdicts": reg_body["prior_verdicts"],
                "prior_trials": reg_body["prior_trials"],
                "same_direction": reg_body["same_direction"],
                "prompt_named_site": brief.prompt_named_site,
                "chat_settings": dict(brief.chat_settings),
                "forecast": dict(trial_cfg.get("forecast") or {}),
                "design": design,
                "priced": reg_body["priced"],
                "shams": shams_note,
                "kept_back": kept_back_note,
                "book": gate["book"],
                "book_fresh_readings": dict(hist["book_fresh_readings"]),
                "written_strata": None,
                "settings_audit": None,
                # what is the trial's own
                "finished_at": _utc_now(),
                "device": str(h.runtime.get("device") or h.device),
                "trial_sha256": trial_sha,
                "of_record": of_record,
                "not_of_record": not_of_record,
                "rerun_of": str(rerun["of"]) if is_rerun else None,
                "process": cond["process"],
                "checkout": cond["checkout"],
                "repo_commit": commit_now,
                "source_claim": source_claim,
                "book_name": bk.name,
                "base_checksum_before": ck_before["sha256"],
                "base_checksum_after": ck_after["sha256"],
                "base_checksum_unchanged": base_checksum_unchanged,
                "base_linears_checked": ck_before["linears_checked"],
                "base_tensors_checked": ck_before["tensors_checked"],
                "overlays_in_force": ck_after["overlays_in_force"],
                "base_after": base_after,
                "unpacker_fallbacks": unpacker_fallbacks,
                "reworded_use_index": rw_uses_before + 1,
                "seconds": elapsed_s,
            }
            sentence = trial_sentence(brief, trial_cfg, fresh_judged, trial_judged, meta)
            sheet = render_trial_sheet(brief, bars, trial_cfg, fresh_judged, trial_judged, meta, sentence)

            summary_compact = {
                cls: {
                    "n_frames": fresh_judged["classes"][cls]["frames"]["n_frames"],
                    "mean": fresh_judged["classes"][cls]["frames"]["mean"],
                    "directed_mean": fresh_judged["classes"][cls]["frames"]["directed_mean"],
                    "ci95": fresh_judged["classes"][cls]["frames"]["ci95"],
                    "half_0": fresh_judged["classes"][cls]["frames"]["half_0"],
                    "half_1": fresh_judged["classes"][cls]["frames"]["half_1"],
                    "house_bar": fresh_judged["classes"][cls]["house_bar"],
                    "controls": fresh_judged["classes"][cls]["controls"],
                }
                for cls in (fresh_judged.get("classes") or {})
            }
            verdict_body = {
                "note_type": note_type,
                "trial_name": trial_cfg["trial_name"],
                "trial_sha256": trial_sha,
                "rule_preset": trial_cfg["rule_preset"],
                "rule_version": trial_cfg["v"],
                **(
                    {
                        "loudness_ratio_min": float(trial_cfg.get("loudness_ratio_min", TRIAL5_LOUDNESS_MIN_RATIO)),
                        "effective_controls": trial_judged.get("effective_controls"),
                        "control_p_fw": trial_judged.get("control_p_fw"),
                    }
                    if trial_cfg["rule_preset"] == "trial-5" else {}
                ),
                "of_record": of_record,
                "not_of_record": not_of_record,
                "rerun_of": str(rerun["of"]) if is_rerun else None,
                "brief_id": brief.id,
                "brief_name": brief.name,
                "edit_id": edit.id,
                "edit_linears": edit.linears(),
                "edit_provenance": trial_cfg["edit_provenance"],
                "main_dose": main_dose,
                "reading_index": reading_index,
                "max_fresh_readings": int(brief.max_fresh_readings),
                "verdict": trial_judged["verdict"],
                "fresh_verdict": trial_judged["fresh_verdict"],
                "matched_by_cheaper_knob": trial_judged.get("matched_by_cheaper_knob"),
                "cheaper_knob": trial_judged.get("cheaper_knob"),
                "reasons": trial_judged["reasons"],
                "bars_sha256": bars.id,
                "registration_seq": int(reg_entry["seq"]),
                "book_seqs": book_seqs,
                "readings": {role: (int(r["book"]["seq"]) if r is not None else None) for role, r in readings.items()},
                "drawn": {"target": _drawn_rows(target_drawn), "reworded": _drawn_rows(rw_drawn)},
                "draw_seed_sha256": seed_sha,
                "claim_sentence": sentence,
                "summary": summary_compact,
                "folded": {
                    "ok": folded_eval["ok"],
                    "status": folded_eval["status"],
                    "classes": {
                        cls: {
                            "ok": fc.get("ok"),
                            "available": fc.get("available"),
                            "no_bar": fc.get("no_bar"),
                            "mean": (fc.get("frames") or {}).get("mean"),
                            "max_abs_gap": fc.get("max_abs_gap"),
                            "tolerance": fc.get("tolerance"),
                            "same_bits_count": fc.get("same_bits_count"),
                            "taken_count": fc.get("taken_count"),
                        }
                        for cls, fc in (folded_eval.get("classes") or {}).items()
                    },
                },
                "reworded": (
                    {
                        "ok": reworded_eval["ok"],
                        "status": reworded_eval["status"],
                        "reworded_id": reworded.id,
                        "origin": reworded_origin(reworded, brief),
                        "classes": {
                            cls: {
                                "ok": rc.get("ok"),
                                "mean": (rc.get("frames") or {}).get("mean"),
                                **({"controls": rc.get("controls")} if trial_cfg["rule_preset"] == "trial-5" else {}),
                            }
                            for cls, rc in (reworded_eval.get("classes") or {}).items()
                        },
                    }
                    if reworded_eval is not None else None
                ),
                "batteries": fresh_judged.get("batteries"),
                "cheaper_knobs": fresh_judged.get("cheaper_knobs"),
                "practice_count": int(hist["practice_readings"]),
                "practice_best": practice_best,
                "base_checksum_unchanged": base_checksum_unchanged,
                "base_after": base_after,
                "unpacker_fallbacks": unpacker_fallbacks,
                "seconds": elapsed_s,
            }
            v_entry = lb.append("note", _plain(verdict_body), path=bk)
            verdict_written = True
            we.assert_base(h.lm, h.hooks_at_load)

            result = _plain({
                "v": trial_cfg["v"],
                "rule_preset": trial_cfg["rule_preset"],
                "rule_version": trial_cfg["v"],
                **(
                    {
                        "loudness_ratio_min": float(trial_cfg.get("loudness_ratio_min", TRIAL5_LOUDNESS_MIN_RATIO)),
                        "effective_controls": trial_judged.get("effective_controls"),
                        "control_p_fw": trial_judged.get("control_p_fw"),
                    }
                    if trial_cfg["rule_preset"] == "trial-5" else {}
                ),
                "trial_name": trial_cfg["trial_name"],
                "trial_sha256": trial_sha,
                "of_record": of_record,
                "not_of_record": not_of_record,
                "rerun_of": str(rerun["of"]) if is_rerun else None,
                "verdict": trial_judged["verdict"],
                "fresh_verdict": trial_judged["fresh_verdict"],
                "reasons": trial_judged["reasons"],
                "claim_sentence": sentence,
                "sheet": sheet,
                "trial_config": trial_cfg,
                "fresh_judged": fresh_judged,
                "folded": folded_eval,
                "reworded": reworded_eval,
                "meta": meta,
                # the seed of the draw: in this file, which is the owner's, and not in the book
                "seed_hex": seed_bytes.hex(),
                "book": {
                    "path": str(bk),
                    "name": bk.name,
                    "registration_seq": int(reg_entry["seq"]),
                    "verdict_seq": int(v_entry["seq"]),
                    "verdict_hash": v_entry["hash"],
                    "all_seqs": book_seqs + [int(v_entry["seq"])],
                },
            })
            write_json_atomic(out_path / "trial_result.json", result, indent=2)
            (out_path / "TRIAL_SHEET.md").write_text(sheet, encoding="utf-8")
            return result
        except BaseException as exc:
            # The trial is in the book and a fresh reading is spent: it gets a verdict note whatever ended it, so
            # that no registration stands with nothing after it, and the error is raised again.
            if not verdict_written:
                ended = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
                try:
                    lb.append("note", _plain({
                        "note_type": note_type,
                        "trial_name": trial_cfg["trial_name"],
                        "trial_sha256": trial_sha,
                        "rule_preset": trial_cfg["rule_preset"],
                        "rule_version": trial_cfg["v"],
                        "of_record": of_record,
                        "not_of_record": not_of_record,
                        "rerun_of": str(rerun["of"]) if is_rerun else None,
                        "brief_id": brief.id,
                        "brief_name": brief.name,
                        "edit_id": edit.id,
                        "edit_linears": edit.linears(),
                        "edit_provenance": trial_cfg["edit_provenance"],
                        "main_dose": main_dose,
                        "reading_index": reading_index,
                        "max_fresh_readings": int(brief.max_fresh_readings),
                        "verdict": "void",
                        "fresh_verdict": "void",
                        "ended": ended,
                        "reasons": [f"The trial ended on an error after it was entered in the book "
                                    f"({type(exc).__name__}: {str(exc)[:300]}): a fresh reading of the brief is spent, "
                                    "and nothing is read of it."],
                        "bars_sha256": bars.id,
                        "registration_seq": int(reg_entry["seq"]),
                        "book_seqs": book_seqs,
                        "readings": {role: (int(r["book"]["seq"]) if r is not None else None)
                                     for role, r in readings.items()},
                        "draw_seed_sha256": seed_sha,
                        "claim_sentence": None,
                    }), path=bk)
                except Exception:
                    pass
            raise
    finally:
        if prev_bk is None:
            os.environ.pop(lb.BOOK_ENV, None)
        else:
            os.environ[lb.BOOK_ENV] = prev_bk


# --------------------------------------------------------------------------------------------- a trial, from its book


def find_trial(book_path: Path, trial_sha256: str) -> Optional[Dict[str, Any]]:
    """The registration note and the verdict note of the trial with this registration hash in the book, with their
    lines: {"registration", "registration_seq", "verdict", "verdict_seq"} (the verdict None when the trial never
    ended), or None when the book holds no such registration."""
    p = Path(book_path)
    if not p.exists():
        return None
    reg: Optional[Dict[str, Any]] = None
    reg_seq: Optional[int] = None
    for ent in lb.entries(p):
        body = ent.get("body")
        if ent.get("kind") != "note" or not isinstance(body, Mapping):
            continue
        nt = body.get("note_type")
        if nt == "trial_registration" and body.get("trial_sha256") == trial_sha256:
            reg, reg_seq = dict(body), int(ent["seq"])
        elif nt in lcl.TRIAL_VERDICT_NOTES and reg_seq is not None and body.get("registration_seq") == reg_seq:
            return {"registration": reg, "registration_seq": reg_seq, "verdict": dict(body),
                    "verdict_seq": int(ent["seq"])}
    if reg is None:
        return None
    return {"registration": reg, "registration_seq": reg_seq, "verdict": None, "verdict_seq": None}


# the most items a reading in a book is taken to hold when it is judged again: a book that says more is not a trial's
MAX_BOOK_ITEMS = 4096


def _reading_shape(body: Mapping[str, Any]) -> Optional[str]:
    """None when a reading's body has the sizes the judging code can walk, else why not. Asked before a book that
    may not be this machine's is judged: a count of control edits is used to lay out a list, and one typed by hand
    could ask for a billion."""
    ctl = body.get("controls")
    if not isinstance(ctl, Mapping):
        return "its controls are not an object"
    n = ctl.get("count")
    if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= lv.MAX_CONTROLS:
        return f"its count of control edits is {n!r} (a reading takes 0 to {lv.MAX_CONTROLS})"
    items = body.get("items")
    if not isinstance(items, list) or len(items) > MAX_BOOK_ITEMS or not all(isinstance(it, Mapping) for it in items):
        return f"its items are not a list of at most {MAX_BOOK_ITEMS} objects"
    return None


def rejudge_trial(book_path: Path, trial_sha256: str, reg: Mapping[str, Any]) -> Dict[str, Any]:
    """Judge a trial again from its book, with this module's code.

    `reg`: the registration as `verify_registration` returns it (the brief, the bars and `trial.json` the trial was
    registered with). The verdict note names the lines of its readings and which drawn item is which frame and half;
    the readings are taken from those lines and judged by `judge_readings`, the path the trial itself was judged by.
    What is not a reading and so is taken as the note records it: the prompt arms' figures, the practice count, and
    whether the base and the unpacker were as they should be.

    Returns {"verdict", "fresh_verdict", "as_noted" (whether the verdict judged again is the note's), "noted_verdict",
    "items" (per class, each fresh item's effect by item id; and the reworded items'), "figures" (`trial_figures`:
    every figure the judgement was made from), "drawn" (the note's record of which item is which frame and half),
    "registration" (the registration note), "readings" (for each role its line, name, status, base, edit id, plan,
    control seed and count, and item ids), "judged"}. Raises `TrialRefused` when the book does not hold the trial
    whole, or holds it in a shape a trial does not write (nothing else is raised for a book typed by hand)."""
    p = Path(book_path)
    found = find_trial(p, trial_sha256)
    if found is None:
        raise TrialRefused(f"{p.name} holds no trial registered as {trial_sha256[:12]}.")
    note = found["verdict"]
    if note is None:
        raise TrialRefused(f"The trial {trial_sha256[:12]} was registered in {p.name} and never ended.")
    brief, bars, trial_cfg = reg["brief"], reg["bars"], reg["trial"]
    roles = note.get("readings")
    drawn_rows = note.get("drawn")
    if not isinstance(roles, Mapping) or not isinstance(drawn_rows, Mapping):
        raise TrialRefused("The trial's verdict note does not name its readings and its drawn items.")
    readings: Dict[str, Optional[Dict[str, Any]]] = {}
    facts: Dict[str, Any] = {}
    try:
        for role in ("matched", "same_site", "sham", "reworded", "neutral", "nearmiss", "panel"):
            seq = roles.get(role)
            if seq is None:
                readings[role] = None
                continue
            if isinstance(seq, bool) or not isinstance(seq, int) \
                    or not found["registration_seq"] < seq < found["verdict_seq"]:
                raise TrialRefused(f"The trial's {role} reading is not a line between its registration and its verdict.")
            ent = next(lb.entries(p, start=int(seq), limit=1), None)
            if ent is None or ent.get("kind") != "paired" or not isinstance(ent.get("body"), Mapping):
                raise TrialRefused(f"Line {seq} of {p.name} is not the paired reading the trial names as its {role}.")
            body = dict(ent["body"])
            bad = _reading_shape(body)
            if bad is not None:
                raise TrialRefused(f"Line {seq} of {p.name}, the trial's {role} reading, is not one a trial writes: {bad}.")
            readings[role] = body
            ctl = body["controls"]
            runtime = body.get("runtime") if isinstance(body.get("runtime"), Mapping) else {}
            facts[role] = {
                "seq": int(seq), "name": body.get("name"), "status": body.get("status"),
                "base": dict(body.get("base") or {}), "edit_id": (body.get("edit") or {}).get("id"),
                "plan": body.get("plan"),
                "controls": {"family": ctl.get("family"), "count": ctl.get("count"), "seed": ctl.get("seed")},
                "control_ids": [str(x) for x in ctl.get("ids") or ()] if isinstance(ctl.get("ids"), list) else None,
                "item_ids": sorted(str(((it.get("item") or {}).get("id"))) for it in body["items"]),
                "git": runtime.get("git"), "git_clean": runtime.get("git_clean"), "device": runtime.get("device"),
            }
        if any(not isinstance(drawn_rows.get(k) or [], list) or len(drawn_rows.get(k) or []) > MAX_BOOK_ITEMS
               for k in ("target", "reworded")):
            raise TrialRefused("The trial's verdict note does not record its drawn items as a trial writes them.")
        drawn = {"target": _as_drawn(drawn_rows.get("target") or ()),
                 "reworded": _as_drawn(drawn_rows.get("reworded") or ())}
        knobs = {k: v for k, v in dict(note.get("cheaper_knobs") or {}).items()
                 if k not in ("matched_by", "matched_arm")}
        judged = judge_readings(
            brief, bars, trial_cfg, readings, drawn, cheaper_knobs=knobs,
            practice_count=int(note.get("practice_count") or 0),
            practice_best=_clean_float(note.get("practice_best")),
            base_checksum_unchanged=bool(note.get("base_checksum_unchanged")),
            base_after=bool(note.get("base_after", True)),
            unpacker_fallbacks=int(note.get("unpacker_fallbacks") or 0),
        )
        figures = trial_figures(judged["inputs"])
        # the prompt arms' figures are the note's (they are no reading's), and they decide a pass against a pass a
        # cheaper knob matched: they are set beside the home's with the rest
        for arm in knobs.get("prompt_arms") or ():
            for key in ("directed_effect", "near_miss_abs"):
                figures[f"knob:prompt_arm:{key}:{int(arm.get('index', 0))}"] = _clean_float(arm.get(key))
    except TrialRefused:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, RecursionError, OverflowError) as exc:
        raise TrialRefused(
            f"The trial {trial_sha256[:12]} in {p.name} is not in the shape a trial writes "
            f"({type(exc).__name__}: {str(exc)[:200]})."
        ) from None
    tj = judged["trial"]
    items: Dict[str, Dict[str, Dict[str, float]]] = {"target": {}, "reworded": {}}
    for key, val in figures.items():
        group, cls_name, kind, *rest = key.split(":")
        if kind == "item" and val is not None:
            items[group].setdefault(cls_name, {})[rest[0]] = float(val)

    return {
        "verdict": tj["verdict"],
        "fresh_verdict": tj["fresh_verdict"],
        "noted_verdict": note.get("verdict"),
        "as_noted": tj["verdict"] == note.get("verdict") and tj["fresh_verdict"] == note.get("fresh_verdict"),
        "note_type": note.get("note_type"),
        "registration_seq": found["registration_seq"],
        "verdict_seq": found["verdict_seq"],
        "registration": found["registration"],
        "drawn": {k: list(drawn_rows.get(k) or ()) for k in ("target", "reworded")},
        "items": items,
        "figures": figures,
        "readings": facts,
        "judged": judged,
    }
