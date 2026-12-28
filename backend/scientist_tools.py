"""The scientist's tools (`backend/scientist_tools.py`): what the atlas's scientist chat can read and do, the same for
each of its backends.

After the explorer's agent tools (lyramakesmusic/neuron-explorer, `explorer/agent_mcp.py`), on the atlas's routes
(backend/atlas.py). Claude Code and Codex reach them through a stdio MCP server (backend/scientist_mcp.py); a model
behind an OpenAI-compatible endpoint (LM Studio, Ollama, OpenRouter, vLLM, llama.cpp's server) gets them as functions,
and the server runs its tool loop (backend/scientist_chat.py). Standard library only, so the MCP server starts fast.

Two of the instrument's rules shape every reply:
- Layers count as the pages count them, from 1 (page layer = the API's layer + 1), in every argument and every field,
  and neurons are cited `L54 N15491`, heads `L54 h3`: the scientist writes for a person reading the pages. The
  atlas's HTTP API counts from 0 (`from_page` turns arguments into its count, `to_page` turns replies back).
- A neuron's words read through the J++ lens, or by the naked eye, come with the label gate's verdict (`label`:
  "shown", or "held back: <reasons>"); the gate holds back every label below page layer 41 and, under the base-fitted
  lens, one whose two readings share none of their first ten word-pieces (backend/label_gate.py). The words are still
  given, for the scientist to weigh; a held-back label is not evidence of what a neuron does. The steer lens is a
  measured effect, which the gate does not cover.

`call(name, args, api, chat)` runs one tool: `api` reaches the atlas (`await api.get(path, **query)`,
`await api.post(path, body)`, each raising `ToolError` with the server's plain-word refusal), `chat` is the chat the
tool's screen actions go to. `TOOLS` lists them as MCP describes tools ({name, description, inputSchema});
`openai_tools()` as an OpenAI-compatible endpoint takes them.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

PAGE_NOTE = "Layers count from 1, as the pages count them (60 on Gemma-4-31B; `overview` gives this model's)."


class ToolError(Exception):
    """A tool's refusal or failure, in plain words, for the model to read."""


# ----------------------------------------------------------------------------------------------- counting layers


def from_page(args: Any) -> Any:
    """Arguments in the pages' count (layers from 1) turned into the API's (from 0): every "layer" (also inside
    `neurons`, `heads`, `items`) and both ends of `layers`. A layer below 1 is refused."""
    if isinstance(args, dict):
        out: Dict[str, Any] = {}
        for k, v in args.items():
            if k == "layer" and isinstance(v, int) and not isinstance(v, bool):
                if v < 1:
                    raise ToolError(f"Layer {v} does not exist: layers count from 1 here, as on the pages.")
                out[k] = v - 1
            elif k == "layers" and isinstance(v, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in v):
                if any(x < 1 for x in v):
                    raise ToolError("Layers count from 1 here, as on the pages.")
                out[k] = [x - 1 for x in v]
            else:
                out[k] = from_page(v)
        return out
    if isinstance(args, list):
        return [from_page(v) for v in args]
    return args


def to_page(x: Any) -> Any:
    """A reply in the API's count turned into the pages': every "layer" field, every key of a "z_by_layer" table, and
    every entry of "census_layers" and of a census card's "doses_calibrated_layers"."""
    if isinstance(x, dict):
        out: Dict[str, Any] = {}
        for k, v in x.items():
            if k == "layer" and isinstance(v, int) and not isinstance(v, bool):
                out[k] = v + 1
            elif k == "z_by_layer" and isinstance(v, dict):
                out[k] = {str(int(kk) + 1): vv for kk, vv in v.items()}
            elif k in ("census_layers", "natural_firing_layers", "doses_calibrated_layers") and isinstance(v, list):
                out[k] = [int(i) + 1 for i in v]
            else:
                out[k] = to_page(v)
        return out
    if isinstance(x, list):
        return [to_page(v) for v in x]
    return x


def cite(layer: int, n: int) -> str:
    """A neuron as the pages cite it, from the API's layer: `L54 N15491`."""
    return f"L{int(layer) + 1} N{int(n)}"


def cite_head(layer: int, head: int) -> str:
    return f"L{int(layer) + 1} h{int(head)}"


def label(check: Optional[Dict[str, Any]]) -> Optional[str]:
    """The label gate's verdict on a face, in words."""
    if not check:
        return None
    if check.get("held_back"):
        return "held back: " + ", ".join(check.get("reasons") or [])
    return "shown"


def steer_check_said(c: Dict[str, Any]) -> str:
    """How the steer lens fared beside the census at a layer (the atlas's `check`, backend/steer_check.py), in a line.
    A layer that was not checked says so: what the nearest checked layer found (`nearest`) is that layer's, and is
    not said of this one."""
    pct = lambda x: f"{round(100 * float(x))} in 100"  # noqa: E731
    shared = (f" On average {c['shared']:g} of a neuron's {c.get('of', 12)} steer-lens word-pieces at this layer are listed by many "
              "of its neurons whichever is pushed." if c.get("shared") else "")
    if c.get("standing") == "unchecked":
        return ("The steer lens was not checked at this layer: no census here checks it, so it rests on its dose rule alone. What a "
                "checked layer nearby found is that layer's, not this one's. Weigh the model's own answers above it." + shared)
    kind = "census trial" if (c.get("census") or {}).get("kind") == "trial" else "census"
    head = (f"Beside this layer's {kind} the steer lens shares a word with the census for {pct(c['matched'])} of the neurons that "
            f"stand out there ({pct(c['shuffled'])} with the neurons shuffled)")
    if c.get("standing") == "agrees":
        return head + ": it agrees with the census here." + shared
    return head + ": a weak guide to a neuron at this layer. Weigh its census words and the model's own answers above it." + shared


def steer_said(st: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The steer lens's own check of a reading, for the scientist: `shared_with_layer`, the words of this reading that
    many of the layer's neurons list too (the layer's, not this neuron's), and `check`, how the lens fared beside the
    census at this layer. Nothing where the atlas gave neither."""
    st = st or {}
    out: Dict[str, Any] = {}
    common = st.get("common")
    if common:
        shared = {sign: [w for w, share in zip(st.get(sign) or [], common.get(sign) or []) if share is not None] for sign in ("up", "down")}
        if shared["up"] or shared["down"]:
            out["shared_with_layer"] = shared
    if st.get("check"):
        out["check"] = steer_check_said(st["check"])
    return out


def blind_card(neuron: str, r: Dict[str, Any]) -> Dict[str, Any]:
    """A blind test's result as a tool gives it back: the figures, how near a miss each pair's quiet passage was, and
    what the other places tried say of the phrase by itself."""
    return {"neuron": neuron, "face": r["face"], "said": r["said"],
            **{k: r[k] for k in ("pairs", "right", "unanswered", "by_chance", "p", "judge", "control", "before", "near_pairs", "by_match",
                                 "places", "strong_pairs", "stale") if k in r},
            "by_pair": [{"truth": x["truth"], "picked": x["picked"], "fires_rel": x["fires"]["rel"], "quiet_rel": x["quiet"]["rel"],
                         "quiet_is": x["quiet"].get("match")} for x in r["by_pair"]],
            "kept": "on the face, with the pattern"}


def steer_card(st: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """A steer-lens reading as the scientist is given it: the atlas's, its check put in words (`steer_said`)."""
    if st is None:
        return None
    return {**{k: v for k, v in st.items() if k not in ("common", "check")}, **steer_said(st)}


def face_words(w: Optional[Dict[str, Any]], k: int = 6) -> Dict[str, Any]:
    """One face's words from an atlas reply ({lens, eye, check, steer}), with the gate's verdict."""
    w = w or {}
    out: Dict[str, Any] = {}
    if w.get("steer"):
        out["steer"] = list(w["steer"])[:k]
    if w.get("lens") is not None:
        out["lens"] = list(w["lens"])[:k]
        out["eye"] = list(w.get("eye") or [])[:k]
        out["label"] = label(w.get("check"))
    if w.get("stale"):
        out["stale"] = w["stale"]
    return out


# --------------------------------------------------------------------------------------------------------- schemas

LN = {"layer": {"type": "integer", "description": "page layer, from 1"}, "n": {"type": "integer", "description": "neuron, from 0"}}
HEAD = {"layer": {"type": "integer", "description": "page layer, from 1"}, "head": {"type": "integer", "description": "head, from 0 (`overview` gives each kind of layer's count)"}}
PUSHES = {"type": "array", "description": "neurons pushed (or layers' whole blocks scaled) during the same pass, at most 32, on any "
          "layers: adds at one layer sum exactly; muls and acts at one layer pass the norm after the block together, so they "
          "do not add up",
          "items": {"type": "object", "properties": {
              **LN, "all": {"type": "boolean", "description": "the layer's whole feed-forward block, silenced (mode mul, dose 0 "
                                                     "only: the norm after the block undoes any other uniform scale)"},
              "dose": {"type": "number", "description": "in the mode's units, any sign; left out: 0.8 for add and act, 2 for mul, "
                                                        "0 for a whole block"},
              "mode": {"type": "string", "enum": ["add", "mul", "act"]}}, "required": ["layer"]}}
HEADS = {"type": "array", "description": "attention heads scaled during the same pass, at most 64 (dose 0 silences one; head 'all' silences every head "
         "of the layer, dose 0 only: the norm after attention undoes any other uniform scale of them all)",
         "items": {"type": "object", "properties": {"layer": {"type": "integer"}, "head": {"type": ["integer", "string"]},
                                                     "dose": {"type": "number", "default": 0}}, "required": ["layer", "head"]}}
AT = {"type": "integer", "description": "a display unit by its index in the returned tokens (negative from the end); overrides token"}
SPARE_BOS = {"type": "boolean", "default": True, "description": "true (the default, as the census reads): the start mark, the "
             "attention sink, is left unpushed; false pushes it too, as a llama.cpp control vector does, to see whether a push "
             "found here holds under llama.cpp (at ±2 there the text can break where it held here)"}

TOOLS: List[Dict[str, Any]] = [
    {"name": "overview", "description": "The model's shape (layers, neurons, attention kinds and head counts), which of the atlas's indexes are "
     "built, which layers have a census, the push's units, the label gate's rule and the lens's caution, and how many neurons "
     "and heads are named. Read it first. " + PAGE_NOTE,
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "neuron", "description": "Everything kept for one neuron: its name and note; both faces' words through the J++ lens and by "
     "the naked eye, each with the label gate's verdict; its steer lens (the next word-piece's measured change when pushed "
     "±0.8, with KL); its activation range; its census rank if any; its 24 strongest direct-path weight links each way "
     "(writes_into, reads_from) by strength across layers (w), each read from rest: a reader on the face the link pushes it "
     "toward (sign), a writer on the face that opens the reader's gate (gate), with that face's words, census words and name.",
     "inputSchema": {"type": "object", "properties": LN, "required": ["layer", "n"]}},
    {"name": "passages", "description": "One face's stored passages, from the passages index (over the corpus it was built on; "
     "rel_to says whose extreme rel is a share of, and when the stats index was read over another corpus): its k "
     "strongest windows, one event each, the peak marked [[like this]], each with its activation, its share of the face's "
     "extreme (rel) and GeGLU's regime there (pp: gate and up both positive; nn: both negative, the double negative; pn, np: "
     "the negative side's two); then a few events drawn at random above half its extreme; and the word-pieces at the peaks "
     "(reads) and just after them (follows), each with its count and its lift over the corpus's base rate. Leads from k "
     "passages, not labels the gate has checked. Read both faces' passages before you name a face. About half of a face's "
     "stored passages (those in odd-numbered windows) are kept back from you, for blind_test: `kept_back` says how many. "
     "Needs the passages index.",
     "inputSchema": {"type": "object", "properties": {**LN, "face": {"type": "string", "enum": ["+", "-"], "default": "+"},
                                                       "k": {"type": "integer", "default": 16}}, "required": ["layer", "n"]}},
    {"name": "rollouts", "description": "The census of a neuron: what the model wrote when it was pushed, per question and dose, beside the "
     "unpushed answers, with its distinctive words, their mass, its empirical p against random-direction controls and the "
     "layer's false-discovery q. The run asks its design's questions (`prompts`) at its design's doses; its card says where "
     "the doses come from, what they are, how the ranking read the answers and whether the doses are calibrated on this "
     "model at this layer (`card.doses_from`, `card.doses`, `card.reading`, `card.doses_calibrated`): where they are not, "
     "a low rank may only mean the dose was wrong for this layer. Its words leave out the collapse words, those random "
     "pushes bring as hard at the largest doses (`stats.collapse_words_left_out`, the rule in `card.collapse`); `card.lead_says` "
     "says what a high rank means. Empty when the layer has no census.",
     "inputSchema": {"type": "object", "properties": {**LN, "max_chars": {"type": "integer", "default": 500}}, "required": ["layer", "n"]}},
    {"name": "cone", "description": "The neuron's cone: its weight links chained forward (what reads it, hop > 0, from it firing on its + "
     "face and on its - face: `when`) and backward (what feeds it, hop < 0: `drives`, the face of the neuron it pushes toward), "
     "the first hop all of them, later hops each node's top k, read from rest (a writer moves its reader when it fires on the "
     "face that opens the reader's gate; that sign holds for a reader whose gate is open, while one sitting shut, as most did "
     "where it was measured (main_rel's four census questions' last word-piece), is pushed about the other way), or with model \"use\" "
     "at each reader's operating point where it fires hardest on a face (its median gate and up values over its strongest "
     "stored passages of that face, not where it sits at an ordinary word-piece: there a writer moves its reader whichever "
     "way it fires, and the other way round when it fires the other way; needs the passages index). Each neuron reached "
     "with its hop, w (the link's strength over its node's strongest), z, the face it is read on and its words. Multi-hop "
     "paths are weight-only guesses: leads to check, not circuits. Needs the wiring index.",
     "inputSchema": {"type": "object", "properties": {**LN, "k": {"type": "integer", "default": 2}, "limit": {"type": "integer", "default": 120},
                                                       "model": {"type": "string", "enum": ["rest", "use"], "default": "rest"}},
                     "required": ["layer", "n"]}},
    {"name": "web_summary", "description": "The words of the neuron's web, the summary the person sees beside the map: the steer lens (or, "
     "without it, the gate-passing lens labels) pooled over its cone read from rest (or with model \"use\" at each reader's "
     "operating point, as `cone` says), ranked by lift over its layer's base rate. downstream when_plus / when_minus: what "
     "the neurons it drives write when it fires on its + / - face; upstream drives_plus / drives_minus: what the neurons "
     "that push it toward its + / - face write. Weight-only, and pooled over many neurons (the label gate was validated "
     "for single neurons' labels): leads to test. Needs the wiring index.",
     "inputSchema": {"type": "object", "properties": {**LN, "first": {"type": "integer", "default": 5}, "k": {"type": "integer", "default": 2},
                                                       "model": {"type": "string", "enum": ["rest", "use"], "default": "rest"}},
                     "required": ["layer", "n"]}},
    {"name": "search_lens", "description": "Neurons one of whose faces carries a word-piece holding the query (ignoring case) among its first "
     "twelve, through the lens, by the naked eye or in its steer lens; best matches first, each with its words and the gate's verdict.",
     "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 40}}, "required": ["query"]}},
    {"name": "search_census", "description": "Search census concepts across ALL 60 layers without confusing input-side firing "
     "with output-side push. On output-side push layers (L30–L59 / page layers 31–60, track 'push'): neurons whose pushed "
     "census words match the query (for each word, one of the neuron's census words begins with it, or holds it anywhere "
     "with a leading *) above the random controls' mean, with `against_chance` null accounting (`matched` vs "
     "`by_chance_alone`). On lower layers (L0–L29 / page layers 1–30, track 'natural_firing_4c'): when available and "
     "`track` is 'all' or 'natural_firing_4c', returns a separate `natural_firing` block matching blind 4-choice judged "
     "Input-Side Natural-Firing pattern descriptions (what input context makes the neuron fire on corpus text — NOT what "
     "pushing it writes at the output). Use `track` ('all', 'push', or 'natural_firing_4c') to restrict by track, or call "
     "`search_lower_census` for finer L0–L29 filtering (layer range, face, regex, pagination).",
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string"},
         "limit": {"type": "integer", "default": 40},
         "track": {"type": "string", "enum": ["all", "push", "natural_firing_4c"], "default": "all",
                   "description": "which census track(s) to search: 'all' (both tracks, kept clearly separated), 'push' (output-side L30-L59 only), or 'natural_firing_4c' (input-side L0-L29 only)"},
         "regex": {"type": "boolean", "default": False,
                   "description": "treat query as a case-insensitive regular expression for L0-L29 natural_firing_4c descriptions"},
         "nf_filter": {"type": "string", "enum": ["all", "emp_q05", "margin_fdp05", "both", "acc_fdp05"], "default": "all",
                       "description": "significance filter for L0-L29 natural_firing_4c matches"}},
         "required": ["query"]}},
    {"name": "search_lower_census", "description": "Search the Lower-Layer Input-Side Natural-Firing census (`track: 'natural_firing_4c'`, "
     "page layers 1–30 / 0-indexed L0–L29) by substring, multi-word AND terms, quoted phrase, or regex over blind 4-choice "
     "judged pattern descriptions. Every result is explicitly tagged `track: 'natural_firing_4c'` and `side: 'input'`: it "
     "describes what input context makes the neuron fire on corpus text (with `own_right/n_items`, `own_margin`, `q_emp`, "
     "`pass_emp_q05`, `pass_margin_fdp05`), NOT what pushing the neuron writes at the output. " + PAGE_NOTE,
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "substring/terms, quoted phrase, or regex (when regex=true) to match against pattern descriptions"},
         "regex": {"type": "boolean", "default": False, "description": "interpret query as a case-insensitive regex"},
         "filter": {"type": "string", "enum": ["all", "emp_q05", "margin_fdp05", "both", "acc_fdp05"], "default": "all",
                    "description": "filter rows by empirical q <= 0.05, margin fdp05, both, or acc fdp05"},
         "face": {"type": "string", "enum": ["both", "+", "-"], "default": "both", "description": "restrict to + or - GeGLU face"},
         "layers": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2,
                    "description": "optional [lo, hi] page layer range within 1–30"},
         "limit": {"type": "integer", "default": 40, "minimum": 1, "maximum": 200},
         "offset": {"type": "integer", "default": 0, "minimum": 0}},
         "required": ["query"]}},
    {"name": "top_units", "description": "A layer's ranked census neurons. On output-side push layers (page layers 31–60 / L30–L59, "
     "track 'push'): neurons ranked by pushed census words' mass against random-direction controls, with the run's card and "
     "`doses_calibrated`. On lower layers (page layers 1–30 / L0–L29, track 'natural_firing_4c'): when Natural-Firing census "
     "data is available, returns ranked Input-Side Natural-Firing neurons (`pattern`, `own_right/n_items`, `own_margin`, "
     "`q_emp`, `pass_emp_q05`, `pass_margin_fdp05`) plus the layer's whole-layer yield and counterfactual `causality_audit` "
     "summary (clearly tagged `track: 'natural_firing_4c'`, `side: 'input'`). Empty when the layer has neither.",
     "inputSchema": {"type": "object", "properties": {
         "layer": LN["layer"],
         "limit": {"type": "integer", "default": 30},
         "offset": {"type": "integer", "default": 0},
         "query": {"type": "string", "description": "optional substring or regex filter on lower-layer natural_firing_4c patterns"},
         "regex": {"type": "boolean", "default": False},
         "filter": {"type": "string", "enum": ["all", "emp_q05", "margin_fdp05", "both", "acc_fdp05"], "default": "all"},
         "face": {"type": "string", "enum": ["both", "+", "-"], "default": "both"}},
         "required": ["layer"]}},
    {"name": "set_name", "description": "Propose a name for a neuron (an empty string proposes clearing its name). It waits on the atlas "
     "page for the person to keep or discard; until they keep it, the atlas's panel, lists, search and map, and later chats, "
     "read only the name kept before (kept_name). Propose one only when the person asks, or after they agree to a name you suggested.",
     "inputSchema": {"type": "object", "properties": {**LN, "name": {"type": "string"}}, "required": ["layer", "n", "name"]}},
    {"name": "write_note", "description": "Propose a short note on a neuron (your evidence in a few lines, beside its name; an empty string "
     "proposes clearing it). It waits for the person to keep or discard, as a name does. Only when the person asks, or agrees.",
     "inputSchema": {"type": "object", "properties": {**LN, "note": {"type": "string"}}, "required": ["layer", "n", "note"]}},
    {"name": "names", "description": "Every neuron and head named so far (the names the person kept), as {\"L54 N15491\": name} and "
     "{\"L54 h3\": name}; and the neurons and heads whose proposed names or notes still wait for the person (awaiting_the_person, "
     "without their text).",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "steer", "description": "Live: the model answers a chat prompt three ways in one batch, pushed up, as it is, and pushed down. "
     "One neuron (layer, n) or several (neurons: [{layer, n, dose?, mode?}], all at once), not both: a call naming both is "
     "refused. mode add: dose is a share of the stream's median length leaving the layer, along the neuron's write direction (0.8 is "
     "the steer lens's push, already more than most neurons can write by themselves on this model: `neuron`'s ceiling.rel is "
     "that most; 2 to 3 is strong); mul: a factor on its activation (0 silences it); act: a multiple of its largest "
     "|activation|, added to it. The down row pushes the other way: add and act by -dose; mul by x -dose, a sign flip and not "
     "1/dose (so x 0 is silence in both rows, and x 1 leaves the up row as it is but flips the down row's sign); a whole block "
     "silenced (all) is the same in both rows. A dose of any sign is taken: a negative one swaps up and down. "
     "Greedy by default, the reading the census and the method use; a loop is part of what a push "
     "shows. Sample (temperature, a seed, samples up to 8: the three voices share each draw, so they differ only where the push "
     "moves the odds, and on Gemma-4-31B eight samples cost about the time of one) to see whether a theme survives the draw; say "
     "which seeds (`sampling` gives them). Never sample, or add a presence penalty, to make an answer read better. "
     "One call can hold more than one prompt or one set of pushes, and should: calls wait in line for the one GPU, and a "
     "step costs about the same for 3 rows as for 24. `prompts` (up to 8, in place of `prompt`) answers several prompts "
     "under the same pushes: `runs`, one {prompt, up, baseline, down} each; use it for a held-out set. `candidates` (up to "
     "12, in place of layer and n or `neurons`: [{label?, neurons}]) tries several sets of pushes on one prompt: `baseline` "
     "once, then each candidate's `up` (pushed as asked) and, unless `both` is false, its `down` (the other way); use it to "
     "screen neurons before you steer any alone. Either takes one sample, and their rows (prompt and answer) hold at most "
     "6,144 word-pieces together, so many rows want a short max_new. On the GPU a batch's shape can move a row's numbers, "
     "so a greedy row in a larger batch sometimes parts from what it writes in a batch of three (on Gemma-4-31B about four "
     "rows in ten did, unpushed ones among them): read each pushed answer against the `baseline` of its own call, and quote an "
     "answer with the call it came from.",
     "inputSchema": {"type": "object", "properties": {**LN, "prompt": {"type": "string"},
                                                       "prompts": {"type": "array", "items": {"type": "string"}, "description":
                                                                   "several prompts in one batch, in place of prompt (up to 8)"},
                                                       "neurons": PUSHES,
                                                       "candidates": {"type": "array", "description": "several sets of pushes "
                                                                      "tried on one prompt in one batch (up to 12), in place "
                                                                      "of layer and n or neurons",
                                                                      "items": {"type": "object", "properties": {
                                                                          "label": {"type": "string", "description": "a few "
                                                                                    "words to tell it by in the reply"},
                                                                          "neurons": PUSHES}, "required": ["neurons"]}},
                                                       "both": {"type": "boolean", "default": True, "description": "with "
                                                                "candidates: also push each the other way (false: only as "
                                                                "asked, half the rows)"},
                                                       "dose": {"type": "number", "description": "in the mode's units; left out: 0.8 for "
                                                                "add and act, 2 for mul. With `neurons`, it fills only those "
                                                                "pushed in `mode` that name no dose"},
                                                       "mode": {"type": "string", "enum": ["add", "mul", "act"], "default": "add"},
                                                       "max_new": {"type": "integer", "default": 150},
                                                       "spare_bos": SPARE_BOS,
                                                       "temperature": {"type": "number", "default": 0, "description": "0 is greedy; up to 2"},
                                                       "top_k": {"type": "integer", "default": 0, "description": "0 is off"},
                                                       "top_p": {"type": "number", "default": 1, "description": "1 is off"},
                                                       "presence_penalty": {"type": "number", "default": 0, "description":
                                                                            "-2 to 2, off the score of each word-piece already "
                                                                            "written; only with a temperature"},
                                                       "seed": {"type": "integer", "description": "left out: one is drawn, and given back"},
                                                       "samples": {"type": "integer", "default": 1, "description": "1 to 8, sampled only: "
                                                                   "up, baseline and down come as lists when more than one, sample s "
                                                                   "drawn with seed + s (alone at seed + s it can write other words on "
                                                                   "the GPU: ask for the same samples and seed to write it again); "
                                                                   "several hold at most 6,144 word-pieces over "
                                                                   "their rows (prompt and answer), so fewer at a long max_new"}},
                     "required": []}},
    {"name": "export_control_vector", "description": "Write an add push, of one neuron or a recipe of several, as a llama.cpp "
     "control vector: a GGUF file that `llama-server --control-vector-scaled FILE:SCALE` loads beside any Gemma-4-31B-it GGUF, "
     "so others can run the push without this instrument. Give every neuron its dose, as you steered it (mode add; a mul, a "
     "head's scale and a silenced block cannot go into one, nor a push at page layer 1). The file holds dose x the stream's "
     "median length x the neuron's write direction, summed per layer, read from the model this server holds; llama.cpp adds "
     "each to the stream leaving its layer, after the layer scalar, where the instrument adds its push (read in llama.cpp's "
     "source and checked through llama.cpp itself), so SCALE 1 is your doses, -1 the opposite recipe. llama.cpp pushes the "
     "start mark too: steer the recipe with spare_bos false before you export it, and say what you saw. The reply names "
     "the file and its path, each direction's length, and the command; the person's page shows a download link under the "
     "call. Export when the person asks for something others can run, not after every push.",
     "inputSchema": {"type": "object", "properties": {
         "neurons": {"type": "array", "description": "the recipe: each neuron with its add dose (a share of the stream's "
                     "median length leaving its layer, any sign), at most 32",
                     "items": {"type": "object", "properties": {**LN, "dose": {"type": "number"}}, "required": ["layer", "n", "dose"]}},
         "name": {"type": "string", "description": "the file's name: letters, digits, '.', '_' and '-' (.gguf is added); a "
                  "file of that name already among the exports is never written over: the call is refused, so give another "
                  "name, and leave the file there alone (a person may have exported it). Left out: a name that says what is "
                  "in it"}},
                     "required": ["neurons"]}},
    {"name": "activations", "description": "Live: the neuron's activation at every display unit of a text (chat: true makes it a user turn), "
     "beside its range from `neuron`. `neurons` and `heads` are pushed or scaled in the same pass, to test what drives it: compare "
     "with the same call without them. Only what comes before its own feed-forward block can move it.",
     "inputSchema": {"type": "object", "properties": {**LN, "text": {"type": "string"}, "chat": {"type": "boolean", "default": False},
                                                       "neurons": PUSHES, "heads": HEADS, "spare_bos": SPARE_BOS},
                     "required": ["layer", "n", "text"]}},
    {"name": "compare", "description": "Live: many neurons across several texts, one forward per text. Per neuron and text: its strongest "
     "positive and negative activation with the unit, and its peak score (activation over its usual extreme on that side; 1 = as "
     "strong as it usually gets). For screening candidates against targets and controls. Up to 300 neurons and 24 texts.",
     "inputSchema": {"type": "object", "properties": {
         "neurons": {"type": "array", "items": {"type": "object", "properties": LN, "required": ["layer", "n"]}},
         "texts": {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "object", "properties": {
             "label": {"type": "string"}, "text": {"type": "string"}}, "required": ["text"]}]}},
         "chat": {"type": "boolean", "default": False}}, "required": ["neurons", "texts"]}},
    {"name": "logprobs", "description": "Live: the next word-piece's log-probabilities after a text (chat: true, the default, makes it a user "
     "turn and reads the reply's first piece; `prefix` begins the reply). The top k and each target string's first piece. With "
     "`neurons` or `heads` it reads with and without them in one pass: both, the KL from base to intervened, and the pieces that "
     "gained and lost the most probability. The direct read of what an intervention does to the output.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}, "chat": {"type": "boolean", "default": True},
                                                       "prefix": {"type": "string"}, "k": {"type": "integer", "default": 15},
                                                       "targets": {"type": "array", "items": {"type": "string"}},
                                                       "neurons": PUSHES, "heads": HEADS, "spare_bos": SPARE_BOS}, "required": ["text"]}},
    {"name": "direct_logit_attribution", "description": "Live, lens-free Direct Logit Attribution (DLA): dissects why the model prefers "
     "`target_word` over `foil_word` at the final prediction position of `prompt` by projecting each layer's Attention write, FFN write, "
     "and individual FFN neurons directly onto the exact unembedding difference `W_U[target] - W_U[foil]` scaled through final RMSNorm "
     "(zero J++ lens involved — bypasses base-fitted J++ Fault 9). Omit `target_word` to use the #1 next token; omit `foil_word` to "
     "compare against the #2 competing next token (or #1 when `target_word` is not #1). Returns per-layer Attention vs FFN logit deltas "
     "and cumulative margin in 1-based page layers, embed/Attention/FFN totals, and top pro-target and pro-foil FFN neurons cited as "
     "`L54 N15491`. " + PAGE_NOTE,
     "inputSchema": {"type": "object", "properties": {
         "prompt": {"type": "string", "description": "prompt whose final prediction position to dissect"},
         "target_word": {"type": "string", "description": "target single word-piece (omit for the model's #1 next token)"},
         "foil_word": {"type": "string", "description": "competing foil single word-piece (omit for #2 competing token, or #1 if target is not #1)"},
         "chat": {"type": "boolean", "default": True, "description": "wrap prompt in the chat template (true by default)"},
         "system": {"type": "string", "description": "optional system prompt when chat is true"},
         "assistant_prefix": {"type": "string", "description": "optional begun answer appended after the model turn header"},
         "thinking": {"type": "boolean", "default": False, "description": "enable thinking mode in the chat template"},
         "top_neurons": {"type": "integer", "minimum": 1, "maximum": 50, "default": 12,
                         "description": "how many top pro-target and pro-foil FFN neurons to return"}},
         "required": ["prompt"]}},
    {"name": "top_firing", "description": "Live: the neurons that fire hardest on a text against their usual range: each with its face, "
     "score (activation over its usual extreme there; 1 = as strong as it usually gets), raw activation, the unit where it fires "
     "and its words. Over the whole text, or at one unit (`token`: the first holding it; `at`). `layers` [lo, hi] keeps a range. "
     "Use it to find neurons for a concept: write text about it and read what fires on its key word. Leaves the person's screen alone.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}, "token": {"type": "string"}, "at": AT,
                                                       "limit": {"type": "integer", "default": 30},
                                                       "layers": {"type": "array", "items": {"type": "integer"}},
                                                       "chat": {"type": "boolean", "default": False}}, "required": ["text"]}},
    {"name": "steer_lens", "description": "Live: read one neuron's steer lens now (when the steer-lens index is not built, or the neuron is "
     "edited): ± the layer's dose of the stream's median length along its write direction at every word-piece of four contexts, "
     "the next piece's mean change of log-probability (its 12 biggest rises each way) and KL. `dose` is the push and `dose_from` "
     "where it comes from: 'index' or 'pilot' is sized to the layer; 'reference' is 0.8 at every layer, which on this model "
     "agrees with the census near layer 46 and swamps the early layers (nearly every neuron then reads alike), so do not "
     "name an early-layer neuron from it.",
     "inputSchema": {"type": "object", "properties": LN, "required": ["layer", "n"]}},
    {"name": "test_by_writing", "description": "Live: put a face's pattern (a sentence or two saying when it fires) to the test by "
     "writing. `fire`: three or more short texts you write to make the face fire. `quiet`: as many near misses, which share "
     "the firing texts' words or topic but lack what your pattern says matters. Each is read once. You get each text's peak "
     "on the face as a share of the face's extreme (rel; 1 = as strong as anything in the corpus its range was read over) "
     "and the unit it fell on; fired, how many of the texts meant to fire reached half the extreme; beat_corpus, how many "
     "reached 1; quiet_fired, how many near misses reached half; apart, the share of (firing text, near miss) pairs in which "
     "the firing text reads higher. A pattern whose own texts do not fire its neuron, or whose near misses do, is not yet "
     "right: reword it and test again. own: the face's three strongest passages read with only sixty word-pieces before the "
     "peak (alone) beside what they read in their windows (in_window); where own.holds is false they no longer fire, so no "
     "short text can fire this face and your texts' silence is not the pattern's fault: find what the earlier text has to "
     "be, and write a longer one, or test it behind one of its own passages. `behind`: the window of one of the face's "
     "passages (as `passages` lists them). That passage's text is held up to `drop` word-pieces before and including its "
     "peak, and each of your texts is read as its ending in place of the passage's own. Call it first with `behind` and "
     "no `fire` to see where the cut falls (kept_tail, the last of the held text; dropped, what your endings replace, the "
     "peak marked): an ending is joined on as written, so begin it as `dropped` begins. Then give endings written to the "
     "pattern (`fire`) and near-miss endings (`quiet`, required here): with the earlier text held, a near miss that fires "
     "says the earlier text does the firing, not what your pattern names. behind.own_ending is the passage's own ending "
     "read the same way. It tests when the face fires, not what its firing does. The result is kept on the "
     "face with the pattern, for the person to see.",
     "inputSchema": {"type": "object", "properties": {
         **LN, "face": {"type": "string", "enum": ["+", "-"], "default": "+"}, "pattern": {"type": "string"},
         "fire": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 12},
         "quiet": {"type": "array", "items": {"type": "string"}, "maxItems": 12},
         "behind": {"type": "integer", "description": "the window of one of the face's passages, to test behind it"},
         "drop": {"type": "integer", "minimum": 1, "maximum": 64, "default": 8},
         "chat": {"type": "boolean", "default": False}}, "required": ["layer", "n"]}},
    {"name": "blind_test", "description": "Put a face's pattern to a blind test. Each of the face's kept-back passages (the half "
     "`passages` never shows you) is paired with a passage where the face stays quiet, both cut alike with one word-piece "
     "marked. A reader given your pattern and nothing else says which of each pair fires the neuron. You get right of "
     "pairs, and p, the chance of doing as well by guessing (by chance half are right). The quiet passage is a near miss "
     "where the corpus has one (`quiet`: near, the default): another place with the same marked word-piece in the same "
     "phrase where the face stays quiet, so the phrase is in both snippets and only what your pattern says of the rest of "
     "the text tells them apart. near_pairs gives right of pairs over those; by_match by how near (phrase, before, after, "
     "word, anywhere). places says, with no reader, how often the face fired at the other places tried that have the same "
     "phrase: if it fires at few of them, the phrase is not what fires it, whatever the reader scored. `quiet`: anywhere "
     "draws every quiet passage from anywhere in the corpus, the easier test. `before`: word-pieces shown before the "
     "marked one (60; up to 256 for a face that needs more of its text). The reader is an endpoint's model "
     "in a fresh conversation: your own endpoint if you run on one, or the one named in `profile`. Where there is none you "
     "are given the pairs to answer yourself with blind_test_answer, and the result says the reader was you, who wrote "
     "the pattern and have seen the face's other passages: a weaker test. Write the pattern for a reader who knows nothing "
     "of the neuron: what the marked word-piece is, and what must be true of the text before it. Kept on the face. Needs "
     "the passages index.",
     "inputSchema": {"type": "object", "properties": {
         **LN, "face": {"type": "string", "enum": ["+", "-"], "default": "+"}, "pattern": {"type": "string"},
         "pairs": {"type": "integer", "default": 10, "minimum": 4, "maximum": 12},
         "quiet": {"type": "string", "enum": ["near", "anywhere"], "default": "near"},
         "before": {"type": "integer", "default": 60, "minimum": 16, "maximum": 256},
         "profile": {"type": "string", "description": "an endpoint's name, to be the blind reader"}},
         "required": ["layer", "n", "pattern"]}},
    {"name": "blind_test_answer", "description": "Answer a blind test that blind_test gave you the pairs of: `picks`, \"a\" or \"b\" "
     "for each pair in order. Answer from the pattern alone, as a stranger to the neuron would.",
     "inputSchema": {"type": "object", "properties": {"test": {"type": "string"},
                                                       "picks": {"type": "array", "items": {"type": "string", "enum": ["a", "b"]}}},
                     "required": ["test", "picks"]}},
    {"name": "causal_check", "description": "Live: the instrument's own causal test of a face's label (the study's N1A protocol): the "
     "neuron's activation written k times its scale on the face's side at the last word-piece of a prompt, and how the model's own "
     "odds of the label's words move against other words'. Slower than logprobs; the record the instrument keeps.",
     "inputSchema": {"type": "object", "properties": {**LN, "face": {"type": "string", "enum": ["+", "-"], "default": "+"},
                                                       "prompt": {"type": "string"}, "chat": {"type": "boolean", "default": False},
                                                       "k": {"type": "number", "default": 10}}, "required": ["layer", "n", "prompt"]}},
    {"name": "attention", "description": "Live: one head's attention on a text. At the reading unit (the first holding `token`; `at`; else the "
     "last) the weight on every unit up to it, and the strongest single reads anywhere in the text. Softmax weights; sliding "
     "layers see only a window back; first_unit_weight is the mean weight on the first unit (the start mark, the attention sink).",
     "inputSchema": {"type": "object", "properties": {**HEAD, "text": {"type": "string"}, "token": {"type": "string"}, "at": AT,
                                                       "chat": {"type": "boolean", "default": False}}, "required": ["layer", "head", "text"]}},
    {"name": "attn_drive", "description": "Live: which attention heads, feed-forward blocks and earlier neurons drive a neuron at one unit "
     "of a text (the first holding `token`; `at`; else where it fires hardest), and which earlier units each top head read that "
     "from. The activation gelu(gate) up is linearised in the stream entering its block; the parts (heads, blocks, the embedding) "
     "add up to linearised_total; `share` is a part's fraction of it; `from` splits a head's part over the units it read; each "
     "block's part splits over its neurons (neurons_sum), and `neurons` names the 12 strongest across every block, each on the "
     "face it fired on with its words and the gate's verdict: a neuron's direct write only (what it does through the layers "
     "between is in those layers' parts), so leads to test with a push, not causes.",
     "inputSchema": {"type": "object", "properties": {**LN, "text": {"type": "string"}, "token": {"type": "string"}, "at": AT,
                                                       "chat": {"type": "boolean", "default": False}, "top": {"type": "integer", "default": 8}},
                     "required": ["layer", "n", "text"]}},
    {"name": "head", "description": "One attention head from its weights, by role: q / k / v are the earlier neurons whose writes land in "
     "its query (what it looks for from the reading unit), key (what makes an earlier unit findable) and value (what it carries); o "
     "the neurons at its layer or later reading its write. Each role's top neurons with their words, and their words pooled. "
     "`profile`: where it looks over eight reference texts (the mean share on self / previous / 2-5 back / further / the first "
     "unit; the units it reads most against chance; its strongest single reads).",
     "inputSchema": {"type": "object", "properties": HEAD, "required": ["layer", "head"]}},
    {"name": "neuron_heads", "description": "The attention heads a neuron meets, from the weights, by role: q / k / v are later heads whose "
     "query, key or value reads its write; o are heads at its layer or before whose write it reads. z per head over every head of "
     "the role; heads sharing one key-value space are listed together.",
     "inputSchema": {"type": "object", "properties": LN, "required": ["layer", "n"]}},
    {"name": "select_neuron", "description": "Open a neuron on the person's screen: its panel, and its web on the map.",
     "inputSchema": {"type": "object", "properties": LN, "required": ["layer", "n"]}},
    {"name": "select_head", "description": "Open an attention head on the person's screen: its q / k / v / o panel, and its links on the map.",
     "inputSchema": {"type": "object", "properties": HEAD, "required": ["layer", "head"]}},
    {"name": "open_tab", "description": "Switch the open neuron's panel to a tab: census (its census answers), push (the person's own "
     "three-voice push chat), details (words, wiring, heads) or passages (both faces' stored passages).",
     "inputSchema": {"type": "object", "properties": {"tab": {"type": "string", "enum": ["census", "push", "details", "passages"]}}, "required": ["tab"]}},
    {"name": "camera", "description": "Move the person's 3D view: 'home' (the whole model), 'layer' (one layer's sheet face-on; give layer), "
     "'neuron' (close to one neuron; give layer and n; closeness 0.1 very close, 0.5 wide).",
     "inputSchema": {"type": "object", "properties": {"mode": {"type": "string", "enum": ["home", "layer", "neuron"]}, **LN,
                                                       "closeness": {"type": "number", "default": 0.22}}, "required": ["mode"]}},
    {"name": "highlight_neurons", "description": "Mark a set of neurons on the map (replacing the marks before; an empty list clears them). "
     "face '-' draws a neuron in the negative face's colour.",
     "inputSchema": {"type": "object", "properties": {"neurons": {"type": "array", "items": {"type": "object", "properties": {
         **LN, "face": {"type": "string", "enum": ["+", "-"]}}, "required": ["layer", "n"]}}}, "required": ["neurons"]}},
    {"name": "annotate_neurons", "description": "Pin short labels to neurons on the map (they follow the camera), replacing the ones "
     "before; an empty list clears them. A few words each.",
     "inputSchema": {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {
         **LN, "text": {"type": "string"}}, "required": ["layer", "n", "text"]}}}, "required": ["items"]}},
    {"name": "show_text", "description": "Put a text in the atlas's run box and run it, so the person sees its units; with `token`, pin the "
     "first unit holding it, showing the neurons firing hardest there and the links among them on the map.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}, "token": {"type": "string"}}, "required": ["text"]}},
    {"name": "show_search", "description": "Run a lens search in the atlas's left panel, so the person sees the matching neurons listed.",
     "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "level_status", "description": "Levelling status: runtime readiness, model shape, whether the model is cleanly at base "
     "(no active vault edits), live Level Book integrity, replayable books (live plus verified recorded 31B books), and starter briefs summary.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "level_briefs", "description": "List the built-in Levelling starter briefs: each brief's name, target behavior, metric, "
     "direction, least effect, allowed weight projections, fresh-reading budget, controls per family, and practice/kept-back/near-miss frame counts.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "level_estimate", "description": "Dry off-GPU cost quote for a Levelling side-by-side weight-edit audition (never locks the GPU "
     "and writes nothing to the Level Book). Returns estimated forward passes, wall seconds, and peak GiB above the model. "
     "Column ops ('silence', 'scale') target down_proj or o_proj; row ops ('silence_rows', 'scale_rows') target gate_proj, up_proj, q_proj, k_proj, or v_proj. " + PAGE_NOTE,
     "inputSchema": {"type": "object", "properties": {
         "op": {"type": "string", "enum": ["silence", "scale", "silence_rows", "scale_rows"], "default": "silence",
                "description": "weight operation: silence/scale on down_proj or o_proj columns, or silence_rows/scale_rows on gate_proj/up_proj/q_proj/k_proj/v_proj rows"},
         "linear": {"type": "string", "enum": ["down_proj", "o_proj", "gate_proj", "up_proj", "q_proj", "k_proj", "v_proj"], "default": "down_proj",
                    "description": "target projection matrix (down_proj/o_proj for silence/scale; gate_proj/up_proj/q_proj/k_proj/v_proj for silence_rows/scale_rows)"},
         "layer": LN["layer"],
         "neurons": {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 64,
                     "description": "distinct neuron indices (from 0) at this layer to edit"},
         "factor": {"type": "number", "default": 0.0, "description": "scale factor for scale/scale_rows (ignored for silence ops)"},
         "dose": {"type": "number", "default": 1.0, "description": "non-zero edit dose multiplier (default 1.0)"},
         "question": {"type": "string", "description": "optional prompt to price (defaults to a short sample prompt)"},
         "answer": {"type": "string", "description": "optional reference answer for paired metrics pricing"},
         "system": {"type": "string", "description": "optional system prompt"},
         "controls_family": {"type": "string", "enum": ["other_sites", "other_sites_matched", "same_site"], "default": "other_sites",
                             "description": "matched random control family"},
         "controls_count": {"type": "integer", "minimum": 1, "maximum": 19, "default": 3,
                            "description": "number of random control edits (1 to 19)"},
         "controls_seed": {"type": "integer", "minimum": 0, "default": 0},
         "match_tolerance": {"type": "number", "minimum": 1.0, "maximum": 50.0},
         "include_paired": {"type": "boolean", "default": True,
                            "description": "whether to include the paired two-batch-class (small & large) metrics reading"},
         "max_new": {"type": "integer", "minimum": 4, "maximum": 256, "default": 32,
                     "description": "max new tokens to generate in the written three-voice audition"},
         "thinking": {"type": "boolean", "default": False},
         "sampled": {"type": "boolean", "default": False},
         "temperature": {"type": "number", "minimum": 0.0, "maximum": 2.0, "default": 0.8},
         "top_p": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0, "default": 0.95},
         "top_k": {"type": "integer", "minimum": 0, "maximum": 500, "default": 64},
         "sampler_seed": {"type": "integer", "minimum": 0, "default": 1},
         "toward_word": {"type": "string", "description": "optional single-token contrast target word for paired odds"},
         "away_word": {"type": "string", "description": "optional single-token contrast opposite word for paired odds"},
         "odds_at": {"type": "string", "enum": ["end", "span"], "default": "end"},
         "name": {"type": "string", "description": "optional short label for this audition"}},
         "required": ["layer", "neurons"]}},
    {"name": "level_compare", "description": "Live non-destructive weight-edit audition: runs base, the proposed weight edit, and 1 to 19 "
     "random control edits side by side in the same batched forward (plus optional paired two-batch metrics when `answer` is given and "
     "`include_paired` is true). Leaves weights completely untouched after the call (refuses with 409 if any vault edit is active) and "
     "records the reading in the append-only Level Book, returning three-voice outputs, paired metrics, and Level Book `seq`. " + PAGE_NOTE,
     "inputSchema": {"type": "object", "properties": {
         "op": {"type": "string", "enum": ["silence", "scale", "silence_rows", "scale_rows"], "default": "silence",
                "description": "weight operation: silence/scale on down_proj or o_proj columns, or silence_rows/scale_rows on gate_proj/up_proj/q_proj/k_proj/v_proj rows"},
         "linear": {"type": "string", "enum": ["down_proj", "o_proj", "gate_proj", "up_proj", "q_proj", "k_proj", "v_proj"], "default": "down_proj",
                    "description": "target projection matrix (down_proj/o_proj for silence/scale; gate_proj/up_proj/q_proj/k_proj/v_proj for silence_rows/scale_rows)"},
         "layer": LN["layer"],
         "neurons": {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 64,
                     "description": "distinct neuron indices (from 0) at this layer to edit"},
         "factor": {"type": "number", "default": 0.0, "description": "scale factor for scale/scale_rows (ignored for silence ops)"},
         "dose": {"type": "number", "default": 1.0, "description": "non-zero edit dose multiplier (default 1.0)"},
         "question": {"type": "string", "description": "prompt to hear base, edit, and control edits answer side by side"},
         "answer": {"type": "string", "description": "optional reference answer enabling paired two-batch metrics when include_paired is true"},
         "system": {"type": "string", "description": "optional system prompt"},
         "controls_family": {"type": "string", "enum": ["other_sites", "other_sites_matched", "same_site"], "default": "other_sites",
                             "description": "matched random control family"},
         "controls_count": {"type": "integer", "minimum": 1, "maximum": 19, "default": 3,
                            "description": "number of random control edits (1 to 19)"},
         "controls_seed": {"type": "integer", "minimum": 0, "default": 0},
         "match_tolerance": {"type": "number", "minimum": 1.0, "maximum": 50.0},
         "include_paired": {"type": "boolean", "default": True,
                            "description": "when true and `answer` is provided, also run paired small & large batch-class metrics"},
         "max_new": {"type": "integer", "minimum": 4, "maximum": 256, "default": 32,
                     "description": "max new tokens to generate in the written three-voice audition"},
         "thinking": {"type": "boolean", "default": False},
         "sampled": {"type": "boolean", "default": False},
         "temperature": {"type": "number", "minimum": 0.0, "maximum": 2.0, "default": 0.8},
         "top_p": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0, "default": 0.95},
         "top_k": {"type": "integer", "minimum": 0, "maximum": 500, "default": 64},
         "sampler_seed": {"type": "integer", "minimum": 0, "default": 1},
         "toward_word": {"type": "string", "description": "optional single-token contrast target word for paired odds"},
         "away_word": {"type": "string", "description": "optional single-token contrast opposite word for paired odds"},
         "odds_at": {"type": "string", "enum": ["end", "span"], "default": "end"},
         "name": {"type": "string", "description": "optional short label for this audition"}},
         "required": ["layer", "neurons", "question"]}},
    {"name": "level_book", "description": "Model-free replay of the append-only Level Book. Omit `seq` to list the newest entries "
     "(up to `tail`, default 15); pass `seq` to inspect one entry's full replay card (three-voice outputs, paired metrics, verdict, "
     "reasons, batteries, and plan in page layers). Use `book` from `level_status` (default 'live', or a verified recorded 31B book).",
     "inputSchema": {"type": "object", "properties": {
         "seq": {"type": "integer", "minimum": 0, "description": "optional Level Book line number to inspect in full"},
         "book": {"type": "string", "default": "live", "description": "book id from level_status (default 'live')"},
         "tail": {"type": "integer", "minimum": 1, "maximum": 200, "default": 15,
                  "description": "number of newest entries to list when seq is omitted"},
         "redacted": {"type": "boolean", "default": False, "description": "if true, return the redacted driver view"}},
         "required": []}},
]
UI_TOOLS = {"select_neuron": "select", "select_head": "head", "open_tab": "tab", "camera": "camera", "highlight_neurons": "highlight",
            "annotate_neurons": "annotate", "show_text": "text", "show_search": "search"}
NAMES = [t["name"] for t in TOOLS]


def openai_tools() -> List[Dict[str, Any]]:
    """The tools as an OpenAI-compatible endpoint's `tools` (functions with JSON-schema parameters)."""
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]}}
            for t in TOOLS]


# ------------------------------------------------------------------------------------------------------- the calls


def _need(a: Dict[str, Any], *keys: str) -> None:
    missing = [k for k in keys if a.get(k) is None]
    if missing:
        raise ToolError(f"This tool needs {', '.join(missing)}.")


def _slim_link(c: Dict[str, Any]) -> Dict[str, Any]:
    out = {"neuron": cite(c["layer"], c["n"]), "w": c.get("w"), "z": c["z"], "sign": c["sign"], "gate": c.get("gate"), "face": c.get("face"),
           **face_words(c.get("words"), 5)}
    if c.get("census"):
        out["census"] = c["census"]
    if c.get("name"):
        out["name"] = c["name"]
        out["name_by"] = c.get("name_by")
    return out


def _slim_nf_row(x: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "neuron": cite(x["layer"], x["neuron"]),
        "track": x.get("track", "natural_firing_4c"),
        "side": "input",
        "face": x.get("sign") or ("+" if x.get("face") == "pos" else "-"),
        "key": x.get("key"),
        "pattern": x.get("pattern"),
        "own_right": x.get("own_right"),
        "n_items": x.get("n_items"),
        "own_margin": x.get("own_margin"),
        "q_emp": x.get("q_emp"),
        "pass_emp_q05": bool(x.get("pass_emp_q05")),
        "pass_margin_fdp05": bool(x.get("pass_margin_fdp05")),
        "rank_in_its_layer": x.get("rank"),
    }
    if x.get("n_strict"):
        out["strict_right"] = x.get("strict_right")
        out["n_strict"] = x.get("n_strict")
    if x.get("causal_audit_sample"):
        out["causal_audit_sample"] = x["causal_audit_sample"]
    if x.get("name"):
        out["name"] = x["name"]
    return out


def _slim_nf_search(nf: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "track": nf.get("track", "natural_firing_4c"),
        "side": "input",
        "query": nf.get("query"),
        "regex": bool(nf.get("regex")),
        "filter": nf.get("filter"),
        "total": nf.get("total", 0),
        "offset": nf.get("offset", 0),
        "has_more": bool(nf.get("has_more")),
        "says": nf.get("says"),
        **({"stale": nf["stale"]} if nf.get("stale") else {}),
        "layers": [
            {"layer": int(c["layer"]) + 1, "track": "natural_firing_4c", "matched": c["matched"],
             "emp_q05_matched": c["emp_q05_matched"], "total_named": c["total_named"]}
            for c in nf.get("layers") or [] if c.get("matched")
        ],
        "results": [_slim_nf_row(x) for x in nf.get("results") or []],
    }


def _slim_nf_neuron(nf: Dict[str, Any]) -> Dict[str, Any]:
    ls = nf.get("layer_summary") or {}
    ca = ls.get("causality_audit") or {}
    cond = ls.get("causality_cond_whole_q05") or {}
    yw = ls.get("yield_whole") or {}
    out: Dict[str, Any] = {
        "track": nf.get("track", "natural_firing_4c"),
        "side": "input",
        "note": "Input-Side Natural-Firing census: describes what input context makes this neuron fire on corpus text, NOT an output-side push effect.",
        "n_named_faces": nf.get("n_named_faces", 0),
        "n_layer_named": nf.get("n_layer_named", 0),
        "faces": [_slim_nf_row(x) for x in nf.get("faces") or []],
        "layer_yield": {k: yw[k] for k in ("emp_q05_count", "emp_q05_of_layer", "margin_fdp05_count", "named_union_count", "p0_emp") if k in yw},
        "layer_causality_audit": {
            k: ca[k] for k in ("mode", "faces", "fire_rate", "quiet_fire_rate", "other_fire_rate",
                               "paired_fire_gt_quiet_rate", "mean_fire_rel", "mean_quiet_rel", "wilcoxon_fire_gt_quiet_p")
            if k in ca
        },
        **({"layer_causality_cond_q05": cond} if cond else {}),
    }
    if nf.get("stale"):
        out["stale"] = nf["stale"]
    return out


async def _waiting(api: Any) -> List[str]:
    """The neurons and heads whose proposed names or notes wait for the person, cited without their text: a chat reads
    only what the person kept."""
    p = await api.get("/api/atlas/proposals")
    return [cite(*map(int, k.split(":"))) for k in p.get("neurons", {})] + [cite_head(*map(int, k.split(":"))) for k in p.get("heads", {})]


async def call(name: str, args: Optional[Dict[str, Any]], api: Any, chat: str = "") -> Any:
    """Run one tool: its arguments in the pages' count, its reply in the pages' count (see the module's docstring)."""
    if name not in NAMES:
        raise ToolError(f"There is no tool {name!r}.")
    a = from_page(dict(args or {}))
    if name == "overview":
        r = await api.get("/api/atlas/arch")
        notes = await api.get("/api/atlas/notes")
        layers = r["layers"]
        full = [i + 1 for i, s in enumerate(layers) if s["kind"] == "full"]
        sliding = [s for s in layers if s["kind"] == "sliding"]
        lens = r.get("lens") or {}
        return {
            "model": r["model"], "stand_in": r["stand_in"], "layers": r["n_layers"], "neurons_per_layer": r["d_ff"], "d_model": r["d_model"],
            "counting": "layers from 1 as on the pages (the HTTP API counts from 0); neurons and heads from 0",
            "attention": {"full_layers": full, "sliding_window": sliding[0]["window"] if sliding else None,
                          "heads": {"sliding": sliding[0]["n_heads"] if sliding else None,
                                    "full": layers[full[0] - 1]["n_heads"] if full else None},
                          "full_layers_read_values_from_keys": bool(full) and bool(layers[full[0] - 1]["values_from_keys"])},
            "indexes": {k: v.get("built", False) for k, v in r["indexes"].items() if k != "folder"},
            "census_layers": [int(k) + 1 for k in r["census"]],
            **({"natural_firing_layers": [int(k) + 1 for k in sorted(r["natural_firing_census"], key=int)],
                "census_tracks": {"natural_firing_4c": "input-side natural firing (page layers 1-30)",
                                  "push": "output-side push (page layers 31-60)"}}
               if r.get("natural_firing_census") else {}),
            "push": r["push"],
            "label_gate": {"in_page_layers": f"a lens label is held back below page layer {int(r['label_gate']['min_layer']) + 1}; "
                                             "the card below counts layers from 0", "card": r["label_gate"]},
            "lens": {"id": lens.get("id"), "name": lens.get("name"), "fitted_on": lens.get("fitted_on"), "applied_to": lens.get("applied_to"),
                     "caution": lens.get("caution")},
            "named": {"neurons": len(notes.get("neurons", {})), "heads": len(notes.get("heads", {}))},
            "proposals_awaiting_the_person": await _waiting(api),
        }
    if name == "neuron":
        _need(a, "layer", "n")
        r = await api.get("/api/atlas/neuron", layer=a["layer"], n=a["n"])
        notes = await api.get("/api/atlas/notes")
        entry = notes.get("neurons", {}).get(f"{a['layer']}:{a['n']}") or {}
        waiting = (await api.get("/api/atlas/proposals")).get("neurons", {}).get(f"{a['layer']}:{a['n']}") or {}
        faces = {}
        for s in ("+", "-"):
            f = r["faces"][s]
            faces[s] = {"lens": f["lens"], "eye": f["eye"], "label": label(f["check"]), "shared_top10": (f["check"] or {}).get("shared_top10")}
        kept = (await api.get("/api/atlas/neuron/tests", layer=a["layer"], n=a["n"])).get("tests") or {}
        tests = {s: [{"pattern": t["pattern"], "said": t["said"], "at": t["at"], **({"stale": t["stale"]} if t.get("stale") else {})}
                     for t in ts] for s, ts in kept.items() if ts}
        return {
            **({"tests": tests} if tests else {}),
            "neuron": cite(a["layer"], a["n"]), "name": r.get("name") or None, "note": entry.get("note") or None,
            "name_by": entry.get("name_by") if r.get("name") else None, "note_by": entry.get("note_by") if entry.get("note") else None,
            **({"awaiting_the_person": [p for p in ("name", "note") if p in waiting]} if waiting else {}),
            "edited_in_vault": r.get("edited"), "faces": faces, "gate_trigger": r.get("gate_trigger"),
            "steer": steer_card(r.get("steer")), "steer_stale": r.get("steer_stale"), "activation": r.get("act_range"), "ceiling": r.get("ceiling"),
            "census": r.get("census"),
            **({"natural_firing": _slim_nf_neuron(r["natural_firing"])} if r.get("natural_firing") else {}),
            "wiring": r.get("wiring_source"), **{k: r[k] for k in ("scale_stale", "census_stale") if k in r},
            "writes_into": [_slim_link(c) for c in r["writes_into"]], "reads_from": [_slim_link(c) for c in r["reads_from"]],
            "lens": (r.get("lens") or {}).get("name"),
        }
    if name == "passages":
        _need(a, "layer", "n")
        r = await api.get("/api/atlas/neuron/passages", layer=a["layer"], n=a["n"], face=a.get("face", "+"), k=a.get("k", 16), fold="fit")
        if not r.get("ready"):
            return {"neuron": cite(a["layer"], a["n"]), "face": r.get("face"), "ready": False, "note": r.get("note")}
        marked = lambda units: "".join(f"[[{t}]]" if peak else t for t, peak in units)  # noqa: E731
        words = lambda rows: [f"{t['tok']} ({t['n']}, lift {t['lift']})" for t in rows]  # noqa: E731
        return {"neuron": cite(a["layer"], a["n"]), "face": r["face"], "corpus": r["corpus"], "word_pieces": r["tokens"],
                "rel_to": r.get("rel_to"), **({"stale": r["stale"]} if r.get("stale") else {}),
                "passages": [{"kind": x["kind"], "act": x["act"], "rel": x["rel"], "regime": x["regime"], "text": marked(x["units"]),
                              "cut": x["cut"], "window": x["window"]} for x in r["passages"]],
                "reads": words(r["reads"]), "follows": words(r["follows"]), "note": r["words_note"],
                "kept_back": r.get("kept_back_note")}
    if name == "rollouts":
        _need(a, "layer", "n")
        u = await api.get("/api/atlas/census/unit", layer=a["layer"], n=a["n"])
        st, card = u.get("stats") or {}, u.get("card") or {}
        if st.get("collapse") is not None:  # its words as a page shows them, the collapse words named apart
            hide = set(st["collapse"])
            st["words"] = [x for x in st.get("words") or [] if x[0] not in hide]
            st["collapse_words_left_out"] = st.pop("collapse")
        if card.get("collapse"):  # the rule, not the layer's whole list
            card["collapse"] = {"rule": card["collapse"]["rule"], "words": len(card["collapse"]["words"])}
        cut = max(40, int(a.get("max_chars", 500)))
        for key in ("rollouts", "baselines"):
            for row in u.get(key, []):
                row["text"] = row["text"][:cut]
        return to_page(u)
    if name == "cone":
        _need(a, "layer", "n")
        r = await api.get("/api/atlas/cone", layer=a["layer"], n=a["n"], k=a.get("k", 2), limit=a.get("limit", 120), model=a.get("model", "rest"))
        if not r.get("ready"):
            return r
        nodes = [{"neuron": cite(x["layer"], x["n"]), "hop": x["hop"], "w": x["w"], "z": x["z"], "face": x["face"],
                  **{k_: x[k_] for k_ in ("when", "drives") if k_ in x}, **face_words(x.get("words"), 5),
                  **({"census": x["census"]} if x.get("census") else {}), **({"name": x["name"]} if x.get("name") else {})} for x in r["nodes"]]
        return {"neurons": r["neurons"], "per_hop": r["per_hop"], "read": r.get("model", "rest"), "note": r["note"],
                **({"census_stale": r["census_stale"]} if r.get("census_stale") else {}), "nodes": nodes}
    if name == "web_summary":
        _need(a, "layer", "n")
        r = await api.get("/api/atlas/web/summary", layer=a["layer"], n=a["n"], first=a.get("first", 5), k=a.get("k", 2), top=20,
                          model=a.get("model", "rest"))
        if not r.get("ready"):
            missing = {"wiring": "the wiring index is not built: the web needs every neuron's links",
                       "lens": "neither the steer-lens index nor the lens index is built: there are no words to pool"}
            return {"ready": False, "note": r.get("why") or missing.get(r.get("missing"), "not ready")}
        slim = lambda lst: [f"{t['tok']} ({t['n']})" for t in lst]  # noqa: E731
        d, u = r["down"], r["up"]
        # from the steer lens, the faces left out are those at layers where its own check counts it a weak guide or did
        # not check it
        left_out = "left_out_at_weak_or_unchecked_steer_layers" if r["src"] == "steer" else "left_out_by_the_gate"
        return {"pooled": r["src"], "links": r["links"], left_out: r.get("gated"), "read": r.get("model", "rest"),
                "downstream": {"when_plus": {"neurons": d["+"]["neurons"], "words": slim(d["+"]["words"])},
                               "when_minus": {"neurons": d["-"]["neurons"], "words": slim(d["-"]["words"])}},
                "upstream": {"drives_plus": {"neurons": u["+"]["neurons"], "words": slim(u["+"]["words"])},
                             "drives_minus": {"neurons": u["-"]["neurons"], "words": slim(u["-"]["words"])}}}
    if name == "search_lens":
        _need(a, "query")
        r = await api.get("/api/atlas/search", q=a["query"], limit=a.get("limit", 40))
        if not r.get("ready"):
            return {"ready": False, "note": "neither the lens index nor the steer-lens index is built"}
        return {"word_pieces_matched": r["tokens"], "total": r["total"], "held_back_by_the_gate": r.get("held_back", 0),
                **({"census_stale": r["census_stale"]} if r.get("census_stale") else {}),
                "results": [{"neuron": cite(x["layer"], x["n"]), "face": x["sign"], "matched_in": x["src"], "rank": x["rank"],
                             **face_words(x["words"], 6), **({"census": x["census"]} if x.get("census") else {}),
                             **({"name": x["name"]} if x.get("name") else {})} for x in r["results"]]}
    if name == "search_lower_census":
        _need(a, "query")
        lim = max(1, min(int(a.get("limit", 40)), 200))
        off = max(0, int(a.get("offset", 0)))
        lo, hi = 0, 29
        if isinstance(a.get("layers"), list) and len(a["layers"]) == 2:
            lo, hi = int(a["layers"][0]), int(a["layers"][1])
            if lo > hi:
                lo, hi = hi, lo
        r = await api.get(
            "/api/atlas/census/natural_firing/search",
            q=a["query"],
            regex="true" if a.get("regex") else "false",
            filter=a.get("filter", "all"),
            face=a.get("face", "both"),
            lo=lo,
            hi=hi,
            limit=lim,
            offset=off,
        )
        return _slim_nf_search(r)
    if name == "search_census":
        _need(a, "query")
        track = str(a.get("track") or "all")
        if track == "natural_firing_4c":
            r_nf = await api.get(
                "/api/atlas/census/natural_firing/search",
                q=a["query"],
                regex="true" if a.get("regex") else "false",
                filter=a.get("nf_filter", "all"),
                limit=a.get("limit", 40),
            )
            return _slim_nf_search(r_nf)
        q_params: Dict[str, Any] = {"q": a["query"], "limit": a.get("limit", 40)}
        if track != "all":
            q_params["track"] = track
        if a.get("regex"):
            q_params["regex"] = "true"
        if a.get("nf_filter") and a.get("nf_filter") != "all":
            q_params["nf_filter"] = a["nf_filter"]
        r = await api.get("/api/atlas/census/search", **q_params)
        nf_raw = r.get("natural_firing")
        if not r["terms"] and not (nf_raw and nf_raw.get("query")):
            return {"results": [], "total": 0, "note": "the query has no word to search for"}
        if not r["layers"] and not (nf_raw and nf_raw.get("layers")):
            return {"results": [], "total": 0, "note": "no layer has a ranked census to search"}
        ch = r.get("chance")
        against = ({"note": "no layer searched has random controls, so nothing here is set against chance"} if ch is None else
                   {"matched": ch["neurons"], "controls_matched": ch["controls"], "controls": ch["of_controls"],
                    **({"by_chance_at_most": ch["at_most"]} if ch.get("at_most") is not None else {"by_chance_alone": ch["expected"]})})
        out_sc: Dict[str, Any] = {
            "query": r["terms"], "total": r["total"], "against_chance": against, "says": r["says"],
            **({"stale": r["stale"]} if r.get("stale") else {}),
            "layers": [{"layer": int(c["layer"]) + 1, "neurons_matched": c["neurons"], "by_chance_alone": c["by_chance"],
                        "above_controls": c["above"], "controls_matched": c["controls"], "controls": c["of_controls"],
                        **({} if c.get("doses_calibrated") else {"doses_calibrated": False})} for c in r["layers"]],
            **({"layers_not_ranked_yet": [int(l) + 1 for l in r["not_read"]]} if r.get("not_read") else {}),
            "results": [{"neuron": cite(x["layer"], x["n"]), "matched": x["matched"], "score": x["score"],
                         "above_controls": x["above"], "words": x["all_words"], "q": x["q"], "rank_in_its_layer": x["rank"],
                         **({"track": "push", "side": "output"} if nf_raw is not None else {}),
                         **({"mass_from_collapse_words": x["collapse_mass"]} if x.get("collapse_mass") else {}),
                         **({"name": x["name"]} if x.get("name") else {})} for x in r["results"]],
        }
        if nf_raw is not None:
            out_sc["tracks_searched"] = ["push", "natural_firing_4c"]
            out_sc["track_note"] = (
                "`results` holds Output-Side Push matches (L30–L59 / page layers 31–60: words written when pushed); "
                "`natural_firing` holds Input-Side Natural-Firing matches (L0–L29 / page layers 1–30: input contexts that "
                "make the neuron fire on corpus text). Never conflate input-side firing with output-side push."
            )
            out_sc["natural_firing"] = _slim_nf_search(nf_raw)
        return out_sc
    if name == "top_units":
        _need(a, "layer")
        us = [u for u in await api.get("/api/atlas/census/units", layer=a["layer"]) if u["kind"] == "neuron"]
        if not us:
            if 0 <= int(a["layer"]) < 30:
                nf_u = await api.get(
                    "/api/atlas/census/natural_firing/units",
                    layer=a["layer"],
                    q=a.get("query", ""),
                    regex="true" if a.get("regex") else "false",
                    filter=a.get("filter", "all"),
                    face=a.get("face", "both"),
                    offset=int(a.get("offset", 0)),
                    limit=int(a.get("limit", 30)),
                )
                if nf_u.get("available"):
                    s = nf_u.get("summary") or {}
                    return {
                        **({"stale": nf_u["stale"]} if nf_u.get("stale") else {}),
                        "track": "natural_firing_4c",
                        "side": "input",
                        "layer": int(a["layer"]) + 1,
                        "note": "Input-Side Natural-Firing census (L0–L29 / page layers 1–30): describes what input context makes each neuron fire on corpus text, NOT an output-side push effect.",
                        "total": nf_u.get("total", 0),
                        "matched": nf_u.get("matched", 0),
                        "has_more": bool(nf_u.get("has_more")),
                        "yield_whole": s.get("yield_whole") or {},
                        "judge_whole": s.get("judge_whole") or {},
                        "causality_audit": s.get("causality_audit") or {},
                        "causality_cond_whole_q05": s.get("causality_cond_whole_q05") or {},
                        "ranked": [_slim_nf_row(x) for x in nf_u.get("rows") or []],
                    }
            return {"ranked": [], "note": "this layer has no census"}
        card = await api.get("/api/atlas/census/card", layer=a["layer"])
        us.sort(key=lambda u: -u["z"])
        return {**({"stale": card["stale"]} if card.get("stale") else {}),
                "null": card.get("null"), "design": card.get("design"), "doses_from": card.get("doses_from"),
                "doses": card.get("doses"), "reading": card.get("reading"), "doses_calibrated": card.get("doses_calibrated") is True,
                "push_unit_from": card.get("p50_source"), "lead_says": card.get("lead_says"),
                **({"words_left_out": card["collapse"]["rule"]} if card.get("collapse") else {}),
                "dose_unit": card.get("dose_unit", "stream"), **({"stage": card["stage"]} if card.get("stage") else {}),
                **({"writer_floor": card["writer_floor"]["says"]} if card.get("writer_floor") else {}),
                "ranked": [{"neuron": cite(a["layer"], u["n"]), "mass": u["z"], "null_pct": u["null_pct"], "q": u.get("q"), "words": u["words"],
                            **({"mass_from_collapse_words": u["collapse_mass"]} if u.get("collapse_mass") else {}),
                            **({"name": u["name"]} if u.get("name") else {})} for u in us[: int(a.get("limit", 30))]]}
    if name in ("set_name", "write_note"):
        # a proposal, never the notes themselves: it waits on the page for the person to keep or discard
        _need(a, "layer", "n")
        body: Dict[str, Any] = {"kind": "neuron", "layer": a["layer"], "index": a["n"], "chat": chat}
        if name == "set_name":
            _need(a, "name")
            body["name"] = str(a["name"])
        else:
            _need(a, "note")
            body["note"] = str(a["note"])
        r = await api.post("/api/atlas/proposals", body)
        p, kept = r.get("proposal") or {}, r.get("kept") or {}
        await api.post("/api/atlas/scientist/ui", {"chat": chat, "action": "propose", "layer": a["layer"], "n": a["n"],
                                                   **{k: p[k] for k in ("name", "note") if k in body and k in p}})
        return {"ok": True, "proposed": True, "neuron": cite(a["layer"], a["n"]),
                **{k: p[k] for k in ("name", "note") if k in body and k in p},
                "kept_name": kept.get("name") or None, "kept_note": kept.get("note") or None,
                "status": "a proposal, waiting on the atlas page for the person to keep or discard; until they keep it, "
                              "the atlas and later chats read the name and note kept before (kept_name, kept_note)"}
    if name == "names":
        notes = await api.get("/api/atlas/notes")
        out_n = {cite(*map(int, k.split(":"))): e["name"] for k, e in notes.get("neurons", {}).items() if e.get("name")}
        out_h = {cite_head(*map(int, k.split(":"))): e["name"] for k, e in notes.get("heads", {}).items() if e.get("name")}
        by_sci = [cite(*map(int, k.split(":"))) for k, e in notes.get("neurons", {}).items() if e.get("name") and e.get("name_by") == "scientist"]
        by_sci += [cite_head(*map(int, k.split(":"))) for k, e in notes.get("heads", {}).items() if e.get("name") and e.get("name_by") == "scientist"]
        return {"neurons": out_n, "heads": out_h, "named_by_a_scientist": by_sci, "awaiting_the_person": await _waiting(api)}
    if name == "steer":
        if not a.get("prompts"):
            _need(a, "prompt")
        if not a.get("neurons") and not a.get("candidates"):
            _need(a, "layer", "n")
        body = {k: a[k] for k in ("layer", "n", "neurons", "candidates", "both", "prompt", "prompts", "dose", "mode", "max_new", "samples",
                                  "spare_bos") if a.get(k) is not None}
        sampler = {k: a[k] for k in ("temperature", "top_k", "top_p", "presence_penalty", "seed") if a.get(k) is not None}
        if sampler:
            body["sampler"] = sampler
        r = await api.post("/api/atlas/steer", body)
        if "runs" in r:  # several prompts under the same pushes
            return {"pushed": [_cite_push(p) for p in r["pushed"]], "runs": r["runs"], "sampling": r.get("sampling")}
        if "candidates" in r:  # several sets of pushes on one prompt
            return {"prompt": r["prompt"], "baseline": r["baseline"],
                    "candidates": [{"label": c["label"], "pushed": [_cite_push(p) for p in c["pushed"]], "up": c["up"],
                                    **({"down": c["down"]} if "down" in c else {})} for c in r["candidates"]],
                    "sampling": r.get("sampling")}
        return {"prompt": r["prompt"], "pushed": [_cite_push(p) for p in r["pushed"]], "up": r["up"], "baseline": r["baseline"], "down": r["down"],
                "sampling": r.get("sampling")}
    if name == "export_control_vector":
        _need(a, "neurons")
        r = await api.post("/api/atlas/control_vector", {"neurons": a["neurons"], **({"name": a["name"]} if a.get("name") else {})})
        # the file first: the page finds it there, to offer the download under the call
        return {"file": r["file"], "path": r["path"], "bytes": r["bytes"],
                "entries": [{"neuron": cite(e["layer"], e["n"]), "dose": e["dose"], "p50": e["p50"]} for e in r["entries"]],
                "directions": [{"tensor": d["tensor"], "page_layer": d["layer"] + 1, "length": d["length"], "of_p50": d["of_p50"]}
                               for d in r["directions"]],
                "tensors_count": "llama.cpp counts layers from 0: direction.<k> is page layer k + 1",
                "unit_source": r.get("unit_source"),
                **({"vault_edits_in_force": [cite(e["layer"], e["n"]) for e in r["vault_edits_in_force"]]} if r.get("vault_edits_in_force") else {}),
                "load_with": r["load_with"], "says": r["says"]}
    if name == "activations":
        _need(a, "layer", "n", "text")
        body = {k: a[k] for k in ("layer", "n", "text", "chat", "neurons", "heads", "spare_bos") if a.get(k) is not None}
        r = await api.post("/api/atlas/reads", body)
        units = [[u["text"], round(u["act"], 3)] for u in r["units"]]
        return {"tokens": units, "strongest": sorted(units, key=lambda u: -abs(u[1]))[:10], "act_range": r.get("act_range"),
                "pushed": [_cite_push(p) for p in r.get("pushed", [])]}
    if name == "compare":
        _need(a, "neurons", "texts")
        r = await api.post("/api/atlas/compare", {k: a[k] for k in ("neurons", "texts", "chat") if a.get(k) is not None})
        return {"texts": r["texts"], "scale_source": (r.get("scale_source") or {}).get("corpus"),
                **({"scale_stale": r["scale_source"]["stale"]} if (r.get("scale_source") or {}).get("stale") else {}),
                "neurons": [{"neuron": cite(x["layer"], x["n"]), "act_range": x["act_range"], "by_text": x["by_text"]} for x in r["neurons"]]}
    if name == "logprobs":
        _need(a, "text")
        r = await api.post("/api/atlas/logprobs", {k: a[k] for k in ("text", "chat", "prefix", "k", "targets", "neurons", "heads", "spare_bos")
                                                   if a.get(k) is not None})
        if "pushed" in r:
            r["pushed"] = [_cite_push(p) for p in r["pushed"]]
        return r
    if name == "direct_logit_attribution":
        _need(a, "prompt")
        body = {
            k: a[k]
            for k in ("prompt", "target_word", "foil_word", "chat", "system", "assistant_prefix", "thinking", "top_neurons")
            if a.get(k) is not None
        }
        r = await api.post("/api/instrument/dla", body)

        def _fmt_dla_neuron(x: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "neuron": cite(x["layer"], x["n"]),
                "layer": int(x["layer"]) + 1,
                "n": int(x["n"]),
                "face": x["face"],
                "act": x["act"],
                "logit_delta": x["logit_delta"],
                **({"name": x["name"]} if x.get("name") else {}),
                **({"label": x["label"]} if x.get("label") else {}),
            }

        layers = [
            {
                "layer": int(lay["layer"]) + 1,
                "is_global": lay["is_global"],
                "attn_delta": lay["attn_delta"],
                "ffn_delta": lay["ffn_delta"],
                "total_delta": lay["total_delta"],
                "cum_margin": lay["cum_margin"],
            }
            for lay in r.get("layers", [])
        ]
        return {
            "lens_free": bool(r.get("lens_free", True)),
            "prompt": r["prompt"],
            "read_token": r.get("read_token"),
            "n_tokens": r.get("n_tokens"),
            "n_layers": r.get("n_layers"),
            "target": r["target"],
            "foil": r["foil"],
            "final_logit_gap": r["final_logit_gap"],
            "raw_logit_gap": r["raw_logit_gap"],
            "target_prob": r["target_prob"],
            "foil_prob": r["foil_prob"],
            "attn_total": r["attn_total"],
            "ffn_total": r["ffn_total"],
            "embed_contrib": r["embed_contrib"],
            "reconstruction_error": r.get("reconstruction_error"),
            "summary": r["summary"],
            "layers": layers,
            "top_pro_target": [_fmt_dla_neuron(x) for x in r.get("top_pro_target", [])],
            "top_pro_foil": [_fmt_dla_neuron(x) for x in r.get("top_pro_foil", [])],
        }
    if name == "top_firing":
        _need(a, "text")
        r = await api.post("/api/atlas/fires", {k: a[k] for k in ("text", "token", "at", "limit", "layers", "chat") if a.get(k) is not None})
        return {"tokens": r["tokens"], "at": r["at"], "note": r["note"],
                **({"scale_stale": r["scale_source"]["stale"]} if (r.get("scale_source") or {}).get("stale") else {}),
                "neurons": [{"neuron": cite(x["layer"], x["n"]), "face": x["face"], "score": x["score"], "act": x["act"], "token": x["token"],
                             **face_words(x.get("words"), 6)} for x in r["results"]]}
    if name == "steer_lens":
        _need(a, "layer", "n")
        r = await api.post(f"/api/atlas/neuron/steer_lens?layer={int(a['layer'])}&n={int(a['n'])}", {})
        return {"neuron": cite(a["layer"], a["n"]), **{k: r[k] for k in ("up", "down", "kl_up", "kl_down", "dose")},
                **{k: r[k] for k in ("dose_from", "dose_rule", "dose_note") if r.get(k) is not None},
                **({"scale_stale": r["scale_source"]["stale"]} if (r.get("scale_source") or {}).get("stale") else {}), **steer_said(r)}
    if name == "test_by_writing":
        _need(a, "layer", "n")
        behind = {"behind": int(a["behind"]), "drop": int(a.get("drop", 8))} if a.get("behind") is not None else {}
        if behind and not a.get("fire"):  # where the passage is cut, before anything is written to it
            r = await api.get("/api/atlas/neuron/written_test/lead", layer=a["layer"], n=a["n"], face=a.get("face", "+"),
                              window=behind["behind"], drop=behind["drop"])
            return {"neuron": cite(a["layer"], a["n"]), "face": r["face"],
                    **{k: r[k] for k in ("window", "drop", "kept_tail", "dropped", "in_window")},
                    **({"stale": r["stale"]} if r.get("stale") else {}),
                    "next": "call again with pattern, fire (endings to the pattern) and quiet (near-miss endings), the same behind and drop"}
        _need(a, "pattern", "fire")
        r = await api.post("/api/atlas/neuron/written_test", {
            "layer": a["layer"], "n": a["n"], "face": a.get("face", "+"), "pattern": a["pattern"], "fire": a["fire"],
            "quiet": a.get("quiet") or [], "chat": bool(a.get("chat", False)), "by": "scientist", **behind})
        return {"neuron": cite(a["layer"], a["n"]), "face": r["face"], "said": r["said"],
                **{k: r[k] for k in ("fire", "fired", "beat_corpus", "strongest", "quiet", "quiet_fired", "quiet_strongest", "apart",
                                     "fires_at", "rel_to")}, **({"stale": r["stale"]} if r.get("stale") else {}),
                **({"own": r["own"]} if r.get("own") else {}), **({"behind": r["behind"]} if r.get("behind") else {}),
                "texts": r["texts"], "kept": "on the face, with the pattern"}
    if name == "blind_test":
        _need(a, "layer", "n", "pattern")
        start = await api.post("/api/atlas/neuron/blind_test/start", {
            "layer": a["layer"], "n": a["n"], "face": a.get("face", "+"), "pattern": a["pattern"], "pairs": int(a.get("pairs", 10)),
            "quiet": a.get("quiet", "near"), "before": int(a.get("before", 60))})
        slim = lambda r: blind_card(cite(a["layer"], a["n"]), r)  # noqa: E731
        if a.get("profile"):
            return slim(await api.post("/api/atlas/neuron/blind_test/judge", {"test": start["test"], "profile": a["profile"], "by": "scientist"}))
        try:  # an endpoint chat's own model, in a fresh conversation
            return slim(await api.post("/api/atlas/neuron/blind_test/judge", {"test": start["test"], "chat": chat, "by": "scientist"}))
        except ToolError as exc:
            if "Name the endpoint" not in str(exc):
                raise
        return {"neuron": cite(a["layer"], a["n"]), "face": start["face"], "test": start["test"], "pairs": start["pairs"],
                "kept_back": start["kept_back"], **({"stale": start["stale"]} if start.get("stale") else {}),
                "note": "No endpoint is here to read blind, so the pairs are yours: answer with blind_test_answer (test, picks), "
                        "from the pattern alone. The result will say the reader was you, who have seen this face's other passages."}
    if name == "blind_test_answer":
        _need(a, "test", "picks")
        r = await api.post("/api/atlas/neuron/blind_test/answer", {
            "test": a["test"], "picks": a["picks"], "by": "scientist",
            "judge": "the scientist itself, which wrote the pattern and has seen the face's other passages"})
        return blind_card(cite(r["layer"], r["n"]), r)
    if name == "causal_check":
        _need(a, "layer", "n", "prompt")
        body = {"layer": a["layer"], "neuron_idx": a["n"], "polarity": -1.0 if a.get("face") == "-" else 1.0, "contexts": "given",
                "prompt": a["prompt"], "chat": bool(a.get("chat", False)), "k": float(a.get("k", 10))}
        return to_page(await api.post("/api/scientist/causal_check", body))
    if name == "attention":
        _need(a, "layer", "head", "text")
        r = await api.post("/api/atlas/attention", {k: a[k] for k in ("layer", "head", "text", "token", "at", "chat") if a.get(k) is not None})
        return to_page({"head": cite_head(a["layer"], a["head"]), **{k: v for k, v in r.items() if k not in ("layer", "head")}})
    if name == "attn_drive":
        _need(a, "layer", "n", "text")
        r = await api.post("/api/atlas/attn_drive", {k: a[k] for k in ("layer", "n", "text", "token", "at", "chat", "top") if a.get(k) is not None})
        heads = [{"head": cite_head(h["layer"], h["head"]), **{k: v for k, v in h.items() if k not in ("layer", "head")}} for h in r["heads"]]
        mlps = [{"block": f"L{m['layer'] + 1} feed-forward", "contribution": m["contribution"], "neurons_sum": m.get("neurons_sum")} for m in r["mlps"]]
        writers = [{"neuron": cite(x["layer"], x["n"]), "act": x["act"], "face": x["face"], "contribution": x["contribution"], "share": x["share"],
                    **face_words(x.get("words"), 5), **({"name": x["name"], "name_by": x.get("name_by")} if x.get("name") else {})}
                   for x in r.get("neurons", [])]
        rest = {k: v for k, v in r.items() if k not in ("layer", "n", "heads", "mlps", "neurons")}
        return {"neuron": cite(a["layer"], a["n"]), **rest, "heads": heads, "blocks": mlps, "neurons": writers}
    if name == "head":
        _need(a, "layer", "head")
        r = await api.get("/api/atlas/head", layer=a["layer"], head=a["head"])

        def role(key: str) -> Dict[str, Any]:
            pooled = r.get(f"{key}_pooled") or {}
            return {"neurons": [{"neuron": cite(c["layer"], c["n"]), "z": c["z"], **face_words(c.get("words"), 5)} for c in r[key][:12]],
                    "words": [f"{t['tok']} ({t['n']})" for t in pooled.get("tokens", [])[:16]], "pooled": pooled.get("src")}

        out = {"head": cite_head(a["layer"], a["head"]), "kind": r["kind"], "kv_head": r["kv_head"],
               "values_from_keys": r["values_from_keys"], "q": role("q"), "k": role("k"), "v": role("v"), "o": role("o")}
        try:
            p = await api.get("/api/atlas/head/profile", layer=a["layer"], head=a["head"])
            if "dist" in p:
                out["profile"] = {"dist": dict(zip(p["dist_names"], p["dist"])), "src": p["src"],
                                  "pairs": [{"query": x["qt"], "source": x["kt"], "weight": x["w"], "text": x["text"][:160]} for x in p["pairs"]]}
        except ToolError:
            pass
        return out
    if name == "neuron_heads":
        _need(a, "layer", "n")
        r = await api.get("/api/atlas/neuron/heads", layer=a["layer"], n=a["n"])
        return {role: [{"head": cite_head(x["layer"], x["heads"][0]) + (f"-{x['heads'][-1]}" if len(x["heads"]) > 1 else ""), "z": x["z"]}
                       for x in rows] for role, rows in r["roles"].items()}
    if name == "level_status":
        return await api.get("/api/level/status")
    if name == "level_briefs":
        return await api.get("/api/level/briefs")
    if name in ("level_estimate", "level_compare"):
        _need(a, "layer", "neurons")
        if name == "level_compare":
            _need(a, "question")
        if not isinstance(a["neurons"], list) or not a["neurons"]:
            raise ToolError("Provide a non-empty list of integer neuron indices in `neurons`.")
        keys = ("op", "linear", "layer", "neurons", "factor", "dose", "question", "answer", "system",
                "controls_family", "controls_count", "controls_seed", "match_tolerance", "max_new",
                "thinking", "sampled", "temperature", "top_p", "top_k", "sampler_seed", "include_paired",
                "toward_word", "away_word", "odds_at", "name")
        body: Dict[str, Any] = {k: a[k] for k in keys if a.get(k) is not None}
        if name == "level_estimate":
            if not isinstance(body.get("question"), str) or not body["question"].strip():
                body["question"] = "Write a short reply."
            if body.get("include_paired", True) and not (isinstance(body.get("answer"), str) and body["answer"].strip()):
                body["answer"] = "OK."
            r = await api.post("/api/level/estimate", body)
            return {
                **to_page(r),
                "edit": {
                    "layer": int(a["layer"]) + 1,
                    "page_layer": int(a["layer"]) + 1,
                    "neurons": [int(n) for n in a["neurons"]],
                    "cited": [cite(a["layer"], n) for n in a["neurons"]],
                    "op": body.get("op", "silence"),
                    "linear": body.get("linear", "down_proj"),
                    "factor": body.get("factor", 0.0),
                    "dose": body.get("dose", 1.0),
                },
            }
        r = await api.post("/api/level/compare", body)
        out = to_page(r)
        if isinstance(out.get("edit"), dict):
            n_list = out["edit"].get("neurons") or [int(n) for n in a["neurons"]]
            out["edit"]["cited"] = [cite(a["layer"], n) for n in n_list]
            out["edit"]["tensors_count"] = "PyTorch tensor names (`layers.<k>`) count from 0: layers.<k> is page layer k + 1"
        return out
    if name == "level_book":
        book = str(a.get("book") or "live")
        redacted = bool(a.get("redacted", False))
        if a.get("seq") is not None:
            seq = int(a["seq"])
            r = await api.get(f"/api/level/book/{seq}", book=book, redacted="true" if redacted else "false")
            out_b: Dict[str, Any] = {
                "book": r.get("book"),
                "recorded": r.get("recorded"),
                "verify": r.get("verify"),
                "card": to_page(r.get("card")),
            }
            entry_body = (r.get("entry") or {}).get("body") if isinstance(r.get("entry"), dict) else None
            if isinstance(entry_body, dict) and entry_body.get("plan") is not None:
                out_b["plan"] = to_page(entry_body["plan"])
            return out_b
        tail = max(1, min(200, int(a.get("tail", 15))))
        r = await api.get("/api/level/book", book=book, tail=tail, redacted="true" if redacted else "false")
        return to_page(r)
    # the person's screen
    action = UI_TOOLS[name]
    if name in ("select_neuron",):
        _need(a, "layer", "n")
    if name == "select_head":
        _need(a, "layer", "head")
    if name == "camera":
        _need(a, "mode")
        if a["mode"] in ("layer", "neuron"):
            _need(a, "layer")
        if a["mode"] == "neuron":
            _need(a, "n")
    if name == "highlight_neurons":
        _need(a, "neurons")
    if name == "annotate_neurons":
        _need(a, "items")
    if name in ("show_text",):
        _need(a, "text")
    if name == "show_search":
        _need(a, "query")
    if name == "open_tab":
        _need(a, "tab")
    r = await api.post("/api/atlas/scientist/ui", {"chat": chat, "action": action, **a})
    return {"ok": bool(r.get("ok")), "note": r.get("note") or r.get("error")}


def _cite_push(p: Dict[str, Any]) -> Dict[str, Any]:
    if "head" in p:
        return {"head": f"L{p['layer'] + 1} " + ("all heads" if p["head"] == "all" else f"h{p['head']}"), "scale": p.get("scale")}
    return {"neuron": f"L{p['layer'] + 1} " + ("feed-forward (all)" if p.get("n") is None else f"N{p['n']}"), "mode": p.get("mode"), "dose": p.get("dose"),
            **({"stale": p["stale"]} if p.get("stale") else {})}


def as_text(result: Any, cut: Optional[int] = None) -> str:
    """A tool's reply as the text the model reads (JSON), cut to `cut` characters with a note saying so."""
    text = json.dumps(result, ensure_ascii=False)
    if cut is not None and len(text) > cut:
        text = text[:cut] + f" … (cut: {len(text) - cut} more characters; ask for less, with limit or max_chars)"
    return text
