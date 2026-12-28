/**
 * The atlas's routes as the page reads them (backend/atlas.py, backend/scientist_chat.py; ARCHITECTURE.md §4.7-4.8).
 * Layers count from 0 in every field here, as the server sends them; the page shows layer + 1 (`pageLayer`).
 */

export class AtlasError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

async function detailOf(r: Response): Promise<string> {
  const text = await r.text();
  try {
    const d = JSON.parse(text)?.detail;
    if (typeof d === "string") return d;
    if (d) return JSON.stringify(d);
  } catch {
    // not JSON: say what came back
  }
  return text.slice(0, 200) || `HTTP ${r.status}`;
}

const qs = (q?: Record<string, unknown>) => {
  if (!q) return "";
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(q)) if (v !== undefined && v !== null && v !== "") p.set(k, String(v));
  const s = p.toString();
  return s ? `?${s}` : "";
};

export async function get<T>(path: string, q?: Record<string, unknown>, signal?: AbortSignal): Promise<T> {
  let r: Response;
  try {
    r = await fetch(`${path}${qs(q)}`, { signal });
  } catch (e) {
    if ((e as Error)?.name === "AbortError") throw e;
    throw new AtlasError("The server is not answering.", 0);
  }
  if (!r.ok) throw new AtlasError(await detailOf(r), r.status);
  return (await r.json()) as T;
}

export async function post<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  let r: Response;
  try {
    r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body ?? {}), signal });
  } catch (e) {
    if ((e as Error)?.name === "AbortError") throw e;
    throw new AtlasError("The server is not answering.", 0);
  }
  if (!r.ok) throw new AtlasError(await detailOf(r), r.status);
  return (await r.json()) as T;
}

/** A binary reply (the web's int16 rows) with its headers. */
export async function getBinary(path: string, q?: Record<string, unknown>): Promise<{ data: ArrayBuffer; headers: Headers }> {
  const r = await fetch(`${path}${qs(q)}`);
  if (!r.ok) throw new AtlasError(await detailOf(r), r.status);
  return { data: await r.arrayBuffer(), headers: r.headers };
}

/** Lines of a streamed reply as they come: server-sent events ("data: {...}") or NDJSON. */
export async function* streamLines(r: Response, sse: boolean): AsyncGenerator<unknown> {
  const reader = r.body!.getReader();
  const dec = new TextDecoder();
  let buf = "";
  const sep = sse ? "\n\n" : "\n";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i: number;
    while ((i = buf.indexOf(sep)) >= 0) {
      const chunk = buf.slice(0, i);
      buf = buf.slice(i + sep.length);
      if (sse) {
        for (const line of chunk.split("\n")) if (line.startsWith("data: ")) yield JSON.parse(line.slice(6));
      } else if (chunk.trim()) yield JSON.parse(chunk);
    }
  }
}

export const pageLayer = (l: number) => l + 1;
export const cite = (l: number, n: number) => `L${l + 1} N${n}`;
export const citeHead = (l: number, h: number) => `L${l + 1} h${h}`;
/** A list of layers (counted from 0) said as the pages count them, its unbroken runs joined: "40–52", "39 and 53". */
export function layersSaid(layers: number[]): string {
  const runs: [number, number][] = [];
  for (const l of [...new Set(layers)].sort((a, b) => a - b).map(pageLayer)) {
    const last = runs[runs.length - 1];
    if (last && l === last[1] + 1) last[1] = l;
    else runs.push([l, l]);
  }
  const said = runs.map(([a, b]) => (a === b ? `${a}` : `${a}–${b}`));
  return said.length < 2 ? (said[0] ?? "") : `${said.slice(0, -1).join(", ")} and ${said[said.length - 1]}`;
}

/* ------------------------------------------------------------------------------------------------------ replies */

export interface LayerShape {
  kind: "sliding" | "full";
  n_heads: number;
  n_kv: number;
  head_dim: number;
  values_from_keys: boolean;
  window: number | null;
}
export interface IndexStatus {
  built: boolean;
  file?: string;
  refused?: string;
  built_at?: string;
  corpus?: string;
  method?: string;
  [k: string]: unknown;
}
export interface ScaleSource {
  kind: "index" | "study_texts";
  corpus: string;
  tokens: number;
  built_at?: string;
  /** set while a vault edit is in force: the stats index was read before it (backend/atlas.py STATS_STALE) */
  stale?: string;
}
export interface NfArchEntry {
  track: "natural_firing_4c";
  side: "input";
  emp_q05: number;
  margin_fdp05: number;
  named_union: number;
  regime?: string | null;
  causal_mode?: string | null;
}

export interface Arch {
  model: string;
  stand_in: boolean;
  n_layers: number;
  d_model: number;
  d_ff: number;
  vocab_size: number;
  layers: LayerShape[];
  layer_scalars: number[];
  indexes: Record<string, IndexStatus | string>;
  census: Record<string, string>;
  /** layers whose only census is not read, and why (a run taken before the controls were shaped as neurons' writes) */
  census_refused?: Record<string, string>;
  /** validated lower-layer Input-Side Natural-Firing census (L0-L29, natural_firing_4c) */
  natural_firing_census?: Record<string, NfArchEntry>;
  /** exploratory supplementary readings (push on set text L55-L59, corpus firing L0-L29); never counts layers taken */
  supplementary_census?: SupplementaryCensus;
  supplementary_refused?: Record<string, string>;
  push: {
    modes: string[];
    units: Record<string, string>;
    scale_source: ScaleSource | null;
    /** how the voices may be written (backend/sampler_request.py): each field and what it takes, greedy by default, the
     * draw the three voices share, how many samples a whole-text steer writes, and the knobs not offered */
    sampler?: { fields: Record<string, string>; default: string; draw: string; samples: string; not_offered: string[] };
  };
  limits: { text: number; run: number; heads: number; push_new: number };
  label_gate: Record<string, unknown>;
  lens: Record<string, unknown> | null;
}

/** One face's words from the indexes: through the lens and by the naked eye (with the gate's check), the steer lens. */
export interface FaceWords {
  lens: string[] | null;
  eye: string[] | null;
  check: unknown;
  steer: string[] | null;
  stale?: string;
}
/** A weight link, read from rest (backend/atlas_ops.py LINK_MODEL): `gate` is the writer's face that opens the reader's
 * gate, `sign` the reader's face it then pushes toward; `w` its strength as it reaches the reader (Gemma's layer
 * scalars and the norms counted) over the neuron's strongest; `z` how unusual it is within its pair of layers. Read
 * with `model=use` it also carries `use_sign` (LINK_MODEL_USE): per face of the reader, the face it is pushed toward
 * when the writer fires on its `gate` face, at the reader's operating point on that face (null without one): where it
 * fires hardest on that face (its strongest stored passages), not where it sits at an ordinary word-piece. */
export interface Link {
  layer: number;
  n: number;
  z: number;
  w?: number;
  sign: number;
  gate?: number;
  face?: "+" | "-";
  words?: FaceWords;
  census?: string[];
  name?: string;
  use_sign?: Record<"+" | "-", number | null> | null;
}
export interface Wiring {
  layer: number;
  n: number;
  source: "index" | "live";
  down: Link[];
  up: Link[];
  note: string;
  /** set while a vault edit is in force and the links were read live: they were weighed across layers by norm scales
   * read before it (backend/atlas.py STATS_STALE) */
  scale_stale?: string;
  /** set while a vault edit is in force and a link carries census words: the census was taken before it (CENSUS_STALE) */
  census_stale?: string;
  /** with model=use: whether the readers' operating points could be read (`why` when not), and from which passages */
  model?: "use";
  use?: { ready: boolean; why?: string; note: string; stale?: string; operating_points?: { corpus: string | null; tokens: number | null } };
}
/** One earlier neuron's share of a drive: its direct write into the neuron's layer, on the face it fired on. */
export interface DriveNeuron {
  layer: number;
  n: number;
  act: number;
  face: "+" | "-";
  contribution: number;
  share: number | null;
  words: FaceWords;
  name: string;
  name_by?: "reader" | "scientist" | null;
}
/** POST /attn_drive: what drives a neuron at one word-piece, its activation linearised where it reads the stream and
 * split over every head, every earlier feed-forward block (and each block over its neurons) and the embedding. */
export interface Drive {
  layer: number;
  n: number;
  read: "ids" | "text";
  token: string;
  index: number;
  read_pos: number;
  act: number;
  linearised_total: number;
  attention_sum: number;
  mlp_sum: number;
  embedding: number;
  rest: number;
  heads: { layer: number; head: number; contribution: number; share: number | null; from?: [string, number][] }[];
  mlps: { layer: number; contribution: number; neurons_sum?: number }[];
  neurons?: DriveNeuron[];
  note: string;
  neurons_note?: string;
}
export interface Hover {
  layer: number;
  n: number;
  faces: Record<"+" | "-", FaceWords>;
  links: { down: Link[]; up: Link[] } | null;
  name: string;
  regime?: HoverRegime;
  natural_firing?: NfHoverSummary;
  ready: boolean;
}
export interface ActRange {
  act_max: number;
  act_min: number;
  over_tokens: number;
  source: string;
  regimes?: Record<"pp" | "nn" | "pn" | "np", number>;
  /** set while a vault edit is in force at an earlier layer: the range was read before it (backend/atlas.py STATS_STALE) */
  stale?: string;
}
/** What the steer lens's own check found at a layer (backend/steer_check.py): how the lens fares beside the layer's
 * census, and how many of a neuron's word-pieces the layer shares. Layers count from 0 here, as the API does. */
export interface SteerCheck {
  standing: "agrees" | "weak" | "unchecked";
  /** of a neuron's `of` word-pieces at this layer, how many are listed by 2 in 100 of its neurons or more, on average */
  shared?: number;
  of?: number;
  /** the share of the neurons that stand above 95 in 100 controls with a steer-lens word among their census words */
  matched?: number;
  /** the same with the neurons shuffled among themselves */
  shuffled?: number;
  neurons?: number;
  /** for a layer with no census: the nearest layer that was checked and what was found there; that finding is the
   * other layer's, and the page takes no layer's standing from it */
  nearest?: { layer: number; matched: number; standing: "agrees" | "weak" };
  census?: { kind?: "whole" | "trial"; design?: string };
}

/** The check in a sentence for a page, and whether it is a caution (red): the lens is a weak guide at this layer, or
 * was not checked there. */
export function steerCheckSaid(c: SteerCheck): { text: string; caution: boolean } {
  const pct = (x: number | undefined) => `${Math.round(100 * (x ?? 0))} in 100`;
  if (c.standing === "unchecked")
    return {
      text:
        "The steer lens was not checked at this layer: no census here checks it, so these words rest on its dose rule alone. " +
        "What a checked layer nearby found is that layer’s, not this one’s.",
      caution: true,
    };
  const beside = `Set beside this layer’s census${c.census?.kind === "trial" ? " trial" : ""}, the steer lens shares a word with `;
  const tail = ` of the neurons that stand out there (${pct(c.shuffled)} with the neurons shuffled)`;
  if (c.standing === "agrees") return { text: `${beside}${pct(c.matched)}${tail}.`, caution: false };
  return {
    text: `${beside}only ${pct(c.matched)}${tail}. At this layer it is a weak guide to a neuron: weigh its census words above these.`,
    caution: true,
  };
}

export interface SteerLens {
  source: "index" | "live";
  up: string[];
  down: string[];
  kl_up: number;
  kl_down: number;
  /** the push, in the stream's median length at the neuron's layer */
  dose: number;
  /** how that dose was chosen, in words; and where it comes from: the built lens's own dose for the layer, the pilot's
   * for a neuron read live, or the reference's 0.8 at every layer, which is not sized to the layer */
  dose_rule?: string;
  dose_from?: "index" | "pilot" | "reference";
  dose_note?: string;
  /** for each word of each sign, the share of the layer's neurons that list it too where that is 2 in 100 or more (the
   * word is then the layer's as much as this neuron's), else null; given when the steer-lens index is built */
  common?: { up: (number | null)[]; down: (number | null)[] };
  check?: SteerCheck;
}
/** A face's pattern put to the test (backend/pattern_tests.py), as it was kept: by writing texts meant to fire it and
 * near misses, or by a blind reader picking its kept-back passages. It carries the pattern it tested, word for word. */
export interface PatternTest {
  kind: "written" | "blind";
  pattern: string;
  by: "reader" | "scientist";
  at: string;
  said: string;
  /** set when the test was run with a vault edit in force at an earlier layer: the extreme it is set against was read
   * before the edit (backend/atlas.py STATS_STALE) */
  stale?: string;
  /** written: texts meant to fire the face, how many reached half its extreme, how many beat the corpus's strongest */
  fire?: number;
  fired?: number;
  beat_corpus?: number;
  /** the strongest text's peak, as a share of the face's extreme in the corpus */
  strongest?: number | null;
  quiet?: number;
  quiet_fired?: number;
  apart?: number | null;
  texts?: Record<"fire" | "quiet", { text: string; rel: number; at: string }[]>;
  /** written: the face's own strongest passages read with only `before` word-pieces before the peak; `holds` false
   *  means most no longer fire, so no short text can fire the face */
  own?: { passages: { in_window: number; alone: number; window?: number }[]; hold: number; of: number; before: number; holds: boolean };
  /** written behind one of the face's own passages: its text held up to `drop` word-pieces before and including the
   *  peak, each text read as its ending; `own_ending` is the passage's own, read the same way */
  behind?: { window: number; at: number; drop: number; kept: number; kept_tail?: string; own_ending: { text: string; rel: number } };
  /** blind: pairs shown, pairs picked rightly, how many are right by chance, the chance of doing as well by guessing */
  pairs?: number;
  right?: number;
  by_chance?: number;
  p?: number;
  judge?: string;
  /** blind: where the quiet passages came from; with "near", the pairs whose quiet passage is a near miss (the same
   *  word-piece in the same phrase, the face quiet), and how often the face fired at the other such places tried */
  control?: "near" | "anywhere";
  before?: number;
  near_pairs?: { pairs: number; right: number; p: number };
  by_match?: Record<string, { pairs: number; right: number }>;
  places?: Record<string, { found: number; tried: number; fired: number; quiet: number }>;
  /** blind: the pairs whose firing passage reaches `fires_at` of the face's extreme */
  strong_pairs?: { pairs: number; right: number; fires_at: number };
}
export interface TestsReply {
  layer: number;
  n: number;
  tests: Record<"+" | "-", PatternTest[]>;
  file: string;
  warning?: string | null;
}

/** A kept test in a sentence for a page, and whether it went against the pattern (shown in red). */
export function patternTestSaid(t: PatternTest): { text: string; against: boolean } {
  if (t.kind === "written") {
    const fire = t.fire ?? 0;
    const fired = t.fired ?? 0;
    const quiet = t.quiet ?? 0;
    const stirred = t.quiet_fired ?? 0;
    const strongest = t.strongest != null ? `, the strongest at ${t.strongest.toFixed(2)} of its strongest in the corpus` : "";
    const misses = quiet ? ` ${stirred} of ${quiet} near misses did.` : " No near miss was tried.";
    if (t.behind) {
      const top = t.strongest != null ? `, the strongest at ${t.strongest.toFixed(2)} of its strongest in the corpus` : "";
      return {
        text: `Written behind one of its own passages, the last ${t.behind.drop} word-pieces swapped (its own ending reads ${t.behind.own_ending.rel.toFixed(2)}): ${fired} of ${fire} endings meant to fire it did${top}. ${stirred} of ${quiet} near-miss endings did.`,
        against: fired < fire || stirred > 0,
      };
    }
    const own = t.own && t.own.of > 0 && !t.own.holds
      ? ` Its own strongest passages do not fire it either when read alone (${t.own.hold} of ${t.own.of} do, with ${t.own.before} word-pieces before the peak): what fires it lies further back than a short text reaches, and the pattern does not say what. It can be tested behind one of its own passages.`
      : "";
    return {
      text: `Written to the pattern: ${fired} of ${fire} texts meant to fire it did${strongest}.${misses}${own}`,
      against: fired < fire || stirred > 0,
    };
  }
  const p = t.p ?? 1;
  const odds = p < 0.5 ? `; guessing does as well 1 time in ${Math.max(2, Math.round(1 / p)).toLocaleString()}` : "; no better than guessing";
  let near = "";
  if (t.control === "near" && t.near_pairs) {
    near = t.near_pairs.pairs
      ? ` ${t.near_pairs.pairs} of the quiet passages are near misses, the same word-piece where the neuron stays quiet, and ${t.near_pairs.right} of those pairs were picked rightly.`
      : " The corpus had no near miss to set against any of them, so every quiet passage is from anywhere.";
    const said: Record<string, string> = {
      phrase: "the same word-piece between the same two neighbours",
      before: "the same word-piece after the same one",
      after: "the same word-piece before the same one",
      word: "the same word-piece",
    };
    const lv = ["phrase", "before", "after", "word"].find((k) => (t.places?.[k]?.tried ?? 0) > 0);
    if (lv && t.places) near += ` Elsewhere in the corpus it fired at ${t.places[lv].fired} of ${t.places[lv].tried} places tried that have ${said[lv]}.`;
  } else if (t.control === "anywhere") {
    near = " Every quiet passage is from anywhere in the corpus, the easier test.";
  }
  if (t.strong_pairs && t.strong_pairs.pairs < (t.pairs ?? 0)) {
    near += ` In ${t.strong_pairs.pairs} of the pairs the firing passage reaches ${t.strong_pairs.fires_at} of the neuron’s extreme, and ${t.strong_pairs.right} of those were picked rightly.`;
  }
  return {
    text: `Read blind: ${t.right ?? 0} of ${t.pairs ?? 0} pairs picked rightly by ${t.judge ?? "a reader"} (${t.by_chance ?? 0} by chance${odds}).${near}`,
    against: p >= 0.05 || (t.control === "near" && !!t.near_pairs && t.near_pairs.pairs >= 4 && t.near_pairs.p >= 0.05),
  };
}

export interface LensFace {
  lens: string[];
  eye: string[];
  check: unknown;
}
export interface NeuronLens {
  layer: number;
  n: number;
  faces: Record<"+" | "-", LensFace>;
  gate_trigger: string[];
  steer: SteerLens | null;
  /** set when the steer-lens index was read before the vault edit in force on this neuron (it is not shown) */
  steer_stale?: string;
  act_range: ActRange | null;
  edited: boolean;
  /** the most the neuron can ever write to the stream leaving its layer; `rel` is that over the push's unit, so an add
   * push of dose d is d / rel times it */
  ceiling?: { write: number; p50: number | null; rel: number | null; source: string | null; stale?: string } | null;
  lens: Record<string, unknown> | null;
}
export interface HeadRole {
  layer: number;
  head: number;
  heads: number[];
  z: number;
}
export interface NeuronHeads {
  layer: number;
  n: number;
  roles: Record<"q" | "k" | "v" | "o", HeadRole[]>;
  z_by_layer: Record<string, (number | null)[]>;
}
export interface PooledWord {
  tok: string;
  n: number;
  w: number;
}
/** The web's words, the cone followed from rest: `down["+"]`, what the neurons it drives write when it fires on its +
 * face; `up["+"]`, what the neurons that push it toward its + face write (and so for "-"). */
export interface WebSummary {
  src: "steer" | "lens" | null;
  ready: boolean;
  missing?: "wiring" | "lens" | "steer_lens";
  /** set when the neuron is edited in the vault: the index's links predate the edit */
  stale?: string;
  links?: number;
  down?: Record<"+" | "-", { neurons: number; words: PooledWord[] }>;
  up?: Record<"+" | "-", { neurons: number; words: PooledWord[] }>;
  gated?: { down: number; up: number };
}
export interface SearchRow {
  layer: number;
  n: number;
  sign: "+" | "-";
  rank: number;
  matched: number;
  src: "lens" | "eye" | "steer";
  words: FaceWords;
  census?: string[] | null;
  name: string;
}
export interface SearchReply {
  ready: boolean;
  /** matches through the steer lens, or through labels the gate shows */
  results: SearchRow[];
  /** matches through labels the gate holds back: for the apparatus, never the map */
  held?: SearchRow[];
  held_back?: number;
  tokens: number;
  total: number;
}
export interface CensusUnitRow {
  kind: "neuron" | "random";
  n: number;
  z: number;
  null_pct: number | null;
  q?: number | null;
  words: string[];
  /** the share of its mass that comes from collapse words, which `words` leaves out, and the mass of the words shown
   * (census.mark_collapse) */
  collapse_mass?: number;
  mass_shown?: number;
  name: string;
}
/** A neuron found by its census words in any layer with a census (GET /census/search). */
export interface CensusHit {
  layer: number;
  n: number;
  /** the matched word's score against the controls' mean (the least over the query's words) */
  score: number;
  /** whether no random control of its layer brought the word as hard (false throughout a layer without controls). A
   * row that is not above is a weaker lead; one that is above is not thereby set apart from chance (where no control
   * matched, every match is above): `chance` on the reply does that, for the list as a whole */
  above: boolean;
  matched: string[];
  mass: number | null;
  null_pct: number | null;
  q: number | null;
  /** the words a list shows for it (of its five strongest, those shown), and all it may show */
  words: string[];
  all_words: string[];
  /** its place among its layer's neurons, 1 the strongest */
  rank: number;
  collapse_mass?: number;
  name: string;
}
/** A layer's part of a census search: how many neurons matched, how many of them harder than every random control of
 * the layer that matched the same way, how many controls matched and the strongest of them. The controls are the
 * null: `controls / of_controls` of a layer's neurons would match were they random directions (`by_chance`, null for
 * a layer without controls). Where its doses are not calibrated a match or a miss may only say the dose was wrong. */
export interface CensusSearchLayer {
  layer: number;
  neurons: number;
  above: number;
  controls: number;
  control_max: number;
  of_neurons: number;
  of_controls: number;
  by_chance: number | null;
  doses_calibrated: boolean;
}
/** A census search set against chance, over the layers that have controls: `neurons` matched where `expected` would
 * were they random directions; where no control matched at all, `at_most` (a match rate of 3 in as many controls
 * would still show none one time in twenty). */
export interface CensusSearchChance {
  neurons: number;
  of_neurons: number;
  controls: number;
  of_controls: number;
  expected: number;
  at_most: number | null;
}
export interface CensusSearchReply {
  terms: string[];
  results: CensusHit[];
  layers: CensusSearchLayer[];
  total: number;
  /** null when no layer searched has random controls: nothing in the list is set against chance */
  chance: CensusSearchChance | null;
  /** layers whose run is not ranked yet, so not searched */
  not_read: number[];
  says: string;
  stale?: string;
  /** L0-L29 Input-Side Natural-Firing matches, kept separate from L30-L59 Output-Side Push */
  natural_firing?: NfSearchReply;
}
/** One layer with a census (GET /census/layers): L0-L29 Input-Side Natural-Firing OR L30-L59 Output-Side Push. */
export interface CensusLayerRow {
  layer: number;
  track?: "push" | "natural_firing_4c";
  side?: "output" | "input";
  run?: string;
  design?: string | null;
  ranked: boolean;
  doses_calibrated?: boolean;
  neurons?: number;
  controls?: number;
  above_all?: number;
  above_all_by_chance?: number | null;
  q05?: number;
  q05_neurons?: number;
  // Natural-firing fields (track === "natural_firing_4c")
  kit_version?: string | null;
  regime?: string | null;
  causal_mode?: string | null;
  total_neurons?: number;
  eligible_faces?: number | null;
  faces_ge8?: number | null;
  emp_q05_count?: number;
  emp_q05_of_layer?: number | null;
  margin_fdp05_count?: number;
  margin_fdp05_of_layer?: number | null;
  acc_fdp05_count?: number;
  named_union_count?: number;
  named_union_of_layer?: number | null;
  null_faces?: number | null;
  p0_emp?: number | null;
  own_share?: number | null;
  null_share?: number | null;
  margin_auc?: number | null;
  causality_audit?: NfCausalityAudit;
  causality_cond_whole_q05?: NfCausalityCond;
  stale?: string;
}
/** What every census reply says of its run (backend/atlas.py census_card). */
export interface CensusCard {
  /** set while a vault edit is in force: the census was taken before it (backend/atlas.py CENSUS_STALE) */
  stale?: string;
  run: string;
  design: string | null;
  doses_from: string | null;
  /** what a dose counts: a share of the stream's median length, or a multiple of each neuron's write ceiling */
  dose_unit?: "stream" | "ceiling";
  p50_source: string | null;
  read_gain: { neurons: number; controls: number; ratio: number | null } | null;
  null: { neurons: number; controls: number; above_all: number; above_all_by_chance: number | null; q05: number };
  /** the card it was written on; whether its parts were written on more than one runtime class; shards missing */
  device?: string | null;
  mixed_runtime?: boolean;
  partial?: { missing_shards: number[]; missing_answers: number } | null;
  /** how its ranking read its answers (as its ranking file records it, census.write_units): the largest push counted, as
   * a share of the stream; the mean a word is set against ("units": every unit's; "controls": the controls' alone);
   * whose unpushed words are left out */
  reading?: { max_rel: number; reference: "units" | "controls"; exclude: "all" | "own" };
  /** its design's doses, and whether they are calibrated on this model at the run's layer (census.doses_calibrated:
   * break_rel's at layers 39–51 counted from 0, 40–52 on the pages; soft_ceil's at 38 and 52; match_ceil's at 32–37;
   * match_wide's at 31);
   * where they are not, the census and details tabs say so in red, and the left panel's census head says so.
   * `doses_calibrated_layers`: every layer, counted from 0, that the run's design is calibrated at (they need not lie
   * side by side: `layersSaid`); null for a design calibrated at none */
  doses?: number[];
  doses_calibrated?: boolean;
  doses_calibrated_layers?: number[] | null;
  /** the second stage of a two-stage census: the screen whose strongest neurons it retests against fresh controls */
  stage?: { stage: number; screen: string; top: number; of: number; screen_seed: number | null; screen_controls: number | null } | null;
  /** with no push, after how many word-pieces an answer written in batches like this run's parts from the same answer
   * written alone (scripts/verify_atlas_writer.py; k null: not within the pieces measured); null where none is measured */
  writer_floor?: {
    k: number | null;
    batches: number[];
    this_batch: boolean;
    max_new: number | null;
    device: string | null;
    same_runtime: boolean | null;
    runtime_differ: string[] | null;
    file: string;
    says: string;
  } | null;
  /** the words pages leave out of a unit's census words (census.COLLAPSE_RULE: what enough random controls bring at
   * the design's largest doses); null for a design without the rule */
  collapse?: { rule: string; doses: number[]; answers: number; controls: number; controls_needed: number; words: string[] } | null;
  /** what a high rank says (census.LEAD_SAYS) */
  lead_says?: string;
}
export interface Rollout {
  prompt: string;
  dose: number;
  rel_push: number;
  text: string;
  finish: "stop" | "length";
  n_gen: number;
}
export interface CensusStats {
  words: [string, number, number][];
  z: number;
  mass: number;
  null_pct: number | null;
  p?: number | null;
  q?: number | null;
  per_prompt: Record<string, string[]>;
  dose: Record<string, { rel_push: number; distinct4: number; capped: number; logprob: number }>;
  shift?: number | null;
  shift_up?: [string, number][];
  shift_down?: [string, number][];
  /** its words that are collapse words (census.mark_collapse), left out where its words are shown, and the share of its
   * mass they give */
  collapse?: string[];
  collapse_mass?: number;
  mass_shown?: number;
}
export interface CensusUnit {
  layer: number;
  n: number;
  kind: string;
  name: string;
  run?: string;
  prompts?: Record<string, string>;
  design?: string;
  card?: CensusCard;
  rollouts?: Rollout[];
  baselines?: Rollout[];
  stats?: CensusStats | null;
  rank?: number | null;
  n_ranked?: number;
  natural_firing?: NfNeuronReply;
}
export interface Spread {
  x?: number[];
  y?: number[];
  row?: number[];
  kind?: string[];
  neuron?: number[];
  prompt?: string[];
  dose?: number[];
  embedder?: string;
  layout?: string;
}
export interface RunReply {
  ready: boolean;
  tokens: string[];
  pos: number[];
  scale_source: ScaleSource;
  n_pieces: number;
}
export interface RunRow {
  layer: number;
  n: number;
  face: "+" | "-";
  score: number;
  act: number;
  token: string;
  pos: number;
  words: FaceWords;
}
export interface RunView {
  results: RunRow[];
  total: number;
  map?: string;
  shape?: [number, number];
}
export interface HeadLinkNeuron {
  layer: number;
  n: number;
  z: number;
  words?: FaceWords;
}
export interface HeadInfo {
  layer: number;
  head: number;
  kind: "sliding" | "full";
  kv_head: number;
  values_from_keys: boolean;
  q: HeadLinkNeuron[];
  k: HeadLinkNeuron[];
  v: HeadLinkNeuron[];
  o: HeadLinkNeuron[];
  q_pooled: { src: string | null; tokens: PooledWord[]; gated: number };
  k_pooled: { src: string | null; tokens: PooledWord[]; gated: number };
  v_pooled: { src: string | null; tokens: PooledWord[]; gated: number };
  o_pooled: { src: string | null; tokens: PooledWord[]; gated: number };
}
export interface HeadProfile {
  dist: number[];
  dist_names: string[];
  src: [string, number][];
  pairs: { w: number; text: string; q: number; k: number; qt: string; kt: string }[];
}
export interface Note {
  name: string;
  note: string;
  /** who wrote it last; `name_by` and `note_by` who wrote its name and its note */
  by: "reader" | "scientist";
  name_by?: "reader" | "scientist";
  note_by?: "reader" | "scientist";
  at: string;
}
export interface Notes {
  version: number;
  neurons: Record<string, Note>;
  heads: Record<string, Note>;
  file: string;
  warning: string | null;
}
/** A name or note the scientist proposed (its set_name and write_note), waiting for the person to keep or discard it;
 * nothing reads it as a name before it is kept (backend/field_notes.py). An empty string proposes clearing. */
export interface Proposal {
  name?: string;
  note?: string;
  /** the chat that proposed it */
  chat: string;
  at: string;
}
export interface Proposals {
  version: number;
  neurons: Record<string, Proposal>;
  heads: Record<string, Proposal>;
  file: string;
  warning: string | null;
}
export interface ReadsReply {
  units: { text: string; act: number; pieces: number[]; pos: number }[];
  act_range: ActRange | null;
}
/** One stored passage (GET /neuron/passages): the event's activation, its share of the face's extreme, GeGLU's regime
 * there and its gate and up values; its window and position; the display units of `span` [s, e) of the window, the
 * peak marked; why each side stops (`cut`: "start", the window's own; "document", an end mark or a start mark inside
 * the window; "turn", "end", or null where the count ran out); and `ids`, the window up to the span's end, which POST
 * /reads takes to read it again. */
export interface Passage {
  kind: "top" | "sample";
  act: number;
  rel: number | null;
  regime: "pp" | "nn" | "pn" | "np";
  g: number;
  u: number;
  window: number;
  at: number;
  units: [string, boolean][];
  span: [number, number];
  next: string | null;
  cut: [string | null, string | null];
  ids: number[];
  /** kept back from the scientist, for a blind test of the face's pattern (the passages in odd-numbered windows) */
  kept_back?: boolean;
}
export interface PassageWord {
  tok: string;
  id: number;
  n: number;
  lift: number | null;
}
/** One face's stored passages; `reads` and `follows` are counted over the top `k` with their lift over the corpus's
 * base rate: leads (`words_note`), not labels the gate has checked. Not `ready` without the passages index. */
export interface Passages {
  layer: number;
  n: number;
  face: "+" | "-";
  ready: boolean;
  note?: string;
  corpus?: string;
  tokens?: number;
  windows?: number;
  built_at?: string;
  k?: number;
  K?: number;
  sampled?: number;
  sample_threshold?: string | null;
  extreme?: number | null;
  rel_to?: string | null;
  passages?: Passage[];
  reads?: PassageWord[];
  follows?: PassageWord[];
  words_note?: string;
  stale?: string;
}
/** A passage's activation at its peak as POST /reads gives it now, from the reads' units (each unit's pieces end at `pos`). */
export function actAt(r: ReadsReply, at: number): number | null {
  for (const u of r.units) {
    const first = u.pos - u.pieces.length + 1;
    if (at >= first && at <= u.pos) return u.pieces[at - first];
  }
  return null;
}

/* -------------------------------------------------------------------------------------------------- the scientist */

export interface EndpointCard {
  name: string;
  label: string;
  base_url: string;
  this_machine: boolean;
  key: string;
  model: string | null;
  stream: boolean;
}
/** A model the pickers offer (POST /cli_models): the efforts it lists, and the effort a chat on it starts with when
 * none is picked. */
export interface CliModelRow {
  id: string;
  name?: string | null;
  efforts?: string[] | null;
  default_effort?: string | null;
}
export interface CliModelList {
  agent: "agy" | "claude" | "codex" | "gemini";
  models: CliModelRow[];
  default: string | null;
  efforts: string[];
  default_effort: string | null;
  custom_model: boolean;
  /** Codex: whether its own model list answered, and why not */
  listed?: boolean;
  error?: string | null;
  /** Antigravity: when a chat's own process last reported its models (none before one has) */
  listed_at?: number | null;
}
export interface Backends {
  agy: { available: boolean; model: string | null };
  claude: { available: boolean; model: string | null; effort?: string | null; efforts?: string[] };
  codex: { available: boolean; model?: string | null; effort?: string | null };
  gemini: { available: boolean; model: string | null };
  openai: EndpointCard[];
  warning: string | null;
  /** what each backend can do beyond the atlas's tools at the server's reach: "folder" (the default) or "home" (a shell),
   * and what each would do at the folder reach (`folder`) */
  reach?: {
    mode: "folder" | "home";
    env: string;
    agy: string;
    claude: string;
    codex: string;
    gemini: string;
    openai: string;
    folder?: { agy: string; claude: string; codex: string; gemini: string; openai: string };
  };
  /** where an Antigravity, Claude Code, Codex or Gemini scientist keeps its files, and the route that opens one in a browser tab */
  work?: { folder: string; route: string };
}

/** What POST /api/atlas/control_vector says of the file it wrote (backend/control_vector.py); layers count from 0. */
export interface ControlVectorReply {
  file: string;
  path: string;
  bytes: number;
  entries: { layer: number; n: number; dose: number; p50: number }[];
  directions: { layer: number; tensor: string; length: number; of_p50: number | null }[];
  load_with: string;
  says: string;
}
/** Where the page downloads an exported control vector from. */
export const exportUrl = (file: string) => `/api/atlas/exports/${encodeURIComponent(file)}`;
export interface ChatEvent {
  /** `reset`: Gemini CLI retried a reply cut off mid-stream, and what had come of it goes */
  t: "state" | "sent" | "text" | "reset" | "thinking" | "tool" | "tool_result" | "ui" | "error" | "done" | "note" | "stale" | "ping" | "user";
  [k: string]: unknown;
}
export interface PastChat {
  chat: string;
  agent: "agy" | "claude" | "codex" | "gemini" | "openai";
  t: number;
  title: string | null;
  turns: number;
  profile?: string;
  model?: string;
  effort?: string;
}

export const noteKey = (layer: number, n: number) => `${layer}:${n}`;

/** A base64 run of little-endian int16 or float16 values. */
export function b64ToU16(b64: string): Uint16Array {
  const bin = atob(b64);
  const out = new Uint16Array(bin.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
  return out;
}

export function halfToFloat(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const m = h & 0x3ff;
  return e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
}

/* ------------------------------------------------------------------------------- exploratory supplementary regimes */

export type SupplementaryRegimeId = "forced_odd" | "input_census";

export const causalOffsetLabel = (offset: number): string =>
  offset === -1 ? "after" : offset === 0 ? "fires on" : `+${offset}`;

export interface SupplementaryCensus {
  forced_odd: number[];
  input_census: number[];
}

export interface ForcedOddPiece {
  tok: string;
  score: number;
  id: number;
}

export interface ForcedOddMeta {
  layer: number;
  d_ff: number;
  exploratory: boolean;
  not_taken: boolean;
  doses_uncalibrated?: boolean;
  doses_note?: string;
  piece_filter?: string;
  readout_mode: string | null;
  dose_ceil: number | null;
  dose_stat: string | null;
  target_kl: number | null;
  n_cols: number | null;
  n_iso: number | null;
  dual05_count: number;
  dual05_pct: number;
  dual10_count: number | null;
  iso_false_vs_cols?: number | null;
  kl_p50?: number | null;
  kl_p90?: number | null;
  vs_columns: {
    auc_T?: number | null;
    fdp05?: { count?: number; above_max_ctl?: number; threshold?: number | null; fdp?: number | null } | null;
    null_splits_columns?: { n?: number; auc_mean?: number; auc_min?: number; auc_max?: number; fdp05_false_mean?: number; fdp05_false_max?: number } | null;
  } | null;
  vs_isotropic: {
    auc_T?: number | null;
    fdp05?: { count?: number; above_max_ctl?: number; threshold?: number | null; fdp?: number | null } | null;
    null_splits_isotropic?: { n?: number; auc_mean?: number; auc_min?: number; auc_max?: number; fdp05_false_mean?: number; fdp05_false_max?: number } | null;
  } | null;
  half_c?: {
    evaluated?: number;
    matched?: boolean;
    were_dual05_named?: boolean;
    vs_columns?: { evaluated?: number; half_c_auc?: number | null; frac_gt_0?: number | null; frac_p05_vs_ctl?: number | null; median_score_C?: number | null } | null;
    vs_isotropic?: { evaluated?: number; half_c_auc?: number | null; frac_gt_0?: number | null; frac_p05_vs_ctl?: number | null; median_score_C?: number | null } | null;
  } | null;
  weight_lens_agreement?: {
    available?: boolean;
    n_evaluated?: number;
    pos_ge1?: number;
    pos_ge1_rate?: number;
    pos_ge1_shuf_rate?: number;
    both_ge1?: number;
    both_ge1_rate?: number;
  } | null;
}

export interface ForcedOddNeuron {
  regime: "forced_odd";
  label: string;
  exploratory: boolean;
  not_taken: boolean;
  named_dual05: boolean;
  named_dual10: boolean;
  named_col05: boolean;
  named_iso05: boolean;
  T_col: number;
  T_iso: number;
  T_min: number;
  r_ab_res_col: number | null;
  r_ba_res_col: number | null;
  kl_mean: number | null;
  alpha_abs: number | null;
  rank: number | null;
  n_named: number;
  own_lens_match: boolean | null;
  q_own_lens: number | null;
  own_lens_note: string | null;
  pos: ForcedOddPiece[];
  neg: ForcedOddPiece[];
  why_no_words?: string;
  meta: ForcedOddMeta;
}

export interface InputTrigger {
  tok: string;
  id: number;
  offset: number;
  offset_label: string;
  cnt_e: number;
  cnt_o: number;
  lift: number;
}

export interface InputFaceRecord {
  eligible: boolean;
  named: boolean;
  named_2plus2?: boolean;
  named_fdp10?: boolean;
  rank: number | null;
  score: number;
  bigram_rep: boolean;
  smp_hits: number;
  smp_total: number;
  triggers: InputTrigger[];
  next_pieces?: InputTrigger[];
}

export interface InputAblationLayer {
  layer: number;
  neurons: number | null;
  passages: number | null;
  control_kind?: string | null;
  noop_bf16_floor_pk_p50?: number | null;
  kl_pk?: { auc_active_vs_control?: number | null; wilcoxon_p?: number | null; frac_neurons_max4_gt_0_005?: number | null; target_p50?: number | null; control_p50?: number | null };
  kl_span?: { auc_active_vs_control?: number | null; wilcoxon_p?: number | null; frac_neurons_max4_gt_0_005?: number | null; target_p50?: number | null; control_p50?: number | null };
}

export interface InputPrecisionLayer {
  layer: number;
  evaluated?: number | null;
  sampled?: number | null;
  face_prec50_trig_p50?: number | null;
  face_prec50_trig_mean?: number | null;
  frac_prec20_and_lift3x?: number | null;
  auc_vs_freq_ctl?: number | null;
}

export interface InputCensusMeta {
  layer: number;
  exploratory: boolean;
  not_taken: boolean;
  split_kind?: string;
  triggers_note?: string;
  no_passages_stored?: boolean;
  total_faces: number;
  eligible_faces: number;
  named_2plus2_count: number;
  named_fdp05_count: number;
  named_fdp05_pct_elig: number | null;
  named_fdp05_pct_total: number | null;
  named_fdp10_count: number | null;
  threshold_05?: number | null;
  bigram_rep_pct_elig: number | null;
  other_face_null_rate?: number | null;
  smp_named_hits?: number | null;
  smp_named_tot?: number | null;
  smp_named_rate?: number | null;
  smp_freq_rate?: number | null;
  smp_shuf_rate?: number | null;
  ablation_sampled?: boolean;
  ablation_sample_neurons?: number | null;
  ablation_control_kind?: string | null;
  ablation_check?: InputAblationLayer | null;
  ablation_sampled_layers?: number[];
  precision_pilot?: InputPrecisionLayer | null;
}

export interface InputCensusNeuron {
  regime: "input_census";
  label: string;
  exploratory: boolean;
  not_taken: boolean;
  no_passages_stored: boolean;
  faces: Record<"+" | "-", InputFaceRecord>;
  n_named_faces: number;
  meta: InputCensusMeta;
}

export interface RegimeNeuron {
  layer: number;
  n: number;
  exploratory: boolean;
  not_taken: boolean;
  forced_odd: ForcedOddNeuron | null;
  input_census: InputCensusNeuron | null;
  stale?: string;
}

export interface RegimeUnitRow {
  n: number;
  rank: number;
  name: string;
  T_min?: number;
  T_col?: number;
  T_iso?: number;
  own_lens_match?: boolean | null;
  q_own_lens?: number | null;
  own_lens_note?: string | null;
  pos?: [string, number][];
  neg?: [string, number][];
  face?: "+" | "-";
  score?: number;
  bigram_rep?: boolean;
  smp_hits?: number;
  smp_total?: number;
  triggers?: InputTrigger[];
  next_pieces?: InputTrigger[];
}

export interface RegimeUnitsReply {
  regime: SupplementaryRegimeId;
  label: string;
  exploratory: boolean;
  not_taken: boolean;
  layer: number;
  available: boolean;
  no_passages_stored?: boolean;
  meta: ForcedOddMeta | InputCensusMeta | null;
  total: number;
  matched: number;
  rows: RegimeUnitRow[];
  stale?: string;
}

export interface RegimeLayersReply {
  exploratory: boolean;
  not_taken: boolean;
  labels: Record<SupplementaryRegimeId, string>;
  forced_odd: ForcedOddMeta[];
  input_census: InputCensusMeta[];
  input_ablation_check: { control_kind: string | null; note: string; layers: InputAblationLayer[] } | null;
  input_precision_pilot?: { note: string; layers: InputPrecisionLayer[] } | null;
  refused?: Record<string, string>;
  stale?: string;
}

export interface HoverRegime {
  forced_odd?: { exploratory: boolean; not_taken: boolean; own_lens_match: boolean | null; is_last_layer: boolean; pos: string[]; neg: string[] };
  input_census?: { exploratory: boolean; not_taken: boolean; faces: Partial<Record<"+" | "-", { tok: string; offset: number; offset_label: string; lift: number }[]>> };
  stale?: string;
}

export const regimeCaveat = (regime: SupplementaryRegimeId, layer: number, brief = false): string =>
  regime === "forced_odd"
    ? `Exploratory · read after the data were seen · not a registered census · layer ${layer + 1} is not taken. Doses set by this study’s own rule (0.25 nats at the 90th percentile); not calibrated on this model.${layer === 59 ? " At layer 60 this is the weight lens by construction." : ""}`
    : `Exploratory · unregistered · read on the existing passages index · not a push census · layer ${layer + 1} is not taken.${brief ? " No passages are stored; only single word-pieces from them are shown." : " Shows what makes a face fire on corpus text, not what pushing it does; no passages are stored, only single word-pieces from them."}`;

const pct1 = (v: number | null | undefined, digits = 1): string => (v != null ? `${(100 * v).toFixed(digits)}%` : "—");

export function forcedOddMetaText(m: ForcedOddMeta, detailed = false): string {
  const prefix = detailed && (m.doses_note || m.piece_filter) ? `${m.doses_note ?? ""} ${m.piece_filter ?? ""} ` : "";
  const extra = detailed
    ? `, columns AUC ${m.vs_columns?.auc_T ?? "—"}, isotropic AUC ${m.vs_isotropic?.auc_T ?? "—"}` +
      (m.half_c?.vs_columns?.half_c_auc != null ? `, Half-C AUC ${m.half_c.vs_columns.half_c_auc} (matched=${Boolean(m.half_c.matched)})` : "")
    : "";
  const wl =
    m.weight_lens_agreement?.available && m.weight_lens_agreement.pos_ge1_rate != null
      ? ` Lens Pos≥1 ${pct1(m.weight_lens_agreement.pos_ge1_rate)} (shuf ${pct1(m.weight_lens_agreement.pos_ge1_shuf_rate ?? 0)}).`
      : "";
  return `${prefix}Layer ${m.layer + 1}: ${m.dual05_count.toLocaleString()} / ${m.d_ff.toLocaleString()} (${m.dual05_pct}%) above cols (${m.n_cols ?? "—"}) & iso (${m.n_iso ?? "—"}) at FDR ≤ 5%; iso→col ${m.iso_false_vs_cols ?? "—"}; dose ${m.dose_ceil ?? "—"}× ceil (KL p50/p90 ${m.kl_p50 ?? "—"} / ${m.kl_p90 ?? "—"})${extra}.${wl}`;
}

export function inputCensusMetaText(m: InputCensusMeta, detailed = false): string {
  const ab = m.ablation_check
    ? ` Full-context ablation (${m.ablation_check.neurons} neurons vs random): Pk AUC ${m.ablation_check.kl_pk?.auc_active_vs_control ?? "—"}, Span AUC ${m.ablation_check.kl_span?.auc_active_vs_control ?? "—"}${detailed ? ` (p=${m.ablation_check.kl_span?.wilcoxon_p ?? "—"}, bf16 floor ${m.ablation_check.noop_bf16_floor_pk_p50 ?? 0})` : ""}.`
    : "";
  const pr = m.precision_pilot
    ? ` Held-out doc precision: mean ${m.precision_pilot.face_prec50_trig_mean ?? "—"}, ≥20% & 3× ${pct1(m.precision_pilot.frac_prec20_and_lift3x)}${detailed ? `, AUC ${m.precision_pilot.auc_vs_freq_ctl ?? "—"}` : ""}.`
    : "";
  return `Layer ${m.layer + 1}: ${m.eligible_faces.toLocaleString()} / ${m.total_faces.toLocaleString()} eligible faces; ${m.named_2plus2_count.toLocaleString()} replicated ≥2 docs/half (${m.split_kind ?? "document_disjoint"}); unseen-doc recall ${pct1(m.smp_named_rate)} (shuf ${pct1(m.smp_shuf_rate, 2)}).${ab}${pr}`;
}

/* ------------------------------------------------------------------ lower-layer input-side natural-firing (L0-L29) */

export type NfFilterMode = "all" | "emp_q05" | "margin_fdp05" | "both" | "acc_fdp05";
export type NfSortMode = "q_emp" | "margin" | "accuracy" | "neuron";

export interface NfCausalityAudit {
  faces?: number;
  fire_texts?: number;
  fire_rate?: number;
  quiet_texts?: number;
  quiet_fire_rate?: number;
  other_texts?: number;
  other_fire_rate?: number;
  clean_2of3_0quiet?: number;
  clean_2of3_0quiet_rate?: number;
  clean_1of3_0quiet?: number;
  clean_1of3_0quiet_rate?: number;
  mean_apart?: number;
  paired_fire_gt_quiet_rate?: number;
  mean_fire_rel?: number;
  mean_quiet_rel?: number;
  mean_other_rel?: number;
  wilcoxon_fire_gt_quiet_p?: number;
  lift_fdp05_vs_other_count?: number;
  lift_fdp05_vs_other_rate?: number;
  mode?: string;
  own_holds_ge_minrel?: number;
  own_holds_mean?: number;
}

export interface NfCausalityCondSlice {
  n: number;
  fire_rate: number;
  quiet_rate: number;
  mean_fire: number;
  mean_quiet: number;
  pair_win: number;
}

export interface NfCausalityCond {
  pass_emp_q05?: NfCausalityCondSlice;
  fail_emp_q05?: NfCausalityCondSlice;
}

export interface NfYieldWhole {
  p0_emp?: number;
  emp_q05_count?: number;
  emp_q05_of_ge8?: number;
  emp_q05_of_layer?: number;
  emp_q10_count?: number;
  emp_q10_of_ge8?: number;
  emp_q10_of_layer?: number;
  margin_fdp05_count?: number;
  margin_fdp05_of_ge8?: number;
  margin_fdp05_of_layer?: number;
  margin_fdp10_count?: number;
  acc_fdp05_count?: number;
  acc_fdp05_of_layer?: number;
  named_union_count?: number;
  named_union_of_layer?: number;
  null_q05_rate?: number;
  null_q10_rate?: number;
}

export interface NfJudgeWhole {
  own_items?: number;
  own_share?: number;
  null_faces?: number;
  null_items?: number;
  null_share?: number;
  own_minus_null?: number;
  strict_own_share?: number;
  strict_null_share?: number;
  strict_lead?: number;
  same_token_item_frac?: number;
  margin_auc?: number;
  acc_auc?: number;
  paired_wilcoxon_acc_p?: number;
}

export interface NfProvenance {
  card?: string | null;
  kit?: string | null;
  accepted?: boolean | null;
  exact_match?: boolean | null;
  spot_faces?: number | null;
  accepted_at?: string | null;
}

export interface NfLayerSummary {
  layer: number;
  track: "natural_firing_4c";
  side: "input";
  kit_version?: string | null;
  judge_prefix?: string | null;
  read_at?: string | null;
  total_neurons: number;
  eligible_faces?: number | null;
  faces_ge8?: number | null;
  n_shards?: number | null;
  canary_sha256?: string | null;
  config?: {
    layer?: number;
    ctx_before?: number;
    drop_k?: number;
    min_rel?: number;
    causal_mode?: string;
    regime?: string;
  };
  yield_whole: NfYieldWhole;
  judge_whole: NfJudgeWhole;
  causality_audit: NfCausalityAudit;
  causality_cond_whole_q05: NfCausalityCond;
  provenance?: NfProvenance | null;
}

export interface NfAuditSample {
  fire_rels: number[];
  quiet_rels: number[];
  other_rels: number[];
  n_fire: number;
  n_quiet: number;
  n_other: number;
  fire_ge_half: number;
  quiet_ge_half: number;
  mean_fire_rel: number | null;
  mean_quiet_rel: number | null;
  mean_other_rel: number | null;
}

export interface NfUnitRow {
  rank: number;
  layer: number;
  neuron: number;
  n: number;
  face: "pos" | "neg";
  sign: "+" | "-";
  key: string;
  track: "natural_firing_4c";
  side: "input";
  pattern: string;
  n_items: number;
  own_right: number;
  accuracy: number | null;
  own_margin: number;
  n_strict: number;
  strict_right: number;
  q_emp: number;
  q_nom: number;
  pass_emp_q05: boolean;
  pass_emp_q10: boolean;
  pass_margin_fdp05: boolean;
  pass_acc_fdp05: boolean;
  name: string;
  causal_audit_sample?: NfAuditSample | null;
}

export interface NfUnitsReply {
  layer: number;
  track: "natural_firing_4c";
  side: "input";
  label: string;
  available: boolean;
  summary: NfLayerSummary | null;
  filter: NfFilterMode;
  face: string;
  sort: NfSortMode;
  query: string;
  regex: boolean;
  total: number;
  matched: number;
  offset: number;
  limit: number;
  has_more: boolean;
  rows: NfUnitRow[];
  stale?: string;
}

export interface NfNeuronReply {
  layer: number;
  n: number;
  neuron: number;
  track: "natural_firing_4c";
  side: "input";
  label: string;
  available: boolean;
  name: string;
  faces: NfUnitRow[];
  by_face: { pos: NfUnitRow | null; neg: NfUnitRow | null };
  n_named_faces: number;
  n_layer_named: number;
  layer_summary: NfLayerSummary | null;
  stale?: string;
}

export interface NfSearchLayerRow {
  layer: number;
  track: "natural_firing_4c";
  side: "input";
  matched: number;
  emp_q05_matched: number;
  total_named: number;
}

export interface NfSearchReply {
  track: "natural_firing_4c";
  side: "input";
  label: string;
  query: string;
  regex: boolean;
  filter: NfFilterMode;
  face: string;
  lo: number;
  hi: number;
  total: number;
  offset: number;
  limit: number;
  has_more: boolean;
  says: string;
  layers: NfSearchLayerRow[];
  results: NfUnitRow[];
  stale?: string;
}

export interface NfLayersReply {
  track: "natural_firing_4c";
  side: "input";
  label: string;
  available: boolean;
  n_layers: number;
  total_emp_q05: number;
  total_margin_fdp05: number;
  total_named_union: number;
  total_acc_fdp05: number;
  has_deeper_atlas_data: boolean;
  layers: NfLayerSummary[];
  stale?: string;
}

export interface NfHoverSummary {
  track: "natural_firing_4c";
  side: "input";
  stale?: string;
  faces: {
    face: "pos" | "neg";
    sign: "+" | "-";
    rank: number;
    pattern: string;
    own_right: number;
    n_items: number;
    own_margin: number;
    q_emp: number;
    pass_emp_q05: boolean;
    pass_margin_fdp05: boolean;
  }[];
}

export function fmtQEmp(q: number | null | undefined): string {
  if (q == null || !Number.isFinite(q)) return "—";
  if (q === 0) return "0";
  if (q < 0.001) return q.toExponential(1);
  if (q < 0.01) return q.toFixed(4);
  return q.toFixed(3);
}

export function fmtPct(v: number | null | undefined, digits = 1): string {
  if (v == null || !Number.isFinite(v)) return "—";
  return `${(100 * v).toFixed(digits)}%`;
}
