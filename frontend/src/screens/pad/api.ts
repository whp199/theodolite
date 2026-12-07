import type {
  AttentionResult,
  ConceptPhase,
  ContrastNeuronRow,
  ContrastResult,
  JGlimpsePoint,
  NeuronRankBy,
  NeuronTraceResult,
  NextPrediction,
  PadGenerateDoneEvent,
  PadGenerateMetaEvent,
  PadGenerateStreamEvent,
  PadGenerateTokenEvent,
  PadNeuronFiring,
  PadPush,
  PadStatus,
  PadToken,
  PadTokenInspection,
  PadTokenRole,
  PadTraceResult,
  SamplingSettings,
  TopCandidate,
  TopNeuronSummary,
  TrustBand,
} from "./types";

export class PadApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

async function readError(r: Response): Promise<string> {
  const txt = await r.text();
  try {
    const parsed = JSON.parse(txt);
    if (typeof parsed?.detail === "string") return parsed.detail;
    if (parsed?.detail) return JSON.stringify(parsed.detail);
  } catch {
    // non-JSON
  }
  return txt.slice(0, 220) || `HTTP ${r.status}`;
}

function parseFace(rawFace: unknown, act: number): 1 | -1 {
  if (rawFace === "-" || rawFace === "neg" || rawFace === "negative") return -1;
  if (rawFace === "+" || rawFace === "pos" || rawFace === "positive") return 1;
  if (typeof rawFace === "number" && Number.isFinite(rawFace)) return rawFace < 0 ? -1 : 1;
  return act < 0 ? -1 : 1;
}

function parseRole(rawRole: unknown, isTemplate: boolean, inThought: boolean): PadTokenRole {
  if (rawRole === "template" || rawRole === "prompt" || rawRole === "thought" || rawRole === "answer") {
    return rawRole;
  }
  if (isTemplate) return "template";
  if (inThought) return "thought";
  return "answer";
}

function normalizeTopNeuron(raw: unknown): TopNeuronSummary | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Record<string, unknown>;
  const layer = Number(r.layer ?? 0);
  const act = Number(r.act ?? 0);
  const words = Array.isArray(r.words)
    ? r.words.map(String)
    : Array.isArray(r.lens_words)
      ? r.lens_words.map(String)
      : undefined;
  return {
    layer,
    layer_1based: Number(r.layer_1based ?? layer + 1),
    n: Number(r.n ?? r.neuron ?? 0),
    face: parseFace(r.face, act),
    score: Number(r.score ?? Math.abs(act)),
    write_size: r.write_size != null ? Number(r.write_size) : null,
    act,
    label: (r.label ?? r.name ?? (words && words.length ? words.slice(0, 3).join(", ") : null)) as string | null,
    words,
  };
}

function normalizeCandidates(raw: unknown): TopCandidate[] {
  if (!Array.isArray(raw)) return [];
  return raw.map((c) => {
    const o = c as Record<string, unknown>;
    return {
      id: Number(o.id ?? 0),
      str: String(o.str ?? ""),
      prob: Number(o.prob ?? 0),
      logit: Number(o.logit ?? 0),
    };
  });
}

function normalizeGlimpse(raw: unknown): JGlimpsePoint[] {
  if (!Array.isArray(raw)) return [];
  return raw.map((g) => {
    const o = g as Record<string, unknown>;
    const layer = Number(o.layer ?? 0);
    return {
      layer,
      layer_1based: Number(o.layer_1based ?? layer + 1),
      id: o.id != null ? Number(o.id) : undefined,
      str: String(o.str ?? ""),
      prob: o.prob != null ? Number(o.prob) : undefined,
    };
  });
}

function normalizeTraceToken(raw: Record<string, unknown>, fallbackIdx: number): PadToken {
  const idx = Number(raw.idx ?? raw.pos ?? fallbackIdx);
  const isTemplate = Boolean(raw.is_template ?? raw.role === "template");
  const inThought = Boolean(raw.in_thought);
  const role = parseRole(raw.role, isTemplate, inThought);
  const decisionPos =
    raw.decision_pos !== undefined
      ? raw.decision_pos == null
        ? null
        : Number(raw.decision_pos)
      : idx > 0
        ? idx - 1
        : null;
  return {
    idx,
    id: Number(raw.id ?? 0),
    str: String(raw.str ?? ""),
    role,
    is_template: isTemplate,
    in_thought: inThought,
    is_stop: Boolean(raw.is_stop),
    decision_pos: decisionPos,
    prob: raw.prob != null ? Number(raw.prob) : null,
    logit: raw.logit != null ? Number(raw.logit) : null,
    entropy: raw.entropy != null ? Number(raw.entropy) : null,
    surprisal: raw.surprisal != null ? Number(raw.surprisal) : null,
    rank: raw.rank != null ? Number(raw.rank) : null,
    top_k: normalizeCandidates(raw.top_k),
    crystallization_layer: raw.crystallization_layer != null ? Number(raw.crystallization_layer) : null,
    ffn_share: raw.ffn_share != null ? Number(raw.ffn_share) : null,
    j_shift: raw.j_shift != null ? Number(raw.j_shift) : null,
    top_neuron: normalizeTopNeuron(raw.top_neuron),
    j_glimpse: normalizeGlimpse(raw.j_glimpse),
  };
}

function normalizeNextPrediction(raw: unknown): NextPrediction | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Record<string, unknown>;
  return {
    idx: r.idx != null ? Number(r.idx) : undefined,
    decision_pos: Number(r.decision_pos ?? 0),
    predicted_id: r.predicted_id != null ? Number(r.predicted_id) : null,
    predicted_str: r.predicted_str != null ? String(r.predicted_str) : null,
    prob: r.prob != null ? Number(r.prob) : null,
    logit: r.logit != null ? Number(r.logit) : null,
    top_k: normalizeCandidates(r.top_k),
    entropy: r.entropy != null ? Number(r.entropy) : null,
    ffn_share: r.ffn_share != null ? Number(r.ffn_share) : null,
    j_shift: r.j_shift != null ? Number(r.j_shift) : null,
    crystallization_layer: r.crystallization_layer != null ? Number(r.crystallization_layer) : null,
    top_neuron: normalizeTopNeuron(r.top_neuron),
    j_glimpse: normalizeGlimpse(r.j_glimpse),
  };
}

function normalizeNeuron(raw: Record<string, unknown>): PadNeuronFiring {
  const layer = Number(raw.layer ?? 0);
  const layer1 = Number(raw.layer_1based ?? layer + 1);
  const act = Number(raw.act ?? 0);
  const face = parseFace(raw.face, act);
  const gate = (raw.label_check ?? null) as Record<string, unknown> | null;
  const held = Boolean(raw.label_held_back ?? gate?.held_back ?? layer1 < 41);
  const holdReason = (raw.label_hold_reason ?? gate?.reason ?? (layer1 < 41 ? "below_layer_40" : null)) as
    | string
    | null;
  const lensWords = Array.isArray(raw.lens_words)
    ? raw.lens_words.map(String)
    : Array.isArray(raw.label_words)
      ? raw.label_words.map(String)
      : [];
  const eyeWords = Array.isArray(raw.eye_words) ? raw.eye_words.map(String) : [];
  const steerWords = Array.isArray(raw.steer_words) ? raw.steer_words.map(String) : [];
  const censusWords = Array.isArray(raw.census_words) ? raw.census_words.map(String) : [];
  const fn = (raw.field_notes ?? raw.field_note ?? null) as Record<string, unknown> | null;
  const score = Number(raw.score ?? Math.abs(act));
  const writeSize = Number(raw.write_size ?? score);
  return {
    layer,
    layer_1based: layer1,
    n: Number(raw.n ?? raw.neuron ?? 0),
    face,
    act,
    score,
    write_size: writeSize,
    name: (raw.name ?? fn?.name ?? null) as string | null,
    note: (raw.note ?? fn?.note ?? null) as string | null,
    lens_words: lensWords,
    eye_words: eyeWords,
    label_held_back: held,
    label_hold_reason: holdReason,
    label_source: (raw.words_source ?? raw.label_source ?? undefined) as string | undefined,
    steer_words: steerWords,
    census_words: censusWords,
  };
}

function normalizeContrastNeuron(raw: Record<string, unknown>): ContrastNeuronRow {
  const layer = Number(raw.layer ?? 0);
  const layer1 = Number(raw.layer_1based ?? layer + 1);
  const act = Number(raw.act ?? 0);
  const face = parseFace(raw.face, act);
  const gate = (raw.label_check ?? null) as Record<string, unknown> | null;
  const held = Boolean(raw.label_held_back ?? gate?.held_back ?? layer1 < 41);
  const lensWords = Array.isArray(raw.lens_words)
    ? raw.lens_words.map(String)
    : Array.isArray(raw.label_words)
      ? raw.label_words.map(String)
      : [];
  const eyeWords = Array.isArray(raw.eye_words) ? raw.eye_words.map(String) : [];
  return {
    layer,
    layer_1based: layer1,
    n: Number(raw.n ?? raw.neuron ?? 0),
    face,
    act,
    score: Number(raw.score ?? Math.abs(act)),
    logit_push: Number(raw.logit_push ?? raw.delta ?? 0),
    name: (raw.name ?? null) as string | null,
    lens_words: lensWords,
    eye_words: eyeWords,
    label_held_back: held,
    label_hold_reason: (raw.label_hold_reason ?? gate?.reason ?? null) as string | null,
    label_source: (raw.words_source ?? raw.label_source ?? undefined) as string | undefined,
  };
}

function normalizePhase(raw: Record<string, unknown>): ConceptPhase {
  const tb = String(raw.trust_band ?? "validated");
  const trust_band: TrustBand =
    tb === "unvalidated" || tb === "ranking_only" || tb === "validated" ? tb : "validated";
  return {
    start_layer: Number(raw.start_layer ?? 1),
    end_layer: Number(raw.end_layer ?? 1),
    top_word: String(raw.top_word ?? ""),
    alt_words: Array.isArray(raw.alt_words) ? raw.alt_words.map(String) : [],
    mean_ffn_share: Number(raw.mean_ffn_share ?? 0.5),
    trust_band,
    summary: String(raw.summary ?? ""),
  };
}

export async function fetchPadStatus(signal?: AbortSignal): Promise<PadStatus> {
  let r: Response;
  try {
    r = await fetch("/api/pad/status", { signal });
  } catch (e) {
    if ((e as Error)?.name === "AbortError") throw e;
    throw new PadApiError("Server not answering.", 0);
  }
  if (!r.ok) throw new PadApiError(await readError(r), r.status);
  return (await r.json()) as PadStatus;
}

export interface PadGenerateParams {
  prompt: string;
  chat: boolean;
  system: string;
  thinking: boolean;
  assistant_prefix?: string;
  prefix_token_ids?: number[] | null;
  sampling: SamplingSettings;
  unbounded?: boolean;
  top_alts?: number;
  logit_bias: Record<number, number>;
  pushes: PadPush[];
  stop_at_end_of_turn?: boolean;
}

function wireBias(bias: Record<number, number>): Record<string, number> {
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(bias)) {
    if (Number.isFinite(v) && v !== 0) out[String(k)] = Math.max(-20, Math.min(20, v));
  }
  return out;
}

export async function* streamPadGenerate(
  params: PadGenerateParams,
  signal: AbortSignal,
): AsyncGenerator<PadGenerateStreamEvent> {
  const unbounded = params.unbounded ?? Boolean(params.sampling.unbounded);
  const body = {
    prompt: params.prompt,
    chat: params.chat,
    system: params.system,
    thinking: params.thinking,
    assistant_prefix: params.assistant_prefix ?? "",
    prefix_token_ids: params.prefix_token_ids ?? null,
    max_new_tokens: params.sampling.max_new_tokens,
    unbounded,
    temperature: params.sampling.mode === "greedy" ? 0.0 : params.sampling.temperature,
    top_k: params.sampling.top_k,
    top_p: params.sampling.top_p,
    presence_penalty: params.sampling.presence_penalty,
    seed: params.sampling.seed,
    top_alts: params.top_alts ?? 10,
    logit_bias: wireBias(params.logit_bias),
    pushes: params.pushes.map((p) => ({
      layer: p.layer,
      neuron: p.neuron,
      mode: p.mode,
      dose: p.dose,
    })),
    stop_at_end_of_turn: params.stop_at_end_of_turn ?? true,
    stream: true,
  };

  let r: Response;
  try {
    r = await fetch("/api/pad/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (e) {
    if ((e as Error)?.name === "AbortError") throw e;
    throw new PadApiError("Server not answering.", 0);
  }
  if (!r.ok) throw new PadApiError(await readError(r), r.status);
  if (!r.body) {
    const data = (await r.json()) as {
      meta: Omit<PadGenerateMetaEvent, "type">;
      tokens: Omit<PadGenerateTokenEvent, "type">[];
      done: Omit<PadGenerateDoneEvent, "type">;
    };
    yield { type: "meta", ...data.meta };
    for (const tok of data.tokens) yield { type: "token", ...tok };
    yield { type: "done", ...data.done };
    return;
  }

  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let nl: number;
    while ((nl = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (line) yield JSON.parse(line) as PadGenerateStreamEvent;
    }
  }
  if (buf.trim()) yield JSON.parse(buf.trim()) as PadGenerateStreamEvent;
}

export interface PadTraceParams {
  token_ids?: number[] | null;
  prompt_len?: number | null;
  text?: string | null;
  chat?: boolean;
  system?: string;
  thinking?: boolean;
  truncate_tail?: boolean;
  pushes: PadPush[];
}

export async function postPadTrace(params: PadTraceParams, signal?: AbortSignal): Promise<PadTraceResult> {
  let r: Response;
  try {
    r = await fetch("/api/pad/trace", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        token_ids: params.token_ids ?? null,
        prompt_len: params.prompt_len ?? null,
        text: params.text ?? null,
        chat: params.chat ?? false,
        system: params.system ?? "",
        thinking: params.thinking ?? false,
        truncate_tail: Boolean(params.truncate_tail),
        pushes: params.pushes.map((p) => ({
          layer: p.layer,
          neuron: p.neuron,
          mode: p.mode,
          dose: p.dose,
        })),
      }),
      signal,
    });
  } catch (e) {
    if ((e as Error)?.name === "AbortError") throw e;
    throw new PadApiError("Server not answering.", 0);
  }
  if (!r.ok) throw new PadApiError(await readError(r), r.status);
  const raw = (await r.json()) as Record<string, unknown>;
  const rawTokens = Array.isArray(raw.tokens) ? (raw.tokens as Record<string, unknown>[]) : [];
  return {
    trace_id: String(raw.trace_id ?? ""),
    n_layers: Number(raw.n_layers ?? 0),
    n_tokens: Number(raw.n_tokens ?? rawTokens.length),
    prompt_len: Number(raw.prompt_len ?? 0),
    elapsed_ms: Number(raw.elapsed_ms ?? 0),
    stand_in: Boolean(raw.stand_in),
    truncated: Boolean(raw.truncated),
    traced_offset: raw.traced_offset != null ? Number(raw.traced_offset) : 0,
    lens: (raw.lens ?? null) as Record<string, unknown> | null,
    tokens: rawTokens.map((t, i) => normalizeTraceToken(t, i)),
    next_prediction: normalizeNextPrediction(raw.next_prediction),
  };
}

export async function fetchPadToken(
  tokenIdx: number,
  opts: {
    traceId?: string | null;
    topNeurons?: number;
    rankBy?: NeuronRankBy;
    layerLo?: number;
    layerHi?: number;
  },
  signal?: AbortSignal,
): Promise<PadTokenInspection> {
  const qs = new URLSearchParams();
  if (opts.traceId) qs.set("trace_id", opts.traceId);
  if (opts.topNeurons != null) qs.set("top_neurons", String(opts.topNeurons));
  if (opts.rankBy) qs.set("rank_by", opts.rankBy);
  if (opts.layerLo != null) qs.set("layer_lo", String(opts.layerLo));
  if (opts.layerHi != null) qs.set("layer_hi", String(opts.layerHi));
  const r = await fetch(`/api/pad/token/${tokenIdx}?${qs.toString()}`, { signal });
  if (!r.ok) throw new PadApiError(await readError(r), r.status);
  const raw = (await r.json()) as Record<string, unknown>;
  const rawPrev = (raw.prev_token ?? raw.read_token ?? raw.context_token ?? null) as Record<string, unknown> | null;
  const rawChosen = (raw.chosen_token ?? raw.target_token ?? raw.next_token ?? null) as Record<string, unknown> | null;
  return {
    trace_id: raw.trace_id != null ? String(raw.trace_id) : undefined,
    token_idx: Number(raw.token_idx ?? tokenIdx),
    decision_pos: raw.decision_pos != null ? Number(raw.decision_pos) : tokenIdx > 0 ? tokenIdx - 1 : null,
    is_bos: Boolean(raw.is_bos ?? tokenIdx === 0),
    is_next_prediction: Boolean(raw.is_next_predicted ?? raw.is_next_prediction),
    prev_token: rawPrev
      ? {
          idx: rawPrev.idx != null ? Number(rawPrev.idx) : rawPrev.pos != null ? Number(rawPrev.pos) : undefined,
          id: Number(rawPrev.id ?? 0),
          str: String(rawPrev.str ?? ""),
          role: rawPrev.role as PadTokenRole | undefined,
          in_thought: Boolean(rawPrev.in_thought),
        }
      : null,
    chosen_token: rawChosen
      ? {
          id: Number(rawChosen.id ?? 0),
          str: String(rawChosen.str ?? ""),
          prob: Number(rawChosen.prob ?? 0),
          logit: Number(rawChosen.logit ?? 0),
          rank: Number(rawChosen.rank ?? 1),
        }
      : null,
    entropy: raw.entropy != null ? Number(raw.entropy) : null,
    rank_by: (raw.rank_by === "score" ? "score" : "write") as NeuronRankBy,
    scale_source: raw.scale_source != null ? String(raw.scale_source) : undefined,
    top_k: normalizeCandidates(raw.top_k),
    runner_tokens: Array.isArray(raw.runner_tokens)
      ? (raw.runner_tokens as { id: number; str: string }[])
      : [],
    crystallization_layer: raw.crystallization_layer != null ? Number(raw.crystallization_layer) : null,
    thought_summary: String(raw.thought_summary ?? ""),
    phases: Array.isArray(raw.phases)
      ? (raw.phases as Record<string, unknown>[]).map(normalizePhase)
      : [],
    layers: Array.isArray(raw.layers) ? (raw.layers as PadTokenInspection["layers"]) : [],
    neurons: Array.isArray(raw.neurons)
      ? (raw.neurons as Record<string, unknown>[]).map(normalizeNeuron)
      : [],
  };
}

export async function fetchPadContrast(
  tokenIdx: number,
  opts: { traceId?: string | null; altId: number },
  signal?: AbortSignal,
): Promise<ContrastResult> {
  const qs = new URLSearchParams({ alt_id: String(opts.altId) });
  if (opts.traceId) qs.set("trace_id", opts.traceId);
  const r = await fetch(`/api/pad/contrast/${tokenIdx}?${qs.toString()}`, { signal });
  if (!r.ok) throw new PadApiError(await readError(r), r.status);
  const raw = (await r.json()) as Record<string, unknown>;
  return {
    trace_id: String(raw.trace_id ?? ""),
    token_idx: Number(raw.token_idx ?? tokenIdx),
    decision_pos: Number(raw.decision_pos ?? Math.max(0, tokenIdx - 1)),
    chosen: raw.chosen as ContrastResult["chosen"],
    alt: raw.alt as ContrastResult["alt"],
    logit_gap: Number(raw.logit_gap ?? 0),
    summary: String(raw.summary ?? ""),
    layers: Array.isArray(raw.layers) ? (raw.layers as ContrastResult["layers"]) : [],
    pro_chosen: Array.isArray(raw.pro_chosen)
      ? (raw.pro_chosen as Record<string, unknown>[]).map(normalizeContrastNeuron)
      : [],
    pro_alt: Array.isArray(raw.pro_alt)
      ? (raw.pro_alt as Record<string, unknown>[]).map(normalizeContrastNeuron)
      : [],
  };
}

export async function fetchPadNeuronTrace(
  traceId: string,
  layer: number,
  n: number,
  signal?: AbortSignal,
): Promise<NeuronTraceResult> {
  const qs = new URLSearchParams({
    trace_id: traceId,
    layer: String(layer),
    n: String(n),
  });
  const r = await fetch(`/api/pad/neuron_trace?${qs.toString()}`, { signal });
  if (!r.ok) throw new PadApiError(await readError(r), r.status);
  return (await r.json()) as NeuronTraceResult;
}

export async function fetchPadAttention(
  tokenIdx: number,
  opts: { traceId?: string | null; layer: number },
  signal?: AbortSignal,
): Promise<AttentionResult> {
  const qs = new URLSearchParams({ layer: String(opts.layer) });
  if (opts.traceId) qs.set("trace_id", opts.traceId);
  const r = await fetch(`/api/pad/attention/${tokenIdx}?${qs.toString()}`, { signal });
  if (!r.ok) throw new PadApiError(await readError(r), r.status);
  const raw = (await r.json()) as Record<string, unknown>;
  return {
    trace_id: String(raw.trace_id ?? ""),
    token_idx: Number(raw.token_idx ?? tokenIdx),
    decision_pos: Number(raw.decision_pos ?? raw.pos ?? Math.max(0, tokenIdx - 1)),
    layer: Number(raw.layer ?? opts.layer),
    layer_1based: Number(raw.layer_1based ?? opts.layer + 1),
    is_global: Boolean(raw.is_global),
    n_heads: Number(raw.n_heads ?? 0),
    mean_weights: Array.isArray(raw.mean_weights) ? raw.mean_weights.map(Number) : [],
    top_heads: Array.isArray(raw.top_heads) ? (raw.top_heads as AttentionResult["top_heads"]) : [],
  };
}
