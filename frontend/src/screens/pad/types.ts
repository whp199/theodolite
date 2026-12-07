/**
 * Wire & UI types for the Mind Pad (Mikupad-style Thinking Microscope).
 * Target-token aligned: inspecting token `idx` (1..T) examines `decision_pos = idx - 1`
 * (why token `idx` was chosen, or for `idx === T` what the model predicts next).
 */

export type PadTokenRole = "template" | "prompt" | "thought" | "answer";

export type PadOverlayMode =
  | "confidence"
  | "depth"
  | "memory_context"
  | "pivot"
  | "neuron_spotlight";

export type MicroscopeTab = "alternatives" | "contrast" | "ascent" | "neurons" | "attention";

export type NeuronRankBy = "write" | "score";

export type TrustBand = "unvalidated" | "ranking_only" | "validated";

export interface PadStatus {
  ready: boolean;
  model_id: string;
  n_layers: number;
  d_ff: number;
  d_model: number;
  vocab_size: number;
  stand_in: boolean;
  has_atlas_index: boolean;
  has_trace: boolean;
  trace_id: string | null;
  active_vault_edits: number;
  lens: Record<string, unknown> | null;
}

export interface TopCandidate {
  id: number;
  str: string;
  prob: number;
  logit: number;
}

export interface PadPush {
  layer: number; // 0-based
  neuron: number | null;
  mode: "add" | "mul" | "act";
  dose: number;
}

export interface SamplingSettings {
  mode: "greedy" | "sampled";
  temperature: number;
  top_k: number;
  top_p: number;
  presence_penalty: number;
  max_new_tokens: number;
  unbounded: boolean;
  seed: number | null;
}

export interface TopNeuronSummary {
  layer: number; // 0-based
  layer_1based: number;
  n: number;
  face: 1 | -1;
  score: number;
  write_size?: number | null;
  act: number;
  label: string | null;
  words?: string[];
}

export interface JGlimpsePoint {
  layer: number;
  layer_1based: number;
  id?: number;
  str: string;
  prob?: number;
}

export interface PadToken {
  idx: number;
  id: number;
  str: string;
  role: PadTokenRole;
  is_template: boolean;
  in_thought: boolean;
  is_stop?: boolean;
  /** Position `idx - 1` where the model decided this token (null for idx === 0). */
  decision_pos: number | null;
  /** Probability of this token when decided at `idx - 1`. */
  prob: number | null;
  logit: number | null;
  /** Shannon entropy in bits at `idx - 1`. */
  entropy: number | null;
  surprisal: number | null;
  rank: number | null;
  /** Top competing candidates at `idx - 1` for this token slot. */
  top_k: TopCandidate[];
  crystallization_layer?: number | null; // 1-based
  ffn_share?: number | null; // 0..1
  j_shift?: number | null; // 0..2
  top_neuron?: TopNeuronSummary | null;
  j_glimpse?: JGlimpsePoint[];
}

export interface NextPrediction {
  idx?: number;
  decision_pos: number;
  predicted_id?: number | null;
  predicted_str?: string | null;
  prob?: number | null;
  logit?: number | null;
  top_k: TopCandidate[];
  entropy: number | null;
  ffn_share: number | null;
  j_shift: number | null;
  crystallization_layer: number | null;
  top_neuron: TopNeuronSummary | null;
  j_glimpse?: JGlimpsePoint[];
}

export interface PadGenerateMetaEvent {
  type: "meta";
  prompt_token_ids: number[];
  prompt_tokens: {
    id: number;
    str: string;
    role?: PadTokenRole;
    is_template?: boolean;
    in_thought?: boolean;
  }[];
  n_prompt: number;
  seed: number | null;
  thinking: boolean;
  unbounded?: boolean;
  effective_max_tokens?: number;
}

export interface PadGenerateTokenEvent {
  type: "token";
  index: number;
  pos: number;
  id: number;
  str: string;
  role?: PadTokenRole;
  prob: number;
  logit: number;
  entropy: number;
  in_thought: boolean;
  is_template?: boolean;
  is_stop: boolean;
  top_k: TopCandidate[];
}

export interface PadGenerateDoneEvent {
  type: "done";
  stop_reason: string;
  n_generated: number;
  elapsed_ms: number;
  all_token_ids: number[];
}

export interface PadGenerateErrorEvent {
  type: "error";
  detail: string;
}

export type PadGenerateStreamEvent =
  | PadGenerateMetaEvent
  | PadGenerateTokenEvent
  | PadGenerateDoneEvent
  | PadGenerateErrorEvent;

export interface PadTraceResult {
  trace_id: string;
  n_layers: number;
  n_tokens: number;
  prompt_len: number;
  elapsed_ms: number;
  stand_in: boolean;
  truncated: boolean;
  traced_offset: number;
  lens: Record<string, unknown> | null;
  tokens: PadToken[];
  next_prediction: NextPrediction | null;
}

export interface ConceptPhase {
  start_layer: number; // 1-based
  end_layer: number; // 1-based
  top_word: string;
  alt_words: string[];
  mean_ffn_share: number;
  trust_band: TrustBand;
  summary: string;
}

export interface LayerReading {
  layer: number; // 0-based
  layer_1based: number;
  is_global: boolean;
  trust_band: TrustBand;
  jpp_top: TopCandidate[];
  eye_top: TopCandidate[];
  chosen_jpp_prob: number;
  chosen_jpp_rank: number | null;
  chosen_eye_prob: number;
  runners_jpp_prob: number[];
  attn_norm: number;
  ffn_norm: number;
  ffn_share: number;
  resid_norm: number;
  j2d: [number, number];
}

export interface PadNeuronFiring {
  layer: number; // 0-based
  layer_1based: number;
  n: number;
  face: 1 | -1;
  act: number;
  score: number;
  write_size: number;
  name?: string | null;
  note?: string | null;
  lens_words: string[];
  eye_words: string[];
  label_held_back: boolean;
  label_hold_reason?: string | null;
  label_source?: "atlas" | "on_the_fly" | string;
  steer_words: string[];
  census_words: string[];
}

export interface TokenRef {
  idx?: number;
  id: number;
  str: string;
  role?: PadTokenRole;
  in_thought?: boolean;
}

export interface ChosenTokenInfo {
  id: number;
  str: string;
  prob: number;
  logit: number;
  rank: number;
}

export interface PadTokenInspection {
  trace_id?: string;
  token_idx: number;
  decision_pos: number | null;
  is_bos?: boolean;
  is_next_prediction?: boolean;
  prev_token: TokenRef | null;
  chosen_token: ChosenTokenInfo | null;
  entropy: number | null;
  rank_by: NeuronRankBy;
  scale_source?: string;
  top_k: TopCandidate[];
  runner_tokens: { id: number; str: string }[];
  crystallization_layer: number | null;
  thought_summary: string;
  phases: ConceptPhase[];
  layers: LayerReading[];
  neurons: PadNeuronFiring[];
}

export interface ContrastLayerRow {
  layer: number; // 0-based
  layer_1based: number;
  is_global: boolean;
  trust_band: TrustBand;
  attn_delta: number;
  ffn_delta: number;
  total_delta: number;
  cum_jpp_logit_diff: number;
}

export interface ContrastNeuronRow {
  layer: number; // 0-based
  layer_1based: number;
  n: number;
  face: 1 | -1;
  act: number;
  score: number;
  logit_push: number;
  name?: string | null;
  lens_words: string[];
  eye_words: string[];
  label_held_back: boolean;
  label_hold_reason?: string | null;
  label_source?: string;
}

export interface ContrastResult {
  trace_id: string;
  token_idx: number;
  decision_pos: number;
  chosen: { id: number; str: string; prob: number; logit: number };
  alt: { id: number; str: string; prob: number; logit: number };
  logit_gap: number;
  summary: string;
  layers: ContrastLayerRow[];
  pro_chosen: ContrastNeuronRow[];
  pro_alt: ContrastNeuronRow[];
}

export interface NeuronTraceResult {
  trace_id: string;
  layer: number;
  layer_1based: number;
  n: number;
  name: string | null;
  acts: number[];
  scores: number[];
  decision_acts?: (number | null)[];
  decision_scores?: (number | null)[];
  next_act?: number | null;
  next_score?: number | null;
  max_abs_score: number;
}

export interface AttentionHeadRow {
  head: number;
  peak_pos: number;
  peak_weight: number;
  weights: number[];
}

export interface AttentionResult {
  trace_id: string;
  token_idx: number;
  decision_pos: number;
  layer: number;
  layer_1based: number;
  is_global: boolean;
  n_heads: number;
  mean_weights: number[];
  top_heads: AttentionHeadRow[];
}

export interface BranchRecord {
  id: string;
  parentId: string | null;
  label: string;
  forkIdx: number | null;
  createdAt: number;
  chat: boolean;
  system: string;
  thinking: boolean;
  prompt: string;
  tokens: PadToken[];
  nextPrediction: NextPrediction | null;
  promptLen: number;
  selectedIdx: number | null;
  logitBias: Record<number, number>;
  pushes: PadPush[];
  traceId: string | null;
  isDemoMode: boolean;
  nLayers: number;
}

export interface PadExport {
  version: 2;
  exported_at: string;
  chat: boolean;
  system: string;
  thinking: boolean;
  prompt: string;
  sampling: SamplingSettings;
  logitBias: Record<number, number>;
  pushes: PadPush[];
  tokens: PadToken[];
  nextPrediction: NextPrediction | null;
  promptLen: number;
  nLayers: number;
}
