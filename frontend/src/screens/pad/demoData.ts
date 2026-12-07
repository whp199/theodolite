import type {
  AttentionResult,
  ConceptPhase,
  ContrastLayerRow,
  ContrastNeuronRow,
  ContrastResult,
  LayerReading,
  PadNeuronFiring,
  PadToken,
  PadTokenInspection,
  PadTokenRole,
  NeuronRankBy,
  NeuronTraceResult,
  NextPrediction,
  TopCandidate,
  TrustBand,
} from "./types";

export const PAD_DEMO_TRACE_ID = "pad-demo-gemma4-31b";
export const PAD_DEMO_N_LAYERS = 60;
export const PAD_DEMO_PROMPT =
  "Who wrote Pride and Prejudice, and why does Darcy’s letter change Elizabeth’s mind?";
export const PAD_DEMO_SYSTEM = "Answer concisely and cite the turning point in the novel.";

interface DemoPieceSpec {
  id: number;
  str: string;
  role: PadTokenRole;
  is_template?: boolean;
  in_thought?: boolean;
  prob?: number;
  entropy?: number;
  cryst?: number;
  ffn?: number;
  jShift?: number;
  alts?: [string, number][];
  earlyWords?: [string, string, string];
  neuronLayer1?: number;
  neuronIdx?: number;
  neuronFace?: 1 | -1;
  neuronScore?: number;
  neuronTag?: string;
  summaryHint?: string;
}

/**
 * Target-token aligned Pride & Prejudice demo sequence.
 * Includes authentic chat-template framing (folded cleanly by default), multi-piece BPE words
 * ("Pre"+"judice", "Eliz"+"abeth", "ex"+"posing") to verify seamless typography, a collapsible
 * <|channel>thought trace, and the rich "forces" vs "changes" pivot token.
 */
const DEMO_SPECS: DemoPieceSpec[] = [
  // Template framing before prompt
  { id: 2, str: "<bos>", role: "template", is_template: true },
  { id: 105, str: "<|turn>", role: "template", is_template: true },
  { id: 2364, str: "user\n", role: "template", is_template: true },

  // Prompt tokens
  {
    id: 500, str: "Who", role: "prompt", prob: 0.88, entropy: 0.62, cryst: 19, ffn: 0.45, jShift: 0.08,
    alts: [["Who", 0.88], ["What", 0.06], ["Which", 0.03]],
    earlyWords: ["Question", "Who", "Who"],
    neuronLayer1: 42, neuronIdx: 1840, neuronFace: 1, neuronScore: 0.72, neuronTag: "interrogative · person",
  },
  {
    id: 501, str: " wrote", role: "prompt", prob: 0.74, entropy: 1.04, cryst: 28, ffn: 0.61, jShift: 0.14,
    alts: [[" wrote", 0.74], [" authored", 0.14], [" is", 0.06]],
    earlyWords: ["did", "wrote", "wrote"],
    neuronLayer1: 48, neuronIdx: 9104, neuronFace: 1, neuronScore: 0.86, neuronTag: "authorship · literary",
  },
  {
    id: 502, str: " Pride", role: "prompt", prob: 0.87, entropy: 0.58, cryst: 26, ffn: 0.71, jShift: 0.11,
    alts: [[" Pride", 0.87], [" Sense", 0.05], [" Emma", 0.03]],
    earlyWords: ["the", "Pride", "Pride"],
    neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronScore: 1.18, neuronTag: "Austen · novel title",
  },
  {
    id: 503, str: " and", role: "prompt", prob: 0.99, entropy: 0.09, cryst: 14, ffn: 0.54, jShift: 0.04,
    alts: [[" and", 0.99], [" &", 0.005], [",", 0.002]],
    earlyWords: ["and", "and", "and"],
    neuronLayer1: 35, neuronIdx: 412, neuronFace: 1, neuronScore: 0.56, neuronTag: "title conjunction",
  },
  {
    id: 504, str: " Pre", role: "prompt", prob: 0.98, entropy: 0.14, cryst: 17, ffn: 0.77, jShift: 0.05,
    alts: [[" Pre", 0.98], [" Sens", 0.01], [" Per", 0.005]],
    earlyWords: ["Pre", "Pre", "Pre"],
    neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronScore: 1.26, neuronTag: "Austen · novel title",
  },
  {
    id: 505, str: "judice", role: "prompt", prob: 0.997, entropy: 0.03, cryst: 12, ffn: 0.79, jShift: 0.03,
    alts: [["judice", 0.997], ["cision", 0.001], ["sence", 0.001]],
    earlyWords: ["judice", "judice", "judice"],
    neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronScore: 1.38, neuronTag: "Austen · novel title",
  },
  {
    id: 506, str: ",", role: "prompt", prob: 0.84, entropy: 0.68, cryst: 22, ffn: 0.42, jShift: 0.09,
    alts: [[",", 0.84], ["?", 0.11], [" —", 0.02]],
    earlyWords: [",", ",", ","],
    neuronLayer1: 33, neuronIdx: 2201, neuronFace: 1, neuronScore: 0.54, neuronTag: "clause boundary",
  },
  {
    id: 507, str: " and", role: "prompt", prob: 0.92, entropy: 0.36, cryst: 20, ffn: 0.44, jShift: 0.07,
    alts: [[" and", 0.92], [" what", 0.03], [" how", 0.02]],
    earlyWords: ["and", "and", "and"],
    neuronLayer1: 41, neuronIdx: 7710, neuronFace: 1, neuronScore: 0.51, neuronTag: "compound question",
  },
  {
    id: 508, str: " why", role: "prompt", prob: 0.81, entropy: 0.82, cryst: 29, ffn: 0.47, jShift: 0.16,
    alts: [[" why", 0.81], [" how", 0.14], [" what", 0.02]],
    earlyWords: ["how", "why", "why"],
    neuronLayer1: 45, neuronIdx: 4412, neuronFace: 1, neuronScore: 0.79, neuronTag: "causal explanation",
  },
  {
    id: 509, str: " does", role: "prompt", prob: 0.94, entropy: 0.28, cryst: 21, ffn: 0.41, jShift: 0.06,
    alts: [[" does", 0.94], [" did", 0.04], [" is", 0.01]],
    earlyWords: ["does", "does", "does"],
    neuronLayer1: 44, neuronIdx: 3019, neuronFace: 1, neuronScore: 0.62, neuronTag: "literary present tense",
  },
  {
    id: 510, str: " Darcy", role: "prompt", prob: 0.89, entropy: 0.50, cryst: 27, ffn: 0.69, jShift: 0.12,
    alts: [[" Darcy", 0.89], [" Mr.", 0.07], [" Fitzwilliam", 0.02]],
    earlyWords: ["Mr", "Darcy", "Darcy"],
    neuronLayer1: 54, neuronIdx: 15491, neuronFace: 1, neuronScore: 1.09, neuronTag: "Regency persona · Darcy",
  },
  {
    id: 511, str: "’s", role: "prompt", prob: 0.96, entropy: 0.18, cryst: 19, ffn: 0.49, jShift: 0.05,
    alts: [["’s", 0.96], ["'s", 0.03], [" letter", 0.004]],
    earlyWords: ["'s", "’s", "’s"],
    neuronLayer1: 31, neuronIdx: 880, neuronFace: 1, neuronScore: 0.48, neuronTag: "possessive link",
  },
  {
    id: 512, str: " letter", role: "prompt", prob: 0.93, entropy: 0.31, cryst: 26, ffn: 0.64, jShift: 0.10,
    alts: [[" letter", 0.93], [" proposal", 0.04], [" confession", 0.01]],
    earlyWords: ["note", "letter", "letter"],
    neuronLayer1: 49, neuronIdx: 16220, neuronFace: 1, neuronScore: 1.15, neuronTag: "epistolary evidence",
  },
  {
    id: 513, str: " change", role: "prompt", prob: 0.84, entropy: 0.66, cryst: 31, ffn: 0.45, jShift: 0.19,
    alts: [[" change", 0.84], [" alter", 0.08], [" shift", 0.04]],
    earlyWords: ["affect", "change", "change"],
    neuronLayer1: 51, neuronIdx: 5313, neuronFace: 1, neuronScore: 0.95, neuronTag: "belief revision · pivot",
  },
  {
    id: 514, str: " Eliz", role: "prompt", prob: 0.95, entropy: 0.24, cryst: 24, ffn: 0.63, jShift: 0.09,
    alts: [[" Eliz", 0.95], [" Liz", 0.02], [" Benn", 0.01]],
    earlyWords: ["her", "Eliz", "Eliz"],
    neuronLayer1: 54, neuronIdx: 15491, neuronFace: -1, neuronScore: 0.88, neuronTag: "listener stance · Elizabeth",
  },
  {
    id: 515, str: "abeth", role: "prompt", prob: 0.998, entropy: 0.02, cryst: 11, ffn: 0.67, jShift: 0.02,
    alts: [["abeth", 0.998], ["a", 0.001], ["abet", 0.0005]],
    earlyWords: ["abeth", "abeth", "abeth"],
    neuronLayer1: 54, neuronIdx: 15491, neuronFace: -1, neuronScore: 0.91, neuronTag: "listener stance · Elizabeth",
  },
  {
    id: 516, str: "’s mind?", role: "prompt", prob: 0.87, entropy: 0.55, cryst: 30, ffn: 0.43, jShift: 0.18,
    alts: [["’s mind?", 0.87], ["’s view?", 0.06], ["’s opinion?", 0.04]],
    earlyWords: ["opinion", "mind", "’s mind?"],
    neuronLayer1: 51, neuronIdx: 5313, neuronFace: 1, neuronScore: 1.04, neuronTag: "epistemic shift",
  },

  // Template framing entering model + thought channel
  { id: 106, str: "<turn|>", role: "template", is_template: true },
  { id: 105, str: "<|turn>", role: "template", is_template: true },
  { id: 4368, str: "model\n", role: "template", is_template: true },
  { id: 110, str: "<|channel>", role: "template", is_template: true },
  { id: 111, str: "thought\n", role: "template", is_template: true },

  // Inner thought tokens
  {
    id: 601, str: "Two", role: "thought", in_thought: true, prob: 0.52, entropy: 1.92, cryst: 43, ffn: 0.41, jShift: 0.36,
    alts: [["Two", 0.52], ["The", 0.24], ["First", 0.12], ["Jane", 0.06], ["1.", 0.03]],
    earlyWords: ["Jane", "First", "Two"],
    neuronLayer1: 47, neuronIdx: 6210, neuronFace: 1, neuronScore: 1.12, neuronTag: "planning · two-part outline",
    summaryHint: "Inside the thought channel, the model pivoted from immediately printing 'Jane Austen' to planning a two-part answer.",
  },
  {
    id: 602, str: " questions:", role: "thought", in_thought: true, prob: 0.86, entropy: 0.61, cryst: 33, ffn: 0.39, jShift: 0.14,
    alts: [[" questions:", 0.86], [" parts:", 0.08], [" items:", 0.03]],
    earlyWords: ["parts", "questions:", "questions:"],
    neuronLayer1: 47, neuronIdx: 6210, neuronFace: 1, neuronScore: 0.96, neuronTag: "planning · two-part outline",
  },
  {
    id: 603, str: " author", role: "thought", in_thought: true, prob: 0.78, entropy: 0.94, cryst: 36, ffn: 0.44, jShift: 0.18,
    alts: [[" author", 0.78], [" 1)", 0.11], [" Austen", 0.06]],
    earlyWords: ["who", "author", "author"],
    neuronLayer1: 48, neuronIdx: 9104, neuronFace: 1, neuronScore: 0.89, neuronTag: "authorship · literary",
  },
  {
    id: 604, str: " (Jane", role: "thought", in_thought: true, prob: 0.68, entropy: 1.18, cryst: 39, ffn: 0.74, jShift: 0.21,
    alts: [[" (Jane", 0.68], [" is", 0.16], [" —", 0.09], [":", 0.04]],
    earlyWords: ["Jane", "Austen", " (Jane"],
    neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronScore: 1.41, neuronTag: "Austen · novel title",
  },
  {
    id: 605, str: " Austen)", role: "thought", in_thought: true, prob: 0.98, entropy: 0.12, cryst: 22, ffn: 0.81, jShift: 0.06,
    alts: [[" Austen)", 0.98], [" Austen,", 0.01], [" Austen.", 0.005]],
    earlyWords: ["Austen", "Austen)", "Austen)"],
    neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronScore: 1.56, neuronTag: "Austen · novel title",
  },
  {
    id: 606, str: " and", role: "thought", in_thought: true, prob: 0.89, entropy: 0.49, cryst: 25, ffn: 0.37, jShift: 0.10,
    alts: [[" and", 0.89], [";", 0.06], [",", 0.03]],
    earlyWords: ["and", "and", "and"],
    neuronLayer1: 47, neuronIdx: 6210, neuronFace: 1, neuronScore: 0.65, neuronTag: "planning · two-part outline",
  },
  {
    id: 607, str: " Wickham", role: "thought", in_thought: true, prob: 0.41, entropy: 2.15, cryst: 48, ffn: 0.66, jShift: 0.44,
    alts: [[" Wickham", 0.41], [" the", 0.22], [" Bingley", 0.19], [" why", 0.10], [" two", 0.04]],
    earlyWords: ["truth", "Bingley", "Wickham"],
    neuronLayer1: 55, neuronIdx: 18402, neuronFace: 1, neuronScore: 1.48, neuronTag: "Wickham · deceit recall",
    summaryHint: "High-entropy competition between 'Bingley' and 'Wickham'; FFN memory crystallized 'Wickham' late at layer 48.",
  },
  {
    id: 608, str: " +", role: "thought", in_thought: true, prob: 0.63, entropy: 1.32, cryst: 41, ffn: 0.36, jShift: 0.24,
    alts: [[" +", 0.63], [" &", 0.19], [" and", 0.12]],
    earlyWords: ["and", "and", " +"],
    neuronLayer1: 47, neuronIdx: 6210, neuronFace: 1, neuronScore: 0.71, neuronTag: "planning · two-part outline",
  },
  {
    id: 609, str: " Bingley", role: "thought", in_thought: true, prob: 0.94, entropy: 0.29, cryst: 30, ffn: 0.72, jShift: 0.11,
    alts: [[" Bingley", 0.94], [" Jane", 0.04], [" his", 0.01]],
    earlyWords: ["Jane", "Bingley", "Bingley"],
    neuronLayer1: 49, neuronIdx: 16220, neuronFace: 1, neuronScore: 1.21, neuronTag: "epistolary evidence",
  },
  {
    id: 610, str: " explanations.", role: "thought", in_thought: true, prob: 0.74, entropy: 1.05, cryst: 38, ffn: 0.45, jShift: 0.21,
    alts: [[" explanations.", 0.74], [" facts.", 0.14], [" defence.", 0.06]],
    earlyWords: ["reasons", "facts", "explanations."],
    neuronLayer1: 49, neuronIdx: 16220, neuronFace: 1, neuronScore: 0.99, neuronTag: "epistolary evidence",
  },

  // Template closing thought channel
  { id: 112, str: "<channel|>", role: "template", is_template: true },

  // Answer tokens
  {
    id: 701, str: "Jane", role: "answer", prob: 0.93, entropy: 0.34, cryst: 29, ffn: 0.76, jShift: 0.15,
    alts: [["Jane", 0.93], ["Pride", 0.04], ["The", 0.02]],
    earlyWords: ["The", "Jane", "Jane"],
    neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronScore: 1.44, neuronTag: "Austen · novel title",
    summaryHint: "Feed-forward memory dominates (76%), retrieving 'Jane' directly from factual associations with 'Pride and Prejudice'.",
  },
  {
    id: 702, str: " Austen", role: "answer", prob: 0.996, entropy: 0.04, cryst: 17, ffn: 0.82, jShift: 0.03,
    alts: [[" Austen", 0.996], [" Austen’s", 0.002], [" Eyre", 0.001]],
    earlyWords: ["Austen", "Austen", "Austen"],
    neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronScore: 1.62, neuronTag: "Austen · novel title",
  },
  {
    id: 703, str: " wrote", role: "answer", prob: 0.91, entropy: 0.41, cryst: 26, ffn: 0.48, jShift: 0.08,
    alts: [[" wrote", 0.91], [" is", 0.05], [" published", 0.02]],
    earlyWords: ["wrote", "wrote", "wrote"],
    neuronLayer1: 48, neuronIdx: 9104, neuronFace: 1, neuronScore: 0.91, neuronTag: "authorship · literary",
  },
  {
    id: 704, str: " Pride", role: "answer", prob: 0.86, entropy: 0.59, cryst: 28, ffn: 0.42, jShift: 0.11,
    alts: [[" Pride", 0.86], [" the", 0.09], [" it", 0.03]],
    earlyWords: ["the", "Pride", "Pride"],
    neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronScore: 1.10, neuronTag: "Austen · novel title",
  },
  {
    id: 705, str: " and", role: "answer", prob: 0.99, entropy: 0.06, cryst: 15, ffn: 0.52, jShift: 0.03,
    alts: [[" and", 0.99], [" &", 0.004], [",", 0.002]],
    earlyWords: ["and", "and", "and"],
    neuronLayer1: 35, neuronIdx: 412, neuronFace: 1, neuronScore: 0.44, neuronTag: "title conjunction",
  },
  {
    id: 706, str: " Prejudice", role: "answer", prob: 0.995, entropy: 0.04, cryst: 16, ffn: 0.74, jShift: 0.04,
    alts: [[" Prejudice", 0.995], [" Sensibility", 0.002], [" Persuasion", 0.001]],
    earlyWords: ["Prejudice", "Prejudice", "Prejudice"],
    neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronScore: 1.28, neuronTag: "Austen · novel title",
  },
  {
    id: 707, str: ".", role: "answer", prob: 0.72, entropy: 1.04, cryst: 34, ffn: 0.41, jShift: 0.19,
    alts: [[".", 0.72], [" (", 0.16], [",", 0.08]],
    earlyWords: ["(", ".", "."],
    neuronLayer1: 33, neuronIdx: 2201, neuronFace: 1, neuronScore: 0.62, neuronTag: "clause boundary",
  },
  {
    id: 708, str: " Darcy’s", role: "answer", prob: 0.69, entropy: 1.24, cryst: 36, ffn: 0.34, jShift: 0.23,
    alts: [[" Darcy’s", 0.69], [" In", 0.15], [" His", 0.11]],
    earlyWords: ["The", "His", "Darcy’s"],
    neuronLayer1: 54, neuronIdx: 15491, neuronFace: 1, neuronScore: 1.07, neuronTag: "Regency persona · Darcy",
  },
  {
    id: 709, str: " letter", role: "answer", prob: 0.95, entropy: 0.25, cryst: 24, ffn: 0.38, jShift: 0.07,
    alts: [[" letter", 0.95], [" long", 0.03], [" explanation", 0.01]],
    earlyWords: ["letter", "letter", "letter"],
    neuronLayer1: 49, neuronIdx: 16220, neuronFace: 1, neuronScore: 1.19, neuronTag: "epistolary evidence",
  },
  {
    id: 710, str: " forces", role: "answer", prob: 0.38, entropy: 2.38, cryst: 49, ffn: 0.44, jShift: 0.46,
    alts: [
      [" forces", 0.38],
      [" changes", 0.25],
      [" dismantles", 0.16],
      [" reveals", 0.12],
      [" shows", 0.04],
      [" compels", 0.024],
      [" leads", 0.013],
      [" makes", 0.008],
    ],
    earlyWords: ["shows", "changes", "forces"],
    neuronLayer1: 51, neuronIdx: 5313, neuronFace: 1, neuronScore: 1.38, neuronTag: "belief revision · pivot",
    summaryHint:
      "Late J-space pivot at layer 49: attention gathered the narrative stakes while 'changes' yielded to the sharper verb 'forces' (+0.42 logit lead).",
  },
  {
    id: 711, str: " Eliz", role: "answer", prob: 0.92, entropy: 0.36, cryst: 28, ffn: 0.32, jShift: 0.09,
    alts: [[" Eliz", 0.92], [" her", 0.06], [" Liz", 0.01]],
    earlyWords: ["her", "Eliz", "Eliz"],
    neuronLayer1: 54, neuronIdx: 15491, neuronFace: -1, neuronScore: 0.94, neuronTag: "listener stance · Elizabeth",
  },
  {
    id: 712, str: "abeth", role: "answer", prob: 0.998, entropy: 0.02, cryst: 11, ffn: 0.65, jShift: 0.02,
    alts: [["abeth", 0.998], ["a", 0.001], ["abet", 0.0005]],
    earlyWords: ["abeth", "abeth", "abeth"],
    neuronLayer1: 54, neuronIdx: 15491, neuronFace: -1, neuronScore: 0.92, neuronTag: "listener stance · Elizabeth",
  },
  {
    id: 713, str: " to", role: "answer", prob: 0.96, entropy: 0.19, cryst: 21, ffn: 0.43, jShift: 0.06,
    alts: [[" to", 0.96], [" into", 0.02], [" back", 0.01]],
    earlyWords: ["to", "to", "to"],
    neuronLayer1: 37, neuronIdx: 1904, neuronFace: 1, neuronScore: 0.45, neuronTag: "infinitive bridge",
  },
  {
    id: 714, str: " confront", role: "answer", prob: 0.47, entropy: 1.98, cryst: 46, ffn: 0.49, jShift: 0.38,
    alts: [[" confront", 0.47], [" question", 0.24], [" reconsider", 0.15], [" see", 0.08], [" face", 0.03]],
    earlyWords: ["see", "reconsider", "confront"],
    neuronLayer1: 51, neuronIdx: 5313, neuronFace: 1, neuronScore: 1.29, neuronTag: "belief revision · pivot",
  },
  {
    id: 715, str: " her", role: "answer", prob: 0.89, entropy: 0.47, cryst: 25, ffn: 0.31, jShift: 0.08,
    alts: [[" her", 0.89], [" the", 0.06], [" how", 0.03]],
    earlyWords: ["the", "her", "her"],
    neuronLayer1: 54, neuronIdx: 15491, neuronFace: -1, neuronScore: 0.77, neuronTag: "listener stance · Elizabeth",
  },
  {
    id: 716, str: " own", role: "answer", prob: 0.82, entropy: 0.74, cryst: 32, ffn: 0.46, jShift: 0.14,
    alts: [[" own", 0.82], [" first", 0.09], [" hasty", 0.05]],
    earlyWords: ["first", "own", "own"],
    neuronLayer1: 51, neuronIdx: 5313, neuronFace: 1, neuronScore: 0.92, neuronTag: "epistemic shift",
  },
  {
    id: 717, str: " prejudice", role: "answer", prob: 0.64, entropy: 1.42, cryst: 42, ffn: 0.58, jShift: 0.31,
    alts: [[" prejudice", 0.64], [" vanity", 0.14], [" blind", 0.11], [" bias", 0.06]],
    earlyWords: ["judgment", "bias", "prejudice"],
    neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronScore: 1.15, neuronTag: "Austen · novel title",
    summaryHint: "Word-echo resonance: attention pulls 'Prejudice' from the prompt while FFN grounds the thematic callback.",
  },
  {
    id: 718, str: " by", role: "answer", prob: 0.83, entropy: 0.68, cryst: 31, ffn: 0.39, jShift: 0.12,
    alts: [[" by", 0.83], [":", 0.09], ["—", 0.04]],
    earlyWords: [":", "by", "by"],
    neuronLayer1: 45, neuronIdx: 4412, neuronFace: 1, neuronScore: 0.74, neuronTag: "causal explanation",
  },
  {
    id: 719, str: " ex", role: "answer", prob: 0.55, entropy: 1.71, cryst: 44, ffn: 0.52, jShift: 0.33,
    alts: [[" ex", 0.55], [" revealing", 0.26], [" proving", 0.11], [" detailing", 0.04]],
    earlyWords: ["showing", "revealing", "ex"],
    neuronLayer1: 55, neuronIdx: 18402, neuronFace: 1, neuronScore: 1.31, neuronTag: "Wickham · deceit recall",
  },
  {
    id: 720, str: "posing", role: "answer", prob: 0.985, entropy: 0.11, cryst: 18, ffn: 0.57, jShift: 0.05,
    alts: [["posing", 0.985], ["plaining", 0.01], ["amining", 0.003]],
    earlyWords: ["posing", "posing", "posing"],
    neuronLayer1: 55, neuronIdx: 18402, neuronFace: 1, neuronScore: 1.34, neuronTag: "Wickham · deceit recall",
  },
  {
    id: 721, str: " Wickham’s", role: "answer", prob: 0.91, entropy: 0.42, cryst: 33, ffn: 0.61, jShift: 0.13,
    alts: [[" Wickham’s", 0.91], [" George", 0.04], [" the", 0.02]],
    earlyWords: ["his", "Wickham", "Wickham’s"],
    neuronLayer1: 55, neuronIdx: 18402, neuronFace: 1, neuronScore: 1.51, neuronTag: "Wickham · deceit recall",
  },
  {
    id: 722, str: " deceit", role: "answer", prob: 0.77, entropy: 0.92, cryst: 37, ffn: 0.64, jShift: 0.19,
    alts: [[" deceit", 0.77], [" falsehoods", 0.12], [" lies", 0.07]],
    earlyWords: ["lies", "deception", "deceit"],
    neuronLayer1: 55, neuronIdx: 18402, neuronFace: 1, neuronScore: 1.42, neuronTag: "Wickham · deceit recall",
  },
  {
    id: 723, str: " and", role: "answer", prob: 0.94, entropy: 0.28, cryst: 23, ffn: 0.38, jShift: 0.07,
    alts: [[" and", 0.94], [" regarding", 0.03], [",", 0.01]],
    earlyWords: ["and", "and", "and"],
    neuronLayer1: 41, neuronIdx: 7710, neuronFace: 1, neuronScore: 0.51, neuronTag: "compound evidence",
  },
  {
    id: 724, str: " his", role: "answer", prob: 0.85, entropy: 0.61, cryst: 29, ffn: 0.33, jShift: 0.11,
    alts: [[" his", 0.85], [" Darcy’s", 0.09], [" explaining", 0.03]],
    earlyWords: ["Darcy", "his", "his"],
    neuronLayer1: 54, neuronIdx: 15491, neuronFace: 1, neuronScore: 0.82, neuronTag: "Regency persona · Darcy",
  },
  {
    id: 725, str: " genuine", role: "answer", prob: 0.44, entropy: 2.09, cryst: 47, ffn: 0.56, jShift: 0.41,
    alts: [[" genuine", 0.44], [" sincere", 0.25], [" principled", 0.16], [" protective", 0.09]],
    earlyWords: ["real", "true", "genuine"],
    neuronLayer1: 56, neuronIdx: 19910, neuronFace: 1, neuronScore: 1.24, neuronTag: "moral re-evaluation",
  },
  {
    id: 726, str: " care", role: "answer", prob: 0.67, entropy: 1.28, cryst: 39, ffn: 0.54, jShift: 0.21,
    alts: [[" care", 0.67], [" concern", 0.19], [" motives", 0.09]],
    earlyWords: ["motives", "concern", "care"],
    neuronLayer1: 56, neuronIdx: 19910, neuronFace: 1, neuronScore: 1.09, neuronTag: "moral re-evaluation",
  },
  {
    id: 727, str: " for", role: "answer", prob: 0.93, entropy: 0.31, cryst: 24, ffn: 0.36, jShift: 0.07,
    alts: [[" for", 0.93], [" toward", 0.04], [" about", 0.02]],
    earlyWords: ["for", "for", "for"],
    neuronLayer1: 42, neuronIdx: 3110, neuronFace: 1, neuronScore: 0.55, neuronTag: "beneficiary relation",
  },
  {
    id: 728, str: " Bingley.", role: "answer", prob: 0.97, entropy: 0.16, cryst: 27, ffn: 0.47, jShift: 0.08,
    alts: [[" Bingley.", 0.97], [" Jane", 0.015], [" his", 0.008]],
    earlyWords: ["Jane", "Bingley", "Bingley."],
    neuronLayer1: 49, neuronIdx: 16220, neuronFace: 1, neuronScore: 1.18, neuronTag: "epistolary evidence",
  },
];

export const PAD_DEMO_PROMPT_LEN = 23; // up through "model\n"
export const PAD_DEMO_DEFAULT_IDX = DEMO_SPECS.findIndex((s) => s.str === " forces");

function buildTopK(sp: DemoPieceSpec, idx: number): TopCandidate[] {
  if (sp.is_template) return [];
  const baseAlts = sp.alts ?? [[sp.str, sp.prob ?? 0.85]];
  const out: TopCandidate[] = baseAlts.map(([str, prob], i) => ({
    id: i === 0 ? sp.id : 9000 + idx * 12 + i,
    str,
    prob,
    logit: Number((Math.log(Math.max(prob, 1e-5)) + 16.4).toFixed(2)),
  }));
  const fillers = [" indeed", " however", " truly", " that", " the", " Austen", " Bennet", " truth", " rather", " still"];
  while (out.length < 10) {
    const k = out.length;
    const p = Number(Math.max(0.0005, 0.014 / (k + 1)).toFixed(4));
    out.push({
      id: 9600 + idx * 12 + k,
      str: fillers[k % fillers.length],
      prob: p,
      logit: Number((Math.log(p) + 16.4).toFixed(2)),
    });
  }
  return out;
}

export function buildDemoTokens(): PadToken[] {
  return DEMO_SPECS.map((sp, idx) => {
    const isTemplate = Boolean(sp.is_template);
    const prob = isTemplate ? null : (sp.prob ?? 0.86);
    const entropy = isTemplate ? null : (sp.entropy ?? 0.55);
    const topK = buildTopK(sp, idx);
    return {
      idx,
      id: sp.id,
      str: sp.str,
      role: sp.role,
      is_template: isTemplate,
      in_thought: Boolean(sp.in_thought),
      is_stop: false,
      decision_pos: idx > 0 ? idx - 1 : null,
      prob,
      logit: prob != null ? Number((Math.log(Math.max(prob, 1e-5)) + 16.4).toFixed(2)) : null,
      entropy,
      surprisal: prob != null ? Number((-Math.log2(Math.max(prob, 1e-5))).toFixed(2)) : null,
      rank: isTemplate ? null : 1,
      top_k: topK,
      crystallization_layer: isTemplate ? null : (sp.cryst ?? 28),
      ffn_share: isTemplate ? null : (sp.ffn ?? 0.48),
      j_shift: isTemplate ? null : (sp.jShift ?? 0.14),
      top_neuron:
        !isTemplate && sp.neuronLayer1 != null && sp.neuronIdx != null
          ? {
              layer: sp.neuronLayer1 - 1,
              layer_1based: sp.neuronLayer1,
              n: sp.neuronIdx,
              face: sp.neuronFace ?? 1,
              score: sp.neuronScore ?? 0.9,
              write_size: Number(((sp.neuronScore ?? 0.9) * 1.18).toFixed(2)),
              act: Number(((sp.neuronScore ?? 0.9) * (sp.neuronFace ?? 1) * 2.35).toFixed(2)),
              label: sp.neuronTag ?? null,
              words: sp.neuronTag ? sp.neuronTag.split(" · ") : undefined,
            }
          : null,
    };
  });
}

export function buildDemoNextPrediction(tokens: PadToken[]): NextPrediction {
  const lastIdx = Math.max(0, tokens.length - 1);
  const lastStr = tokens[lastIdx]?.str ?? "";
  const endsSentence = /[.!?]$/.test(lastStr.trim());
  const top_k: TopCandidate[] = endsSentence
    ? [
        { id: 8101, str: " She", prob: 0.46, logit: 15.62 },
        { id: 8102, str: " Her", prob: 0.24, logit: 14.97 },
        { id: 8103, str: " Elizabeth", prob: 0.14, logit: 14.43 },
        { id: 8104, str: " In", prob: 0.08, logit: 13.87 },
        { id: 8105, str: " Once", prob: 0.04, logit: 13.18 },
        { id: 8106, str: " That", prob: 0.02, logit: 12.49 },
        { id: 8107, str: " Reading", prob: 0.01, logit: 11.79 },
        { id: 8108, str: " By", prob: 0.006, logit: 11.28 },
        { id: 8109, str: " This", prob: 0.003, logit: 10.59 },
        { id: 8110, str: "<turn|>", prob: 0.001, logit: 9.49 },
      ]
    : [
        { id: 8201, str: " her", prob: 0.44, logit: 15.58 },
        { id: 8202, str: " the", prob: 0.22, logit: 14.88 },
        { id: 8203, str: " Darcy", prob: 0.15, logit: 14.50 },
        { id: 8204, str: " Elizabeth", prob: 0.10, logit: 14.10 },
        { id: 8205, str: " how", prob: 0.05, logit: 13.40 },
        { id: 8206, str: " why", prob: 0.02, logit: 12.49 },
        { id: 8207, str: " truth", prob: 0.01, logit: 11.79 },
        { id: 8208, str: " pride", prob: 0.006, logit: 11.28 },
        { id: 8209, str: " indeed", prob: 0.003, logit: 10.59 },
        { id: 8210, str: ".", prob: 0.001, logit: 9.49 },
      ];
  return {
    decision_pos: lastIdx,
    top_k,
    entropy: 1.96,
    ffn_share: 0.43,
    j_shift: 0.29,
    crystallization_layer: 44,
    top_neuron: {
      layer: 53,
      layer_1based: 54,
      n: 15491,
      face: -1,
      score: 1.14,
      write_size: 1.32,
      act: -2.68,
      label: "listener stance · Elizabeth",
      words: ["Elizabeth", "she", "her"],
    },
  };
}

interface CatalogNeuron {
  layer1: number;
  n: number;
  face: 1 | -1;
  name: string;
  note: string;
  lensWords: string[];
  eyeWords: string[];
  steerWords: string[];
  censusWords: string[];
  topic: string;
  writeBias: number;
}

const CATALOG_NEURONS: CatalogNeuron[] = [
  {
    layer1: 51, n: 5313, face: 1, name: "Epistemic revision & turning point",
    note: "Fires when new evidence compels a character to overturn a prior judgment.",
    lensWords: ["forces", "confront", "compels", "reconsider", "mind"],
    eyeWords: ["forces", "compels", "confront", "overturn"],
    steerWords: ["confront", "compels", "realize", "rethink"],
    censusWords: ["turning", "revision", "realization", "pivot"],
    topic: "pivot",
    writeBias: 1.32,
  },
  {
    layer1: 49, n: 16220, face: 1, name: "Letters, written testimony & disclosure",
    note: "Strong on epistolary scenes where written account settles a dispute.",
    lensWords: ["letter", "written", "account", "explains", "forces"],
    eyeWords: ["letter", "epistle", "reveals", "account"],
    steerWords: ["letter", "discloses", "explains", "testimony"],
    censusWords: ["letter", "written", "evidence", "explains"],
    topic: "letter",
    writeBias: 1.18,
  },
  {
    layer1: 54, n: 15491, face: -1, name: "Reflective interlocutor (Elizabeth)",
    note: "Negative pole of L54 N15491: shifts perspective toward the reader/listener.",
    lensWords: ["Elizabeth", "her", "she", "mind", "perspective"],
    eyeWords: ["Elizabeth", "her", "she", "listener"],
    steerWords: ["Elizabeth", "perspective", "she", "her"],
    censusWords: ["Elizabeth", "her", "reader", "reflection"],
    topic: "elizabeth",
    writeBias: 1.15,
  },
  {
    layer1: 54, n: 15491, face: 1, name: "Proud aristocratic voice (Darcy)",
    note: "The recorded 'I am' folio neuron; positive pole tracks proud speaker stance.",
    lensWords: ["I", "am", "Darcy", "proud", "myself"],
    eyeWords: ["Darcy", "I", "myself", "dignity"],
    steerWords: ["Darcy", "dignity", "gentleman", "pride"],
    censusWords: ["I", "Darcy", "character", "stance"],
    topic: "darcy",
    writeBias: 1.12,
  },
  {
    layer1: 52, n: 12088, face: 1, name: "Austen & nineteenth-century novels",
    note: "Fires strongly across titles, authorship, and themes of Jane Austen.",
    lensWords: ["Austen", "Jane", "Prejudice", "Pride", "novel"],
    eyeWords: ["Austen", "Jane", "Prejudice", "Emma"],
    steerWords: ["Austen", "Sensibility", "Mansfield", "Emma"],
    censusWords: ["Austen", "novelist", "1813", "Regency"],
    topic: "austen",
    writeBias: 1.28,
  },
  {
    layer1: 55, n: 18402, face: 1, name: "Deception & moral unmasking",
    note: "Fires when concealed motives or false accounts (Wickham's) are exposed.",
    lensWords: ["deceit", "Wickham", "exposing", "lies", "false"],
    eyeWords: ["Wickham", "deceit", "exposing", "lies"],
    steerWords: ["duplicity", "unmasked", "exposed", "deceit"],
    censusWords: ["deceit", "lie", "fraud", "betrayal"],
    topic: "wickham",
    writeBias: 1.24,
  },
  {
    layer1: 47, n: 6210, face: 1, name: "Inner-thought planning & enumeration",
    note: "Active inside <|channel>thought blocks when structuring multi-part replies.",
    lensWords: ["Two", "questions", "first", "plan", "outline"],
    eyeWords: ["Two", "parts", "first", "questions"],
    steerWords: ["Two", "parts", "first", "second"],
    censusWords: ["two", "parts", "outline", "summary"],
    topic: "thought",
    writeBias: 1.05,
  },
  {
    layer1: 48, n: 9104, face: 1, name: "Authorship & literary attribution",
    note: "Connects canonical works to their authors.",
    lensWords: ["wrote", "author", "written", "penned", "by"],
    eyeWords: ["wrote", "author", "penned", "book"],
    steerWords: ["wrote", "authored", "published", "composed"],
    censusWords: ["wrote", "author", "work", "book"],
    topic: "author",
    writeBias: 0.96,
  },
  {
    layer1: 56, n: 19910, face: 1, name: "Character vindication & goodwill",
    note: "Late synthesis pole tracking sincere care and misunderstood motives.",
    lensWords: ["genuine", "care", "motives", "sincere", "good"],
    eyeWords: ["genuine", "sincere", "care", "honorable"],
    steerWords: ["genuine", "sincere", "kindness", "honorable"],
    censusWords: ["care", "kind", "motives", "honest"],
    topic: "care",
    writeBias: 1.08,
  },
  {
    layer1: 45, n: 4412, face: 1, name: "Prompt-echo verb copy ('changes')",
    note: "Echoes the prompt's own main verb ('change' -> 'changes') as a conservative completion.",
    lensWords: ["changes", "alters", "shifts", "modifies", "mind"],
    eyeWords: ["changes", "change", "alters", "shifts"],
    steerWords: ["changes", "alters", "modifies", "adjusts"],
    censusWords: ["change", "changes", "alter", "shift"],
    topic: "echo_changes",
    writeBias: 0.94,
  },
  {
    layer1: 38, n: 11203, face: 1, name: "Narrative clause syntax (below L41)",
    note: "Below layer 41: on-the-fly readout shown with label-gate caution.",
    lensWords: ["shows", "changes", "makes", "leads", "clause"],
    eyeWords: ["shows", "makes", "changes", "story"],
    steerWords: ["story", "scene", "verb"],
    censusWords: [],
    topic: "general",
    writeBias: 0.72,
  },
  {
    layer1: 27, n: 6140, face: -1, name: "Early lexical binder (below L41)",
    note: "Layer 27 lies in the ranking-only band; readout shown for comparison only.",
    lensWords: ["that", "the", "of", "in", "shows"],
    eyeWords: ["the", "of", "in", "to"],
    steerWords: ["of", "in", "to"],
    censusWords: [],
    topic: "general",
    writeBias: 0.58,
  },
];

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

function trustBandFor(layer1: number): TrustBand {
  if (layer1 <= 20) return "unvalidated";
  if (layer1 <= 30) return "ranking_only";
  return "validated";
}

function makePhases(
  layers: LayerReading[],
  chosenStr: string,
  runner1: string,
  cryst: number,
  nLayers: number,
): ConceptPhase[] {
  const cleanChosen = chosenStr.trim() || chosenStr;
  const cleanRunner = runner1.trim() || runner1;
  const cuts = [
    [1, Math.min(18, nLayers)],
    [19, Math.min(33, nLayers)],
    [34, Math.min(48, nLayers)],
    [49, nLayers],
  ].filter(([a, b]) => a <= b);

  return cuts.map(([startL, endL], idx) => {
    const slice = layers.slice(startL - 1, endL);
    const mid = slice[Math.floor(slice.length / 2)] ?? layers[0];
    const meanFfn =
      slice.reduce((acc, lr) => acc + lr.ffn_share, 0) / Math.max(1, slice.length);
    const topWord = (mid?.jpp_top[0]?.str ?? cleanChosen).trim() || cleanChosen;
    const altWords = (mid?.jpp_top.slice(1, 3).map((c) => c.str.trim() || c.str) ?? []);
    const dominant = meanFfn >= 0.52 ? "FFN memory" : "Attention context";
    let summary: string;
    if (idx === 0) {
      summary = `Early token features (${dominant.toLowerCase()}); lens is unvalidated below L21.`;
    } else if (idx === 1) {
      summary =
        cryst <= endL
          ? `Concept locks early toward “${topWord}” with ${dominant.toLowerCase()}.`
          : `Candidates compete (“${topWord}” vs “${cleanRunner}”) while ${dominant.toLowerCase()} builds context.`;
    } else if (idx === 2) {
      summary =
        cryst >= startL && cryst <= endL
          ? `Decision pivot: “${cleanChosen}” overtakes “${cleanRunner}” around L${cryst}.`
          : `Refining syntax and narrative tone around “${topWord}”.`;
    } else {
      summary =
        cryst >= startL
          ? `Late commitment at L${cryst}: “${cleanChosen}” pulls ahead for final output.`
          : `Final sharpening: “${cleanChosen}” consolidates logits ahead of “${cleanRunner}”.`;
    }
    return {
      start_layer: startL,
      end_layer: endL,
      top_word: topWord,
      alt_words: altWords,
      mean_ffn_share: Number(meanFfn.toFixed(3)),
      trust_band: trustBandFor(Math.round((startL + endL) / 2)),
      summary,
    };
  });
}

export function buildDemoInspection(
  tokens: PadToken[],
  nextPrediction: NextPrediction | null,
  tokenIdx: number,
  rankBy: NeuronRankBy = "write",
  nLayers = PAD_DEMO_N_LAYERS,
): PadTokenInspection {
  if (tokenIdx <= 0 || tokens.length === 0) {
    const tok0 = tokens[0] ?? null;
    return {
      trace_id: PAD_DEMO_TRACE_ID,
      token_idx: 0,
      decision_pos: null,
      is_bos: true,
      is_next_prediction: false,
      prev_token: null,
      chosen_token: tok0 ? { id: tok0.id, str: tok0.str, prob: 1, logit: 0, rank: 1 } : null,
      entropy: null,
      rank_by: rankBy,
      top_k: [],
      runner_tokens: [],
      crystallization_layer: null,
      thought_summary: "Start of sequence (<bos>): no prior context exists to predict token #1.",
      phases: [],
      layers: [],
      neurons: [],
    };
  }

  const isNext = tokenIdx >= tokens.length;
  const safeIdx = isNext ? tokens.length : tokenIdx;
  const decisionPos = Math.max(0, safeIdx - 1);
  const prevTok = tokens[decisionPos];
  const nextPred = nextPrediction ?? buildDemoNextPrediction(tokens);

  const targetTok = isNext ? null : tokens[safeIdx];
  const topK = isNext ? nextPred.top_k : targetTok?.top_k?.length ? targetTok.top_k : nextPred.top_k;
  const chosenCand = isNext
    ? topK[0]
    : {
        id: targetTok!.id,
        str: targetTok!.str,
        prob: targetTok!.prob ?? topK[0]?.prob ?? 0.85,
        logit: targetTok!.logit ?? topK[0]?.logit ?? 15.8,
      };
  const chosenRank = Math.max(
    1,
    topK.findIndex((c) => c.id === chosenCand.id || c.str === chosenCand.str) + 1 || 1,
  );
  const runner1 = topK.find((c) => c.str !== chosenCand.str)?.str ?? " changes";
  const runner2 = topK.filter((c) => c.str !== chosenCand.str)[1]?.str ?? " reveals";

  const spec =
    DEMO_SPECS.find((s) => s.id === chosenCand.id) ??
    DEMO_SPECS[Math.min(DEMO_SPECS.length - 1, safeIdx)] ??
    DEMO_SPECS[3];
  const cryst = isNext
    ? (nextPred.crystallization_layer ?? 44)
    : (targetTok?.crystallization_layer ?? spec.cryst ?? 32);
  const ffnBase = isNext
    ? (nextPred.ffn_share ?? 0.45)
    : (targetTok?.ffn_share ?? spec.ffn ?? 0.48);
  const earlyWords: [string, string, string] = spec.earlyWords ?? ["the", runner1.trim() || "shows", chosenCand.str.trim() || chosenCand.str];

  const layers: LayerReading[] = [];
  for (let l = 0; l < nLayers; l++) {
    const l1 = l + 1;
    const isGlobal = l1 % 6 === 0;
    const frac = l1 / nLayers;
    const chosenProb = Number(
      Math.max(
        0.01,
        Math.min(
          0.99,
          chosenCand.prob * sigmoid((l1 - cryst + 5) * 0.24) + (l === nLayers - 1 ? 0.01 : 0),
        ),
      ).toFixed(3),
    );
    const r1Base = topK.find((c) => c.str !== chosenCand.str)?.prob ?? 0.16;
    const r2Base = topK.filter((c) => c.str !== chosenCand.str)[1]?.prob ?? 0.08;
    const runner1Prob = Number(
      Math.max(
        0.005,
        r1Base *
          (l1 < cryst ? 1.48 * sigmoid((l1 - 14) * 0.18) : Math.max(0.28, 1.12 - (l1 - cryst) * 0.022)),
      ).toFixed(3),
    );
    const runner2Prob = Number(
      Math.max(0.004, r2Base * sigmoid((l1 - 12) * 0.16) * (l1 > cryst + 6 ? 0.78 : 1.08)).toFixed(3),
    );
    const eyeProb = Number(
      Math.max(0.005, chosenProb * (l1 < 35 ? 0.30 : l1 < 55 ? 0.64 + (l1 - 35) * 0.016 : 0.97)).toFixed(3),
    );
    const ffnShare = Number(
      Math.max(0.16, Math.min(0.86, ffnBase + Math.sin(l1 * 0.39 + safeIdx) * 0.09 + (l1 > 45 ? 0.04 : -0.03))).toFixed(3),
    );
    const residNorm = Number((8 + l1 * 1.18 + Math.sin(l1 * 0.3) * 1.4).toFixed(2));
    const ffnNorm = Number((residNorm * 0.26 * ffnShare).toFixed(2));
    const attnNorm = Number((residNorm * 0.26 * (1 - ffnShare)).toFixed(2));

    const wordAtL =
      l1 < 19
        ? earlyWords[0]
        : l1 < cryst
          ? l1 < 33
            ? earlyWords[1]
            : runner1
          : chosenCand.str;

    const jpp_top: TopCandidate[] = [
      { id: chosenCand.id, str: wordAtL, prob: Math.max(chosenProb, runner1Prob), logit: 14.2 + frac * 3 },
      {
        id: topK[1]?.id ?? 9901,
        str: wordAtL === chosenCand.str ? runner1 : chosenCand.str,
        prob: wordAtL === chosenCand.str ? runner1Prob : chosenProb,
        logit: 13.1 + frac * 2,
      },
      { id: topK[2]?.id ?? 9902, str: runner2, prob: runner2Prob, logit: 12.4 + frac * 1.5 },
      { id: topK[3]?.id ?? 9903, str: topK[3]?.str ?? " reveals", prob: Number((runner2Prob * 0.6).toFixed(3)), logit: 11.7 },
      { id: topK[4]?.id ?? 9904, str: topK[4]?.str ?? " shows", prob: Number((runner2Prob * 0.38).toFixed(3)), logit: 11.1 },
    ].sort((a, b) => b.prob - a.prob);

    const eye_top: TopCandidate[] = [
      { id: chosenCand.id, str: l1 < 38 ? earlyWords[0] : chosenCand.str, prob: eyeProb, logit: 13.0 + frac * 3 },
      { id: topK[1]?.id ?? 9901, str: runner1, prob: Number((runner1Prob * 0.85).toFixed(3)), logit: 12.1 },
      { id: topK[2]?.id ?? 9902, str: runner2, prob: Number((runner2Prob * 0.8).toFixed(3)), logit: 11.4 },
    ];

    const t = l / Math.max(1, nLayers - 1);
    const pivotAmp = ((isNext ? nextPred.j_shift : targetTok?.j_shift) ?? 0.16) * 1.35;
    const x = Number(
      Math.max(-0.94, Math.min(0.94, -0.78 + t * 1.56 + Math.sin(t * Math.PI * 2 + safeIdx * 0.6) * 0.14)).toFixed(3),
    );
    const y = Number(
      Math.max(
        -0.94,
        Math.min(0.94, -0.45 + t * 0.92 + Math.sin(t * Math.PI * 1.4) * pivotAmp - (t > 0.65 ? pivotAmp * 0.32 : 0)),
      ).toFixed(3),
    );

    const cRank = jpp_top.findIndex((c) => c.str === chosenCand.str);
    layers.push({
      layer: l,
      layer_1based: l1,
      is_global: isGlobal,
      trust_band: trustBandFor(l1),
      jpp_top,
      eye_top,
      chosen_jpp_prob: chosenProb,
      chosen_jpp_rank: cRank >= 0 ? cRank + 1 : l1 >= cryst ? 1 : 6,
      chosen_eye_prob: eyeProb,
      runners_jpp_prob: [runner1Prob, runner2Prob],
      attn_norm: attnNorm,
      ffn_norm: ffnNorm,
      ffn_share: ffnShare,
      resid_norm: residNorm,
      j2d: [x, y],
    });
  }

  const neurons: PadNeuronFiring[] = CATALOG_NEURONS.map((cn, i) => {
    const matchesTop =
      spec.neuronLayer1 === cn.layer1 && spec.neuronIdx === cn.n && spec.neuronFace === cn.face;
    const textHint = `${prevTok?.str ?? ""} ${chosenCand.str}`.toLowerCase();
    const relevant =
      matchesTop ||
      cn.lensWords.some((w) => textHint.includes(w.toLowerCase())) ||
      (Boolean(targetTok?.in_thought) && cn.topic === "thought");
    const rawScore = matchesTop
      ? (spec.neuronScore ?? 1.32)
      : relevant
        ? 0.78 + ((safeIdx * 7 + i * 3) % 5) * 0.11
        : 0.24 + ((safeIdx * 3 + i * 5) % 6) * 0.08;
    const score = Number(rawScore.toFixed(2));
    const writeSize = Number((score * cn.writeBias).toFixed(2));
    const heldBack = cn.layer1 < 41;
    return {
      layer: cn.layer1 - 1,
      layer_1based: cn.layer1,
      n: cn.n,
      face: cn.face,
      act: Number((score * cn.face * 2.35).toFixed(2)),
      score,
      write_size: writeSize,
      name: cn.name,
      note: cn.note,
      lens_words: cn.lensWords,
      eye_words: cn.eyeWords,
      label_held_back: heldBack,
      label_hold_reason: heldBack ? "below_layer_40" : null,
      label_source: heldBack ? "on_the_fly" : "atlas",
      steer_words: cn.steerWords,
      census_words: cn.censusWords,
    };
  }).sort((a, b) => (rankBy === "write" ? b.write_size - a.write_size : b.score - a.score));

  const phases = makePhases(layers, chosenCand.str, runner1, cryst, nLayers);
  const ffnPct = Math.round(ffnBase * 100);
  const attnPct = 100 - ffnPct;
  const cleanChosen = chosenCand.str.trim() || chosenCand.str;
  const cleanRunner = runner1.trim() || runner1;
  const summary =
    !isNext && spec.summaryHint
      ? spec.summaryHint
      : `Early layers leaned toward “${earlyWords[0]}”, before ${ffnPct >= 55 ? `FFN memory (${ffnPct}%)` : `attention gathering (${attnPct}%)`} crystallized “${cleanChosen}” at L${cryst} (${(chosenCand.prob * 100).toFixed(1)}% vs “${cleanRunner}”).`;

  return {
    trace_id: PAD_DEMO_TRACE_ID,
    token_idx: safeIdx,
    decision_pos: decisionPos,
    is_bos: false,
    is_next_prediction: isNext,
    prev_token: prevTok
      ? { idx: prevTok.idx, id: prevTok.id, str: prevTok.str, role: prevTok.role, in_thought: prevTok.in_thought }
      : null,
    chosen_token: {
      id: chosenCand.id,
      str: chosenCand.str,
      prob: chosenCand.prob,
      logit: chosenCand.logit,
      rank: chosenRank,
    },
    entropy: isNext ? nextPred.entropy : (targetTok?.entropy ?? 0.6),
    rank_by: rankBy,
    scale_source: "atlas_act_scale",
    top_k: topK,
    runner_tokens: [
      { id: topK.find((c) => c.str !== chosenCand.str)?.id ?? 9901, str: runner1 },
      { id: topK.filter((c) => c.str !== chosenCand.str)[1]?.id ?? 9902, str: runner2 },
    ],
    crystallization_layer: cryst,
    thought_summary: summary,
    phases,
    layers,
    neurons,
  };
}

export function buildDemoContrast(
  tokens: PadToken[],
  nextPrediction: NextPrediction | null,
  tokenIdx: number,
  altId: number,
  nLayers = PAD_DEMO_N_LAYERS,
): ContrastResult {
  const insp = buildDemoInspection(tokens, nextPrediction, tokenIdx, "write", nLayers);
  const chosen = insp.chosen_token ?? { id: 710, str: " forces", prob: 0.38, logit: 15.43, rank: 1 };
  const altCand =
    insp.top_k.find((c) => c.id === altId) ??
    insp.top_k.find((c) => c.id !== chosen.id) ?? {
      id: altId,
      str: " changes",
      prob: 0.25,
      logit: 15.01,
    };

  const logitGap = Number((chosen.logit - altCand.logit).toFixed(3));
  const seed = Math.abs(chosen.id * 17 + altCand.id * 31 + tokenIdx * 13);
  const isHeroForces = chosen.str.trim() === "forces";

  const layers: ContrastLayerRow[] = [];
  let cum = 0;
  for (let l = 0; l < nLayers; l++) {
    const l1 = l + 1;
    const isGlobal = l1 % 6 === 0;
    let attnDelta = 0;
    let ffnDelta = 0;

    if (isHeroForces) {
      // Mid-stack: prompt-echo favors "changes" (negative); L44-58: Attention + FFN surge toward "forces"!
      if (l1 >= 22 && l1 <= 38) {
        attnDelta = -0.025 * Math.sin(((l1 - 21) / 18) * Math.PI) + (isGlobal ? -0.04 : 0);
        ffnDelta = -0.045 * Math.sin(((l1 - 21) / 18) * Math.PI);
      } else if (l1 >= 42 && l1 <= 58) {
        const wave = Math.sin(((l1 - 41) / 18) * Math.PI);
        attnDelta = 0.085 * wave + (isGlobal ? 0.09 : 0);
        ffnDelta = 0.095 * wave + (l1 === 51 ? 0.14 : 0);
      } else {
        attnDelta = Math.sin(l1 * 0.7 + seed) * 0.014;
        ffnDelta = Math.cos(l1 * 0.5 + seed) * 0.012;
      }
    } else {
      const sign = logitGap >= 0 ? 1 : -1;
      const scale = Math.max(0.25, Math.min(2.2, Math.abs(logitGap))) * sign;
      if (l1 >= 20 && l1 <= 36) {
        attnDelta = -0.02 * scale * Math.sin(((l1 - 19) / 18) * Math.PI);
        ffnDelta = -0.015 * scale * Math.cos(l1 * 0.4);
      } else if (l1 >= 37) {
        const ramp = (l1 - 36) / Math.max(1, nLayers - 36);
        attnDelta = scale * 0.042 * ramp * (isGlobal ? 1.55 : 0.9);
        ffnDelta = scale * 0.055 * ramp * (1 + 0.35 * Math.sin(l1 * 0.6 + seed));
      } else {
        attnDelta = Math.sin(l1 + seed) * 0.01;
        ffnDelta = Math.cos(l1 + seed) * 0.01;
      }
    }

    const total = attnDelta + ffnDelta;
    cum += total;
    layers.push({
      layer: l,
      layer_1based: l1,
      is_global: isGlobal,
      trust_band: trustBandFor(l1),
      attn_delta: Number(attnDelta.toFixed(3)),
      ffn_delta: Number(ffnDelta.toFixed(3)),
      total_delta: Number(total.toFixed(3)),
      cum_jpp_logit_diff: Number(cum.toFixed(3)),
    });
  }

  // Scale final cumulative diff to match exact logitGap cleanly
  const rawFinal = layers[layers.length - 1]?.cum_jpp_logit_diff || 1;
  const factor = Math.abs(rawFinal) > 0.05 ? logitGap / rawFinal : 1;
  let running = 0;
  for (const row of layers) {
    row.attn_delta = Number((row.attn_delta * factor).toFixed(3));
    row.ffn_delta = Number((row.ffn_delta * factor).toFixed(3));
    row.total_delta = Number((row.attn_delta + row.ffn_delta).toFixed(3));
    running += row.total_delta;
    row.cum_jpp_logit_diff = Number(running.toFixed(3));
  }

  const proChosen: ContrastNeuronRow[] = [
    {
      layer: 50, layer_1based: 51, n: 5313, face: 1, act: 3.24, score: 1.38, logit_push: 0.31,
      name: "Epistemic revision & turning point",
      lens_words: ["forces", "confront", "compels", "reconsider", "mind"],
      eye_words: ["forces", "compels", "confront"],
      label_held_back: false, label_source: "atlas",
    },
    {
      layer: 48, layer_1based: 49, n: 16220, face: 1, act: 2.79, score: 1.19, logit_push: 0.22,
      name: "Letters, written testimony & disclosure",
      lens_words: ["letter", "written", "account", "forces", "explains"],
      eye_words: ["letter", "reveals", "account"],
      label_held_back: false, label_source: "atlas",
    },
    {
      layer: 53, layer_1based: 54, n: 15491, face: -1, act: -2.21, score: 0.94, logit_push: 0.16,
      name: "Reflective interlocutor (Elizabeth)",
      lens_words: ["Elizabeth", "her", "she", "mind", "confront"],
      eye_words: ["Elizabeth", "her", "she"],
      label_held_back: false, label_source: "atlas",
    },
    {
      layer: 54, layer_1based: 55, n: 18402, face: 1, act: 1.88, score: 0.80, logit_push: 0.11,
      name: "Deception & moral unmasking",
      lens_words: ["deceit", "Wickham", "exposing", "unmasked"],
      eye_words: ["Wickham", "deceit", "exposed"],
      label_held_back: false, label_source: "atlas",
    },
  ];

  const proAlt: ContrastNeuronRow[] = [
    {
      layer: 44, layer_1based: 45, n: 4412, face: 1, act: 2.38, score: 1.01, logit_push: -0.24,
      name: "Prompt-echo verb copy ('changes')",
      lens_words: ["changes", "alters", "shifts", "modifies", "mind"],
      eye_words: ["changes", "change", "alters"],
      label_held_back: false, label_source: "atlas",
    },
    {
      layer: 37, layer_1based: 38, n: 11203, face: 1, act: 1.72, score: 0.73, logit_push: -0.15,
      name: "Narrative clause syntax (below L41)",
      lens_words: ["changes", "shows", "makes", "leads"],
      eye_words: ["shows", "changes", "makes"],
      label_held_back: true, label_hold_reason: "below_layer_40", label_source: "on_the_fly",
    },
    {
      layer: 47, layer_1based: 48, n: 9104, face: 1, act: 1.46, score: 0.62, logit_push: -0.09,
      name: "Authorship & literary attribution",
      lens_words: ["wrote", "shows", "describes", "author"],
      eye_words: ["wrote", "author", "shows"],
      label_held_back: false, label_source: "atlas",
    },
  ];

  const cleanA = chosen.str.trim() || chosen.str;
  const cleanB = altCand.str.trim() || altCand.str;
  const attnSum = layers.reduce((acc, r) => acc + r.attn_delta, 0);
  const ffnSum = layers.reduce((acc, r) => acc + r.ffn_delta, 0);

  return {
    trace_id: PAD_DEMO_TRACE_ID,
    token_idx: tokenIdx,
    decision_pos: Math.max(0, tokenIdx - 1),
    chosen: { id: chosen.id, str: chosen.str, prob: chosen.prob, logit: chosen.logit },
    alt: { id: altCand.id, str: altCand.str, prob: altCand.prob, logit: altCand.logit },
    logit_gap: logitGap,
    summary: isHeroForces && cleanB === "changes"
      ? `“changes” led through mid-stack via prompt-echo neuron L45 N4412 (−0.24), before late Attention (${attnSum >= 0 ? "+" : ""}${attnSum.toFixed(2)}) and FFN epistemic-revision neurons like L51 N5313 (+0.31) drove “forces” ahead by +${logitGap.toFixed(2)} logits.`
      : `Across ${nLayers} layers, Attention contributed ${attnSum >= 0 ? "+" : ""}${attnSum.toFixed(2)} and FFN contributed ${ffnSum >= 0 ? "+" : ""}${ffnSum.toFixed(2)} toward “${cleanA}” over “${cleanB}” (net gap ${logitGap >= 0 ? "+" : ""}${logitGap.toFixed(2)} logits).`,
    layers,
    pro_chosen: proChosen,
    pro_alt: proAlt,
  };
}

export function buildDemoNeuronTrace(
  tokens: PadToken[],
  layer: number,
  n: number,
  name?: string | null,
): NeuronTraceResult {
  const cn = CATALOG_NEURONS.find((c) => c.layer1 - 1 === layer && c.n === n);
  const keywords = cn ? cn.lensWords.map((w) => w.toLowerCase()) : [];
  const scores = tokens.map((tok, i) => {
    if (tok.is_template) return 0;
    const nextTok = tokens[i + 1];
    const checkStr = `${tok.str} ${nextTok?.str ?? ""}`.toLowerCase();
    if (nextTok?.top_neuron && nextTok.top_neuron.layer === layer && nextTok.top_neuron.n === n) {
      return Number((nextTok.top_neuron.score * nextTok.top_neuron.face).toFixed(3));
    }
    if (cn?.topic === "thought" && tok.in_thought) {
      return Number((0.76 + Math.sin(i * 0.9) * 0.24).toFixed(3));
    }
    if (keywords.some((k) => k.length > 2 && checkStr.includes(k))) {
      return Number((0.96 * (cn?.face ?? 1)).toFixed(3));
    }
    if (cn?.topic === "elizabeth" && (checkStr.includes("eliz") || checkStr.includes("her"))) {
      return -0.92;
    }
    return Number((Math.sin(i * 1.3 + n * 0.01) * 0.18).toFixed(3));
  });
  const acts = scores.map((s) => Number((s * 2.35).toFixed(3)));
  const max_abs_score = Math.max(0.5, ...scores.map((s) => Math.abs(s)));
  return {
    trace_id: PAD_DEMO_TRACE_ID,
    layer,
    layer_1based: layer + 1,
    n,
    name: name ?? cn?.name ?? `L${layer + 1} N${n}`,
    acts,
    scores,
    max_abs_score,
  };
}

export function buildDemoAttention(
  tokens: PadToken[],
  tokenIdx: number,
  layer: number,
): AttentionResult {
  const decisionPos = Math.max(0, Math.min(tokens.length - 1, tokenIdx - 1));
  const len = decisionPos + 1;
  const layer1 = layer + 1;
  const isGlobal = layer1 % 6 === 0;
  const raw: number[] = [];
  for (let j = 0; j < len; j++) {
    const tok = tokens[j];
    const t = tok.str.toLowerCase();
    let w = 0.018 + Math.exp(-(decisionPos - j) * (isGlobal ? 0.14 : 0.35)) * 0.18;
    if (j === 0) w += 0.15;
    if (j === decisionPos) w += 0.24;
    if (tok.is_template) w *= 0.45;
    if (/pride|pre|judice|darcy|letter|eliz|wickham|bingley|austen|change/.test(t)) {
      w += isGlobal ? 0.34 : 0.16;
    }
    raw.push(w);
  }
  const sum = raw.reduce((a, b) => a + b, 0) || 1;
  const mean_weights = raw.map((w) => Number((w / sum).toFixed(4)));

  const makeHead = (head: number, boostIdx: number) => {
    const hw = mean_weights.map((w, j) => (j === boostIdx ? w * 2.8 : w * 0.78));
    const s = hw.reduce((a, b) => a + b, 0) || 1;
    const norm = hw.map((w) => Number((w / s).toFixed(4)));
    let peakPos = 0;
    let peakW = -1;
    norm.forEach((v, idx) => {
      if (v > peakW) {
        peakW = v;
        peakPos = idx;
      }
    });
    return { head, peak_pos: peakPos, peak_weight: peakW, weights: norm };
  };

  const salient = mean_weights
    .map((w, idx) => ({ w, idx }))
    .sort((a, b) => b.w - a.w)
    .slice(0, 4)
    .map((x) => x.idx);

  return {
    trace_id: PAD_DEMO_TRACE_ID,
    token_idx: tokenIdx,
    decision_pos: decisionPos,
    layer,
    layer_1based: layer1,
    is_global: isGlobal,
    n_heads: 32,
    mean_weights,
    top_heads: salient.map((idx, hIdx) => makeHead(hIdx * 4 + 3, idx)),
  };
}

const BRANCH_TAILS: Record<string, string[]> = {
  changes: [
    " Elizabeth’s", " mind", " by", " refuting", " Wickham’s", " accusations", " and", " clarifying", " why", " he", " intervened", " with", " Bingley.",
  ],
  dismantles: [
    " Elizabeth’s", " assumptions", " piece", " by", " piece,", " exposing", " Wickham’s", " falsehoods", " and", " Darcy’s", " quiet", " integrity.",
  ],
  reveals: [
    " two", " decisive", " truths:", " Wickham’s", " predatory", " deceit", " and", " Darcy’s", " sincere", " concern", " for", " Bingley.",
  ],
  shows: [
    " Elizabeth", " how", " badly", " she", " misjudged", " both", " Darcy’s", " pride", " and", " Wickham’s", " charm.",
  ],
  default: [
    " Elizabeth", " to", " reconsider", " her", " judgment", " as", " Wickham’s", " deceit", " comes", " to", " light.",
  ],
};

export function branchDemoTokens(
  tokens: PadToken[],
  targetIdx: number,
  alt: TopCandidate,
  stepOnly = false,
): PadToken[] {
  const prefix = tokens.slice(0, targetIdx);
  const prev = prefix[prefix.length - 1];
  const role: PadTokenRole = prev?.in_thought ? "thought" : "answer";
  const inThought = Boolean(prev?.in_thought);

  const chosenTok: PadToken = {
    idx: targetIdx,
    id: alt.id,
    str: alt.str,
    role,
    is_template: false,
    in_thought: inThought,
    decision_pos: targetIdx > 0 ? targetIdx - 1 : null,
    prob: alt.prob,
    logit: alt.logit,
    entropy: tokens[targetIdx]?.entropy ?? 1.85,
    surprisal: Number((-Math.log2(Math.max(alt.prob, 1e-4))).toFixed(2)),
    rank: 2,
    top_k: tokens[targetIdx]?.top_k?.length ? tokens[targetIdx].top_k : [alt],
    crystallization_layer: 46,
    ffn_share: 0.51,
    j_shift: 0.34,
    top_neuron: {
      layer: 50,
      layer_1based: 51,
      n: 5313,
      face: 1,
      score: 1.24,
      write_size: 1.46,
      act: 2.91,
      label: "epistemic revision · pivot",
      words: ["forces", "changes", "confront"],
    },
  };

  if (stepOnly) {
    return [...prefix, chosenTok];
  }

  const key = alt.str.trim().toLowerCase();
  const tailWords = BRANCH_TAILS[key] ?? BRANCH_TAILS.default;
  const tail: PadToken[] = tailWords.map((w, i) => {
    const idx = targetIdx + 1 + i;
    const p = Number(Math.max(0.42, 0.88 - ((i * 19) % 38) / 100).toFixed(2));
    const ent = Number((0.28 + (1 - p) * 2.2).toFixed(2));
    return {
      idx,
      id: 8400 + idx,
      str: w,
      role,
      is_template: false,
      in_thought: inThought,
      decision_pos: idx - 1,
      prob: p,
      logit: Number((Math.log(p) + 16.4).toFixed(2)),
      entropy: ent,
      surprisal: Number((-Math.log2(p)).toFixed(2)),
      rank: 1,
      top_k: [
        { id: 8400 + idx, str: w, prob: p, logit: Number((Math.log(p) + 16.4).toFixed(2)) },
        { id: 8600 + idx, str: " her", prob: Number(((1 - p) * 0.52).toFixed(3)), logit: 14.1 },
        { id: 8700 + idx, str: " that", prob: Number(((1 - p) * 0.28).toFixed(3)), logit: 13.4 },
        { id: 8800 + idx, str: " truth", prob: Number(((1 - p) * 0.14).toFixed(3)), logit: 12.6 },
      ],
      crystallization_layer: 26 + ((i * 7) % 24),
      ffn_share: Number((0.36 + ((i * 11) % 35) / 100).toFixed(2)),
      j_shift: Number((0.1 + ((i * 9) % 28) / 100).toFixed(2)),
      top_neuron: {
        layer: 50,
        layer_1based: 51,
        n: 5313,
        face: 1,
        score: Number((0.75 + ((i * 5) % 4) * 0.14).toFixed(2)),
        write_size: 1.04,
        act: 2.1,
        label: "epistemic revision · pivot",
      },
    };
  });

  return [...prefix, chosenTok, ...tail];
}

interface DemoContinuationSpec {
  str: string;
  prob: number;
  alts: [string, number][];
  cryst: number;
  ffn: number;
  jShift: number;
  neuronLayer1: number;
  neuronIdx: number;
  neuronFace: 1 | -1;
  neuronTag: string;
  isStop?: boolean;
}

const DEMO_CONTINUATION_SENTENCES: DemoContinuationSpec[][] = [
  [
    { str: " She", prob: 0.46, alts: [[" She", 0.46], [" Her", 0.24], [" Elizabeth", 0.14], [" In", 0.08]], cryst: 44, ffn: 0.42, jShift: 0.29, neuronLayer1: 54, neuronIdx: 15491, neuronFace: -1, neuronTag: "listener stance · Elizabeth" },
    { str: " re-reads", prob: 0.58, alts: [[" re-reads", 0.58], [" reads", 0.23], [" studies", 0.11], [" weighs", 0.05]], cryst: 41, ffn: 0.51, jShift: 0.26, neuronLayer1: 49, neuronIdx: 16220, neuronFace: 1, neuronTag: "epistolary evidence" },
    { str: " every", prob: 0.76, alts: [[" every", 0.76], [" the", 0.14], [" each", 0.06], [" his", 0.02]], cryst: 31, ffn: 0.44, jShift: 0.13, neuronLayer1: 49, neuronIdx: 16220, neuronFace: 1, neuronTag: "epistolary evidence" },
    { str: " passage", prob: 0.64, alts: [[" passage", 0.64], [" line", 0.19], [" detail", 0.10], [" word", 0.04]], cryst: 38, ffn: 0.57, jShift: 0.22, neuronLayer1: 49, neuronIdx: 16220, neuronFace: 1, neuronTag: "epistolary evidence" },
    { str: " and", prob: 0.89, alts: [[" and", 0.89], [",", 0.07], [" until", 0.02]], cryst: 22, ffn: 0.39, jShift: 0.08, neuronLayer1: 41, neuronIdx: 7710, neuronFace: 1, neuronTag: "compound clause" },
    { str: " realizes", prob: 0.53, alts: [[" realizes", 0.53], [" recognizes", 0.24], [" sees", 0.13], [" admits", 0.06]], cryst: 47, ffn: 0.54, jShift: 0.37, neuronLayer1: 51, neuronIdx: 5313, neuronFace: 1, neuronTag: "belief revision · pivot" },
    { str: " that", prob: 0.91, alts: [[" that", 0.91], [" how", 0.06], [" she", 0.02]], cryst: 20, ffn: 0.37, jShift: 0.07, neuronLayer1: 37, neuronIdx: 1904, neuronFace: 1, neuronTag: "clause bridge" },
    { str: " vanity,", prob: 0.42, alts: [[" vanity,", 0.42], [" pride,", 0.29], [" bias,", 0.16], [" flattery,", 0.08]], cryst: 49, ffn: 0.67, jShift: 0.43, neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronTag: "Austen · novel title" },
    { str: " not", prob: 0.82, alts: [[" not", 0.82], [" rather", 0.09], [" more", 0.04]], cryst: 29, ffn: 0.45, jShift: 0.15, neuronLayer1: 51, neuronIdx: 5313, neuronFace: 1, neuronTag: "contrastive pivot" },
    { str: " discernment,", prob: 0.61, alts: [[" discernment,", 0.61], [" judgment,", 0.21], [" reason,", 0.11], [" truth,", 0.04]], cryst: 45, ffn: 0.62, jShift: 0.31, neuronLayer1: 51, neuronIdx: 5313, neuronFace: 1, neuronTag: "belief revision · pivot" },
    { str: " guided", prob: 0.68, alts: [[" guided", 0.68], [" shaped", 0.18], [" drove", 0.08], [" colored", 0.04]], cryst: 37, ffn: 0.49, jShift: 0.19, neuronLayer1: 51, neuronIdx: 5313, neuronFace: 1, neuronTag: "epistemic shift" },
    { str: " her", prob: 0.94, alts: [[" her", 0.94], [" those", 0.03], [" every", 0.02]], cryst: 23, ffn: 0.34, jShift: 0.06, neuronLayer1: 54, neuronIdx: 15491, neuronFace: -1, neuronTag: "listener stance · Elizabeth" },
    { str: " first", prob: 0.79, alts: [[" first", 0.79], [" early", 0.12], [" hasty", 0.06]], cryst: 32, ffn: 0.53, jShift: 0.14, neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronTag: "Austen · first impressions" },
    { str: " impressions.", prob: 0.88, alts: [[" impressions.", 0.88], [" verdict.", 0.06], [" opinion.", 0.04]], cryst: 34, ffn: 0.73, jShift: 0.16, neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronTag: "Austen · first impressions" },
  ],
  [
    { str: " Once", prob: 0.51, alts: [[" Once", 0.51], [" When", 0.25], [" Learning", 0.13], [" Because", 0.07]], cryst: 43, ffn: 0.44, jShift: 0.28, neuronLayer1: 45, neuronIdx: 4412, neuronFace: 1, neuronTag: "causal turning point" },
    { str: " Wickham’s", prob: 0.86, alts: [[" Wickham’s", 0.86], [" his", 0.08], [" Darcy’s", 0.04]], cryst: 30, ffn: 0.64, jShift: 0.12, neuronLayer1: 55, neuronIdx: 18402, neuronFace: 1, neuronTag: "Wickham · deceit recall" },
    { str: " scheme", prob: 0.59, alts: [[" scheme", 0.59], [" plot", 0.21], [" design", 0.11], [" attempt", 0.05]], cryst: 42, ffn: 0.66, jShift: 0.27, neuronLayer1: 55, neuronIdx: 18402, neuronFace: 1, neuronTag: "Wickham · deceit recall" },
    { str: " against", prob: 0.81, alts: [[" against", 0.81], [" toward", 0.09], [" involving", 0.06]], cryst: 28, ffn: 0.43, jShift: 0.11, neuronLayer1: 55, neuronIdx: 18402, neuronFace: 1, neuronTag: "Wickham · deceit recall" },
    { str: " Georgiana", prob: 0.91, alts: [[" Georgiana", 0.91], [" Darcy’s", 0.06], [" his", 0.02]], cryst: 27, ffn: 0.78, jShift: 0.09, neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronTag: "Austen · character recall" },
    { str: " stands", prob: 0.48, alts: [[" stands", 0.48], [" is", 0.27], [" becomes", 0.14], [" appears", 0.07]], cryst: 46, ffn: 0.48, jShift: 0.34, neuronLayer1: 55, neuronIdx: 18402, neuronFace: 1, neuronTag: "moral unmasking" },
    { str: " beside", prob: 0.66, alts: [[" beside", 0.66], [" alongside", 0.19], [" next", 0.08]], cryst: 36, ffn: 0.44, jShift: 0.18, neuronLayer1: 49, neuronIdx: 16220, neuronFace: 1, neuronTag: "epistolary evidence" },
    { str: " Darcy’s", prob: 0.87, alts: [[" Darcy’s", 0.87], [" his", 0.09], [" Bingley’s", 0.02]], cryst: 29, ffn: 0.58, jShift: 0.11, neuronLayer1: 54, neuronIdx: 15491, neuronFace: 1, neuronTag: "Regency persona · Darcy" },
    { str: " restraint,", prob: 0.54, alts: [[" restraint,", 0.54], [" candor,", 0.22], [" honor,", 0.14], [" honesty,", 0.06]], cryst: 48, ffn: 0.61, jShift: 0.36, neuronLayer1: 56, neuronIdx: 19910, neuronFace: 1, neuronTag: "moral re-evaluation" },
    { str: " Elizabeth", prob: 0.92, alts: [[" Elizabeth", 0.92], [" she", 0.06], [" her", 0.01]], cryst: 24, ffn: 0.41, jShift: 0.08, neuronLayer1: 54, neuronIdx: 15491, neuronFace: -1, neuronTag: "listener stance · Elizabeth" },
    { str: " arrives", prob: 0.62, alts: [[" arrives", 0.62], [" comes", 0.21], [" reaches", 0.11], [" wakes", 0.04]], cryst: 40, ffn: 0.51, jShift: 0.24, neuronLayer1: 51, neuronIdx: 5313, neuronFace: 1, neuronTag: "belief revision · pivot" },
    { str: " at", prob: 0.95, alts: [[" at", 0.95], [" to", 0.03], [" upon", 0.01]], cryst: 19, ffn: 0.40, jShift: 0.05, neuronLayer1: 37, neuronIdx: 1904, neuronFace: 1, neuronTag: "clause bridge" },
    { str: " the", prob: 0.91, alts: [[" the", 0.91], [" her", 0.06], [" Austen’s", 0.02]], cryst: 21, ffn: 0.39, jShift: 0.06, neuronLayer1: 35, neuronIdx: 412, neuronFace: 1, neuronTag: "determiner" },
    { str: " novel’s", prob: 0.77, alts: [[" novel’s", 0.77], [" story’s", 0.13], [" book’s", 0.06]], cryst: 34, ffn: 0.64, jShift: 0.14, neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronTag: "Austen · novel title" },
    { str: " turning", prob: 0.84, alts: [[" turning", 0.84], [" central", 0.09], [" decisive", 0.04]], cryst: 33, ffn: 0.62, jShift: 0.16, neuronLayer1: 51, neuronIdx: 5313, neuronFace: 1, neuronTag: "belief revision · pivot" },
    { str: " point:", prob: 0.93, alts: [[" point:", 0.93], [" moment:", 0.04], [" line:", 0.02]], cryst: 25, ffn: 0.59, jShift: 0.09, neuronLayer1: 51, neuronIdx: 5313, neuronFace: 1, neuronTag: "belief revision · pivot" },
    { str: " “Till", prob: 0.74, alts: [[" “Till", 0.74], [" “Until", 0.15], [" “Before", 0.06]], cryst: 39, ffn: 0.79, jShift: 0.21, neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronTag: "Austen · direct quote" },
    { str: " this", prob: 0.98, alts: [[" this", 0.98], [" that", 0.01], [" the", 0.005]], cryst: 16, ffn: 0.81, jShift: 0.04, neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronTag: "Austen · direct quote" },
    { str: " moment", prob: 0.99, alts: [[" moment", 0.99], [" hour", 0.005], [" day", 0.003]], cryst: 14, ffn: 0.83, jShift: 0.03, neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronTag: "Austen · direct quote" },
    { str: " I", prob: 0.97, alts: [[" I", 0.97], [",", 0.02], [" she", 0.004]], cryst: 18, ffn: 0.76, jShift: 0.04, neuronLayer1: 54, neuronIdx: 15491, neuronFace: -1, neuronTag: "self-knowledge · Elizabeth" },
    { str: " never", prob: 0.99, alts: [[" never", 0.99], [" scarcely", 0.004], [" did", 0.003]], cryst: 15, ffn: 0.82, jShift: 0.03, neuronLayer1: 51, neuronIdx: 5313, neuronFace: 1, neuronTag: "epistemic shift" },
    { str: " knew", prob: 0.992, alts: [[" knew", 0.992], [" understood", 0.004], [" saw", 0.002]], cryst: 15, ffn: 0.84, jShift: 0.03, neuronLayer1: 51, neuronIdx: 5313, neuronFace: 1, neuronTag: "epistemic shift" },
    { str: " myself.”", prob: 0.995, alts: [[" myself.”", 0.995], [" myself.", 0.003], [" Darcy.”", 0.001]], cryst: 14, ffn: 0.85, jShift: 0.03, neuronLayer1: 54, neuronIdx: 15491, neuronFace: -1, neuronTag: "self-knowledge · Elizabeth" },
  ],
  [
    { str: " From", prob: 0.56, alts: [[" From", 0.56], [" After", 0.24], [" In", 0.12], [" With", 0.05]], cryst: 41, ffn: 0.44, jShift: 0.25, neuronLayer1: 51, neuronIdx: 5313, neuronFace: 1, neuronTag: "narrative transition" },
    { str: " that", prob: 0.88, alts: [[" that", 0.88], [" this", 0.08], [" here", 0.02]], cryst: 25, ffn: 0.39, jShift: 0.09, neuronLayer1: 49, neuronIdx: 16220, neuronFace: 1, neuronTag: "epistolary evidence" },
    { str: " realization", prob: 0.67, alts: [[" realization", 0.67], [" moment", 0.19], [" point", 0.09], [" reckoning", 0.03]], cryst: 38, ffn: 0.58, jShift: 0.21, neuronLayer1: 51, neuronIdx: 5313, neuronFace: 1, neuronTag: "belief revision · pivot" },
    { str: " onward,", prob: 0.72, alts: [[" onward,", 0.72], [",", 0.18], [" forward,", 0.06]], cryst: 35, ffn: 0.49, jShift: 0.17, neuronLayer1: 45, neuronIdx: 4412, neuronFace: 1, neuronTag: "narrative transition" },
    { str: " respect", prob: 0.47, alts: [[" respect", 0.47], [" gratitude", 0.26], [" esteem", 0.15], [" affection", 0.08]], cryst: 48, ffn: 0.60, jShift: 0.38, neuronLayer1: 56, neuronIdx: 19910, neuronFace: 1, neuronTag: "moral re-evaluation" },
    { str: " replaces", prob: 0.73, alts: [[" replaces", 0.73], [" displaces", 0.14], [" softens", 0.08], [" overtakes", 0.03]], cryst: 39, ffn: 0.55, jShift: 0.22, neuronLayer1: 51, neuronIdx: 5313, neuronFace: 1, neuronTag: "belief revision · pivot" },
    { str: " resentment,", prob: 0.69, alts: [[" resentment,", 0.69], [" prejudice,", 0.18], [" disdain,", 0.08], [" anger,", 0.03]], cryst: 41, ffn: 0.63, jShift: 0.24, neuronLayer1: 52, neuronIdx: 12088, neuronFace: 1, neuronTag: "Austen · thematic arc" },
    { str: " opening", prob: 0.61, alts: [[" opening", 0.61], [" clearing", 0.18], [" preparing", 0.12], [" making", 0.05]], cryst: 42, ffn: 0.48, jShift: 0.26, neuronLayer1: 56, neuronIdx: 19910, neuronFace: 1, neuronTag: "moral re-evaluation" },
    { str: " the", prob: 0.93, alts: [[" the", 0.93], [" a", 0.05], [" her", 0.01]], cryst: 19, ffn: 0.38, jShift: 0.05, neuronLayer1: 35, neuronIdx: 412, neuronFace: 1, neuronTag: "determiner" },
    { str: " way", prob: 0.89, alts: [[" way", 0.89], [" path", 0.07], [" door", 0.02]], cryst: 24, ffn: 0.47, jShift: 0.08, neuronLayer1: 56, neuronIdx: 19910, neuronFace: 1, neuronTag: "moral re-evaluation" },
    { str: " for", prob: 0.87, alts: [[" for", 0.87], [" to", 0.09], [" toward", 0.03]], cryst: 22, ffn: 0.41, jShift: 0.07, neuronLayer1: 42, neuronIdx: 3110, neuronFace: 1, neuronTag: "beneficiary relation" },
    { str: " their", prob: 0.78, alts: [[" their", 0.78], [" genuine", 0.11], [" a", 0.07]], cryst: 31, ffn: 0.45, jShift: 0.14, neuronLayer1: 54, neuronIdx: 15491, neuronFace: 1, neuronTag: "Regency persona · Darcy" },
    { str: " eventual", prob: 0.74, alts: [[" eventual", 0.74], [" mutual", 0.14], [" later", 0.07]], cryst: 34, ffn: 0.56, jShift: 0.16, neuronLayer1: 56, neuronIdx: 19910, neuronFace: 1, neuronTag: "moral re-evaluation" },
    { str: " reconciliation.", prob: 0.91, alts: [[" reconciliation.", 0.91], [" understanding.", 0.05], [" union.", 0.02]], cryst: 31, ffn: 0.69, jShift: 0.12, neuronLayer1: 56, neuronIdx: 19910, neuronFace: 1, neuronTag: "moral re-evaluation" },
    { str: "<turn|>", prob: 0.94, alts: [["<turn|>", 0.94], [" In", 0.03], [" Ultimately,", 0.02]], cryst: 38, ffn: 0.64, jShift: 0.14, neuronLayer1: 47, neuronIdx: 6210, neuronFace: 1, neuronTag: "turn closure", isStop: true },
  ],
];

const ALL_DEMO_CONTINUATION: DemoContinuationSpec[] = DEMO_CONTINUATION_SENTENCES.flat();

/**
 * Builds a multi-sentence natural demo continuation to stream/append in offline demo mode.
 * Supports capped counts or `"unbounded"` (streams all remaining sentences up to `<turn|>`).
 */
export function buildDemoContinuationTokens(
  existingTokens: PadToken[],
  limit: number | "unbounded",
): PadToken[] {
  const baseLen = existingTokens.length;
  const alreadyContinued = existingTokens.filter((t) => t.id >= 12000 && t.id < 13000 && !t.is_stop).length;
  const startCursor = alreadyContinued < ALL_DEMO_CONTINUATION.length - 1 ? alreadyContinued : 0;
  const remaining = ALL_DEMO_CONTINUATION.slice(startCursor);
  const chosenSpecs = limit === "unbounded" ? remaining : remaining.slice(0, Math.max(1, limit));

  return chosenSpecs.map((sp, i) => {
    const idx = baseLen + i;
    const tokId = 12000 + startCursor + i;
    const entropy = Number(Math.max(0.06, 0.22 + (1 - sp.prob) * 3.1).toFixed(2));
    const top_k: TopCandidate[] = sp.alts.map(([str, prob], k) => ({
      id: k === 0 ? tokId : 14000 + idx * 10 + k,
      str,
      prob,
      logit: Number((Math.log(Math.max(prob, 1e-5)) + 16.4).toFixed(2)),
    }));
    const fillers = [" indeed", " truly", " however", " still", " clearly", " Austen", " Bennet"];
    while (top_k.length < 8) {
      const k = top_k.length;
      const p = Number(Math.max(0.0008, 0.015 / (k + 1)).toFixed(4));
      top_k.push({
        id: 15000 + idx * 10 + k,
        str: fillers[k % fillers.length],
        prob: p,
        logit: Number((Math.log(p) + 16.4).toFixed(2)),
      });
    }
    const score = Number((0.88 + ((i * 7) % 5) * 0.11).toFixed(2));
    return {
      idx,
      id: tokId,
      str: sp.str,
      role: "answer",
      is_template: false,
      in_thought: false,
      is_stop: Boolean(sp.isStop),
      decision_pos: idx > 0 ? idx - 1 : null,
      prob: sp.prob,
      logit: Number((Math.log(Math.max(sp.prob, 1e-5)) + 16.4).toFixed(2)),
      entropy,
      surprisal: Number((-Math.log2(Math.max(sp.prob, 1e-5))).toFixed(2)),
      rank: 1,
      top_k,
      crystallization_layer: sp.cryst,
      ffn_share: sp.ffn,
      j_shift: sp.jShift,
      top_neuron: {
        layer: sp.neuronLayer1 - 1,
        layer_1based: sp.neuronLayer1,
        n: sp.neuronIdx,
        face: sp.neuronFace,
        score,
        write_size: Number((score * 1.18).toFixed(2)),
        act: Number((score * sp.neuronFace * 2.35).toFixed(2)),
        label: sp.neuronTag,
        words: sp.neuronTag.split(" · "),
      },
    };
  });
}
