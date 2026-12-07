import type { NeuronTraceResult, PadOverlayMode, PadToken } from "./types";

export interface OverlayVisual {
  background?: string;
  underlineColor?: string;
  color?: string;
}

export interface OverlayMeta {
  id: PadOverlayMode;
  label: string;
  short: string;
  description: string;
  legend: { color: string; label: string }[];
}

export const PAD_OVERLAY_MODES: OverlayMeta[] = [
  {
    id: "confidence",
    label: "Confidence (P)",
    short: "confidence",
    description:
      "Certainty when each word was chosen: clean vellum when the model was sure, gilt when alternatives competed, rubric at high-entropy forks.",
    legend: [
      { color: "transparent", label: "certain (≥ 80%)" },
      { color: "rgba(160, 122, 46, 0.22)", label: "divided (45–80%)" },
      { color: "rgba(143, 43, 30, 0.26)", label: "fork / high entropy (< 45%)" },
    ],
  },
  {
    id: "depth",
    label: "Depth of Thought",
    short: "depth",
    description:
      "Earliest layer where the chosen word crystallized in J-space: early (lapis) through late deep-layer commitment (rubric).",
    legend: [
      { color: "rgba(46, 74, 125, 0.14)", label: "early commit" },
      { color: "rgba(160, 122, 46, 0.24)", label: "mid-stack" },
      { color: "rgba(143, 43, 30, 0.28)", label: "late crystallization" },
    ],
  },
  {
    id: "memory_context",
    label: "Memory vs Context",
    short: "memory / context",
    description:
      "Upper-half balance between feed-forward remembering (gilt) and attention gathering from earlier words (lapis).",
    legend: [
      { color: "rgba(46, 74, 125, 0.26)", label: "attention gathered" },
      { color: "transparent", label: "balanced" },
      { color: "rgba(160, 122, 46, 0.28)", label: "FFN remembered" },
    ],
  },
  {
    id: "pivot",
    label: "J-Space Pivot",
    short: "J-space pivot",
    description:
      "Marks tokens whose J-space trajectory pivoted sharply between mid-stack and the final layer (1 − cos).",
    legend: [
      { color: "transparent", label: "steady path" },
      { color: "rgba(160, 122, 46, 0.22)", label: "moderate turn" },
      { color: "rgba(143, 43, 30, 0.30)", label: "late concept pivot" },
    ],
  },
  {
    id: "neuron_spotlight",
    label: "Neuron Spotlight",
    short: "spotlight",
    description:
      "Colors every token by the spotlighted neuron’s signed firing at the position that decided it: + pole in gilt, − pole in lapis.",
    legend: [
      { color: "rgba(160, 122, 46, 0.34)", label: "+ positive pole" },
      { color: "transparent", label: "near zero" },
      { color: "rgba(46, 74, 125, 0.32)", label: "− negative pole" },
    ],
  },
];

const clamp01 = (x: number) => Math.max(0, Math.min(1, x));

export function padOverlayVisual(
  tok: PadToken,
  mode: PadOverlayMode,
  nLayers: number,
  spotlight: NeuronTraceResult | null,
): OverlayVisual {
  if (tok.is_template) return {};

  if (mode === "confidence") {
    const p = tok.prob;
    const ent = tok.entropy;
    if (p == null && ent == null) return {};
    const unc = p != null ? clamp01(1 - p) : clamp01((ent ?? 0) / 4);
    if (unc < 0.2) return {};
    if (unc < 0.55) {
      const a = 0.09 + unc * 0.26;
      return {
        background: `rgba(160, 122, 46, ${a.toFixed(2)})`,
        underlineColor: "rgba(160, 122, 46, 0.65)",
      };
    }
    const a = 0.13 + unc * 0.23;
    return {
      background: `rgba(143, 43, 30, ${a.toFixed(2)})`,
      underlineColor: "var(--rubric)",
    };
  }

  if (mode === "depth") {
    const c = tok.crystallization_layer;
    if (c == null || nLayers <= 1) return {};
    const frac = clamp01((c - 1) / Math.max(1, nLayers - 1));
    if (frac < 0.42) {
      return {
        background: `rgba(46, 74, 125, ${(0.07 + frac * 0.18).toFixed(2)})`,
        underlineColor: "rgba(46, 74, 125, 0.45)",
      };
    }
    if (frac < 0.72) {
      return {
        background: `rgba(160, 122, 46, ${(0.14 + (frac - 0.42) * 0.44).toFixed(2)})`,
        underlineColor: "var(--gilt)",
      };
    }
    return {
      background: `rgba(143, 43, 30, ${(0.18 + (frac - 0.72) * 0.62).toFixed(2)})`,
      underlineColor: "var(--rubric)",
    };
  }

  if (mode === "memory_context") {
    const share = tok.ffn_share;
    if (share == null) return {};
    const diff = share - 0.5;
    if (Math.abs(diff) < 0.04) return {};
    if (diff > 0) {
      const a = clamp01(diff * 2.2) * 0.34 + 0.07;
      return {
        background: `rgba(160, 122, 46, ${a.toFixed(2)})`,
        underlineColor: "var(--gilt)",
      };
    }
    const a = clamp01(-diff * 2.2) * 0.32 + 0.07;
    return {
      background: `rgba(46, 74, 125, ${a.toFixed(2)})`,
      underlineColor: "var(--lapis)",
    };
  }

  if (mode === "pivot") {
    const shift = tok.j_shift;
    if (shift == null || shift < 0.14) return {};
    if (shift < 0.32) {
      return {
        background: `rgba(160, 122, 46, ${(0.11 + shift * 0.44).toFixed(2)})`,
        underlineColor: "var(--gilt)",
      };
    }
    const a = Math.min(0.38, 0.17 + (shift - 0.28) * 0.45);
    return {
      background: `rgba(143, 43, 30, ${a.toFixed(2)})`,
      underlineColor: "var(--rubric)",
    };
  }

  if (mode === "neuron_spotlight") {
    if (!spotlight) return {};
    const decScore = spotlight.decision_scores?.[tok.idx];
    const pos = tok.decision_pos != null ? tok.decision_pos : tok.idx;
    const s = decScore != null ? decScore : (spotlight.scores[pos] ?? spotlight.scores[tok.idx]);
    if (s == null || Math.abs(s) < 0.08) return {};
    const denom = Math.max(0.25, spotlight.max_abs_score || 1);
    const mag = clamp01(Math.abs(s) / denom);
    if (s > 0) {
      return {
        background: `rgba(160, 122, 46, ${(0.09 + mag * 0.34).toFixed(2)})`,
        underlineColor: "var(--gilt)",
      };
    }
    return {
      background: `rgba(46, 74, 125, ${(0.09 + mag * 0.32).toFixed(2)})`,
      underlineColor: "var(--lapis)",
    };
  }

  return {};
}
