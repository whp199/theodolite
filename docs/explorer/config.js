/**
 * Theodolite 60-Layer Gemma-4-31B-it Census Explorer — Configuration & Constants.
 *
 * All dataset coordinates match the canonical Apache-2.0 Tier-1 Parquet release
 * on Hugging Face (`anon135/theodolite-gemma4-31b-census`).
 *
 * Override the base URL at runtime via `?base=<url>` (relative or absolute, e.g.
 * `?base=http://127.0.0.1:8081` or `?base=hf://anon135/theodolite-gemma4-31b-census`).
 */

export const MODEL_ID = "google/gemma-4-31B-it-qat-w4a16-ct";
export const MODEL_COMMIT_SHA = "52f3f65bc7a02d555763bc923bd1d9094898219d";
export const TOTAL_LAYERS = 60;
export const NEURONS_PER_LAYER = 21504;
export const TOTAL_NEURONS = TOTAL_LAYERS * NEURONS_PER_LAYER; // 1,290,240

export const DEFAULT_HF_REPO = "anon135/theodolite-gemma4-31b-census";
export const DEFAULT_HF_URL = `https://huggingface.co/datasets/${DEFAULT_HF_REPO}`;
export const DEFAULT_BASE_URL = `https://huggingface.co/datasets/${DEFAULT_HF_REPO}/resolve/main`;
export const GITHUB_REPO_URL = "https://github.com/whp199/theodolite";

export const DUCKDB_CDN_ESM =
  "https://cdn.jsdelivr.net/npm/@duckdb/duckdb-wasm@1.29.0/+esm";

/**
 * Relative paths to the Tier-1 Parquet shards under `base`.
 * Fallback flat filenames are tried automatically if a custom `?base=` serves
 * flat files instead of Hugging Face's `data/<subset>/train-00000-of-00001.parquet` tree.
 */
export const DATASET_FILES = {
  manifest: {
    table: "layer_manifest",
    paths: [
      "data/layer_manifest/train-00000-of-00001.parquet",
      "layer_manifest.parquet",
    ],
    alwaysBuffer: true,
    label: "60-layer manifest",
  },
  lower: {
    table: "lower_natural_firing",
    paths: [
      "data/lower_natural_firing/train-00000-of-00001.parquet",
      "lower_natural_firing.parquet",
    ],
    alwaysBuffer: false,
    label: "L0–L29 Natural-Firing",
  },
  upper: {
    table: "upper_push_units",
    paths: [
      "data/upper_push_units/train-00000-of-00001.parquet",
      "upper_push_units.parquet",
    ],
    alwaysBuffer: false,
    label: "L30–L59 Output Push",
  },
  audits: {
    table: "lower_causal_audits",
    paths: [
      "data/lower_causal_audits/train-00000-of-00001.parquet",
      "lower_causal_audits.parquet",
    ],
    alwaysBuffer: true,
    optional: true,
    label: "L0–L29 causal audits",
  },
};

/**
 * Maximum file size (bytes) to stream into browser RAM via `registerFileBuffer`
 * so repeated queries run in ~15–40 ms. Larger files stay on HTTP Range mode
 * when the host supports HTTP 206 Partial Content.
 */
export const MAX_AUTO_BUFFER_BYTES = 115 * 1024 * 1024; // 115 MiB

/** Built-in industry-friendly concept chips for one-click exploration. */
export const EXAMPLE_QUERIES = [
  { label: "New York", query: "New York", note: "Proper nouns & geographic firing + push" },
  { label: "citations", query: "citations", note: "Academic delimiters & reference markers" },
  { label: "Python", query: "Python", note: "Code syntax & programming concepts" },
  { label: "French", query: "French", note: "Multilingual grammar & lexical steering" },
  { label: "caring", query: "caring", note: "Affective tone & steering recipe leads" },
  { label: "deception", query: "deception", note: "Epistemic & safety-relevant concepts" },
];

/**
 * Documented multi-neuron steering recipes from docs/ATLAS.md.
 * Note: docs/ATLAS.md lists 1-indexed pages (36, 44, 40, 42, 43); here `layer`
 * is strictly 0-indexed (`page = layer + 1`) matching scripts/export_*.py and Parquet.
 */
export const PRESET_RECIPES = {
  caring: {
    name: "Caring (ATLAS.md)",
    note: "Three-neuron additive steering recipe from docs/ATLAS.md (pages 36 & 44 -> L35, L43). Flip every sign for 'contempt'.",
    items: [
      { layer: 35, neuron: 1095, face: null, track: "push", mode: "add", dose: 0.35, summary: "care, leave, mood" },
      { layer: 43, neuron: 9148, face: null, track: "push", mode: "add", dose: 0.5, summary: "fun, party, soft" },
      { layer: 43, neuron: 2057, face: null, track: "push", mode: "add", dose: -0.25, summary: "lovey, holding, hands, love" },
    ],
  },
  villain: {
    name: "Stage Villain (ATLAS.md)",
    note: "Three-neuron additive steering recipe from docs/ATLAS.md (pages 40, 42, 43 -> L39, L41, L42).",
    items: [
      { layer: 39, neuron: 21379, face: null, track: "push", mode: "add", dose: -1.0, summary: "more, common, interesting" },
      { layer: 41, neuron: 4330, face: null, track: "push", mode: "add", dose: -0.5, summary: "mischief, malicious, intent" },
      { layer: 42, neuron: 8862, face: null, track: "push", mode: "add", dose: 0.4, summary: "global, world, mwahahaha" },
    ],
  },
};

/** Resolve `?base=` parameter cleanly, supporting `hf://org/repo` shorthand. */
export function resolveBaseUrl(search = window.location.search) {
  const params = new URLSearchParams(search);
  const raw = (params.get("base") || "").trim();
  if (!raw) {
    return { baseUrl: DEFAULT_BASE_URL, isCustom: false, displaySource: DEFAULT_HF_REPO };
  }
  if (raw.startsWith("hf://")) {
    const repo = raw.slice(5).replace(/^\/+|\/+$/g, "");
    return {
      baseUrl: `https://huggingface.co/datasets/${repo}/resolve/main`,
      isCustom: true,
      displaySource: repo,
    };
  }
  const normalized = raw.replace(/\/+$/, "");
  return {
    baseUrl: normalized,
    isCustom: true,
    displaySource: normalized,
  };
}
