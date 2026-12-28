/**
 * Theodolite 60-Layer Gemma-4-31B-it Census Explorer
 * Zero-GPU, zero-backend static web application powered by DuckDB-WASM.
 *
 * All dynamic text is inserted via safe DOM APIs (textContent / createElement);
 * untrusted data is never concatenated into innerHTML.
 */

import {
  DATASET_FILES,
  DEFAULT_BASE_URL,
  DEFAULT_HF_REPO,
  DUCKDB_CDN_ESM,
  EXAMPLE_QUERIES,
  MODEL_COMMIT_SHA,
  MODEL_ID,
  NEURONS_PER_LAYER,
  PRESET_RECIPES,
  TOTAL_LAYERS,
  resolveBaseUrl,
} from "./config.js";

const PAGE_SIZE = 50;

/* ==========================================================================
 * Application State
 * ========================================================================== */

const state = {
  baseUrl: DEFAULT_BASE_URL,
  displaySource: DEFAULT_HF_REPO,
  loadMode: "auto", // "auto" | "buffer" | "http"
  duckdb: null,
  db: null,
  conn: null,
  workerUrl: null,
  loaded: {
    manifest: false,
    lower: false,
    upper: false,
    audits: false,
  },
  tableFiles: {
    manifest: null,
    lower: null,
    upper: null,
    audits: null,
  },
  searchSources: {
    lower: null,
    upper: null,
  },
  manifestRows: [],
  manifestByLayer: new Map(),

  // Query & filter state
  query: "",
  track: "all", // "all" | "nf" | "push"
  layerMin: 0,
  layerMax: 59,
  pinnedLayer: null, // number | null
  passEmpQ05: true,
  passMarginFdp05: false,
  pushSigOnly: true,
  beatsControlsOnly: false,
  calibratedOnly: false,
  sort: "sig_asc", // "sig_asc" | "sig_desc" | "score_desc" | "score_asc" | "layer_asc" | "layer_desc"
  page: 0,

  // Results
  querySeq: 0,
  rows: [],
  totalCount: 0,
  nfCount: 0,
  pushCount: 0,
  lastElapsedMs: 0,
  selectedKey: null,

  // Multi-neuron recipe builder
  recipe: [],
};

/* ==========================================================================
 * DOM References
 * ========================================================================== */

const $ = (id) => document.getElementById(id);

const dom = {
  rubricsToggle: $("rubrics-toggle"),
  openRecipeBtn: $("open-recipe-btn"),
  recipeCountBadge: $("recipe-count-badge"),
  statNfTotal: $("stat-nf-total"),
  statPushTotal: $("stat-push-total"),
  statBeatsTotal: $("stat-beats-total"),
  engineDot: $("engine-dot"),
  engineStatusText: $("engine-status-text"),
  engineProgress: $("engine-progress"),
  baseUrlInput: $("base-url-input"),
  applyBaseBtn: $("apply-base-btn"),
  resetBaseBtn: $("reset-base-btn"),
  localParquetInput: $("local-parquet-input"),
  layerStrip: $("layer-strip"),
  layerAxis: $("layer-axis"),
  stripReadout: $("strip-readout"),
  clearLayerPinBtn: $("clear-layer-pin-btn"),
  manifestTableBody: $("manifest-table-body"),
  searchForm: $("search-form"),
  queryInput: $("query-input"),
  clearAllBtn: $("clear-all-btn"),
  exampleChips: $("example-chips"),
  layerMinInput: $("layer-min-input"),
  layerMaxInput: $("layer-max-input"),
  layerMinSlider: $("layer-min-slider"),
  layerMaxSlider: $("layer-max-slider"),
  pageMinLabel: $("page-min-label"),
  pageMaxLabel: $("page-max-label"),
  sortSelect: $("sort-select"),
  toggleEmpQ05: $("toggle-emp-q05"),
  toggleMarginFdp05: $("toggle-margin-fdp05"),
  togglePushSig: $("toggle-push-sig"),
  toggleBeatsControls: $("toggle-beats-controls"),
  toggleCalibrated: $("toggle-calibrated"),
  resultsSummary: $("results-summary"),
  liveAnnouncer: $("live-announcer"),
  prevPageBtn: $("prev-page-btn"),
  nextPageBtn: $("next-page-btn"),
  pageIndicator: $("page-indicator"),
  resultsTable: $("results-table"),
  resultsTbody: $("results-tbody"),
  inspectorDialog: $("inspector-dialog"),
  inspectorEyebrow: $("inspector-eyebrow"),
  inspectorTitle: $("inspector-title"),
  inspectorBody: $("inspector-body"),
  recipeDialog: $("recipe-dialog"),
  recipeBody: $("recipe-body"),
};

/* ==========================================================================
 * Pure Formatting & Value Helpers (Arrow/BigInt-safe)
 * ========================================================================== */

function toNum(v) {
  if (v === null || v === undefined) return null;
  if (typeof v === "bigint") return Number(v);
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function toBool(v) {
  if (v === null || v === undefined) return null;
  return Boolean(v);
}

function toArr(v) {
  if (!v) return [];
  if (Array.isArray(v)) return v.map((x) => (typeof x === "bigint" ? Number(x) : x));
  if (typeof v.toArray === "function") {
    return Array.from(v.toArray(), (x) => (typeof x === "bigint" ? Number(x) : x));
  }
  if (typeof v[Symbol.iterator] === "function" && typeof v !== "string") {
    return Array.from(v, (x) => (typeof x === "bigint" ? Number(x) : x));
  }
  return [];
}

function fmtInt(n) {
  const num = toNum(n);
  return num === null ? "—" : num.toLocaleString("en-US");
}

function fmtPct(frac, digits = 1) {
  const num = toNum(frac);
  return num === null ? "—" : `${(num * 100).toFixed(digits)}%`;
}

function fmtPval(p) {
  const num = toNum(p);
  if (num === null) return "—";
  if (num === 0) return "<1e-300";
  if (num < 0.0005) return num.toExponential(1);
  if (num < 0.01) return num.toFixed(4);
  return num.toFixed(3);
}

function fmtScore(x, digits = 2) {
  const num = toNum(x);
  return num === null ? "—" : num.toFixed(digits);
}

function fmtDose(d) {
  const num = toNum(d);
  if (num === null) return "0";
  if (num > 0) return `+${num}`;
  return String(num);
}

function fmtBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const mb = bytes / (1024 * 1024);
  return mb >= 1 ? `${mb.toFixed(1)} MB` : `${(bytes / 1024).toFixed(0)} KB`;
}

function clampLayer(v, fallback) {
  const n = Number.parseInt(String(v), 10);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(0, Math.min(TOTAL_LAYERS - 1, n));
}

function sqlQuote(str) {
  return `'${String(str).replaceAll("'", "''")}'`;
}

function sqlLikePattern(term) {
  const escaped = String(term)
    .replaceAll("\\", "\\\\")
    .replaceAll("%", "\\%")
    .replaceAll("_", "\\_");
  return sqlQuote(`%${escaped}%`);
}

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = String(v);
    else if (k === "dataset") {
      for (const [dk, dv] of Object.entries(v)) {
        if (dv !== null && dv !== undefined) node.dataset[dk] = String(dv);
      }
    } else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2), v);
    } else if (v === true) {
      node.setAttribute(k, "");
    } else {
      node.setAttribute(k, String(v));
    }
  }
  const list = Array.isArray(children) ? children : [children];
  for (const child of list) {
    if (child === null || child === undefined || child === false) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

/**
 * Parse a user search query:
 * - Recognizes neuron shortcuts: `L46 N17966`, `L46:17966`, `46:17966`, `L0-n2m`, `L0-n2p`
 * - Recognizes explicit quoted phrases `"New York"`
 * - Otherwise splits into whitespace tokens for multi-term AND matching
 */
function parseSearchQuery(raw) {
  const trimmed = String(raw || "").trim();
  if (!trimmed) return { kind: "empty", terms: [], highlightTerms: [] };

  // Key shortcut: L0-n2m / L0-n2p / L45-n13641
  const keyMatch = trimmed.match(/^L(\d{1,2})[-_:]n?(\d{1,5})([pm])?$/i);
  if (keyMatch) {
    const layer = clampLayer(keyMatch[1], -1);
    const neuron = Number.parseInt(keyMatch[2], 10);
    const faceChar = keyMatch[3]?.toLowerCase();
    const face = faceChar === "p" ? "pos" : faceChar === "m" ? "neg" : null;
    if (layer >= 0 && neuron >= 0 && neuron < NEURONS_PER_LAYER) {
      return { kind: "neuron", layer, neuron, face, terms: [], highlightTerms: [] };
    }
  }

  // Layer + neuron shortcut: "L46 N17966", "L46 17966", "46:17966"
  const lnMatch = trimmed.match(/^L?(\d{1,2})[\s:·,/]+N?(\d{1,5})$/i);
  if (lnMatch) {
    const layer = clampLayer(lnMatch[1], -1);
    const neuron = Number.parseInt(lnMatch[2], 10);
    if (layer >= 0 && neuron >= 0 && neuron < NEURONS_PER_LAYER) {
      return { kind: "neuron", layer, neuron, face: null, terms: [], highlightTerms: [] };
    }
  }

  // Extract quoted phrases + remaining bare words
  const terms = [];
  const regex = /"([^"]+)"|(\S+)/g;
  let match;
  while ((match = regex.exec(trimmed)) !== null) {
    const tok = (match[1] ?? match[2] ?? "").trim();
    if (tok) terms.push(tok);
  }
  return {
    kind: "text",
    terms,
    highlightTerms: terms.filter((t) => t.length >= 2),
  };
}

/** Build safe highlighted DocumentFragment using <mark class="hl"> (zero innerHTML). */
function renderHighlightedText(text, terms) {
  const str = String(text ?? "");
  const frag = document.createDocumentFragment();
  if (!terms || !terms.length || !str) {
    frag.append(document.createTextNode(str));
    return frag;
  }
  const escaped = terms
    .map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))
    .filter(Boolean);
  if (!escaped.length) {
    frag.append(document.createTextNode(str));
    return frag;
  }
  const re = new RegExp(`(${escaped.join("|")})`, "gi");
  let lastIdx = 0;
  let m;
  while ((m = re.exec(str)) !== null) {
    if (m.index > lastIdx) {
      frag.append(document.createTextNode(str.slice(lastIdx, m.index)));
    }
    frag.append(el("mark", { class: "hl", text: m[0] }));
    lastIdx = m.index + m[0].length;
    if (m[0].length === 0) break;
  }
  if (lastIdx < str.length) {
    frag.append(document.createTextNode(str.slice(lastIdx)));
  }
  return frag;
}

/* ==========================================================================
 * Engine Status & Announcements
 * ========================================================================== */

function setEngineStatus(text, statusState = "loading", progressPct = null) {
  dom.engineStatusText.textContent = text;
  dom.engineDot.dataset.state = statusState;
  if (progressPct === null) {
    dom.engineProgress.hidden = true;
  } else {
    dom.engineProgress.hidden = false;
    dom.engineProgress.value = Math.max(0, Math.min(100, progressPct));
  }
}

let lastAnnouncement = "";
function announce(msg) {
  let out = String(msg || "");
  if (!out) return;
  if (out === lastAnnouncement) out += "\u00A0";
  lastAnnouncement = out;
  dom.liveAnnouncer.textContent = out;
}

/* ==========================================================================
 * DuckDB-WASM Initialization & Hybrid Parquet Loading
 * ========================================================================== */

async function initDuckDB() {
  if (state.conn) return;
  setEngineStatus("Loading DuckDB-WASM runtime from jsDelivr…", "loading", 8);

  const duckdb = await import(DUCKDB_CDN_ESM);
  const bundles = duckdb.getJsDelivrBundles();
  const bundle = await duckdb.selectBundle(bundles);

  // Blob-wrapped worker avoids cross-origin Worker SecurityError from CDN URLs
  const workerUrl = URL.createObjectURL(
    new Blob([`importScripts("${bundle.mainWorker}");`], { type: "text/javascript" }),
  );
  const worker = new Worker(workerUrl);
  const logger = new duckdb.ConsoleLogger(duckdb.LogLevel.WARNING);
  const db = new duckdb.AsyncDuckDB(logger, worker);
  await db.instantiate(bundle.mainModule, bundle.pthreadWorker);
  const conn = await db.connect();

  state.duckdb = duckdb;
  state.db = db;
  state.conn = conn;
  state.workerUrl = workerUrl;
}

let dbLock = Promise.resolve();
function withDbLock(fn) {
  const next = dbLock.then(fn, fn);
  dbLock = next.catch(() => {});
  return next;
}

async function queryRows(sql) {
  const result = await state.conn.query(sql);
  return result.toArray().map((row) => row.toJSON());
}

/** Read a Fetch Response body as Uint8Array with live progress callbacks. */
async function readResponseWithProgress(resp, onProgress) {
  const total = Number.parseInt(resp.headers.get("content-length") || "0", 10) || 0;
  if (!resp.body || typeof resp.body.getReader !== "function") {
    const buf = new Uint8Array(await resp.arrayBuffer());
    onProgress?.(buf.byteLength, buf.byteLength);
    return buf;
  }
  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    onProgress?.(received, total || received);
  }
  const merged = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return merged;
}

/**
 * Probe a candidate URL for availability, total size, and HTTP Range support.
 * Normalizes to an absolute URL so DuckDB's blob: Web Worker can fetch it cleanly.
 */
async function probeParquetUrl(baseUrl, candidatePaths, onProgress) {
  for (const rel of candidatePaths) {
    const absUrl = new URL(`${baseUrl}/${rel}`, window.location.href).href;
    try {
      const resp = await fetch(absUrl, {
        method: "GET",
        headers: { Range: "bytes=0-3" },
      });
      if (resp.status === 206) {
        const cr = resp.headers.get("content-range") || "";
        const totalMatch = cr.match(/\/(\d+)$/);
        const size = totalMatch ? Number.parseInt(totalMatch[1], 10) : null;
        await resp.arrayBuffer();
        return { url: absUrl, ok: true, size, acceptsRange: true };
      }
      if (resp.ok) {
        // Non-Range server (e.g. python3 -m http.server) returned 200 OK with full body
        const buf = await readResponseWithProgress(resp, onProgress);
        return { url: absUrl, ok: true, size: buf.byteLength, acceptsRange: false, prefetchedBuffer: buf };
      }
    } catch {
      // Try next candidate path
    }
  }
  return null;
}

/** Fetch a Parquet file with streaming byte-progress callback. */
async function fetchWithProgress(url, onProgress) {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} fetching ${url}`);
  }
  return readResponseWithProgress(resp, onProgress);
}

/**
 * Build compact projected in-memory DuckDB search tables so repeated full-text
 * searches across all 60 layers run in ~15–40 ms with zero repeat network traffic,
 * while heavy inspector-only columns (per_prompt_json, dose_metrics_json, arrays)
 * remain in Parquet and are fetched on demand via single row-group pruning.
 */
async function buildSearchIndexTable(key) {
  const file = state.tableFiles[key];
  if (!file) return;
  if (key === "lower") {
    await state.conn.query(`
      CREATE OR REPLACE TEMP TABLE lower_search_idx AS
      SELECT
        CAST(layer AS TINYINT) AS layer,
        CAST(page AS TINYINT) AS page,
        CAST(neuron AS INTEGER) AS neuron,
        face,
        key AS unit_key,
        pattern AS summary_text,
        CAST(q_emp AS DOUBLE) AS sig,
        CAST(own_margin AS DOUBLE) AS score,
        CAST(own_right AS SMALLINT) AS own_right,
        CAST(n_items AS SMALLINT) AS n_items,
        CAST(own_acc AS REAL) AS own_acc,
        pass_emp_q05 AS flag_primary,
        pass_margin_fdp05 AS flag_secondary,
        regime AS meta_tag
      FROM read_parquet(${sqlQuote(file)})
    `);
    state.searchSources.lower = "lower_search_idx";
  } else if (key === "upper") {
    await state.conn.query(`
      CREATE OR REPLACE TEMP TABLE upper_search_idx AS
      SELECT
        CAST(layer AS TINYINT) AS layer,
        CAST(page AS TINYINT) AS page,
        CAST(neuron AS INTEGER) AS neuron,
        key AS unit_key,
        words_text AS summary_text,
        CAST(q AS DOUBLE) AS sig,
        CAST(z AS REAL) AS score,
        pass_q05 AS flag_primary,
        beats_all_controls AS flag_secondary,
        doses_calibrated,
        CAST(p AS DOUBLE) AS push_p,
        CAST(mass AS REAL) AS push_mass,
        top_word,
        design AS meta_tag
      FROM read_parquet(${sqlQuote(file)})
      WHERE kind = 'neuron'
    `);
    state.searchSources.upper = "upper_search_idx";
  }
}

/**
 * Register a dataset Parquet file in DuckDB-WASM.
 * On Range-capable hosts (Hugging Face or Range-enabled HTTP servers), uses
 * DuckDBDataProtocol.HTTP for large shards so column projection skips ~90 MB of
 * inspector-only JSON/array columns during index build, and automatically falls
 * back to streaming fetch + registerFileBuffer if HTTP Range is unavailable.
 */
async function registerDatasetFile(key, baseUrl, onProgress) {
  const spec = DATASET_FILES[key];
  const virtualName = `${spec.table}.parquet`;

  const probe = await probeParquetUrl(baseUrl, spec.paths, onProgress);
  if (!probe) {
    if (spec.optional) return false;
    throw new Error(`Could not locate ${spec.label} under ${baseUrl}`);
  }

  const preferHttpProjection =
    !spec.alwaysBuffer &&
    probe.acceptsRange &&
    state.loadMode !== "buffer";

  if (preferHttpProjection) {
    const okHttp = await withDbLock(async () => {
      try {
        await state.db.dropFile(virtualName);
      } catch {
        // Ignore if not previously registered
      }
      await state.db.registerFileURL(
        virtualName,
        probe.url,
        state.duckdb.DuckDBDataProtocol.HTTP,
        false,
      );
      try {
        state.tableFiles[key] = virtualName;
        if (key === "lower" || key === "upper") {
          // Column-projected load over HTTP Range: reads only search columns (~30 MB vs 124 MB)
          onProgress?.(Math.round((probe.size || 100) * 0.25), probe.size || 100);
          await buildSearchIndexTable(key);
          onProgress?.(probe.size || 100, probe.size || 100);
        } else {
          await state.conn.query(`SELECT 1 FROM read_parquet(${sqlQuote(virtualName)}) LIMIT 1`);
          onProgress?.(1, 1);
        }
        state.loaded[key] = true;
        return true;
      } catch (httpErr) {
        console.warn(`[Theodolite Explorer] HTTP Range fallback for ${key}:`, httpErr?.message || httpErr);
        try {
          await state.db.dropFile(virtualName);
        } catch {
          // ignore
        }
        return false;
      }
    });
    if (okHttp) return true;
  }

  const buf =
    probe.prefetchedBuffer ??
    (await fetchWithProgress(probe.url, (got, tot) => {
      onProgress?.(got, tot || probe.size || got);
    }));

  await withDbLock(async () => {
    try {
      await state.db.dropFile(virtualName);
    } catch {
      // ignore
    }
    await state.db.registerFileBuffer(virtualName, buf);
    state.tableFiles[key] = virtualName;
    if (key === "lower" || key === "upper") {
      await buildSearchIndexTable(key);
    }
    state.loaded[key] = true;
  });
  return true;
}

async function loadAllDatasets(baseUrl) {
  state.baseUrl = baseUrl;
  state.loaded = { manifest: false, lower: false, upper: false, audits: false };
  state.searchSources = { lower: null, upper: null };
  dom.baseUrlInput.value = baseUrl;

  try {
    await initDuckDB();

    // Stage 1: Load 60-layer manifest first (~25 KB) -> instant interactive chart!
    setEngineStatus(`Loading 60-layer manifest from ${state.displaySource}…`, "loading", 18);
    await registerDatasetFile("manifest", baseUrl);
    await loadManifestIntoUI();

    // Stage 2: Load lower_natural_firing, upper_push_units, and lower_causal_audits in parallel
    const progress = {
      lower: { got: 0, tot: 1 },
      upper: { got: 0, tot: 1 },
      audits: { got: 0, tot: 1 },
    };

    const reportCombinedProgress = () => {
      const got = progress.lower.got + progress.upper.got + progress.audits.got;
      const tot = Math.max(1, progress.lower.tot + progress.upper.tot + progress.audits.tot);
      const pct = 22 + Math.round((Math.min(got, tot) / tot) * 76);
      const mbStr = got > 1024 ? ` (${fmtBytes(got)} / ${fmtBytes(tot)})` : "";
      setEngineStatus(`Streaming census Parquet shards${mbStr}…`, "loading", pct);
    };

    const lowerPromise = registerDatasetFile("lower", baseUrl, (g, t) => {
      progress.lower = { got: g, tot: Math.max(t, g, 1) };
      reportCombinedProgress();
    }).then(() => {
      // If user only wants L0-L29, render results immediately once lower shard arrives
      if (state.track === "nf") void runSearch();
    });

    const upperPromise = registerDatasetFile("upper", baseUrl, (g, t) => {
      progress.upper = { got: g, tot: Math.max(t, g, 1) };
      reportCombinedProgress();
    }).then(() => {
      if (state.track === "push") void runSearch();
    });

    const auditsPromise = registerDatasetFile("audits", baseUrl, (g, t) => {
      progress.audits = { got: g, tot: Math.max(t, g, 1) };
      reportCombinedProgress();
    });

    await Promise.all([lowerPromise, upperPromise, auditsPromise]);

    const auditNote = state.loaded.audits ? " · 3,840 causal audits ready" : "";
    setEngineStatus(
      `Ready · DuckDB-WASM · Source: ${state.displaySource}${auditNote}`,
      "ready",
      null,
    );
    await runSearch();
    await maybeOpenDeepLinkedNeuron();
  } catch (err) {
    console.error("[Theodolite Explorer] Dataset load error:", err);
    setEngineStatus(
      `Failed to load Parquet data from ${baseUrl}: ${err?.message || err}. Use "Data Source & Local Files" to point to local Parquet files or ?base=<url>.`,
      "error",
      null,
    );
    dom.resultsSummary.textContent = "Unable to load census Parquet shards.";
    dom.resultsTbody.replaceChildren(
      el("tr", {}, [
        el("td", {
          colspan: "6",
          class: "empty-state",
          text: "Dataset files could not be reached. Open 'Data Source & Local Files' above to set a local ?base= URL or drop local Parquet files.",
        }),
      ]),
    );
  }
}

/** Allow offline users to pick local .parquet files directly in the browser. */
async function handleLocalParquetFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  try {
    await initDuckDB();
    setEngineStatus(`Loading ${files.length} local Parquet file(s)…`, "loading", 35);
    for (const file of files) {
      const name = file.name.toLowerCase();
      let key = null;
      if (name.includes("manifest")) key = "manifest";
      else if (name.includes("lower_natural") || name.includes("natural_firing")) key = "lower";
      else if (name.includes("upper_push") || name.includes("push_units")) key = "upper";
      else if (name.includes("causal_audit") || name.includes("audit")) key = "audits";
      if (!key) continue;

      const virtualName = `${DATASET_FILES[key].table}.parquet`;
      try {
        await state.db.dropFile(virtualName);
      } catch {
        // ignore
      }
      const buf = new Uint8Array(await file.arrayBuffer());
      await state.db.registerFileBuffer(virtualName, buf);
      state.tableFiles[key] = virtualName;
      if (key === "lower" || key === "upper") {
        await buildSearchIndexTable(key);
      }
      state.loaded[key] = true;
    }
    if (state.loaded.manifest) await loadManifestIntoUI();
    state.displaySource = "local files";
    setEngineStatus("Ready · DuckDB-WASM · Source: local browser files", "ready", null);
    await runSearch();
  } catch (err) {
    setEngineStatus(`Local file load error: ${err?.message || err}`, "error", null);
  }
}

/* ==========================================================================
 * 60-Layer Manifest & Overview Yield Bar Strip
 * ========================================================================== */

async function loadManifestIntoUI() {
  const rows = await queryRows(`
    SELECT * FROM read_parquet(${sqlQuote(state.tableFiles.manifest)})
    ORDER BY layer ASC
  `);
  state.manifestRows = rows;
  state.manifestByLayer.clear();

  let nfQ05 = 0;
  let pushQ05 = 0;
  let pushBeats = 0;

  for (const r of rows) {
    const layer = toNum(r.layer);
    state.manifestByLayer.set(layer, r);
    if (r.side === "input") {
      nfQ05 += toNum(r.nf_emp_q05_count) ?? toNum(r.primary_yield_count) ?? 0;
    } else {
      pushQ05 += toNum(r.push_q05_count) ?? 0;
      pushBeats += toNum(r.push_beats_all_controls_count) ?? 0;
    }
  }

  dom.statNfTotal.textContent = fmtInt(nfQ05);
  dom.statPushTotal.textContent = fmtInt(pushQ05);
  dom.statBeatsTotal.textContent = fmtInt(pushBeats);

  renderLayerStrip();
  renderManifestTable();
}

function layerPrimaryCount(r) {
  if (!r) return 0;
  if (r.side === "input") {
    return toNum(r.nf_emp_q05_count) ?? toNum(r.primary_yield_count) ?? 0;
  }
  const q05 = toNum(r.push_q05_count) ?? 0;
  const beats = toNum(r.push_beats_all_controls_count) ?? 0;
  const u2a = r.u2_pass_2a ? (toNum(r.u2_2a_count) ?? 0) : 0;
  const u2b = r.u2_pass_2b ? (toNum(r.u2_2b_count) ?? 0) : 0;
  // For L30-L59, show push_q05_count if >0, else passing U2 count or beats_all_controls so low-q layers remain visible
  return q05 > 0 ? q05 : Math.max(u2a, u2b, beats);
}

function layerSecondaryCount(r) {
  if (!r) return 0;
  if (r.side === "input") return toNum(r.nf_named_union_count) ?? 0;
  return toNum(r.push_beats_all_controls_count) ?? 0;
}

function renderLayerStrip() {
  const rows = state.manifestRows;
  if (!rows.length) return;

  const maxCount = Math.max(
    1,
    ...rows.map((r) => Math.max(layerPrimaryCount(r), layerSecondaryCount(r))),
  );

  const stripFrag = document.createDocumentFragment();
  const axisFrag = document.createDocumentFragment();

  for (let layer = 0; layer < TOTAL_LAYERS; layer++) {
    if (layer === 30) {
      stripFrag.append(el("div", { class: "layer-boundary", "aria-hidden": "true" }));
      axisFrag.append(el("span", { class: "axis-tick", text: "|" }));
    }

    const r = state.manifestByLayer.get(layer);
    const side = r?.side ?? (layer < 30 ? "input" : "output");
    const calibrated = side === "output" ? Boolean(r?.doses_calibrated) : true;
    const primary = layerPrimaryCount(r);
    const secondary = layerSecondaryCount(r);
    const pct = Math.max(2, Math.round((primary / maxCount) * 100));
    const secPct = Math.max(0, Math.min(100, Math.round((secondary / maxCount) * 100)));
    const inRange = layer >= state.layerMin && layer <= state.layerMax;
    const pinned = state.pinnedLayer === layer;

    const labelParts = [
      `Layer ${layer} (page ${layer + 1})`,
      side === "input" ? "Input-Side Natural-Firing" : "Output-Side Push",
      side === "input"
        ? `${fmtInt(primary)} emp q<=0.05`
        : `${fmtInt(toNum(r?.push_q05_count) ?? 0)} q<=0.05, ${fmtInt(toNum(r?.push_beats_all_controls_count) ?? 0)} beat controls`,
    ];
    if (side === "output" && !calibrated) labelParts.push("doses not calibrated");

    const barFill = el("span", { class: "bar-fill" });
    barFill.style.setProperty("--bar-pct", `${pct}%`);

    const btnChildren = [barFill];
    if (secondary > 0 && secondary !== primary) {
      const tick = el("span", { class: "bar-secondary-tick", "aria-hidden": "true" });
      tick.style.setProperty("--sec-pct", `${secPct}%`);
      btnChildren.push(tick);
    }

    const btn = el(
      "button",
      {
        type: "button",
        class: "layer-bar-btn",
        "aria-label": labelParts.join(" · "),
        "aria-pressed": pinned ? "true" : "false",
        dataset: {
          layer,
          side,
          calibrated: String(calibrated),
          inRange: String(inRange),
        },
        onmouseenter: () => updateStripReadout(layer),
        onfocus: () => updateStripReadout(layer),
        onclick: () => togglePinLayer(layer),
      },
      btnChildren,
    );
    stripFrag.append(btn);

    const showTick = layer === 0 || layer === 14 || layer === 29 || layer === 30 || layer === 45 || layer === 59;
    axisFrag.append(el("span", { class: "axis-tick", text: showTick ? `L${layer}` : "" }));
  }

  dom.layerStrip.replaceChildren(stripFrag);
  dom.layerAxis.replaceChildren(axisFrag);
  updateStripHighlight();
}

function updateStripHighlight() {
  const buttons = dom.layerStrip.querySelectorAll(".layer-bar-btn");
  for (const btn of buttons) {
    const l = Number(btn.dataset.layer);
    btn.dataset.inRange = String(l >= state.layerMin && l <= state.layerMax);
    btn.setAttribute("aria-pressed", state.pinnedLayer === l ? "true" : "false");
  }
  dom.clearLayerPinBtn.hidden = state.pinnedLayer === null;
}

function updateStripReadout(layer) {
  const r = state.manifestByLayer.get(layer);
  if (!r) return;

  const frag = document.createDocumentFragment();
  frag.append(el("strong", { class: "mono", text: `L${layer} (p.${layer + 1})` }));
  frag.append(document.createTextNode(" · "));

  if (r.side === "input") {
    frag.append(el("span", { class: "track-badge nf", text: `Input · NF (${r.regime || "nf-2"})` }));
    frag.append(
      document.createTextNode(
        `  emp q≤0.05: ${fmtInt(r.nf_emp_q05_count)} (${fmtPct((toNum(r.nf_emp_q05_count) ?? 0) / NEURONS_PER_LAYER)})` +
          ` · margin FDP05: ${fmtInt(r.nf_margin_fdp05_count)}` +
          ` · union: ${fmtInt(r.nf_named_union_count)}` +
          ` · causal audit p=${fmtPval(r.nf_causal_wilcoxon_p)}`,
      ),
    );
  } else {
    const cal = Boolean(r.doses_calibrated);
    frag.append(
      el("span", {
        class: `track-badge ${cal ? "push-cal" : "push-uncal"}`,
        text: cal ? `Output · Push (${r.design}) · calibrated` : `Output · Push (${r.design}) · uncalibrated`,
      }),
    );
    const hasU2 = toNum(r.u2_2a_count) !== null || toNum(r.u2_2b_count) !== null;
    const u2aStr = `${fmtInt(r.u2_2a_count)}${r.u2_pass_2a === false ? " (miss)" : ""}`;
    const u2bStr = `${fmtInt(r.u2_2b_count)}${r.u2_pass_2b === false ? " (miss)" : ""}`;
    const extraU2 = hasU2 ? ` · U2 2A: ${u2aStr}, 2B: ${u2bStr}` : "";
    frag.append(
      document.createTextNode(
        `  q≤0.05: ${fmtInt(r.push_q05_count)} · beats all controls: ${fmtInt(r.push_beats_all_controls_count)}${extraU2}`,
      ),
    );
  }

  if (r.volunteer_credit) {
    frag.append(el("span", { class: "muted", text: ` · ${r.volunteer_credit}` }));
  }

  // Keep the clear-pin button at the right
  dom.stripReadout.replaceChildren(el("span", {}, [frag]), dom.clearLayerPinBtn);
  dom.clearLayerPinBtn.hidden = state.pinnedLayer === null;
}

function togglePinLayer(layer) {
  if (state.pinnedLayer === layer) {
    clearLayerPin();
    return;
  }
  state.pinnedLayer = layer;
  state.layerMin = layer;
  state.layerMax = layer;
  // Ensure track includes this layer
  if (layer < 30 && state.track === "push") setTrack("all", false);
  if (layer >= 30 && state.track === "nf") setTrack("all", false);
  state.page = 0;
  syncControlsFromState();
  updateStripHighlight();
  updateStripReadout(layer);
  void runSearch();
}

function resetStripReadout() {
  dom.stripReadout.replaceChildren(
    el("span", {
      class: "muted",
      text: "Hover or focus any layer bar to inspect yield, calibration, and audit figures; click to filter.",
    }),
    dom.clearLayerPinBtn,
  );
  dom.clearLayerPinBtn.hidden = true;
}

function clearLayerPin() {
  state.pinnedLayer = null;
  if (state.track === "nf") {
    state.layerMin = 0;
    state.layerMax = 29;
  } else if (state.track === "push") {
    state.layerMin = 30;
    state.layerMax = 59;
  } else {
    state.layerMin = 0;
    state.layerMax = 59;
  }
  state.page = 0;
  syncControlsFromState();
  updateStripHighlight();
  resetStripReadout();
  void runSearch();
}

function renderManifestTable() {
  const frag = document.createDocumentFragment();
  for (const r of state.manifestRows) {
    const layer = toNum(r.layer);
    const isInput = r.side === "input";
    const calText = isInput
      ? "empirical null"
      : r.doses_calibrated
        ? "calibrated"
        : r.calibration_status || "uncalibrated";
    const primary = isInput
      ? `${fmtInt(r.nf_emp_q05_count)} emp q≤0.05`
      : `${fmtInt(r.push_q05_count)} q≤0.05`;
    const secondary = isInput
      ? `${fmtInt(r.nf_margin_fdp05_count)} mFDP05 · audit p=${fmtPval(r.nf_causal_wilcoxon_p)}`
      : `${fmtInt(r.push_beats_all_controls_count)} beat controls`;
    const hw = [r.volunteer_credit, r.hardware_card].filter(Boolean).join(" · ") || "—";

    const tr = el(
      "tr",
      {
        onclick: () => togglePinLayer(layer),
        style: "cursor: pointer;",
      },
      [
        el("td", { class: "mono", text: `L${layer}` }),
        el("td", { class: "mono", text: `p.${toNum(r.page)}` }),
        el("td", {}, [
          el("span", {
            class: `track-badge ${isInput ? "nf" : r.doses_calibrated ? "push-cal" : "push-uncal"}`,
            text: isInput ? "Input · NF" : "Output · Push",
          }),
        ]),
        el("td", { class: "mono", text: isInput ? r.regime || "—" : r.design || "—" }),
        el("td", { class: "mono", text: r.kit || "—" }),
        el("td", { class: !isInput && !r.doses_calibrated ? "red" : "", text: calText }),
        el("td", { class: "mono", text: primary }),
        el("td", { class: "mono muted", text: secondary }),
        el("td", { class: "muted", text: hw }),
      ],
    );
    frag.append(tr);
  }
  dom.manifestTableBody.replaceChildren(frag);
}

/* ==========================================================================
 * Unified Cross-Track SQL Builder & Search Execution
 * ========================================================================== */

function buildLowerWhere(parsed) {
  if (parsed.kind === "neuron") {
    const conds = [`layer = ${parsed.layer}`, `neuron = ${parsed.neuron}`];
    if (parsed.face) conds.push(`face = ${sqlQuote(parsed.face)}`);
    return conds.join(" AND ");
  }
  const conds = [
    `layer >= ${clampLayer(state.layerMin, 0)}`,
    `layer <= ${Math.min(29, clampLayer(state.layerMax, 59))}`,
  ];
  if (state.passEmpQ05) conds.push("flag_primary IS TRUE");
  if (state.passMarginFdp05) conds.push("flag_secondary IS TRUE");

  if (parsed.kind === "text") {
    for (const term of parsed.terms) {
      conds.push(`summary_text ILIKE ${sqlLikePattern(term)} ESCAPE '\\'`);
    }
  }
  return conds.join(" AND ");
}

function buildUpperWhere(parsed) {
  if (parsed.kind === "neuron") {
    return `layer = ${parsed.layer} AND neuron = ${parsed.neuron}`;
  }
  const conds = [
    `layer >= ${Math.max(30, clampLayer(state.layerMin, 0))}`,
    `layer <= ${clampLayer(state.layerMax, 59)}`,
  ];
  if (state.beatsControlsOnly) {
    conds.push("flag_secondary IS TRUE");
  } else if (state.pushSigOnly) {
    conds.push("(flag_primary IS TRUE OR flag_secondary IS TRUE)");
  }
  if (state.calibratedOnly) {
    conds.push("doses_calibrated IS TRUE");
  }

  if (parsed.kind === "text") {
    for (const term of parsed.terms) {
      conds.push(`summary_text ILIKE ${sqlLikePattern(term)} ESCAPE '\\'`);
    }
  }
  return conds.join(" AND ");
}

function orderBySql() {
  switch (state.sort) {
    case "sig_desc":
      return "sig DESC NULLS LAST, score ASC NULLS LAST, layer ASC, neuron ASC";
    case "score_desc":
      return "score DESC NULLS LAST, sig ASC NULLS LAST, layer ASC, neuron ASC";
    case "score_asc":
      return "score ASC NULLS LAST, sig ASC NULLS LAST, layer ASC, neuron ASC";
    case "layer_asc":
      return "layer ASC, neuron ASC, face ASC NULLS LAST";
    case "layer_desc":
      return "layer DESC, neuron DESC, face ASC NULLS LAST";
    case "sig_asc":
    default:
      return "sig ASC NULLS LAST, score DESC NULLS LAST, layer ASC, neuron ASC";
  }
}

async function runSearch() {
  const seq = ++state.querySeq;
  const parsed = parseSearchQuery(state.query);
  const directNeuron = parsed.kind === "neuron";

  const wantLower =
    state.loaded.lower &&
    Boolean(state.searchSources.lower) &&
    (directNeuron ? parsed.layer < 30 : (state.track === "all" || state.track === "nf") && state.layerMin <= 29);
  const wantUpper =
    state.loaded.upper &&
    Boolean(state.searchSources.upper) &&
    (directNeuron ? parsed.layer >= 30 : (state.track === "all" || state.track === "push") && state.layerMax >= 30);

  if (!wantLower && !wantUpper) {
    if (!state.loaded.lower && !state.loaded.upper) return;
    state.rows = [];
    state.totalCount = 0;
    state.nfCount = 0;
    state.pushCount = 0;
    renderResults([], 0);
    return;
  }

  const t0 = performance.now();

  const lowerSelect = `
    SELECT
      'input' AS side,
      CAST(layer AS INTEGER) AS layer,
      CAST(page AS INTEGER) AS page,
      CAST(neuron AS INTEGER) AS neuron,
      face,
      unit_key,
      summary_text,
      sig,
      CAST(score AS DOUBLE) AS score,
      CAST(own_right AS INTEGER) AS own_right,
      CAST(n_items AS INTEGER) AS n_items,
      CAST(own_acc AS DOUBLE) AS own_acc,
      flag_primary,
      flag_secondary,
      CAST(NULL AS BOOLEAN) AS doses_calibrated,
      CAST(NULL AS DOUBLE) AS push_p,
      CAST(NULL AS DOUBLE) AS push_mass,
      CAST(NULL AS VARCHAR) AS top_word,
      meta_tag
    FROM ${state.searchSources.lower}
    WHERE ${buildLowerWhere(parsed)}
  `;

  const upperSelect = `
    SELECT
      'output' AS side,
      CAST(layer AS INTEGER) AS layer,
      CAST(page AS INTEGER) AS page,
      CAST(neuron AS INTEGER) AS neuron,
      CAST(NULL AS VARCHAR) AS face,
      unit_key,
      summary_text,
      sig,
      CAST(score AS DOUBLE) AS score,
      CAST(NULL AS INTEGER) AS own_right,
      CAST(NULL AS INTEGER) AS n_items,
      CAST(NULL AS DOUBLE) AS own_acc,
      flag_primary,
      flag_secondary,
      doses_calibrated,
      push_p,
      CAST(push_mass AS DOUBLE) AS push_mass,
      top_word,
      meta_tag
    FROM ${state.searchSources.upper}
    WHERE ${buildUpperWhere(parsed)}
  `;

  const parts = [];
  if (wantLower) parts.push(lowerSelect);
  if (wantUpper) parts.push(upperSelect);
  const unionSql = parts.join("\nUNION ALL\n");

  const offset = state.page * PAGE_SIZE;
  const countSql = `
    SELECT
      COUNT(*) AS total,
      SUM(CASE WHEN side = 'input' THEN 1 ELSE 0 END) AS nf_cnt,
      SUM(CASE WHEN side = 'output' THEN 1 ELSE 0 END) AS push_cnt
    FROM (${unionSql}) AS u
  `;
  const pageSql = `
    SELECT *
    FROM (${unionSql}) AS u
    ORDER BY ${orderBySql()}
    LIMIT ${PAGE_SIZE} OFFSET ${offset}
  `;

  try {
    const [countRes, pageRows] = await Promise.all([queryRows(countSql), queryRows(pageSql)]);
    if (seq !== state.querySeq) return; // stale query superseded

    const elapsedMs = Math.max(1, Math.round(performance.now() - t0));
    const c = countRes[0] || {};
    state.totalCount = toNum(c.total) ?? 0;
    state.nfCount = toNum(c.nf_cnt) ?? 0;
    state.pushCount = toNum(c.push_cnt) ?? 0;
    state.rows = pageRows;
    state.lastElapsedMs = elapsedMs;

    renderResults(pageRows, elapsedMs, parsed.highlightTerms);
    syncUrlFromState();
  } catch (err) {
    if (seq !== state.querySeq) return;
    console.error("[Theodolite Explorer] Query error:", err);
    dom.resultsSummary.textContent = `Query error: ${err?.message || err}`;
  }
}

/* ==========================================================================
 * Results Rendering
 * ========================================================================== */

function renderResults(rows, elapsedMs, highlightTerms = []) {
  const totalPages = Math.max(1, Math.ceil(state.totalCount / PAGE_SIZE));
  const start = state.totalCount === 0 ? 0 : state.page * PAGE_SIZE + 1;
  const end = Math.min(state.totalCount, (state.page + 1) * PAGE_SIZE);

  // Build crisp summary with clickable track split pills when viewing All 60 Layers
  const sumFrag = document.createDocumentFragment();
  sumFrag.append(
    el("strong", { text: fmtInt(state.totalCount) }),
    document.createTextNode(
      ` matching neuron${state.totalCount === 1 ? "" : "s"}` +
        (state.totalCount > 0 ? ` (showing ${fmtInt(start)}–${fmtInt(end)})` : ""),
    ),
  );
  if (state.track === "all" && (state.nfCount > 0 || state.pushCount > 0)) {
    sumFrag.append(document.createTextNode(" · "));
    sumFrag.append(
      el("button", {
        type: "button",
        class: "btn-chip btn-sm",
        text: `L0–L29 NF: ${fmtInt(state.nfCount)}`,
        onclick: () => setTrack("nf", true),
      }),
    );
    sumFrag.append(document.createTextNode(" "));
    sumFrag.append(
      el("button", {
        type: "button",
        class: "btn-chip btn-sm",
        text: `L30–L59 Push: ${fmtInt(state.pushCount)}`,
        onclick: () => setTrack("push", true),
      }),
    );
  }
  sumFrag.append(el("span", { class: "muted mono", text: ` · ${elapsedMs} ms` }));
  dom.resultsSummary.replaceChildren(sumFrag);

  dom.prevPageBtn.disabled = state.page <= 0;
  dom.nextPageBtn.disabled = state.page + 1 >= totalPages;
  dom.pageIndicator.textContent = `Page ${state.page + 1} of ${fmtInt(totalPages)}`;

  // Update table sort header aria-sort attributes cleanly (only on active sorted <th>)
  updateSortableHeaders();

  if (!rows.length) {
    dom.resultsTbody.replaceChildren(
      el("tr", {}, [
        el("td", {
          colspan: "6",
          class: "empty-state",
          text: state.query
            ? `No neurons matched "${state.query}" under the current filters. Try switching track to All 60 Layers, widening the layer range, or relaxing FDR/calibration toggles.`
            : "No neurons match the current filter combination.",
        }),
      ]),
    );
    announce(`0 matching neurons`);
    return;
  }

  const frag = document.createDocumentFragment();
  for (const r of rows) {
    const layer = toNum(r.layer);
    const page = toNum(r.page);
    const neuron = toNum(r.neuron);
    const isInput = r.side === "input";
    const rowKey = `${r.side}:${layer}:${neuron}:${r.face || ""}`;
    const inRecipe = isInRecipe(layer, neuron);

    // Column 1: Neuron ID (<th scope="row">)
    const idBtn = el("button", {
      type: "button",
      class: "neuron-id-link",
      text: `L${layer} · N${neuron}`,
      onclick: (ev) => {
        ev.stopPropagation();
        void openInspector(r);
      },
    });
    const idLine = el("div", {}, [
      idBtn,
      isInput && r.face
        ? el("span", {
            class: `face-pill ${r.face === "pos" ? "pos" : "neg"}`,
            text: r.face === "pos" ? "+" : "−",
            title: r.face === "pos" ? "Positive GeGLU pole" : "Negative GeGLU pole",
          })
        : null,
    ]);
    const thNeuron = el("th", { scope: "row" }, [
      el("div", { class: "neuron-id-cell" }, [
        idLine,
        el("span", { class: "page-sub", text: `page ${page} · ${r.unit_key || ""}` }),
      ]),
    ]);

    // Column 2: Track & Calibration / Pass Badges
    const trackBadge = isInput
      ? el("span", { class: "track-badge nf", text: "Input · NF" })
      : el("span", {
          class: `track-badge ${r.doses_calibrated ? "push-cal" : "push-uncal"}`,
          text: r.doses_calibrated ? "Output · Push" : "Push · Uncal.",
        });

    const flags = [];
    if (isInput) {
      if (r.flag_primary) flags.push(el("span", { class: "mini-flag good", text: "emp q≤0.05" }));
      if (r.flag_secondary) flags.push(el("span", { class: "mini-flag good", text: "mFDP05" }));
      if (r.meta_tag) flags.push(el("span", { class: "mini-flag", text: r.meta_tag }));
    } else {
      if (r.flag_secondary) flags.push(el("span", { class: "mini-flag good", text: "beats controls" }));
      if (r.doses_calibrated === false) flags.push(el("span", { class: "mini-flag warn", text: "uncalibrated" }));
      if (r.meta_tag) flags.push(el("span", { class: "mini-flag", text: r.meta_tag }));
    }

    const tdTrack = el("td", { dataset: { label: "Track" } }, [
      trackBadge,
      flags.length ? el("div", { class: "mini-flags" }, flags) : null,
    ]);

    // Column 3: Natural-Firing Pattern or Promoted Push Words
    let descContent;
    if (isInput) {
      const p = el("p", { class: "pattern-text" });
      p.append(renderHighlightedText(r.summary_text || "(no pattern)", highlightTerms));
      descContent = p;
    } else {
      const words = String(r.summary_text || "")
        .split(",")
        .map((w) => w.trim())
        .filter(Boolean)
        .slice(0, 10);
      const wrap = el("div", { class: "word-chips" });
      if (words.length) {
        for (const w of words) {
          const chip = el("span", { class: "word-chip" });
          chip.append(renderHighlightedText(w, highlightTerms));
          wrap.append(chip);
        }
      } else {
        wrap.append(el("span", { class: "muted", text: "(no promoted words above baseline)" }));
      }
      descContent = wrap;
    }
    const tdDesc = el("td", { class: "desc-cell", dataset: { label: isInput ? "Pattern" : "Promoted Words" } }, [
      descContent,
    ]);

    // Column 4: Significance
    const sigLines = isInput
      ? [
          el("span", { class: "metric-primary", text: `q_emp ${fmtPval(r.sig)}` }),
          el("span", {
            class: "metric-sub",
            text: `${fmtInt(r.own_right)}/${fmtInt(r.n_items)} (${fmtPct(r.own_acc, 0)})`,
          }),
        ]
      : [
          el("span", { class: "metric-primary", text: `q ${fmtPval(r.sig)}` }),
          el("span", { class: "metric-sub", text: `p ${fmtPval(r.push_p)}` }),
        ];
    const tdSig = el("td", { dataset: { label: "Significance" } }, [
      el("div", { class: "metric-stack" }, sigLines),
    ]);

    // Column 5: Margin / z-score
    const scoreLines = isInput
      ? [
          el("span", { class: "metric-primary", text: `margin ${fmtScore(r.score, 2)}` }),
          el("span", { class: "metric-sub", text: "log-odds margin" }),
        ]
      : [
          el("span", { class: "metric-primary", text: `z ${fmtScore(r.score, 2)}` }),
          el("span", { class: "metric-sub", text: `mass ${fmtScore(r.push_mass, 1)}` }),
        ];
    const tdScore = el("td", { dataset: { label: isInput ? "Margin" : "Push z" } }, [
      el("div", { class: "metric-stack" }, scoreLines),
    ]);

    // Column 6: Actions
    const inspectBtn = el("button", {
      type: "button",
      class: "btn-ghost btn-sm",
      text: "Inspect",
      "aria-label": `Inspect layer ${layer} neuron ${neuron}`,
      onclick: (ev) => {
        ev.stopPropagation();
        void openInspector(r);
      },
    });
    const recipeBtn = el("button", {
      type: "button",
      class: "btn-ghost btn-sm",
      text: inRecipe ? "In Recipe ✓" : "+ Recipe",
      "aria-pressed": inRecipe ? "true" : "false",
      "aria-label": `${inRecipe ? "Remove" : "Add"} layer ${layer} neuron ${neuron} ${inRecipe ? "from" : "to"} recipe`,
      onclick: (ev) => {
        ev.stopPropagation();
        toggleRecipeNeuron({
          layer,
          neuron,
          face: r.face || null,
          track: isInput ? "natural_firing_4c" : "push",
          mode: isInput ? "mul" : "add",
          dose: isInput ? 0.0 : 1.0,
          summary: String(r.summary_text || "").slice(0, 72),
        });
        renderResults(state.rows, state.lastElapsedMs, highlightTerms);
      },
    });
    const tdActions = el("td", { dataset: { label: "Actions" } }, [
      el("div", { class: "row-actions" }, [inspectBtn, recipeBtn]),
    ]);

    const tr = el(
      "tr",
      {
        dataset: { key: rowKey, selected: String(state.selectedKey === rowKey) },
        onclick: () => {
          if (window.getSelection()?.toString()) return;
          void openInspector(r);
        },
      },
      [thNeuron, tdTrack, tdDesc, tdSig, tdScore, tdActions],
    );
    frag.append(tr);
  }

  dom.resultsTbody.replaceChildren(frag);
  announce(`Showing ${rows.length} of ${fmtInt(state.totalCount)} matching neurons`);
}

function updateSortableHeaders() {
  const ths = dom.resultsTable.tHead.querySelectorAll("th[data-sort-col]");
  for (const th of ths) th.removeAttribute("aria-sort");

  const map = {
    sig_asc: ["sig", "ascending"],
    sig_desc: ["sig", "descending"],
    score_desc: ["score", "descending"],
    score_asc: ["score", "ascending"],
    layer_asc: ["layer", "ascending"],
    layer_desc: ["layer", "descending"],
  };
  const [col, dir] = map[state.sort] || ["sig", "ascending"];
  const activeTh = dom.resultsTable.tHead.querySelector(`th[data-sort-col="${col}"]`);
  if (activeTh) activeTh.setAttribute("aria-sort", dir);
}

/* ==========================================================================
 * Neuron Inspector Drawer (<dialog>)
 * ========================================================================== */

async function openInspector(summaryRow) {
  const layer = toNum(summaryRow.layer);
  const page = toNum(summaryRow.page) ?? layer + 1;
  const neuron = toNum(summaryRow.neuron);
  const isInput = summaryRow.side === "input" || layer < 30;
  const face = summaryRow.face || null;
  state.selectedKey = `${isInput ? "input" : "output"}:${layer}:${neuron}:${face || ""}`;

  dom.inspectorEyebrow.textContent = `Layer ${layer} (Page ${page}) · Neuron ${neuron}${face ? ` · ${face} pole` : ""}`;
  dom.inspectorTitle.textContent = `L${layer} · N${neuron}${face ? ` (${face === "pos" ? "+" : "−"})` : ""}`;
  dom.inspectorBody.replaceChildren(el("p", { class: "muted", text: "Reading full census record…" }));

  if (!dom.inspectorDialog.open) {
    dom.inspectorDialog.showModal();
  }

  // Query full record (+ audit record for L0-L29) from Parquet via DuckDB-WASM
  let full = null;
  let audit = null;
  const layerMeta = state.manifestByLayer.get(layer) || null;

  try {
    if (isInput && state.loaded.lower) {
      const faceClause = face ? `AND face = ${sqlQuote(face)}` : "";
      const res = await queryRows(`
        SELECT * FROM read_parquet(${sqlQuote(state.tableFiles.lower)})
        WHERE layer = ${layer} AND neuron = ${neuron} ${faceClause}
        ORDER BY q_emp ASC NULLS LAST
        LIMIT 1
      `);
      full = res[0] || null;
      if (state.loaded.audits) {
        const auditFace = full?.face || face;
        const aRes = await queryRows(`
          SELECT * FROM read_parquet(${sqlQuote(state.tableFiles.audits)})
          WHERE layer = ${layer} AND neuron = ${neuron}
            ${auditFace ? `AND face = ${sqlQuote(auditFace)}` : ""}
          LIMIT 1
        `);
        audit = aRes[0] || null;
      }
    } else if (!isInput && state.loaded.upper) {
      const res = await queryRows(`
        SELECT * FROM read_parquet(${sqlQuote(state.tableFiles.upper)})
        WHERE kind = 'neuron' AND layer = ${layer} AND neuron = ${neuron}
        LIMIT 1
      `);
      full = res[0] || null;
    }
  } catch (err) {
    console.error("[Theodolite Explorer] Inspector query error:", err);
  }

  renderInspectorContent({ layer, page, neuron, isInput, full, audit, layerMeta });
  syncUrlFromState(layer, neuron, full?.face || face);
}

function renderInspectorContent({ layer, page, neuron, isInput, full, audit, layerMeta }) {
  const frag = document.createDocumentFragment();
  const face = full?.face || null;
  const calibrated = !isInput && Boolean(full?.doses_calibrated ?? layerMeta?.doses_calibrated);

  // 1. Honest Methodological Caveat Banner
  if (isInput) {
    frag.append(
      el("div", { class: "caveat-box is-nf" }, [
        el("p", {
          class: "caveat-title lapis",
          text: `Input-Side Natural-Firing (${full?.track || "natural_firing_4c"}, kit ${full?.kit || "nf-2"})`,
        }),
        el("p", {
          text:
            "Describes when this neuron fires naturally in running text, validated against 2,048 deranged null faces " +
            "and 128 counterfactual forward-pass audits per layer. It does NOT claim that additively pushing this neuron " +
            "produces the described concept on the output side (push census is shut below L30).",
        }),
      ]),
    );
  } else if (calibrated) {
    frag.append(
      el("div", { class: "caveat-box" }, [
        el("p", {
          class: "caveat-title gilt-text",
          text: `Output-Side Push Census (${full?.design || layerMeta?.design || "push"}) · Doses Calibrated`,
        }),
        el("p", {
          text:
            "Measures words promoted when the residual stream leaving layer " +
            layer +
            " is additively pushed along this neuron's write direction unit(w_post ⊙ W_down[:, n]). " +
            "A high rank is a strong causal push lead against 2,048 random directions — not a claim of what the neuron fires on naturally.",
        }),
      ]),
    );
  } else {
    frag.append(
      el("div", { class: "caveat-box is-uncal" }, [
        el("p", {
          class: "caveat-title red",
          text: `Output-Side Push Census (${full?.design || layerMeta?.design || "push"}) · Doses Not Calibrated at Layer ${layer}`,
        }),
        el("p", {
          text:
            (layerMeta?.calibration_note
              ? `${layerMeta.calibration_note} `
              : "Doses are not counted calibrated at this layer (inked without gilt). ") +
            "Measures words promoted under additive residual push against controls — treat as an exploratory push lead, not a natural-firing label.",
        }),
      ]),
    );
  }

  // 2. Primary Description / Words Summary + Action Bar
  const summaryText = isInput
    ? full?.pattern || "(no natural-firing description)"
    : full?.words_text || "(no promoted words)";
  const inRecipe = isInRecipe(layer, neuron);

  const recipeToggleBtn = el("button", {
    type: "button",
    class: "btn-primary",
    text: inRecipe ? "In Recipe Builder ✓" : "+ Add to Recipe Builder",
    onclick: () => {
      toggleRecipeNeuron({
        layer,
        neuron,
        face,
        track: isInput ? "natural_firing_4c" : "push",
        mode: isInput ? "mul" : "add",
        dose: isInput ? 0.0 : 1.0,
        summary: String(summaryText).slice(0, 72),
      });
      renderInspectorContent({ layer, page, neuron, isInput, full, audit, layerMeta });
      renderResults(state.rows, state.lastElapsedMs, parseSearchQuery(state.query).highlightTerms);
    },
  });

  const openRecipeFromInspector = el("button", {
    type: "button",
    class: "btn-ghost",
    text: `Open Recipe (${state.recipe.length})`,
    onclick: () => {
      dom.inspectorDialog.close();
      openRecipeDrawer();
    },
  });

  const deepLinkVal = buildNeuronShareUrl(layer, neuron, face);
  const deepLinkCode = el("span", { id: "inspector-share-url", class: "visually-hidden", text: deepLinkVal });
  const copyLinkControl = createCopyControl("inspector-share-url", "Copy Link", "Copy direct link to this neuron");

  frag.append(
    el("div", { class: "inspector-actions" }, [
      recipeToggleBtn,
      openRecipeFromInspector,
      deepLinkCode,
      copyLinkControl,
    ]),
  );

  // 3. Full Metrics Section
  if (isInput && full) {
    frag.append(renderLowerMetricsSection(full, layerMeta));
    if (audit) {
      frag.append(renderCausalAuditSection(audit));
    }
  } else if (!isInput && full) {
    frag.append(renderUpperMetricsSection(full, layerMeta));
  } else {
    frag.append(
      el("p", {
        class: "muted",
        text: "Full record not found in the currently loaded Parquet file for this neuron.",
      }),
    );
  }

  // 4. Copyable PyTorch Hook / Steering Snippet & Theodolite CLI / GGUF Export Commands
  const pytorchCode = generateSinglePyTorchSnippet({ layer, page, neuron, isInput, face, full });
  const cliCode = generateSingleCliSnippet({ layer, page, neuron, isInput, face });

  frag.append(
    el("section", { class: "drawer-section" }, [
      el("h2", { text: "Reproducible Code & Export Snippets" }),
      createSnippetBlock(
        "snippet-pytorch",
        isInput ? "PyTorch Hook — Monitor or Silence GeGLU Neuron" : "PyTorch Hook — Additive Residual Stream Push",
        pytorchCode,
        "Copy PyTorch hook snippet",
      ),
      createSnippetBlock(
        "snippet-cli",
        "Theodolite CLI & llama.cpp GGUF Export",
        cliCode,
        "Copy Theodolite CLI and GGUF export commands",
      ),
    ]),
  );

  dom.inspectorBody.replaceChildren(frag);
}

function renderLowerMetricsSection(full, layerMeta) {
  const items = [
    ["Pattern", full.pattern || "—"],
    ["Key / Pole", `${full.key || "—"} (${full.face === "pos" ? "positive GeGLU pole (+)" : "negative GeGLU pole (−)"})`],
    ["Empirical FDR (q_emp)", `${fmtPval(full.q_emp)} (nominal q_nom: ${fmtPval(full.q_nom)})`],
    [
      "Pass Badges",
      [
        full.pass_emp_q05 ? "pass_emp_q05" : null,
        full.pass_margin_fdp05 ? "pass_margin_fdp05" : null,
        full.pass_acc_fdp05 ? "pass_acc_fdp05" : null,
        full.pass_emp_q10 ? "pass_emp_q10" : null,
      ]
        .filter(Boolean)
        .join(", ") || "below threshold (exploratory)",
    ],
    [
      "4-Choice Accuracy",
      `${fmtInt(full.own_right)} / ${fmtInt(full.n_items)} (${fmtPct(full.own_acc, 1)}) · strict: ${fmtInt(full.strict_right)} / ${fmtInt(full.n_strict)}`,
    ],
    [
      "Log-Odds Margin",
      `${fmtScore(full.own_margin, 3)} (strict: ${fmtScore(full.strict_margin, 3)} · median mass: ${fmtScore(full.own_median_mass, 4)})`,
    ],
    [
      "Regime & Config",
      `${full.regime || "—"} · ctx_before=${fmtInt(full.ctx_before)} · min_rel=${fmtScore(full.min_rel, 2)} · extreme=${fmtScore(full.extreme, 3)}`,
    ],
  ];
  if (layerMeta) {
    items.push([
      "Layer Judge & Null",
      `own=${fmtPct(layerMeta.nf_own_share, 1)} vs deranged null=${fmtPct(layerMeta.nf_null_share, 1)} · fire=${fmtPct(layerMeta.nf_causal_fire_rate, 1)} vs quiet=${fmtPct(layerMeta.nf_causal_quiet_rate, 1)}`,
    ]);
    items.push([
      "Layer Audit & Provenance",
      `Layer Wilcoxon p=${fmtPval(layerMeta.nf_causal_wilcoxon_p)} · ${layerMeta.volunteer_credit || "—"} (${layerMeta.hardware_card || "—"})`,
    ]);
  }

  return el("section", { class: "drawer-section" }, [
    el("h2", { text: "Natural-Firing Validation Metrics" }),
    buildDl(items),
  ]);
}

function renderCausalAuditSection(audit) {
  const items = [
    ["Audit Mode", `${audit.causal_mode || "—"} (min_rel ${fmtScore(audit.min_rel, 2)})`],
    [
      "Counterfactual Hits",
      `Fire: ${fmtInt(audit.fire_hits_ge05)}/${fmtInt(audit.n_fire)} (mean rel ${fmtScore(audit.mean_fire_rel, 3)}) · ` +
        `Quiet: ${fmtInt(audit.quiet_hits_ge05)}/${fmtInt(audit.n_quiet)} (mean rel ${fmtScore(audit.mean_quiet_rel, 3)}) · ` +
        `Other: mean rel ${fmtScore(audit.mean_other_fire_rel, 3)}`,
    ],
    [
      "Pairwise Separation",
      `${fmtInt(audit.pair_wins)} / ${fmtInt(audit.pair_total)} fire > quiet · clean 2/3 & 0 quiet: ${audit.clean_2of3_0quiet ? "YES" : "no"}`,
    ],
  ];

  const fireTexts = toArr(audit.fire_texts);
  const fireRels = toArr(audit.fire_rels);
  const quietTexts = toArr(audit.quiet_texts);
  const quietRels = toArr(audit.quiet_rels);

  const probeEls = [];
  if (fireTexts.length) {
    probeEls.push(el("p", { class: "sc muted", style: "margin: 4px 0 0; font-size: 12.5px;", text: "Synthetic Counterfactual Fire Probes" }));
    const list = el("div", { class: "audit-probes" });
    fireTexts.slice(0, 3).forEach((txt, i) => {
      list.append(
        el("div", { class: "audit-probe-item" }, [
          el("span", { class: "probe-rel", text: `rel=${fmtScore(fireRels[i], 3)}` }),
          document.createTextNode(String(txt)),
        ]),
      );
    });
    probeEls.push(list);
  }
  if (quietTexts.length) {
    probeEls.push(el("p", { class: "sc muted", style: "margin: 6px 0 0; font-size: 12.5px;", text: "Matched Quiet Control Probes" }));
    const list = el("div", { class: "audit-probes" });
    quietTexts.slice(0, 2).forEach((txt, i) => {
      list.append(
        el("div", { class: "audit-probe-item" }, [
          el("span", { class: "probe-rel", text: `rel=${fmtScore(quietRels[i], 3)}` }),
          document.createTextNode(String(txt)),
        ]),
      );
    });
    probeEls.push(list);
  }

  return el("section", { class: "drawer-section" }, [
    el("h2", { text: "Counterfactual Forward-Pass Audit (128/Layer Subset)" }),
    buildDl(items),
    ...probeEls,
  ]);
}

function renderUpperMetricsSection(full, layerMeta) {
  const collapseWords = toArr(full.collapse_words);
  const shiftDownWords = toArr(full.shift_down_words);
  const shiftDownZ = toArr(full.shift_down_z);

  const items = [
    ["Significance", `q = ${fmtPval(full.q)} · p = ${fmtPval(full.p)} · null_pct = ${fmtPct(full.null_pct, 2)}`],
    ["Push Strength", `z = ${fmtScore(full.z, 3)} · mass = ${fmtScore(full.mass, 2)} (shown: ${fmtScore(full.mass_shown, 2)}) · shift = ${fmtScore(full.shift, 2)}`],
    [
      "Verdict Flags",
      [
        full.pass_q05 ? "pass_q05" : null,
        full.beats_all_controls ? "beats_all_controls" : null,
        full.u2_pass_2a ? "u2_pass_2a" : null,
        full.u2_pass_2b ? "u2_pass_2b" : null,
      ]
        .filter(Boolean)
        .join(", ") || "none",
    ],
    [
      "Design & Calibration",
      `${full.design || "—"} (${full.dose_unit || "stream"} unit · ${full.reading_track || "single_control"} · kit ${full.kit || "—"}) · ${
        full.doses_calibrated ? "CALIBRATED" : "NOT CALIBRATED"
      }`,
    ],
    [
      "Collapse Check",
      full.has_collapse || collapseWords.length
        ? `collapse_mass=${fmtScore(full.collapse_mass, 3)} (${collapseWords.slice(0, 8).join(", ")})`
        : "no collapse words flagged (collapse_mass 0.000)",
    ],
  ];

  if (shiftDownWords.length) {
    const sup = shiftDownWords
      .slice(0, 6)
      .map((w, i) => `${w} (${fmtScore(shiftDownZ[i], 2)})`)
      .join(", ");
    items.push(["Suppressed Words", sup]);
  }

  if (layerMeta) {
    if (toNum(layerMeta.push_rep_ab_auc) !== null) {
      items.push([
        "Layer Split-Half Carry",
        `A→B=${fmtScore(layerMeta.push_rep_ab_auc, 3)} · B→A=${fmtScore(layerMeta.push_rep_ba_auc, 3)} · controls=${fmtInt(layerMeta.push_n_controls)}`,
      ]);
    }
    items.push([
      "Layer Provenance",
      `${layerMeta.volunteer_credit || "—"} · ${layerMeta.hardware_card || "—"} (${layerMeta.bits_class || "—"})`,
    ]);
  }

  // Promoted words breakdown table
  const words = toArr(full.top_words);
  const counts = toArr(full.top_word_counts);
  const zs = toArr(full.top_word_z);
  let perPrompt = {};
  try {
    if (full.per_prompt_json) perPrompt = JSON.parse(full.per_prompt_json);
  } catch {
    perPrompt = {};
  }

  let wordsTable = null;
  if (words.length) {
    const tbody = el("tbody");
    words.slice(0, 12).forEach((w, i) => {
      const prompts = Array.isArray(perPrompt[w]) ? perPrompt[w].join(", ") : "—";
      tbody.append(
        el("tr", {}, [
          el("td", { text: String(w) }),
          el("td", { class: "num-col", text: fmtInt(counts[i]) }),
          el("td", { class: "num-col", text: fmtScore(zs[i], 2) }),
          el("td", { class: "muted", style: "font-size: 13px;", text: prompts }),
        ]),
      );
    });
    wordsTable = el("table", { class: "word-rank-table" }, [
      el("thead", {}, [
        el("tr", {}, [
          el("th", { scope: "col", text: "Promoted Word" }),
          el("th", { scope: "col", text: "Count" }),
          el("th", { scope: "col", text: "z" }),
          el("th", { scope: "col", text: "Prompts" }),
        ]),
      ]),
      tbody,
    ]);
  }

  // Per-dose coherence metrics if present
  let doseTable = null;
  try {
    if (full.dose_metrics_json) {
      const dm = JSON.parse(full.dose_metrics_json);
      const keys = Object.keys(dm);
      if (keys.length) {
        const dtbody = el("tbody");
        for (const dk of keys) {
          const m = dm[dk] || {};
          dtbody.append(
            el("tr", {}, [
              el("td", { class: "mono", text: dk }),
              el("td", { class: "num-col", text: fmtScore(m.rel_push, 2) }),
              el("td", { class: "num-col", text: fmtScore(m.distinct4, 3) }),
              el("td", { class: "num-col", text: fmtScore(m.logprob, 3) }),
            ]),
          );
        }
        doseTable = el("table", { class: "word-rank-table" }, [
          el("thead", {}, [
            el("tr", {}, [
              el("th", { scope: "col", text: "Dose" }),
              el("th", { scope: "col", text: "Rel Push" }),
              el("th", { scope: "col", text: "Distinct-4" }),
              el("th", { scope: "col", text: "Mean Logprob" }),
            ]),
          ]),
          dtbody,
        ]);
      }
    }
  } catch {
    doseTable = null;
  }

  return el("section", { class: "drawer-section" }, [
    el("h2", { text: "Output-Side Push Census Metrics" }),
    buildDl(items),
    wordsTable,
    doseTable,
  ]);
}

function buildDl(pairs) {
  const dl = el("dl", { class: "metrics-dl" });
  for (const [k, v] of pairs) {
    dl.append(el("dt", { text: k }), el("dd", { text: String(v) }));
  }
  return dl;
}

/* ==========================================================================
 * PyTorch Hook & Theodolite CLI / GGUF Snippet Generators
 * ========================================================================== */

function generateSinglePyTorchSnippet({ layer, page, neuron, isInput, face }) {
  if (isInput) {
    const signNote = face === "neg" ? "negative pole (a < 0)" : "positive pole (a > 0)";
    return [
      `# Theodolite Census — L${layer} (page ${page}) Neuron ${neuron} [${face || "pos"} pole, Input-Side Natural-Firing]`,
      `# Model: ${MODEL_ID} (${MODEL_COMMIT_SHA.slice(0, 8)})`,
      `import torch`,
      ``,
      `LAYER, NEURON = ${layer}, ${neuron}  # 0-indexed layer (page ${page})`,
      `SCALE = 0.0  # 0.0 silences neuron; 1.0 = read-only monitor`,
      `lm = model.model.language_model if hasattr(model.model, "language_model") else model.model`,
      `activations = []`,
      ``,
      `def hook_down_proj_in(_mod, inputs):`,
      `    x = inputs[0]  # GeGLU activations [batch, seq, 21504]; ${signNote}`,
      `    activations.append(x[:, :, NEURON].detach().float().cpu())`,
      `    if SCALE != 1.0:`,
      `        x = x.clone()`,
      `        sl = slice(1, None) if x.shape[1] > 1 else slice(None)  # spare <bos> on prefill, act on decode steps`,
      `        x[:, sl, NEURON] *= SCALE`,
      `        return (x, *inputs[1:])`,
      ``,
      `handle = lm.layers[LAYER].mlp.down_proj.register_forward_pre_hook(hook_down_proj_in)`,
      `# ... run model.generate(...) or model(**inputs), then handle.remove()`,
    ].join("\n");
  }

  return [
    `# Theodolite Census — L${layer} (page ${page}) Neuron ${neuron} [Output-Side Push]`,
    `# Model: ${MODEL_ID} (${MODEL_COMMIT_SHA.slice(0, 8)})`,
    `# Note: Gemma 4 applies post_feedforward_layernorm after down_proj (erratum E47),`,
    `# so additive push adds dose * p50 * unit(w_post * W_down[:, n]) to the layer output stream.`,
    `import torch`,
    ``,
    `LAYER, NEURON, DOSE = ${layer}, ${neuron}, 1.0  # 0-indexed layer (page ${page})`,
    `lm = model.model.language_model if hasattr(model.model, "language_model") else model.model`,
    `blk = lm.layers[LAYER]`,
    ``,
    `# For W4A16 checkpoints, dequantize column via backend.engine_runtime.dequantize_w4a16_cols`,
    `w_down_col = blk.mlp.down_proj.weight[:, NEURON].detach().float()`,
    `w_post = blk.post_feedforward_layernorm.weight.detach().float()`,
    `u = w_post * w_down_col`,
    `u = u / u.norm().clamp(min=1e-30)  # unit write direction`,
    `STREAM_P50 = 150.0  # replace with layer p50 from act_scale.npz (or use Theodolite CLI below)`,
    ``,
    `def hook_resid_post(_mod, _inp, out):`,
    `    h = out[0] if isinstance(out, tuple) else out`,
    `    delta = (DOSE * STREAM_P50) * u.to(h.device, h.dtype)`,
    `    h = h.clone()`,
    `    sl = slice(1, None) if h.shape[1] > 1 else slice(None)  # spare <bos> on prefill, steer all decode steps`,
    `    h[:, sl, :] += delta`,
    `    return (h, *out[1:]) if isinstance(out, tuple) else h`,
    ``,
    `handle = blk.register_forward_hook(hook_resid_post)`,
    `# ... run model.generate(...), then handle.remove()`,
  ].join("\n");
}

function generateSingleCliSnippet({ layer, page, neuron, isInput }) {
  if (isInput) {
    return [
      `# Silence (mul 0) L${layer} (page ${page}) neuron ${neuron} as a rank-1 llama.cpp GGUF LoRA:`,
      `.venv/bin/python -I scripts/export_lora.py \\`,
      `  --gguf gemma-4-31B-it-Q4_K_M.gguf \\`,
      `  --layer ${layer} --neuron ${neuron} --mul 0 \\`,
      `  -o theodolite-L${layer}-n${neuron}-mul0.gguf`,
      ``,
      `# Serve in llama.cpp (per-request scaling: scale=1 silences, scale=0 restores):`,
      `llama-server -m gemma-4-31B-it-Q4_K_M.gguf \\`,
      `  --lora theodolite-L${layer}-n${neuron}-mul0.gguf --lora-init-without-apply`,
      ``,
      `# Note: L0–L29 labels are Input-Side Natural-Firing; additive control-vector push is uncalibrated below L30.`,
    ].join("\n");
  }

  return [
    `# 1. Export additive push as a llama.cpp Control Vector GGUF (exact W4A16 write dir + p50):`,
    `.venv/bin/python -I scripts/export_control_vector.py \\`,
    `  --layer ${layer} --neuron ${neuron} --dose 1.0 \\`,
    `  -o theodolite-L${layer}-n${neuron}.gguf`,
    ``,
    `llama-server -m gemma-4-31B-it-Q4_K_M.gguf \\`,
    `  --control-vector-scaled theodolite-L${layer}-n${neuron}.gguf:1`,
    ``,
    `# 2. Or silence / scale this neuron as a rank-1 llama.cpp GGUF LoRA (mul 0):`,
    `.venv/bin/python -I scripts/export_lora.py \\`,
    `  --gguf gemma-4-31B-it-Q4_K_M.gguf \\`,
    `  --layer ${layer} --neuron ${neuron} --mul 0 \\`,
    `  -o theodolite-L${layer}-n${neuron}-mul0.gguf`,
  ].join("\n");
}

/* ==========================================================================
 * Multi-Neuron Recipe Builder (<dialog>)
 * ========================================================================== */

function isInRecipe(layer, neuron) {
  return state.recipe.some((item) => item.layer === layer && item.neuron === neuron);
}

function toggleRecipeNeuron(item) {
  const idx = state.recipe.findIndex((x) => x.layer === item.layer && x.neuron === item.neuron);
  if (idx >= 0) {
    state.recipe.splice(idx, 1);
  } else {
    state.recipe.push({ ...item });
  }
  updateRecipeBadge();
}

function updateRecipeBadge() {
  dom.recipeCountBadge.textContent = String(state.recipe.length);
}

function openRecipeDrawer() {
  renderRecipeDrawer();
  if (!dom.recipeDialog.open) {
    dom.recipeDialog.showModal();
  }
}

function loadPresetRecipe(presetKey) {
  const preset = PRESET_RECIPES[presetKey];
  if (!preset) return;
  state.recipe = preset.items.map((x) => ({ ...x }));
  updateRecipeBadge();
  renderRecipeDrawer();
  renderResults(state.rows, state.lastElapsedMs, parseSearchQuery(state.query).highlightTerms);
}

function renderRecipeDrawer() {
  const frag = document.createDocumentFragment();

  // Preset quick-loaders
  frag.append(
    el("div", { class: "caveat-box" }, [
      el("p", { class: "caveat-title gilt-text", text: "Multi-Neuron Recipe Builder" }),
      el("p", {
        text:
          "Combine neurons from across all 60 layers into a single PyTorch hook bundle, llama.cpp control vector (add), " +
          "or rank-1 GGUF LoRA (mul/silence). Layers below are strictly 0-indexed (page = layer + 1).",
      }),
    ]),
  );

  frag.append(
    el("div", { class: "inspector-actions" }, [
      el("button", {
        type: "button",
        class: "btn-ghost btn-sm",
        text: "Load 'Caring' preset (ATLAS.md)",
        onclick: () => loadPresetRecipe("caring"),
      }),
      el("button", {
        type: "button",
        class: "btn-ghost btn-sm",
        text: "Load 'Stage Villain' preset",
        onclick: () => loadPresetRecipe("villain"),
      }),
      state.recipe.length
        ? el("button", {
            type: "button",
            class: "btn-ghost btn-sm",
            text: "Clear All",
            onclick: () => {
              state.recipe = [];
              updateRecipeBadge();
              renderRecipeDrawer();
              renderResults(state.rows, state.lastElapsedMs, parseSearchQuery(state.query).highlightTerms);
            },
          })
        : null,
    ]),
  );

  if (!state.recipe.length) {
    frag.append(
      el("p", {
        class: "muted",
        style: "font-style: italic;",
        text: "Your recipe is empty. Click '+ Recipe' on any neuron in the table or inspector, or load a documented preset above.",
      }),
    );
    dom.recipeBody.replaceChildren(frag);
    return;
  }

  const ul = el("ul", { class: "recipe-list" });
  state.recipe.forEach((item, idx) => {
    const modeSelect = el(
      "select",
      {
        class: "recipe-mode-select",
        "aria-label": `Intervention mode for layer ${item.layer} neuron ${item.neuron}`,
        onchange: (ev) => {
          item.mode = ev.target.value;
          if (item.mode === "mul" && item.dose === 1.0) item.dose = 0.0;
          if (item.mode === "add" && item.dose === 0.0) item.dose = 1.0;
          renderRecipeDrawer();
        },
      },
      [
        el("option", { value: "add", text: "add (push)", selected: item.mode === "add" }),
        el("option", { value: "mul", text: "mul (scale/silence)", selected: item.mode === "mul" }),
      ],
    );

    const doseInput = el("input", {
      type: "number",
      step: "0.05",
      class: "recipe-dose-input",
      value: String(item.dose),
      "aria-label": `Dose for layer ${item.layer} neuron ${item.neuron}`,
      onchange: (ev) => {
        const v = Number.parseFloat(ev.target.value);
        if (Number.isFinite(v)) {
          item.dose = v;
          renderRecipeDrawer();
        }
      },
    });

    const removeBtn = el("button", {
      type: "button",
      class: "btn-ghost btn-sm",
      text: "Remove",
      "aria-label": `Remove layer ${item.layer} neuron ${item.neuron} from recipe`,
      onclick: () => {
        state.recipe.splice(idx, 1);
        updateRecipeBadge();
        renderRecipeDrawer();
        renderResults(state.rows, state.lastElapsedMs, parseSearchQuery(state.query).highlightTerms);
      },
    });

    const l0AddWarn =
      item.layer === 0 && item.mode === "add"
        ? el("div", {
            class: "red",
            style: "font-size: 13px; margin-top: 2px;",
            text: "Layer 0 add is excluded from llama.cpp control-vector export (llama.cpp rejects direction.0); use mul or PyTorch hooks.",
          })
        : null;

    ul.append(
      el("li", { class: "recipe-item" }, [
        el("div", {}, [
          el("div", { class: "mono", text: `L${item.layer} (p.${item.layer + 1}) · N${item.neuron}` }),
          el("div", { class: "muted", style: "font-size: 14px;", text: item.summary || "—" }),
          l0AddWarn,
        ]),
        el("div", { class: "recipe-item-controls" }, [modeSelect, doseInput, removeBtn]),
      ]),
    );
  });

  frag.append(ul);

  // Combined Snippets
  const addItems = state.recipe.filter((x) => x.mode === "add");
  const addExportable = addItems.filter((x) => x.layer >= 1);
  const addL0Skipped = addItems.filter((x) => x.layer === 0);
  const mulItems = state.recipe.filter((x) => x.mode === "mul");

  if (addL0Skipped.length) {
    frag.append(
      el("div", { class: "caveat-box is-uncal" }, [
        el("p", { class: "caveat-title red", text: "Layer 0 Excluded from GGUF Control Vector" }),
        el("p", {
          text:
            `llama.cpp refuses direction.0 (scripts/export_control_vector.py requires layer >= 1), so L0 neuron(s) ` +
            `${addL0Skipped.map((x) => `N${x.neuron}`).join(", ")} are omitted from the control-vector CLI command below. ` +
            `Switch them to mode "mul" (export_lora.py supports L0) or use the PyTorch hook snippet instead.`,
        }),
      ]),
    );
  }

  const cliLines = [];
  if (addExportable.length) {
    const setArg = addExportable.map((x) => `${x.layer}:${x.neuron}:${x.dose}`).join(",");
    cliLines.push(
      `# Additive push recipe -> llama.cpp Control Vector GGUF (${addExportable.length} neuron${addExportable.length === 1 ? "" : "s"}):`,
      `.venv/bin/python -I scripts/export_control_vector.py \\`,
      `  --set ${setArg} -o theodolite-recipe.gguf`,
      `llama-server -m gemma-4-31B-it-Q4_K_M.gguf --control-vector-scaled theodolite-recipe.gguf:1`,
    );
  }
  if (addL0Skipped.length) {
    if (cliLines.length) cliLines.push("");
    cliLines.push(
      `# Note: skipped L0 add entry/entries (${addL0Skipped.map((x) => `L0:N${x.neuron}`).join(", ")}) — llama.cpp rejects direction.0.`,
      `# Use mode "mul" via scripts/export_lora.py or the PyTorch hook snippet below for L0.`,
    );
  }
  if (mulItems.length) {
    const pushJson = JSON.stringify(
      mulItems.map((x) => ({ layer: x.layer, n: x.neuron, mode: "mul", dose: x.dose })),
    );
    if (cliLines.length) cliLines.push("");
    cliLines.push(
      `# Multiplicative / silencing recipe -> llama.cpp GGUF LoRA (${mulItems.length} neuron${mulItems.length === 1 ? "" : "s"}):`,
      `.venv/bin/python -I scripts/export_lora.py \\`,
      `  --gguf gemma-4-31B-it-Q4_K_M.gguf -o theodolite-recipe-lora.gguf \\`,
      `  --push '${pushJson}'`,
      `llama-server -m gemma-4-31B-it-Q4_K_M.gguf --lora theodolite-recipe-lora.gguf --lora-init-without-apply`,
    );
  }

  const pyLines = [
    `# Combined Theodolite Multi-Neuron PyTorch Recipe (${state.recipe.length} entries, 0-indexed layers)`,
    `RECIPE = [`,
    ...state.recipe.map(
      (x) => `    {"layer": ${x.layer}, "neuron": ${x.neuron}, "mode": "${x.mode}", "dose": ${x.dose}},  # p.${x.layer + 1}`,
    ),
    `]`,
    `lm = model.model.language_model if hasattr(model.model, "language_model") else model.model`,
    `handles = []`,
    `for entry in RECIPE:`,
    `    blk = lm.layers[entry["layer"]]`,
    `    n, d = entry["neuron"], entry["dose"]`,
    `    if entry["mode"] == "mul":`,
    `        def _pre(_m, inp, n=n, d=d):`,
    `            x = inp[0].clone()`,
    `            sl = slice(1, None) if x.shape[1] > 1 else slice(None)  # spare <bos> on prefill, act on decode steps`,
    `            x[:, sl, n] *= d`,
    `            return (x, *inp[1:])`,
    `        handles.append(blk.mlp.down_proj.register_forward_pre_hook(_pre))`,
    `    else:`,
    `        u = blk.post_feedforward_layernorm.weight.detach().float() * blk.mlp.down_proj.weight[:, n].detach().float()`,
    `        u = u / u.norm().clamp(min=1e-30)`,
    `        def _post(_m, _i, out, u=u, d=d):`,
    `            h = (out[0] if isinstance(out, tuple) else out).clone()`,
    `            sl = slice(1, None) if h.shape[1] > 1 else slice(None)  # spare <bos> on prefill, steer decode steps`,
    `            h[:, sl, :] += (d * 150.0) * u.to(h.device, h.dtype)  # replace 150.0 with layer p50`,
    `            return (h, *out[1:]) if isinstance(out, tuple) else h`,
    `        handles.append(blk.register_forward_hook(_post))`,
    `# Run model.generate(...), then: for h in handles: h.remove()`,
  ];

  frag.append(
    el("section", { class: "drawer-section" }, [
      el("h2", { text: "Combined Export Commands & PyTorch Recipe" }),
      createSnippetBlock("recipe-cli-code", "Theodolite CLI / GGUF Export", cliLines.join("\n"), "Copy recipe CLI commands"),
      createSnippetBlock("recipe-py-code", "PyTorch Multi-Neuron Hooks", pyLines.join("\n"), "Copy recipe PyTorch hooks"),
    ]),
  );

  dom.recipeBody.replaceChildren(frag);
}

/* ==========================================================================
 * Accessible Copy Controls (Modern Web Guidance: Invoker Commands + Fallback)
 * ========================================================================== */

function createCopyControl(targetId, label, ariaLabel) {
  return el("span", { class: "copy-wrap" }, [
    el("button", {
      type: "button",
      class: "copy-btn",
      command: "--copy",
      commandfor: targetId,
      "aria-label": ariaLabel,
      text: label,
    }),
    el("span", { class: "copy-tip", role: "status" }),
  ]);
}

function createSnippetBlock(codeId, title, codeText, copyAriaLabel) {
  const captionId = `${codeId}-caption`;
  return el("div", { class: "snippet-block" }, [
    el("div", { class: "snippet-head" }, [
      el("h3", { id: captionId, class: "snippet-title", text: title }),
      createCopyControl(codeId, "Copy", copyAriaLabel),
    ]),
    el(
      "pre",
      {
        class: "code-box",
        role: "region",
        "aria-labelledby": captionId,
        tabindex: "0",
      },
      [el("code", { id: codeId, text: codeText })],
    ),
  ]);
}

const copyTimers = new WeakMap();
let lastCopyMessage = "";

function reportCopyStatus(button, ok) {
  const tip = button.nextElementSibling;
  if (!tip) return;
  clearTimeout(copyTimers.get(button));
  button.removeAttribute("data-copied");
  button.removeAttribute("data-failed");

  let message = ok ? "Copied" : "Copy failed";
  if (message === lastCopyMessage) message += "\u00A0";
  lastCopyMessage = message;

  tip.textContent = "";
  void button.offsetWidth;
  button.setAttribute(ok ? "data-copied" : "data-failed", "");
  requestAnimationFrame(() => {
    tip.textContent = message;
  });
  copyTimers.set(
    button,
    setTimeout(() => {
      button.removeAttribute("data-copied");
      button.removeAttribute("data-failed");
      tip.textContent = "";
    }, 2200),
  );
}

function legacyCopy(text, sourceEl = null) {
  const prev = document.activeElement;
  const area = Object.assign(document.createElement("textarea"), { value: text });
  area.setAttribute("readonly", "");
  area.style.cssText = "position:fixed;inset-block-start:0;inset-inline-start:0;opacity:0;pointer-events:none";
  // Mount inside any open modal <dialog> so document.body being inert does not block selection/copy
  const host = sourceEl?.closest?.("dialog[open]") || document.querySelector("dialog[open]") || document.body;
  host.append(area);
  area.focus({ preventScroll: true });
  area.select();
  area.setSelectionRange(0, text.length);
  try {
    return document.execCommand("copy");
  } finally {
    area.remove();
    prev?.focus?.({ preventScroll: true });
  }
}

async function performCopy(button, target) {
  const text = target.matches("input, textarea")
    ? target.value
    : (target.textContent || "").trim();
  if (!text) return;
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
    } else if (!legacyCopy(text, button)) {
      throw new Error("clipboard unavailable");
    }
    reportCopyStatus(button, true);
  } catch {
    try {
      if (legacyCopy(text, button)) {
        reportCopyStatus(button, true);
        return;
      }
    } catch {
      // fall through
    }
    reportCopyStatus(button, false);
  }
}

/* ==========================================================================
 * URL Sync & Deep Linking
 * ========================================================================== */

function buildNeuronShareUrl(layer, neuron, face) {
  const url = new URL(window.location.href);
  url.searchParams.set("layer", String(layer));
  url.searchParams.set("neuron", String(neuron));
  if (face) url.searchParams.set("face", face);
  else url.searchParams.delete("face");
  return url.toString();
}

function readStateFromUrl() {
  const params = new URLSearchParams(window.location.search);
  const baseInfo = resolveBaseUrl(window.location.search);
  state.baseUrl = baseInfo.baseUrl;
  state.displaySource = baseInfo.displaySource;

  const mode = params.get("mode");
  if (mode === "http" || mode === "buffer" || mode === "auto") state.loadMode = mode;

  if (params.has("q")) state.query = params.get("q") || "";
  const tr = params.get("track");
  if (tr === "all" || tr === "nf" || tr === "push") state.track = tr;

  if (params.has("lmin")) state.layerMin = clampLayer(params.get("lmin"), 0);
  if (params.has("lmax")) state.layerMax = clampLayer(params.get("lmax"), 59);
  if (state.layerMin > state.layerMax) {
    const tmp = state.layerMin;
    state.layerMin = state.layerMax;
    state.layerMax = tmp;
  }
  if (state.layerMin === state.layerMax && (params.has("lmin") || params.has("lmax"))) {
    state.pinnedLayer = state.layerMin;
  }

  if (params.get("emp05") === "0") state.passEmpQ05 = false;
  if (params.get("mfdp05") === "1") state.passMarginFdp05 = true;
  if (params.get("cal") === "1") state.calibratedOnly = true;
  if (params.get("beats") === "1") state.beatsControlsOnly = true;
}

function syncUrlFromState(openLayer = null, openNeuron = null, openFace = null) {
  const url = new URL(window.location.href);
  const setOrDel = (k, v, def) => {
    if (v === def || v === "" || v === null || v === undefined) url.searchParams.delete(k);
    else url.searchParams.set(k, String(v));
  };
  setOrDel("q", state.query.trim(), "");
  setOrDel("track", state.track, "all");
  setOrDel("lmin", state.layerMin, 0);
  setOrDel("lmax", state.layerMax, 59);
  setOrDel("emp05", state.passEmpQ05 ? "1" : "0", "1");
  setOrDel("mfdp05", state.passMarginFdp05 ? "1" : "0", "0");
  setOrDel("cal", state.calibratedOnly ? "1" : "0", "0");
  setOrDel("beats", state.beatsControlsOnly ? "1" : "0", "0");

  if (openLayer !== null && openNeuron !== null) {
    url.searchParams.set("layer", String(openLayer));
    url.searchParams.set("neuron", String(openNeuron));
    if (openFace) url.searchParams.set("face", openFace);
    else url.searchParams.delete("face");
  }
  history.replaceState(null, "", url.toString());
}

async function maybeOpenDeepLinkedNeuron() {
  const params = new URLSearchParams(window.location.search);
  if (!params.has("layer") || !params.has("neuron")) return;
  const layer = clampLayer(params.get("layer"), -1);
  const neuron = Number.parseInt(params.get("neuron") || "", 10);
  const face = params.get("face") || null;
  if (layer >= 0 && Number.isFinite(neuron) && neuron >= 0 && neuron < NEURONS_PER_LAYER) {
    await openInspector({
      side: layer < 30 ? "input" : "output",
      layer,
      page: layer + 1,
      neuron,
      face,
    });
  }
}

/* ==========================================================================
 * Control Wiring & Event Handlers
 * ========================================================================== */

function syncControlsFromState() {
  dom.queryInput.value = state.query;
  dom.layerMinInput.value = String(state.layerMin);
  dom.layerMaxInput.value = String(state.layerMax);
  dom.layerMinSlider.value = String(state.layerMin);
  dom.layerMaxSlider.value = String(state.layerMax);
  dom.pageMinLabel.textContent = `p.${state.layerMin + 1}`;
  dom.pageMaxLabel.textContent = `p.${state.layerMax + 1}`;
  dom.toggleEmpQ05.checked = state.passEmpQ05;
  dom.toggleMarginFdp05.checked = state.passMarginFdp05;
  dom.togglePushSig.checked = state.pushSigOnly;
  dom.toggleBeatsControls.checked = state.beatsControlsOnly;
  dom.toggleCalibrated.checked = state.calibratedOnly;

  // Match dropdown to closest option
  if ([...dom.sortSelect.options].some((o) => o.value === state.sort)) {
    dom.sortSelect.value = state.sort;
  }

  // Track buttons
  for (const btn of document.querySelectorAll("[data-track]")) {
    btn.setAttribute("aria-pressed", btn.dataset.track === state.track ? "true" : "false");
  }

  // Example chips pressed state
  for (const chip of dom.exampleChips.querySelectorAll("button[data-example-query]")) {
    const active = chip.dataset.exampleQuery.toLowerCase() === state.query.trim().toLowerCase();
    chip.setAttribute("aria-pressed", active ? "true" : "false");
  }
}

function setTrack(track, runNow = true) {
  state.track = track;
  state.pinnedLayer = null;
  if (track === "nf") {
    state.layerMin = 0;
    state.layerMax = 29;
  } else if (track === "push") {
    state.layerMin = 30;
    state.layerMax = 59;
  } else {
    state.layerMin = 0;
    state.layerMax = 59;
  }
  state.page = 0;
  syncControlsFromState();
  updateStripHighlight();
  if (runNow) void runSearch();
}

function handleTableSort(sortKey) {
  if (sortKey === "sig") {
    state.sort = state.sort === "sig_asc" ? "sig_desc" : "sig_asc";
  } else if (sortKey === "score") {
    state.sort = state.sort === "score_desc" ? "score_asc" : "score_desc";
  } else if (sortKey === "layer") {
    state.sort = state.sort === "layer_asc" ? "layer_desc" : "layer_asc";
  }
  state.page = 0;
  syncControlsFromState();
  void runSearch();
}

function renderExampleChips() {
  const frag = document.createDocumentFragment();
  for (const ex of EXAMPLE_QUERIES) {
    frag.append(
      el("button", {
        type: "button",
        class: "btn-chip",
        text: ex.label,
        title: ex.note,
        "aria-pressed": "false",
        dataset: { exampleQuery: ex.query },
        onclick: () => {
          state.query = ex.query;
          state.page = 0;
          if (state.pinnedLayer !== null) {
            state.pinnedLayer = null;
            state.layerMin = state.track === "push" ? 30 : 0;
            state.layerMax = state.track === "nf" ? 29 : 59;
          }
          syncControlsFromState();
          updateStripHighlight();
          void runSearch();
        },
      }),
    );
  }
  dom.exampleChips.replaceChildren(frag);
}

function installDialogLightDismissFallback() {
  if ("closedBy" in HTMLDialogElement.prototype) return;
  const outside = (e, dialog) => {
    const r = dialog.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
    let pressedOutside = false;
    dialog.addEventListener("pointerdown", (e) => {
      pressedOutside = outside(e, dialog);
    });
    dialog.addEventListener("pointerup", (e) => {
      if (pressedOutside && outside(e, dialog)) dialog.close();
    });
  }
}

function wireEvents() {
  // Rubrics toggle
  dom.rubricsToggle.addEventListener("click", () => {
    const on = document.body.dataset.rubrics !== "off";
    document.body.dataset.rubrics = on ? "off" : "on";
    dom.rubricsToggle.setAttribute("aria-pressed", on ? "false" : "true");
  });

  // Recipe drawer trigger
  dom.openRecipeBtn.addEventListener("click", openRecipeDrawer);

  // Reset returnValue on close (Modern Web Guidance) + clear deep link params on inspector close
  dom.inspectorDialog.addEventListener("close", () => {
    dom.inspectorDialog.returnValue = "";
    const url = new URL(window.location.href);
    url.searchParams.delete("layer");
    url.searchParams.delete("neuron");
    url.searchParams.delete("face");
    history.replaceState(null, "", url.toString());
  });
  dom.recipeDialog.addEventListener("close", () => {
    dom.recipeDialog.returnValue = "";
  });
  installDialogLightDismissFallback();

  // Copy & table sort Invoker Commands + feature-detected click fallbacks
  document.addEventListener(
    "command",
    (event) => {
      if (event.command === "--copy") {
        void performCopy(event.source, event.target);
      }
    },
    true,
  );
  if (!("CommandEvent" in window)) {
    document.addEventListener("click", (event) => {
      if (event.defaultPrevented) return;
      const btn = event.target.closest('button[command="--copy"]');
      if (!btn) return;
      const target = document.getElementById(btn.getAttribute("commandfor") || "");
      if (target) void performCopy(btn, target);
    });
  }

  dom.resultsTable.addEventListener("command", (event) => {
    if (event.command === "--sort") {
      handleTableSort(event.source?.dataset?.sortKey || "sig");
    }
  });
  if (!("commandForElement" in HTMLButtonElement.prototype)) {
    for (const btn of dom.resultsTable.tHead.querySelectorAll('button[command="--sort"]')) {
      btn.addEventListener("click", () => handleTableSort(btn.dataset.sortKey || "sig"));
    }
  }

  // Search form: explicit submit + IME-safe Enter + debounced live search
  let debounceTimer = null;
  dom.searchForm.addEventListener("submit", (event) => {
    event.preventDefault();
    clearTimeout(debounceTimer);
    state.query = dom.queryInput.value;
    state.page = 0;
    syncControlsFromState();
    void runSearch();
  });

  dom.queryInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      if (event.isComposing || event.keyCode === 229) return;
      dom.searchForm.requestSubmit();
    }
  });

  dom.queryInput.addEventListener("input", () => {
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(() => {
      state.query = dom.queryInput.value;
      state.page = 0;
      syncControlsFromState();
      void runSearch();
    }, 220);
  });

  dom.clearAllBtn.addEventListener("click", () => {
    state.query = "";
    state.track = "all";
    state.layerMin = 0;
    state.layerMax = 59;
    state.pinnedLayer = null;
    state.passEmpQ05 = true;
    state.passMarginFdp05 = false;
    state.pushSigOnly = true;
    state.beatsControlsOnly = false;
    state.calibratedOnly = false;
    state.sort = "sig_asc";
    state.page = 0;
    syncControlsFromState();
    updateStripHighlight();
    resetStripReadout();
    void runSearch();
  });

  dom.clearLayerPinBtn.addEventListener("click", clearLayerPin);

  // Track segmented buttons
  for (const btn of document.querySelectorAll("[data-track]")) {
    btn.addEventListener("click", () => setTrack(btn.dataset.track, true));
  }

  // Layer range controls (synced inputs + sliders)
  const applyRange = (minVal, maxVal) => {
    let lo = clampLayer(minVal, 0);
    let hi = clampLayer(maxVal, 59);
    if (lo > hi) {
      if (minVal !== state.layerMin) hi = lo;
      else lo = hi;
    }
    state.layerMin = lo;
    state.layerMax = hi;
    state.pinnedLayer = lo === hi ? lo : null;
    state.page = 0;
    syncControlsFromState();
    updateStripHighlight();
    void runSearch();
  };

  dom.layerMinInput.addEventListener("change", () => applyRange(dom.layerMinInput.value, state.layerMax));
  dom.layerMaxInput.addEventListener("change", () => applyRange(state.layerMin, dom.layerMaxInput.value));
  dom.layerMinSlider.addEventListener("input", () => applyRange(dom.layerMinSlider.value, state.layerMax));
  dom.layerMaxSlider.addEventListener("input", () => applyRange(state.layerMin, dom.layerMaxSlider.value));

  // Sort dropdown
  dom.sortSelect.addEventListener("change", () => {
    state.sort = dom.sortSelect.value;
    state.page = 0;
    void runSearch();
  });

  // Checkboxes
  dom.toggleEmpQ05.addEventListener("change", () => {
    state.passEmpQ05 = dom.toggleEmpQ05.checked;
    state.page = 0;
    void runSearch();
  });
  dom.toggleMarginFdp05.addEventListener("change", () => {
    state.passMarginFdp05 = dom.toggleMarginFdp05.checked;
    state.page = 0;
    void runSearch();
  });
  dom.togglePushSig.addEventListener("change", () => {
    state.pushSigOnly = dom.togglePushSig.checked;
    state.page = 0;
    void runSearch();
  });
  dom.toggleBeatsControls.addEventListener("change", () => {
    state.beatsControlsOnly = dom.toggleBeatsControls.checked;
    state.page = 0;
    void runSearch();
  });
  dom.toggleCalibrated.addEventListener("change", () => {
    state.calibratedOnly = dom.toggleCalibrated.checked;
    state.page = 0;
    void runSearch();
  });

  // Pagination
  dom.prevPageBtn.addEventListener("click", () => {
    if (state.page > 0) {
      state.page -= 1;
      void runSearch();
    }
  });
  dom.nextPageBtn.addEventListener("click", () => {
    const totalPages = Math.max(1, Math.ceil(state.totalCount / PAGE_SIZE));
    if (state.page + 1 < totalPages) {
      state.page += 1;
      void runSearch();
    }
  });

  // Custom base URL & local files
  dom.applyBaseBtn.addEventListener("click", () => {
    const raw = dom.baseUrlInput.value.trim();
    if (!raw) return;
    const url = new URL(window.location.href);
    url.searchParams.set("base", raw);
    history.replaceState(null, "", url.toString());
    const resolved = resolveBaseUrl(url.search);
    state.displaySource = resolved.displaySource;
    void loadAllDatasets(resolved.baseUrl);
  });

  dom.resetBaseBtn.addEventListener("click", () => {
    const url = new URL(window.location.href);
    url.searchParams.delete("base");
    history.replaceState(null, "", url.toString());
    state.displaySource = DEFAULT_HF_REPO;
    void loadAllDatasets(DEFAULT_BASE_URL);
  });

  dom.localParquetInput.addEventListener("change", () => {
    void handleLocalParquetFiles(dom.localParquetInput.files);
  });
}

/* ==========================================================================
 * Bootstrap
 * ========================================================================== */

function main() {
  readStateFromUrl();
  renderExampleChips();
  syncControlsFromState();
  updateRecipeBadge();
  wireEvents();
  void loadAllDatasets(state.baseUrl);
}

main();
