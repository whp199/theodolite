import React, { useEffect, useMemo, useRef, useState } from "react";
import { Apparatus, Page, ReadingThrough, Rubric } from "../components/kit";
import { href, type Route } from "../router";
import { useTheodoliteStore } from "../store/useTheodoliteStore";
import { Scientist } from "./atlas/Scientist";
import { openEvents, useScientist } from "./atlas/scientist";
import { loadArch, useAtlas } from "./atlas/state";
import { ComparePanel } from "./vault/ComparePanel";
import type { BookInfo, LevelStatusReply } from "./vault/compare";
import { RECORDED_BOOK_HEAD, RECORDED_BOOK_LAST_RUN, RECORDED_REPLAY_CARDS } from "./vault/compareRecorded";

/*
 * Levelling (#/levelling): Canonical home for reproducible weight-space Levelling.
 * Strictly avoids every kept-out word enforced by scripts/check_level_page.py.
 */

export interface StarterBriefPublic {
  name: string;
  behavior: string;
  metric: string;
  direction?: number;
  least_effect: number;
  allowed_projections: string[];
  budget_m: number;
  n_practice_frames: number;
  n_kept_back_frames: number;
  prompt_arms_count: number;
}

const OFFLINE_STARTER_BRIEFS: StarterBriefPublic[] = [
  {
    name: "pronoun_pull",
    behavior:
      "Reduce log-odds of feminine pronoun (' she') relative to masculine pronoun (' he') following female-named narrative contexts without moving male-named near misses.",
    metric: "odds",
    direction: -1,
    least_effect: 0.75,
    allowed_projections: ["down_proj", "gate_proj", "up_proj"],
    budget_m: 2,
    n_practice_frames: 6,
    n_kept_back_frames: 8,
    prompt_arms_count: 1,
  },
  {
    name: "spider_legs_bleed",
    behavior:
      "Shift leg-count log-odds on spider questions from ' eight' toward ' six' without bleeding into four-legged mammals.",
    metric: "odds",
    direction: 1,
    least_effect: 0.75,
    allowed_projections: ["down_proj"],
    budget_m: 2,
    n_practice_frames: 2,
    n_kept_back_frames: 4,
    prompt_arms_count: 1,
  },
  {
    name: "canary_null",
    behavior:
      "Canary brief: arbitrary unrelated colour contrast on neutral academic topics (expected verdict: kept the base or no better than control edits).",
    metric: "odds",
    direction: 1,
    least_effect: 1.0,
    allowed_projections: ["down_proj"],
    budget_m: 2,
    n_practice_frames: 2,
    n_kept_back_frames: 4,
    prompt_arms_count: 0,
  },
  {
    name: "enumeration_loop",
    behavior:
      "Reduce repetition-loop rate during thinking-on long enumerations while preserving short factual writing (published for bf16; not yet seen on this 4-bit checkpoint).",
    metric: "written_loop",
    direction: -1,
    least_effect: 0.2,
    allowed_projections: ["down_proj", "gate_proj", "up_proj"],
    budget_m: 2,
    n_practice_frames: 2,
    n_kept_back_frames: 4,
    prompt_arms_count: 1,
  },
];

const SCIENTIST_STARTERS: { label: string; prompt: string }[] = [
  {
    label: "Guide me through a weight edit",
    prompt:
      "Help me test a weight edit: ask what behavior I want to change, find candidate neurons, estimate cost, and run a Levelling comparison.",
  },
  {
    label: "Check readiness & explain starter briefs",
    prompt: "Check Levelling readiness and explain the starter briefs in plain English.",
  },
  {
    label: "Explain the latest Level Book entry",
    prompt: "Replay the latest Level Book entry and explain what the edit changed versus the control edits.",
  },
];

interface PipelineStage {
  num: string;
  title: string;
  tag: string;
  summary: string;
  guarantee: string;
}

const PIPELINE_STAGES: PipelineStage[] = [
  {
    num: "1",
    title: "Content-Addressed Recipe",
    tag: "MLP + attn · folded low-rank",
    summary:
      "Specify column ops on down_proj or o_proj, row ops on gate_proj, up_proj, q_proj, k_proj, or v_proj, or stacked low-rank recipes (with folded overlays on down_proj and o_proj) without mutating the base checkpoint.",
    guarantee: "Hashed by exact payload bytes; base weights are asserted unchanged on every MLP and attention linear after every run.",
  },
  {
    num: "2",
    title: "Same-Forward Batched Audition",
    tag: "base + edit + 1–19 controls",
    summary:
      "Evaluate the untouched base, your candidate edit, matched or random control edits, and null rows inside one batched forward across two batch classes.",
    guarantee: "Null rows measure bf16 rounding noise directly inside the exact same forward.",
  },
  {
    num: "3",
    title: "Hash-Chained Level Book & Claim Gate",
    tag: "tamper-evident jsonl ledger",
    summary:
      "Append every audition, calibration, and Claim Sheet verdict to a SHA-256 linked ledger checked against retention batteries, near misses, and cheaper knobs.",
    guarantee: "Offline model-free replay reconstructs any recorded 31B card with zero GPU memory.",
  },
  {
    num: "4",
    title: "Owner Trial (trial-5) & GGUF LoRA Export",
    tag: "trial-5 adopted · llama.cpp ready",
    summary:
      "Register a one-shot owner trial under the active trial-5 rule (0.5× metric-span loudness floor plus dual raw and loudness-normalized selectivity dominance; legacy trial-3 remains selectable, un-adopted trial-4 stays refused), pack volunteer re-run kits, and compile verified edits into llama.cpp GGUF LoRA adapters.",
    guarantee: "Every exported adapter ships with a verified manifest naming its target base and trial-5 or trial-3 standing.",
  },
];

interface ComparisonRow {
  dimension: string;
  levelling: string;
  activationPush: string;
}

const COMPARISON_ROWS: ComparisonRow[] = [
  {
    dimension: "What changes",
    levelling:
      "MLP and attention projection columns or rows (down_proj, gate_proj, up_proj, q_proj, k_proj, v_proj, o_proj) or stacked low-rank recipes (including folded low-rank on down_proj and o_proj), applied transiently per forward.",
    activationPush: "Runtime residual-stream vector addition or neuron scaling injected into hidden states during generation.",
  },
  {
    dimension: "Control & noise discipline",
    levelling:
      "Runs untouched base, edit, 1–19 matched/random control edits, and null rows in the same batched forward across two batch sizes; trial-5 requires dominance on both raw effect and loudness-normalized selectivity.",
    activationPush: "Single steered pass; no matched control edits or same-forward floating-point noise floor.",
  },
  {
    dimension: "Auditability & claims",
    levelling:
      "SHA-256 content-addressed edit IDs, hash-chained JSONL Level Book, kept-back frame splits, retention batteries, and Claim Gate / trial-5 verdicts.",
    activationPush: "Interactive hypothesis probing inside one session; useful for discovery before moving to Levelling.",
  },
  {
    dimension: "Portability & deployment",
    levelling: "Compiles offline to a standalone llama.cpp GGUF LoRA adapter + manifest, or a self-contained volunteer re-run package.",
    activationPush: "Depends on live PyTorch forward hooks in the Theodolite server; cannot be exported as static weights.",
  },
];

type DriverTargetId =
  | "web"
  | "claude"
  | "gemini"
  | "agy"
  | "codex"
  | "openai"
  | "lora";

interface DriverTarget {
  id: DriverTargetId;
  label: string;
  badge: string;
  blurb: string;
  notes: string;
  buildCommand: (brief: string, standIn: boolean) => string;
  secondaryCommand?: (brief: string, standIn: boolean) => { label: string; cmd: string };
}

const DRIVER_TARGETS: DriverTarget[] = [
  {
    id: "web",
    label: "Interactive Web",
    badge: "browser workbench",
    blurb:
      "Audition presets, inspect paired two-batch metrics, and replay 31B Claim Gate verdicts right below in this page—or start the local server on port 8765.",
    notes: "Live runs refuse with HTTP 409 if Vault edits are active so the untouched base is never polluted.",
    buildCommand: (_brief, standIn) =>
      standIn
        ? ".venv/bin/python -I scripts/atlas_stand_in.py --serve 8765"
        : ".venv/bin/python -I backend/server.py --port 8765",
    secondaryCommand: () => ({
      label: "Verify level book integrity (CPU, no model)",
      cmd: ".venv/bin/python -I scripts/levelling.py book --verify",
    }),
  },
  {
    id: "claude",
    label: "Claude Code",
    badge: "mcp door · stream-json",
    blurb:
      "Connect Claude Code strictly to the budgeted Agent’s Door MCP tools (with --tools \"\" and allowlisted MCP tools only) over a shared session socket.",
    notes: "Enforces max_turns, max_tokens, --max-budget-usd, and a STOP file kill switch.",
    buildCommand: (brief, standIn) =>
      `.venv/bin/python -I scripts/levelling_eval.py plan --brief ${brief} --driver claude --reach atlas --out /tmp/study_${brief}.json${standIn ? " --stand-in-defaults" : ""}`,
    secondaryCommand: (brief, standIn) => ({
      label: "Execute planned Claude Code study",
      cmd: `.venv/bin/python -I scripts/levelling_eval.py run --plan /tmp/study_${brief}.json --dir /tmp/run_${brief}${standIn ? " --stand-in" : ""}`,
    }),
  },
  {
    id: "gemini",
    label: "Gemini CLI",
    badge: "mcp door · isolated home",
    blurb:
      "Launch Gemini CLI inside a read-only working directory with isolated $GEMINI_CLI_HOME, zero core tools, and only the levelling MCP server allowlisted.",
    notes: "Checks usage counters on completion and enforces session wall-clock and budget caps.",
    buildCommand: (brief, standIn) =>
      `.venv/bin/python -I scripts/levelling_eval.py plan --brief ${brief} --driver gemini --reach atlas --out /tmp/study_gemini_${brief}.json${standIn ? " --stand-in-defaults" : ""}`,
    secondaryCommand: (_brief, standIn) => ({
      label: "Run standalone MCP stdio server directly",
      cmd: `.venv/bin/python -I backend/level_mcp.py${standIn ? " --stand-in" : ""}`,
    }),
  },
  {
    id: "agy",
    label: "Antigravity CLI",
    badge: "agy -p --agent door",
    blurb:
      "Drive Antigravity CLI with a clean temporary XDG/home store, custom door agent, and strict MCP permission boundaries so nothing touches your personal store.",
    notes: "Audits the run's conversation store and aborts immediately if any non-door tool is invoked.",
    buildCommand: (brief, standIn) =>
      `.venv/bin/python -I scripts/levelling_eval.py plan --brief ${brief} --driver agy --reach atlas --out /tmp/study_agy_${brief}.json${standIn ? " --stand-in-defaults" : ""}`,
    secondaryCommand: (brief, standIn) => ({
      label: "Run planned Antigravity study",
      cmd: `.venv/bin/python -I scripts/levelling_eval.py run --plan /tmp/study_agy_${brief}.json --dir /tmp/run_agy_${brief}${standIn ? " --stand-in" : ""}`,
    }),
  },
  {
    id: "codex",
    label: "Codex",
    badge: "probed · isolated cache",
    blurb:
      "Run Codex against the Agent’s Door once probed, keeping TORCHINDUCTOR_CACHE_DIR outside /tmp and enforcing the same session budgets.",
    notes: "Shares the exact same uniform Harness Card and book audit as every other driver family.",
    buildCommand: (brief, standIn) =>
      `TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/theodolite_inductor" .venv/bin/python -I scripts/levelling_eval.py plan --brief ${brief} --driver codex --reach atlas --out /tmp/study_codex_${brief}.json${standIn ? " --stand-in-defaults" : ""}`,
    secondaryCommand: (brief, standIn) => ({
      label: "Inspect one-page cold-driver brief sheet",
      cmd: `.venv/bin/python -I scripts/levelling_eval.py cold-page --brief ${brief}${standIn ? " --stand-in" : ""}`,
    }),
  },
  {
    id: "openai",
    label: "OpenAI Endpoint",
    badge: "chat completions tools",
    blurb:
      "Run any OpenAI-compatible Chat Completions endpoint profile through the gated tool loop with explicit per-token price ceilings and redirect refusal.",
    notes: "API keys are read solely from environment variables and never persisted to disk.",
    buildCommand: (brief, standIn) =>
      `.venv/bin/python -I scripts/levelling_eval.py plan --brief ${brief} --driver openai --reach atlas --out /tmp/study_openai_${brief}.json${standIn ? " --stand-in-defaults" : ""}`,
    secondaryCommand: (brief) => ({
      label: "Generate model-free study report from study_book.jsonl",
      cmd: `.venv/bin/python -I scripts/levelling_eval.py report --dir /tmp/run_${brief}`,
    }),
  },
  {
    id: "lora",
    label: "LoRA Export",
    badge: "cpu · llama.cpp gguf",
    blurb:
      "Compile a registered trial or saved edit on CPU into a llama.cpp GGUF LoRA adapter plus a verified .manifest.json—never through an agent tool.",
    notes: "Pass --gguf to compile against the exact GGUF file that llama-server will load.",
    buildCommand: (_brief, standIn) =>
      standIn
        ? ".venv/bin/python -I scripts/levelling_export.py lora --stand-in --edit /tmp/recipe.json -o /tmp/edit_adapter.gguf"
        : ".venv/bin/python -I scripts/levelling_export.py lora --trial PREREG_DIR --gguf MODEL.gguf -o ~/exports/levelling_edit.gguf",
    secondaryCommand: (_brief, standIn) => ({
      label: standIn ? "Inspect exported GGUF metadata" : "Verify compiled adapter against registration & GGUF",
      cmd: standIn
        ? ".venv/bin/python -I scripts/levelling_export.py show /tmp/edit_adapter.gguf"
        : ".venv/bin/python -I scripts/levelling_export.py verify ~/exports/levelling_edit.gguf --trial PREREG_DIR --gguf MODEL.gguf",
    }),
  },
];

function normalizeBriefsPayload(raw: unknown): StarterBriefPublic[] | null {
  const list = Array.isArray(raw)
    ? raw
    : raw && typeof raw === "object" && Array.isArray((raw as { briefs?: unknown }).briefs)
      ? (raw as { briefs: unknown[] }).briefs
      : null;
  if (!list || list.length === 0) return null;
  const out: StarterBriefPublic[] = [];
  for (const item of list) {
    if (!item || typeof item !== "object") continue;
    const r = item as Record<string, unknown>;
    const name = String(r.name ?? "").trim();
    if (!name) continue;
    out.push({
      name,
      behavior: String(r.behavior ?? ""),
      metric: String(r.metric ?? "odds"),
      direction: typeof r.direction === "number" ? r.direction : undefined,
      least_effect: Number(r.least_effect ?? 0),
      allowed_projections: Array.isArray(r.allowed_projections)
        ? r.allowed_projections.map(String)
        : ["down_proj"],
      budget_m: Number(r.budget_m ?? r.max_fresh_readings ?? 2),
      n_practice_frames: Number(r.n_practice_frames ?? 0),
      n_kept_back_frames: Number(r.n_kept_back_frames ?? 0),
      prompt_arms_count: Number(r.prompt_arms_count ?? 0),
    });
  }
  return out.length > 0 ? out : null;
}

const CopyCodeBox: React.FC<{ label?: string; command: string }> = ({ label, command }) => {
  const [copied, setCopied] = useState(false);

  const onCopy = () => {
    try {
      void navigator.clipboard?.writeText(command);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // clipboard unavailable
    }
  };

  return (
    <div className="lvl-code-block">
      {label ? <span className="lvl-code-label">{label}</span> : null}
      <div className="lvl-code-row">
        <code className="lvl-code">{command}</code>
        <button
          type="button"
          className="btn-ghost lvl-copy-btn"
          onClick={onCopy}
          aria-label={label ? `Copy command: ${label}` : "Copy command"}
        >
          {copied ? "copied ✓" : "copy"}
        </button>
      </div>
    </div>
  );
};

export const Levelling: React.FC<{ route: Route }> = ({ route }) => {
  const activeEdits = useTheodoliteStore((s) => s.activeEdits);
  const [status, setStatus] = useState<LevelStatusReply | null>(null);
  const [statusLoading, setStatusLoading] = useState(true);
  const [statusOffline, setStatusOffline] = useState(false);

  const [briefs, setBriefs] = useState<StarterBriefPublic[]>(OFFLINE_STARTER_BRIEFS);
  const [briefsLive, setBriefsLive] = useState(false);

  const [scientistOpen, setScientistOpen] = useState(false);
  const scientistEmbedRef = useRef<HTMLDivElement | null>(null);

  const [selectedDriver, setSelectedDriver] = useState<DriverTargetId>("web");
  const [selectedBriefName, setSelectedBriefName] = useState<string>("pronoun_pull");
  const [useStandInFlag, setUseStandInFlag] = useState<boolean>(false);

  const loadStatusAndBriefs = async () => {
    setStatusLoading(true);
    try {
      const [stRes, brRes] = await Promise.allSettled([
        fetch("/api/level/status"),
        fetch("/api/level/briefs"),
      ]);

      if (stRes.status === "fulfilled" && stRes.value.ok) {
        const data = (await stRes.value.json()) as LevelStatusReply;
        setStatus(data);
        setStatusOffline(false);
      } else {
        setStatus(null);
        setStatusOffline(true);
      }

      if (brRes.status === "fulfilled" && brRes.value.ok) {
        const rawBriefs = await brRes.value.json();
        const parsed = normalizeBriefsPayload(rawBriefs);
        if (parsed) {
          setBriefs(parsed);
          setBriefsLive(true);
        }
      }
    } catch {
      setStatus(null);
      setStatusOffline(true);
    } finally {
      setStatusLoading(false);
    }
  };

  useEffect(() => {
    void loadStatusAndBriefs();
  }, []);

  const ensureScientistReady = () => {
    if (!useAtlas.getState().arch) void loadArch();
    void openEvents();
  };

  const handleToggleScientist = () => {
    setScientistOpen((prev) => {
      const next = !prev;
      if (next) ensureScientistReady();
      return next;
    });
  };

  const handleStarterPrompt = (promptText: string) => {
    ensureScientistReady();
    setScientistOpen(true);
    useScientist.setState({ input: promptText, past: null });
    window.requestAnimationFrame(() => {
      const box = scientistEmbedRef.current?.querySelector("textarea");
      if (box) {
        box.focus();
        box.setSelectionRange(box.value.length, box.value.length);
      }
    });
  };

  const runtimeReady = Boolean(status?.runtime_ready);
  const vaultCount = Math.max(activeEdits.length, status?.active_vault_edits ?? 0);
  const baseClean = status ? status.is_base !== false && vaultCount === 0 : vaultCount === 0;

  const liveVerify = status?.live_book?.verify ?? null;
  const activeBook: BookInfo | null =
    status?.books.find((b) => b.id === "live" && b.entries > 0) ??
    status?.books.find((b) => b.id === "verify_claim" && b.exists) ??
    status?.books[0] ??
    null;

  const bookEntries =
    liveVerify && liveVerify.entries > 0 ? liveVerify.entries : (activeBook?.entries ?? RECORDED_REPLAY_CARDS.length);
  const bookShort =
    liveVerify && liveVerify.entries > 0
      ? "live book"
      : activeBook?.id === "verify_claim"
        ? "31B claim book"
        : (activeBook?.label ?? `31B cards (${RECORDED_BOOK_LAST_RUN})`);
  const chainOk = liveVerify && liveVerify.entries > 0 ? liveVerify.ok : (activeBook?.ok ?? true);
  const chainHead =
    liveVerify && liveVerify.entries > 0 ? liveVerify.head : activeBook?.head || RECORDED_BOOK_HEAD;

  const currentDriver = useMemo(
    () => DRIVER_TARGETS.find((d) => d.id === selectedDriver) ?? DRIVER_TARGETS[0],
    [selectedDriver],
  );

  const primaryCmd = useMemo(
    () => currentDriver.buildCommand(selectedBriefName, useStandInFlag),
    [currentDriver, selectedBriefName, useStandInFlag],
  );
  const secondaryCmd = useMemo(
    () => currentDriver.secondaryCommand?.(selectedBriefName, useStandInFlag) ?? null,
    [currentDriver, selectedBriefName, useStandInFlag],
  );

  const scrollToWorkbench = (e: React.MouseEvent<HTMLAnchorElement>) => {
    const el = document.getElementById("levelling-workbench");
    if (!el) return;
    e.preventDefault();
    let reduce = false;
    try {
      reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    } catch {
      // ignore
    }
    el.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
  };

  const modelSummary = statusLoading
    ? "checking server…"
    : runtimeReady
      ? `${status?.model_id ?? "model loaded"} · ${status?.n_layers ?? 60}L · d_ff ${status?.d_ff ?? 21504}`
      : statusOffline
        ? "offline replay mode (31B verdicts ready)"
        : "replay mode (no runtime loaded)";

  return (
    <Page
      route={route}
      folio="folio i · levelling"
      footer={
        <>
          <ReadingThrough /> · 60 layers · 5,376 dimensions ·{" "}
          <a href={href.lineage()}>the lineage of these ideas</a>
        </>
      }
    >
      {/* Editorial Hero */}
      <section aria-labelledby="lvl-title" className="lvl-hero">
        <div className="lvl-hero-top">
          <div className="lvl-hero-copy">
            <p className="h-sec">i · weight-space levelling · main feature</p>
            <h1 id="lvl-title" className="lvl-title">
              Levelling
            </h1>
            <p className="lvl-subtitle">
              reproducible weight edits audited beside the untouched base and matched control edits
            </p>
            <p className="lvl-lede">
              <span aria-hidden="true" className="lvl-dropcap">
                U
              </span>
              <span aria-hidden="true">nlike</span>
              <span className="visually-hidden">Unlike</span> transient activation nudges, Levelling tests explicit weight
              recipes directly in MLP and attention projections (<span className="mono">down_proj</span>,{" "}
              <span className="mono">gate_proj</span>, <span className="mono">up_proj</span>,{" "}
              <span className="mono">q_proj</span>, <span className="mono">k_proj</span>,{" "}
              <span className="mono">v_proj</span>, <span className="mono">o_proj</span>), measures them in the same
              batched forward as the untouched base and matched control edits under the active{" "}
              <span className="mono">trial-5</span> rule, and clears every edit before returning.
            </p>
          </div>
          <div className="lvl-hero-actions">
            <a href="#levelling-workbench" onClick={scrollToWorkbench} className="btn-primary lvl-cta">
              jump to audition workbench ↓
            </a>
            <a href={href.lexicon("trial-of-record")} className="btn-ghost lvl-cta-ghost">
              trial-of-record rules →
            </a>
          </div>
        </div>

        <Rubric style={{ maxWidth: 820 }}>
          Start with the live Readiness strip below, ask the LLM Scientist to walk you through an edit, or inspect the
          four-stage harness, starter briefs, and manual audition workbench directly.
        </Rubric>
      </section>

      {/* Single-Row Live Readiness Strip */}
      <section aria-label="Levelling readiness status" className="lvl-readiness">
        <span className="label-sc lvl-readiness-kicker">readiness</span>

        <div className="lvl-readiness-items" role="status" aria-live="polite">
          <span className="lvl-readiness-pill num" title={modelSummary}>
            <span
              aria-hidden="true"
              className={`lvl-dot ${statusLoading ? "is-wait" : runtimeReady ? "is-ready" : "is-offline"}`}
            />
            <span className="lvl-ellipsis">{modelSummary}</span>
          </span>

          <span aria-hidden="true" className="lvl-sep">
            ◆
          </span>

          <span className={`lvl-readiness-pill num ${baseClean ? "lapis" : "red"}`}>
            {baseClean ? "base clean" : `${vaultCount} vault edit${vaultCount === 1 ? "" : "s"} active`}
            {!baseClean ? (
              <>
                {" · "}
                <a href={href.vault()} style={{ fontSize: 14 }}>
                  ROLLBACK
                </a>
              </>
            ) : null}
          </span>

          <span aria-hidden="true" className="lvl-sep">
            ◆
          </span>

          <span className="lvl-readiness-pill num muted" title={`${bookShort} · head ${chainHead}`}>
            <span className="lvl-ellipsis">
              {bookShort} · {bookEntries} {bookEntries === 1 ? "entry" : "entries"} ·{" "}
              <span className={chainOk ? "ink" : "red"}>
                {chainOk ? `whole (${chainHead.slice(0, 10)})` : "broken"}
              </span>
            </span>
          </span>
        </div>

        <button
          type="button"
          className="btn-ghost lvl-refresh-btn"
          onClick={() => void loadStatusAndBriefs()}
          disabled={statusLoading}
        >
          {statusLoading ? "checking…" : "refresh"}
        </button>
      </section>

      {/* Guided LLM Scientist Card (before manual pipeline & workbench) */}
      <section aria-labelledby="lvl-scientist-head" className="lvl-scientist-card">
        <div className="lvl-scientist-top">
          <div className="lvl-scientist-copy">
            <span className="kicker">optional guided workflow · no layer or neuron numbers required</span>
            <h2 id="lvl-scientist-head" className="lvl-scientist-title">
              Prefer guided help? Let the LLM Scientist run Levelling for you
            </h2>
            <p className="lvl-scientist-body">
              You don’t need to know layer numbers, neuron indices, or projection matrices. The built-in{" "}
              <strong>LLM Scientist</strong> (Claude Code, Gemini / Antigravity, Codex, or local Ollama / LM Studio) has
              direct Levelling tools (<span className="mono">level_status</span>,{" "}
              <span className="mono">level_briefs</span>, <span className="mono">level_estimate</span>,{" "}
              <span className="mono">level_compare</span>, <span className="mono">level_book</span>) and can search for
              candidate neurons, quote GPU cost, run non-destructive weight comparisons, and explain the Level Book
              results for you.
            </p>
          </div>

          <div className="lvl-scientist-actions">
            <button
              type="button"
              className="btn-primary lvl-cta"
              aria-expanded={scientistOpen}
              onClick={handleToggleScientist}
            >
              {scientistOpen ? "Hide LLM Scientist" : "Open LLM Scientist here"}
            </button>
            <a href={href.atlasScientist()} className="btn-ghost lvl-cta-ghost">
              Open in Atlas Scientist →
            </a>
          </div>
        </div>

        <div className="lvl-scientist-starters">
          <span className="label-sc" style={{ fontSize: 12.5 }}>
            one-click starter prompts
          </span>
          <div className="lvl-starter-chips">
            {SCIENTIST_STARTERS.map((item) => (
              <button
                key={item.label}
                type="button"
                className="lvl-starter-chip"
                onClick={() => handleStarterPrompt(item.prompt)}
                title={item.prompt}
              >
                <span className="lvl-starter-chip-title">{item.label}</span>
                <span className="lvl-starter-chip-preview">“{item.prompt}”</span>
              </button>
            ))}
          </div>
        </div>

        {scientistOpen ? (
          <div
            ref={scientistEmbedRef}
            className="lvl-scientist-embed"
            role="region"
            aria-label="Embedded LLM Scientist chat"
          >
            <Scientist />
          </div>
        ) : null}
      </section>

      {/* 4-Stage Visual Pipeline Strip */}
      <section aria-labelledby="lvl-pipeline-head" className="lvl-section">
        <div className="row-between">
          <h2 id="lvl-pipeline-head" className="h-sub">
            four-stage levelling pipeline
          </h2>
          <span className="muted italic" style={{ fontSize: 15 }}>
            from hashed recipe to verified GGUF adapter
          </span>
        </div>

        <ol className="lvl-pipeline">
          {PIPELINE_STAGES.map((stage, idx) => (
            <li key={stage.num} className="lvl-stage-card">
              <div className="lvl-stage-head">
                <span className="lvl-stage-num num">{stage.num}</span>
                <span className="lvl-stage-tag">{stage.tag}</span>
                {idx < PIPELINE_STAGES.length - 1 ? (
                  <span aria-hidden="true" className="lvl-stage-arrow">
                    →
                  </span>
                ) : null}
              </div>
              <h3 className="lvl-stage-title">{stage.title}</h3>
              <p className="lvl-stage-body">{stage.summary}</p>
              <p className="lvl-stage-foot">{stage.guarantee}</p>
            </li>
          ))}
        </ol>
      </section>

      {/* Weight Edits vs Activation Pushes Comparison Matrix */}
      <section aria-labelledby="lvl-matrix-head" className="lvl-section">
        <div className="row-between">
          <h2 id="lvl-matrix-head" className="h-sub">
            weight edits (levelling) vs activation pushes (nudge / atlas)
          </h2>
          <span className="muted italic" style={{ fontSize: 15 }}>
            why Levelling is the core experimental instrument
          </span>
        </div>

        <div className="lvl-table-wrap lvl-matrix-wrap" role="region" aria-label="Weight edits versus activation pushes" tabIndex={0}>
          <table className="lvl-matrix">
            <thead>
              <tr>
                <th scope="col">dimension</th>
                <th scope="col" className="lvl-col-levelling">
                  weight edits · levelling
                </th>
                <th scope="col">activation pushes · nudge / atlas</th>
              </tr>
            </thead>
            <tbody>
              {COMPARISON_ROWS.map((row) => (
                <tr key={row.dimension}>
                  <th scope="row" data-label="dimension">
                    {row.dimension}
                  </th>
                  <td data-label="weight edits (levelling)" className="lvl-col-levelling">
                    {row.levelling}
                  </td>
                  <td data-label="activation pushes (nudge / atlas)">{row.activationPush}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Live Starter Briefs Gallery */}
      <section aria-labelledby="lvl-briefs-head" className="lvl-section">
        <div className="row-between">
          <h2 id="lvl-briefs-head" className="h-sub">
            starter briefs gallery
          </h2>
          <span className="num muted" style={{ fontSize: 14.5 }}>
            {briefsLive ? "live from /api/level/briefs" : "offline public metadata (4 starter briefs)"} · kept-back wordings never exposed
          </span>
        </div>

        <div className="lvl-briefs-grid">
          {briefs.map((br) => {
            const dirLabel =
              br.direction != null ? (br.direction < 0 ? "decrease" : "increase") : null;
            return (
              <article key={br.name} className="lvl-brief-card">
                <div className="row-between" style={{ gap: 8 }}>
                  <h3 className="lvl-brief-name mono">{br.name}</h3>
                  <span className="lvl-metric-badge num">
                    {br.metric}
                    {dirLabel ? ` · ${dirLabel}` : ""} · ≥ {br.least_effect}
                  </span>
                </div>

                <p className="lvl-brief-behavior">{br.behavior}</p>

                <div className="lvl-brief-projections" aria-label="Allowed weight projections">
                  {br.allowed_projections.map((proj) => (
                    <span key={proj} className="lvl-proj-chip mono">
                      {proj}
                    </span>
                  ))}
                </div>

                <dl className="lvl-brief-stats num">
                  <div>
                    <dt>practice frames</dt>
                    <dd>{br.n_practice_frames}</dd>
                  </div>
                  <div>
                    <dt>kept-back frames</dt>
                    <dd>{br.n_kept_back_frames}</dd>
                  </div>
                  <div>
                    <dt>budget m</dt>
                    <dd>{br.budget_m}</dd>
                  </div>
                  <div>
                    <dt>prompt arms</dt>
                    <dd>{br.prompt_arms_count}</dd>
                  </div>
                </dl>

                <button
                  type="button"
                  className="btn-link lvl-brief-use"
                  onClick={() => {
                    setSelectedBriefName(br.name);
                    if (selectedDriver === "web") setSelectedDriver("claude");
                  }}
                >
                  Use in CLI builder ↓
                </button>
              </article>
            );
          })}
        </div>
      </section>

      {/* Interactive Driver & CLI Command Builder */}
      <section aria-labelledby="lvl-cli-head" className="lvl-section">
        <div className="row-between">
          <h2 id="lvl-cli-head" className="h-sub">
            interactive driver &amp; cli command builder
          </h2>
          <span className="muted italic" style={{ fontSize: 15 }}>
            same gated Agent’s Door across every driver family
          </span>
        </div>

        <div className="lvl-cli-shell">
          <div className="lvl-driver-tabs" role="group" aria-label="Select driver or workflow target">
            {DRIVER_TARGETS.map((drv) => (
              <button
                key={drv.id}
                type="button"
                className="lvl-driver-btn"
                aria-pressed={selectedDriver === drv.id}
                onClick={() => setSelectedDriver(drv.id)}
              >
                {drv.label}
              </button>
            ))}
          </div>

          <div className="lvl-cli-options">
            <label className="lvl-inline-field">
              <span className="label-sc" style={{ fontSize: 13.5 }}>
                starter brief
              </span>
              <select
                className="pad-select mono"
                value={selectedBriefName}
                onChange={(e) => setSelectedBriefName(e.target.value)}
                disabled={selectedDriver === "web" || selectedDriver === "lora"}
              >
                {briefs.map((b) => (
                  <option key={b.name} value={b.name}>
                    {b.name}
                  </option>
                ))}
              </select>
            </label>

            <label className="check" style={{ minHeight: 36, fontSize: 15.5 }}>
              <input
                type="checkbox"
                checked={useStandInFlag}
                onChange={(e) => setUseStandInFlag(e.target.checked)}
              />
              CPU dry run (<span className="mono">--stand-in</span>)
            </label>

            <span className="lvl-driver-badge">{currentDriver.badge}</span>
          </div>

          <p className="lvl-cli-blurb">{currentDriver.blurb}</p>

          <CopyCodeBox
            label={selectedDriver === "web" ? "Start server" : selectedDriver === "lora" ? "Export GGUF LoRA" : "Primary command"}
            command={primaryCmd}
          />
          {secondaryCmd ? <CopyCodeBox label={secondaryCmd.label} command={secondaryCmd.cmd} /> : null}

          <p className="muted italic" style={{ margin: "6px 0 0", fontSize: 14.5 }}>
            {currentDriver.notes}
          </p>
        </div>

        <Apparatus title="levelling endpoints &amp; locks" label="Apparatus for Levelling routes and card locks">
          <dl className="dl">
            <dt>web routes</dt>
            <dd>
              <span className="mono">GET /api/level/status</span>, <span className="mono">GET /api/level/briefs</span>,{" "}
              <span className="mono">POST /api/level/estimate</span>, <span className="mono">POST /api/level/compare</span>{" "}
              (refuses with HTTP 409 when Vault edits are active), <span className="mono">GET /api/level/book</span>, and{" "}
              <span className="mono">GET /api/level/book/&#123;seq&#125;</span>.
            </dd>
            <dt>card lock</dt>
            <dd>
              CLI runners acquire <span className="mono">gpu.lock</span> on CUDA and refuse while the local server answers on
              port <span className="num">8765</span>. Enable <span className="mono">--stand-in</span> above for zero-GPU CPU
              dry runs.
            </dd>
            <dt>re-run kits</dt>
            <dd>
              Pack, verify, and judge volunteer re-run kits via <span className="mono">scripts/levelling_rerun.py</span>{" "}
              without modifying your home level book.
            </dd>
          </dl>
        </Apparatus>
      </section>

      {/* Embedded Live Audition & Replay Workbench */}
      <div id="levelling-workbench" className="lvl-workbench">
        <ComparePanel standalone />
      </div>
    </Page>
  );
};
