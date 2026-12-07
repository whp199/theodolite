import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Page, Rubric } from "../components/kit";
import { bare as rawBare } from "../lib/words";
import { type Route } from "../router";
import {
  fetchPadAttention,
  fetchPadContrast,
  fetchPadNeuronTrace,
  fetchPadStatus,
  fetchPadToken,
  postPadTrace,
  streamPadGenerate,
} from "./pad/api";
import { ControlsBar } from "./pad/ControlsBar";
import {
  PAD_DEMO_DEFAULT_IDX,
  PAD_DEMO_N_LAYERS,
  PAD_DEMO_PROMPT,
  PAD_DEMO_PROMPT_LEN,
  PAD_DEMO_SYSTEM,
  PAD_DEMO_TRACE_ID,
  branchDemoTokens,
  buildDemoAttention,
  buildDemoContinuationTokens,
  buildDemoContrast,
  buildDemoInspection,
  buildDemoNeuronTrace,
  buildDemoNextPrediction,
  buildDemoTokens,
} from "./pad/demoData";
import { ManuscriptCanvas } from "./pad/ManuscriptCanvas";
import { ThinkingMicroscope } from "./pad/ThinkingMicroscope";
import type {
  AttentionResult,
  BranchRecord,
  ContrastResult,
  MicroscopeTab,
  NeuronRankBy,
  NeuronTraceResult,
  NextPrediction,
  PadExport,
  PadOverlayMode,
  PadPush,
  PadStatus,
  PadToken,
  PadTokenInspection,
  SamplingSettings,
  TopCandidate,
} from "./pad/types";

const bare = (s: string | null | undefined) => rawBare(s?.replace(/\u2581/g, " "));

const DEFAULT_SAMPLING: SamplingSettings = {
  mode: "greedy",
  temperature: 0.7,
  top_k: 64,
  top_p: 0.95,
  presence_penalty: 0.0,
  max_new_tokens: 48,
  unbounded: false,
  seed: null,
};

function makeInitialDemo(): {
  tokens: PadToken[];
  nextPrediction: NextPrediction;
  rootBranch: BranchRecord;
} {
  const tokens = buildDemoTokens();
  const nextPrediction = buildDemoNextPrediction(tokens);
  const rootBranch: BranchRecord = {
    id: "root",
    parentId: null,
    label: "Root (“forces”)",
    forkIdx: null,
    createdAt: Date.now(),
    chat: true,
    system: PAD_DEMO_SYSTEM,
    thinking: true,
    prompt: PAD_DEMO_PROMPT,
    tokens,
    nextPrediction,
    promptLen: PAD_DEMO_PROMPT_LEN,
    selectedIdx: PAD_DEMO_DEFAULT_IDX,
    logitBias: {},
    pushes: [],
    traceId: PAD_DEMO_TRACE_ID,
    isDemoMode: true,
    nLayers: PAD_DEMO_N_LAYERS,
  };
  return { tokens, nextPrediction, rootBranch };
}

function sleepAbortable(ms: number, signal: AbortSignal): Promise<boolean> {
  return new Promise((resolve) => {
    if (signal.aborted) {
      resolve(false);
      return;
    }
    const timer = window.setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve(true);
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      resolve(false);
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

export const Pad: React.FC<{ route: Route }> = ({ route }) => {
  const initial = useMemo(() => makeInitialDemo(), []);

  const [status, setStatus] = useState<PadStatus | null>(null);
  const [liveReady, setLiveReady] = useState<boolean>(false);
  const [isDemoMode, setIsDemoMode] = useState<boolean>(true);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const [chat, setChat] = useState<boolean>(true);
  const [thinking, setThinking] = useState<boolean>(true);
  const [system, setSystem] = useState<string>(PAD_DEMO_SYSTEM);
  const [showSystem, setShowSystem] = useState<boolean>(false);
  const [prompt, setPrompt] = useState<string>(PAD_DEMO_PROMPT);

  const [sampling, setSampling] = useState<SamplingSettings>(DEFAULT_SAMPLING);
  const [logitBias, setLogitBias] = useState<Record<number, number>>({});
  const [biasLabels, setBiasLabels] = useState<Record<number, string>>({});
  const [pushes, setPushes] = useState<PadPush[]>([]);

  const [tokens, setTokens] = useState<PadToken[]>(() => initial.tokens);
  const [nextPrediction, setNextPrediction] = useState<NextPrediction | null>(() => initial.nextPrediction);
  const [promptLen, setPromptLen] = useState<number>(PAD_DEMO_PROMPT_LEN);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(PAD_DEMO_DEFAULT_IDX);
  const [traceId, setTraceId] = useState<string | null>(PAD_DEMO_TRACE_ID);
  const [nLayers, setNLayers] = useState<number>(PAD_DEMO_N_LAYERS);

  const [overlay, setOverlay] = useState<PadOverlayMode>("confidence");
  const [spotlight, setSpotlight] = useState<NeuronTraceResult | null>(null);

  const [activeTab, setActiveTab] = useState<MicroscopeTab>("alternatives");
  const [rankBy, setRankBy] = useState<NeuronRankBy>("write");
  const [inspectionCache, setInspectionCache] = useState<Record<number, PadTokenInspection>>({});
  const [inspectionLoading, setInspectionLoading] = useState<boolean>(false);
  const [inspectionError, setInspectionError] = useState<string | null>(null);

  const [contrastAltId, setContrastAltId] = useState<number | null>(null);
  const [contrastCache, setContrastCache] = useState<Record<string, ContrastResult>>({});
  const [contrastLoading, setContrastLoading] = useState<boolean>(false);
  const [contrastError, setContrastError] = useState<string | null>(null);

  const [attentionLayer, setAttentionLayer] = useState<number>(PAD_DEMO_N_LAYERS - 1);
  const [attention, setAttention] = useState<AttentionResult | null>(null);
  const [attentionLoading, setAttentionLoading] = useState<boolean>(false);
  const [attentionHighlightPos, setAttentionHighlightPos] = useState<number | null>(null);

  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [streamedCount, setStreamedCount] = useState<number>(0);
  const [isTracing, setIsTracing] = useState<boolean>(false);

  const [branches, setBranches] = useState<BranchRecord[]>(() => [initial.rootBranch]);
  const [activeBranchId, setActiveBranchId] = useState<string>("root");
  const [undoStack, setUndoStack] = useState<BranchRecord[]>([]);
  const [redoStack, setRedoStack] = useState<BranchRecord[]>([]);

  const genAbortRef = useRef<AbortController | null>(null);
  const stopModeRef = useRef<"none" | "user_stop" | "discard">("none");
  const getStopMode = () => stopModeRef.current;
  const inspectionCacheRef = useRef<Record<number, PadTokenInspection>>({});
  inspectionCacheRef.current = inspectionCache;
  const contrastCacheRef = useRef<Record<string, ContrastResult>>({});
  contrastCacheRef.current = contrastCache;
  const peekInFlightRef = useRef<Set<string>>(new Set());

  // Probe /api/pad/status once on mount, and clean up active streams on unmount
  useEffect(() => {
    const ctrl = new AbortController();
    fetchPadStatus(ctrl.signal)
      .then((st) => {
        setStatus(st);
        setLiveReady(Boolean(st.ready));
      })
      .catch(() => {
        setStatus(null);
        setLiveReady(false);
      });
    return () => {
      ctrl.abort();
      stopModeRef.current = "discard";
      genAbortRef.current?.abort();
    };
  }, []);

  // Clear inspection cache when neuron ranking switches so live / demo re-ranks cleanly
  const handleRankByChange = useCallback((nextRank: NeuronRankBy) => {
    setRankBy(nextRank);
    setInspectionCache({});
  }, []);

  // Load demo inspection immediately when in demo mode
  useEffect(() => {
    if (!isDemoMode || selectedIdx == null || tokens.length === 0) return;
    if (inspectionCache[selectedIdx]) return;
    const insp = buildDemoInspection(tokens, nextPrediction, selectedIdx, rankBy, nLayers);
    setInspectionCache((prev) => ({ ...prev, [selectedIdx]: insp }));
  }, [isDemoMode, selectedIdx, tokens, nextPrediction, rankBy, nLayers, inspectionCache]);

  // Fetch live token inspection when live trace is active
  useEffect(() => {
    if (isStreaming || isTracing || isDemoMode || selectedIdx == null || !traceId || traceId === PAD_DEMO_TRACE_ID) {
      setInspectionLoading(false);
      return;
    }
    const existing = inspectionCacheRef.current[selectedIdx];
    if (existing && existing.rank_by === rankBy) {
      setInspectionLoading(false);
      return;
    }
    const ctrl = new AbortController();
    setInspectionLoading(true);
    setInspectionError(null);
    fetchPadToken(selectedIdx, { traceId, topNeurons: 24, rankBy }, ctrl.signal)
      .then((insp) => {
        if (ctrl.signal.aborted) return;
        setInspectionCache((prev) => ({ ...prev, [selectedIdx]: insp }));
        setInspectionLoading(false);
      })
      .catch((err) => {
        if ((err as Error)?.name === "AbortError" || ctrl.signal.aborted) return;
        setInspectionError(err instanceof Error ? err.message : "Failed to inspect token.");
        setInspectionLoading(false);
      });
    return () => {
      ctrl.abort();
      setInspectionLoading(false);
    };
  }, [isStreaming, isTracing, isDemoMode, selectedIdx, traceId, rankBy]);

  const selectedInspection = selectedIdx != null ? inspectionCache[selectedIdx] ?? null : null;

  // Ensure contrastAltId points to a valid non-chosen runner-up for the selected token
  const effectiveContrastAltId = useMemo(() => {
    if (selectedIdx == null || selectedIdx <= 0) return null;
    const isNext = selectedIdx === tokens.length;
    const topK =
      selectedInspection?.top_k?.length
        ? selectedInspection.top_k
        : isNext
          ? (nextPrediction?.top_k ?? [])
          : (tokens[selectedIdx]?.top_k ?? []);
    const chosenId =
      selectedInspection?.chosen_token?.id ??
      (isNext ? nextPrediction?.top_k?.[0]?.id : tokens[selectedIdx]?.id) ??
      null;
    const runners = topK.filter((c) => c.id !== chosenId);
    if (runners.length === 0) return null;
    if (contrastAltId != null && runners.some((r) => r.id === contrastAltId)) return contrastAltId;
    return runners[0].id;
  }, [selectedIdx, tokens, nextPrediction, selectedInspection, contrastAltId]);

  const contrastKey =
    selectedIdx != null && effectiveContrastAltId != null
      ? `${traceId ?? "none"}:${selectedIdx}:${effectiveContrastAltId}`
      : null;

  // Load "Why A over B?" Contrast Attribution when Contrast tab is active
  useEffect(() => {
    if (
      isStreaming ||
      isTracing ||
      activeTab !== "contrast" ||
      selectedIdx == null ||
      selectedIdx <= 0 ||
      effectiveContrastAltId == null ||
      !contrastKey
    ) {
      setContrastLoading(false);
      return;
    }
    if (contrastCacheRef.current[contrastKey]) {
      setContrastLoading(false);
      return;
    }
    if (isDemoMode) {
      const res = buildDemoContrast(tokens, nextPrediction, selectedIdx, effectiveContrastAltId, nLayers);
      setContrastCache((prev) => ({ ...prev, [contrastKey]: res }));
      setContrastError(null);
      return;
    }
    if (!traceId || traceId === PAD_DEMO_TRACE_ID) {
      setContrastLoading(false);
      return;
    }
    const ctrl = new AbortController();
    setContrastLoading(true);
    setContrastError(null);
    fetchPadContrast(selectedIdx, { traceId, altId: effectiveContrastAltId }, ctrl.signal)
      .then((res) => {
        if (ctrl.signal.aborted) return;
        setContrastCache((prev) => ({ ...prev, [contrastKey]: res }));
        setContrastLoading(false);
      })
      .catch((err) => {
        if ((err as Error)?.name === "AbortError" || ctrl.signal.aborted) return;
        setContrastError(err instanceof Error ? err.message : "Failed to compute contrast attribution.");
        setContrastLoading(false);
      });
    return () => {
      ctrl.abort();
      setContrastLoading(false);
    };
  }, [
    isStreaming,
    isTracing,
    activeTab,
    selectedIdx,
    effectiveContrastAltId,
    contrastKey,
    isDemoMode,
    traceId,
    tokens,
    nextPrediction,
    nLayers,
  ]);

  // Load attention weights when Attention tab is open
  useEffect(() => {
    if (isStreaming || isTracing || activeTab !== "attention" || selectedIdx == null || selectedIdx <= 0 || tokens.length === 0) {
      setAttention(null);
      setAttentionLoading(false);
      return;
    }
    const clampedLayer = Math.max(0, Math.min(nLayers - 1, attentionLayer));
    if (isDemoMode) {
      setAttention(buildDemoAttention(tokens, selectedIdx, clampedLayer));
      return;
    }
    if (!traceId || traceId === PAD_DEMO_TRACE_ID) {
      setAttention(null);
      setAttentionLoading(false);
      return;
    }
    const ctrl = new AbortController();
    setAttentionLoading(true);
    fetchPadAttention(selectedIdx, { traceId, layer: clampedLayer }, ctrl.signal)
      .then((res) => {
        if (ctrl.signal.aborted) return;
        setAttention(res);
        setAttentionLoading(false);
      })
      .catch((err) => {
        if ((err as Error)?.name === "AbortError" || ctrl.signal.aborted) return;
        setAttentionLoading(false);
      });
    return () => {
      ctrl.abort();
      setAttentionLoading(false);
    };
  }, [isStreaming, isTracing, activeTab, selectedIdx, attentionLayer, nLayers, isDemoMode, traceId, tokens]);

  const makeBranchRecord = useCallback(
    (id: string, label: string, forkIdx: number | null): BranchRecord => ({
      id,
      parentId: activeBranchId,
      label,
      forkIdx,
      createdAt: Date.now(),
      chat,
      system,
      thinking,
      prompt,
      tokens,
      nextPrediction,
      promptLen,
      selectedIdx,
      logitBias,
      pushes,
      traceId,
      isDemoMode,
      nLayers,
    }),
    [
      activeBranchId,
      chat,
      system,
      thinking,
      prompt,
      tokens,
      nextPrediction,
      promptLen,
      selectedIdx,
      logitBias,
      pushes,
      traceId,
      isDemoMode,
      nLayers,
    ],
  );

  const restoreBranchRecord = useCallback((rec: BranchRecord) => {
    setChat(rec.chat);
    setSystem(rec.system);
    setThinking(rec.thinking);
    setPrompt(rec.prompt);
    setTokens(rec.tokens);
    setNextPrediction(rec.nextPrediction);
    setPromptLen(rec.promptLen);
    setSelectedIdx(rec.selectedIdx);
    setLogitBias(rec.logitBias);
    setPushes(rec.pushes);
    setTraceId(rec.traceId);
    setIsDemoMode(rec.isDemoMode);
    setNLayers(rec.nLayers);
    setAttentionLayer(Math.max(0, rec.nLayers - 1));
    setActiveBranchId(rec.id);
    setInspectionCache({});
    setContrastCache({});
    setSpotlight(null);
  }, []);

  const pushUndo = useCallback(
    (label: string) => {
      const snap = makeBranchRecord(activeBranchId, label, null);
      setUndoStack((prev) => [...prev.slice(-24), snap]);
      setRedoStack([]);
    },
    [makeBranchRecord, activeBranchId],
  );

  const handleUndo = useCallback(() => {
    if (undoStack.length === 0 || isStreaming) return;
    const prev = undoStack[undoStack.length - 1];
    const current = makeBranchRecord(activeBranchId, "redo", null);
    setUndoStack((s) => s.slice(0, -1));
    setRedoStack((r) => [...r, current]);
    restoreBranchRecord(prev);
  }, [undoStack, isStreaming, makeBranchRecord, activeBranchId, restoreBranchRecord]);

  const handleRedo = useCallback(() => {
    if (redoStack.length === 0 || isStreaming) return;
    const next = redoStack[redoStack.length - 1];
    const current = makeBranchRecord(activeBranchId, "undo", null);
    setRedoStack((r) => r.slice(0, -1));
    setUndoStack((s) => [...s, current]);
    restoreBranchRecord(next);
  }, [redoStack, isStreaming, makeBranchRecord, activeBranchId, restoreBranchRecord]);

  const handleSelectBranch = useCallback(
    (id: string) => {
      if (isStreaming || id === activeBranchId) return;
      const target = branches.find((b) => b.id === id);
      if (!target) return;
      pushUndo(`switch to ${target.label}`);
      restoreBranchRecord(target);
      setStatusMessage(`Switched to branch: ${target.label}.`);
    },
    [isStreaming, activeBranchId, branches, pushUndo, restoreBranchRecord],
  );

  // Global keyboard shortcuts: Ctrl+Z / Ctrl+Shift+Z and ← / → stepping
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inInput =
        target != null &&
        (target.tagName === "TEXTAREA" ||
          target.tagName === "INPUT" ||
          target.tagName === "SELECT" ||
          target.isContentEditable);

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !inInput) {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
        return;
      }

      if (!inInput && target?.getAttribute("role") !== "tab" && selectedIdx != null) {
        if (e.key === "ArrowLeft") {
          for (let i = selectedIdx - 1; i >= 1; i--) {
            if (!tokens[i]?.is_template) {
              e.preventDefault();
              setSelectedIdx(i);
              return;
            }
          }
        } else if (e.key === "ArrowRight") {
          for (let i = selectedIdx + 1; i < tokens.length; i++) {
            if (!tokens[i]?.is_template) {
              e.preventDefault();
              setSelectedIdx(i);
              return;
            }
          }
          if (nextPrediction && selectedIdx < tokens.length) {
            e.preventDefault();
            setSelectedIdx(tokens.length);
          }
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [handleUndo, handleRedo, selectedIdx, tokens, nextPrediction]);

  const registerBranch = useCallback((rec: BranchRecord) => {
    setBranches((prev) => {
      const exists = prev.findIndex((b) => b.id === rec.id);
      if (exists >= 0) {
        const next = [...prev];
        next[exists] = rec;
        return next;
      }
      return [...prev.slice(-7), rec];
    });
    setActiveBranchId(rec.id);
  }, []);

  const runLiveTrace = useCallback(
    async (
      tokenIds: number[],
      pLen: number,
      branchId: string,
      branchLabel: string,
      forkIdx: number | null,
      signal?: AbortSignal,
      statusPrefix = "",
    ) => {
      setIsTracing(true);
      setTraceId(null);
      setStatusMessage(`${statusPrefix}Tracing target-aligned J-space and GeGLU neurons…`);
      try {
        const res = await postPadTrace(
          {
            token_ids: tokenIds,
            prompt_len: pLen,
            truncate_tail: true,
            pushes,
          },
          signal,
        );
        setTraceId(res.trace_id);
        setNLayers(res.n_layers);
        setPromptLen(res.prompt_len);
        setAttentionLayer((prev) => Math.min(prev, Math.max(0, res.n_layers - 1)));
        setTokens(res.tokens);
        setNextPrediction(res.next_prediction);
        setInspectionCache({});
        setContrastCache({});

        const lastNonTemplate =
          [...res.tokens].reverse().find((t) => !t.is_template)?.idx ??
          Math.max(0, res.tokens.length - 1);
        const adjustedFork =
          forkIdx != null && res.traced_offset > 0 ? forkIdx - res.traced_offset : forkIdx;
        const pickIdx =
          adjustedFork != null && adjustedFork >= 0 && adjustedFork < res.tokens.length
            ? adjustedFork
            : lastNonTemplate;
        setSelectedIdx(pickIdx);

        registerBranch({
          id: branchId,
          parentId: activeBranchId,
          label: branchLabel,
          forkIdx: adjustedFork != null && adjustedFork >= 0 ? adjustedFork : null,
          createdAt: Date.now(),
          chat,
          system,
          thinking,
          prompt,
          tokens: res.tokens,
          nextPrediction: res.next_prediction,
          promptLen: res.prompt_len,
          selectedIdx: pickIdx,
          logitBias,
          pushes,
          traceId: res.trace_id,
          isDemoMode: false,
          nLayers: res.n_layers,
        });

        if (res.truncated) {
          setStatusMessage(
            `${statusPrefix}Long sequence (${tokenIds.length} tokens) tail-traced at 512 tokens (showing tokens #${res.traced_offset + 1}–${res.traced_offset + res.n_tokens}) across ${res.n_layers} layers in ${Math.round(res.elapsed_ms)} ms.`,
          );
        } else {
          setStatusMessage(
            `${statusPrefix}Traced ${res.n_tokens} tokens across ${res.n_layers} layers in ${Math.round(res.elapsed_ms)} ms.`,
          );
        }
      } catch (err) {
        if ((err as Error)?.name === "AbortError") return;
        setStatusMessage(err instanceof Error ? err.message : "Trace failed.");
      } finally {
        setIsTracing(false);
      }
    },
    [pushes, registerBranch, activeBranchId, chat, system, thinking, prompt, logitBias],
  );

  const runGeneration = useCallback(
    async (opts: {
      maxTokens?: number;
      unbounded?: boolean;
      prefixTokenIds?: number[] | null;
      prefixTokens?: PadToken[];
      pLen?: number;
      branchLabel?: string;
      forkIdx?: number | null;
      forceDemo?: boolean;
    }) => {
      const effectiveUnbounded =
        opts.unbounded ?? (opts.maxTokens != null ? false : sampling.unbounded);

      // Offline demo path (or Continue while viewing the demo manuscript)
      if (!liveReady || opts.forceDemo) {
        const rawBase = opts.prefixTokens ?? tokens;
        const baseTokens =
          rawBase.length > 0 && rawBase[rawBase.length - 1]?.is_stop
            ? rawBase.slice(0, -1)
            : rawBase;

        // Instant single-token step for Step +1
        if (opts.maxTokens === 1) {
          pushUndo("demo step");
          setIsDemoMode(true);
          const nextCand = nextPrediction?.top_k?.[0] ?? { id: 8101, str: " She", prob: 0.46, logit: 15.62 };
          const branched = branchDemoTokens(baseTokens, baseTokens.length, nextCand, true);
          const nextPred = buildDemoNextPrediction(branched);
          const brId = `br-${Date.now()}`;
          const brLabel = opts.branchLabel ?? `+ “${bare(nextCand.str)}”`;
          setTokens(branched);
          setNextPrediction(nextPred);
          setSelectedIdx(branched.length - 1);
          setInspectionCache({});
          setContrastCache({});
          registerBranch({
            id: brId,
            parentId: activeBranchId,
            label: brLabel,
            forkIdx: baseTokens.length,
            createdAt: Date.now(),
            chat,
            system,
            thinking,
            prompt,
            tokens: branched,
            nextPrediction: nextPred,
            promptLen: opts.pLen ?? promptLen,
            selectedIdx: branched.length - 1,
            logitBias,
            pushes,
            traceId: PAD_DEMO_TRACE_ID,
            isDemoMode: true,
            nLayers,
          });
          setStatusMessage("Simulated demo step (connect server for live Gemma-4 generation).");
          return;
        }

        // Smooth multi-sentence demo streaming for Continue or Generate (capped or Free run)
        stopModeRef.current = "discard";
        genAbortRef.current?.abort();
        const ctrl = new AbortController();
        genAbortRef.current = ctrl;
        stopModeRef.current = "none";

        pushUndo(opts.branchLabel ?? (effectiveUnbounded ? "demo free run" : "demo continue"));
        setIsDemoMode(true);
        setIsStreaming(true);
        setStreamedCount(0);
        setNextPrediction(null);
        setInspectionCache({});
        setContrastCache({});
        setSpotlight(null);
        setStatusMessage("Writing… 0 tokens — click Stop anytime");

        const planned = buildDemoContinuationTokens(
          baseTokens,
          effectiveUnbounded ? "unbounded" : (opts.maxTokens ?? sampling.max_new_tokens),
        );
        let workingTokens = [...baseTokens];
        let count = 0;

        for (const tok of planned) {
          const ok = await sleepAbortable(34, ctrl.signal);
          if (!ok) break;
          workingTokens = [...workingTokens, tok];
          count += 1;
          setTokens(workingTokens);
          setStreamedCount(count);
          if (!tok.is_template && !tok.is_stop) setSelectedIdx(tok.idx);
          setStatusMessage(`Writing… ${count} token${count === 1 ? "" : "s"} — click Stop anytime`);
        }

        setIsStreaming(false);
        const demoStopMode = getStopMode();
        if (demoStopMode === "discard") return;

        const stoppedEarly = demoStopMode === "user_stop";
        const hitStop = Boolean(workingTokens[workingTokens.length - 1]?.is_stop);
        const nextPred = buildDemoNextPrediction(workingTokens);
        const pickIdx =
          [...workingTokens].reverse().find((t) => !t.is_template && !t.is_stop)?.idx ??
          Math.max(0, workingTokens.length - 1);
        setNextPrediction(nextPred);
        setSelectedIdx(pickIdx);
        registerBranch({
          id: `demo-run-${Date.now()}`,
          parentId: activeBranchId,
          label: opts.branchLabel ?? (effectiveUnbounded ? "Demo free run" : "Demo continue"),
          forkIdx: baseTokens.length,
          createdAt: Date.now(),
          chat,
          system,
          thinking,
          prompt,
          tokens: workingTokens,
          nextPrediction: nextPred,
          promptLen: opts.pLen ?? promptLen,
          selectedIdx: pickIdx,
          logitBias,
          pushes,
          traceId: PAD_DEMO_TRACE_ID,
          isDemoMode: true,
          nLayers,
        });
        setStatusMessage(
          stoppedEarly
            ? `Stopped demo continuation after ${count} token${count === 1 ? "" : "s"}.`
            : hitStop
              ? `Demo continuation finished naturally (${count} tokens, reached <turn|>).`
              : `Demo continued ${count} tokens (connect server for live Gemma-4 generation).`,
        );
        return;
      }

      // Live streaming path
      stopModeRef.current = "discard";
      genAbortRef.current?.abort();
      const ctrl = new AbortController();
      genAbortRef.current = ctrl;
      stopModeRef.current = "none";

      pushUndo(opts.branchLabel ?? (effectiveUnbounded ? "free run" : "generate"));
      setIsDemoMode(false);
      setTraceId(null);
      setIsStreaming(true);
      setStreamedCount(0);
      setInspectionCache({});
      setContrastCache({});
      setInspectionError(null);
      setContrastError(null);
      setSpotlight(null);
      setStatusMessage("Writing… 0 tokens — click Stop anytime");

      let workingTokens: PadToken[] = opts.prefixTokens ? [...opts.prefixTokens] : [];
      let workingPromptLen = opts.pLen ?? promptLen;
      let allIds: number[] = opts.prefixTokenIds ? [...opts.prefixTokenIds] : [];
      let generatedCount = 0;

      if (opts.prefixTokens) {
        setTokens(workingTokens);
        setNextPrediction(null);
      }

      const branchId = `live-${Date.now()}`;
      const branchLabel =
        opts.branchLabel ??
        (opts.maxTokens === 1 ? "Step +1" : effectiveUnbounded ? "Free run" : "Live run");

      let streamErrored = false;

      try {
        const effectiveSampling: SamplingSettings =
          opts.maxTokens != null
            ? { ...sampling, max_new_tokens: opts.maxTokens, unbounded: effectiveUnbounded }
            : { ...sampling, unbounded: effectiveUnbounded };

        for await (const ev of streamPadGenerate(
          {
            prompt,
            chat,
            system,
            thinking,
            prefix_token_ids: opts.prefixTokenIds ?? null,
            sampling: effectiveSampling,
            unbounded: effectiveUnbounded,
            logit_bias: logitBias,
            pushes,
          },
          ctrl.signal,
        )) {
          if (ev.type === "meta") {
            if (!opts.prefixTokenIds) {
              workingPromptLen = ev.n_prompt;
              setPromptLen(ev.n_prompt);
              workingTokens = ev.prompt_tokens.map((pt, idx) => ({
                idx,
                id: pt.id,
                str: pt.str,
                role: pt.role ?? (pt.is_template ? "template" : "prompt"),
                is_template: Boolean(pt.is_template),
                in_thought: Boolean(pt.in_thought),
                decision_pos: idx > 0 ? idx - 1 : null,
                prob: null,
                logit: null,
                entropy: null,
                surprisal: null,
                rank: null,
                top_k: [],
              }));
              allIds = [...ev.prompt_token_ids];
              setTokens(workingTokens);
            }
          } else if (ev.type === "token") {
            const idx = workingTokens.length;
            const newTok: PadToken = {
              idx,
              id: ev.id,
              str: ev.str,
              role: ev.role ?? (ev.is_template ? "template" : ev.in_thought ? "thought" : "answer"),
              is_template: Boolean(ev.is_template),
              in_thought: ev.in_thought,
              is_stop: ev.is_stop,
              decision_pos: idx > 0 ? idx - 1 : null,
              prob: ev.prob,
              logit: ev.logit,
              entropy: ev.entropy,
              surprisal: ev.prob > 0 ? Number((-Math.log2(ev.prob)).toFixed(2)) : null,
              rank: Math.max(1, ev.top_k.findIndex((c) => c.id === ev.id) + 1 || 1),
              top_k: ev.top_k,
            };
            workingTokens = [...workingTokens, newTok];
            allIds = [...allIds, ev.id];
            generatedCount += 1;
            setTokens(workingTokens);
            setStreamedCount(generatedCount);
            setStatusMessage(
              `Writing… ${generatedCount} token${generatedCount === 1 ? "" : "s"} — click Stop anytime`,
            );
            if (!newTok.is_template) setSelectedIdx(newTok.idx);
          } else if (ev.type === "done") {
            allIds = ev.all_token_ids?.length ? ev.all_token_ids : allIds;
            setStatusMessage(
              `Generated ${ev.n_generated} tokens (${ev.stop_reason}) in ${Math.round(ev.elapsed_ms)} ms.`,
            );
          } else if (ev.type === "error") {
            throw new Error(ev.detail || "Generation stream error.");
          }
        }
      } catch (err) {
        if ((err as Error)?.name === "AbortError") {
          if (getStopMode() === "user_stop") {
            setStatusMessage(
              `Stopped after ${generatedCount} token${generatedCount === 1 ? "" : "s"}. Tracing what was written…`,
            );
          }
        } else {
          streamErrored = true;
          setStatusMessage(err instanceof Error ? err.message : "Generation failed.");
        }
      } finally {
        setIsStreaming(false);
        const mode = getStopMode();
        if (!streamErrored && allIds.length > 0 && mode !== "discard") {
          const prefixNote =
            mode === "user_stop"
              ? `Stopped after ${generatedCount} token${generatedCount === 1 ? "" : "s"}. `
              : "";
          void runLiveTrace(allIds, workingPromptLen, branchId, branchLabel, opts.forkIdx ?? null, undefined, prefixNote);
        }
      }
    },
    [
      liveReady,
      pushUndo,
      tokens,
      nextPrediction,
      registerBranch,
      activeBranchId,
      chat,
      system,
      thinking,
      prompt,
      promptLen,
      logitBias,
      pushes,
      nLayers,
      sampling,
      runLiveTrace,
    ],
  );

  const handleContinue = useCallback(() => {
    if (isStreaming || isTracing || tokens.length === 0) return;
    const baseTokens =
      tokens.length > 0 && tokens[tokens.length - 1]?.is_stop
        ? tokens.slice(0, -1)
        : tokens;

    if (!liveReady || isDemoMode) {
      void runGeneration({
        prefixTokens: baseTokens,
        pLen: promptLen,
        branchLabel: sampling.unbounded ? "Continue (free run)" : "Continue",
        forceDemo: true,
      });
      return;
    }

    void runGeneration({
      prefixTokenIds: baseTokens.map((t) => t.id),
      prefixTokens: baseTokens,
      pLen: promptLen,
      branchLabel: sampling.unbounded ? "Continue (free run)" : "Continue",
    });
  }, [isStreaming, isTracing, tokens, liveReady, isDemoMode, promptLen, sampling.unbounded, runGeneration]);

  const handleStop = useCallback(() => {
    stopModeRef.current = "user_stop";
    genAbortRef.current?.abort();
  }, []);

  const handleInspectText = useCallback(async () => {
    if (!liveReady) {
      setInspectionCache({});
      setContrastCache({});
      setStatusMessage("Refreshed offline 60-layer demo inspection.");
      return;
    }
    pushUndo("inspect text");
    setIsDemoMode(false);
    setTraceId(null);
    setIsTracing(true);
    setInspectionCache({});
    setContrastCache({});
    setInspectionError(null);
    setContrastError(null);
    setStatusMessage("Tracing prompt text…");
    try {
      const res = await postPadTrace({
        text: prompt,
        chat,
        system,
        thinking,
        truncate_tail: true,
        pushes,
      });
      setTraceId(res.trace_id);
      setNLayers(res.n_layers);
      setPromptLen(res.prompt_len);
      setAttentionLayer(Math.max(0, res.n_layers - 1));
      setTokens(res.tokens);
      setNextPrediction(res.next_prediction);
      const lastNonTpl =
        [...res.tokens].reverse().find((t) => !t.is_template)?.idx ?? Math.max(0, res.tokens.length - 1);
      setSelectedIdx(lastNonTpl);
      setInspectionCache({});
      setContrastCache({});
      setSpotlight(null);
      registerBranch({
        id: `inspect-${Date.now()}`,
        parentId: activeBranchId,
        label: "Inspect text",
        forkIdx: null,
        createdAt: Date.now(),
        chat,
        system,
        thinking,
        prompt,
        tokens: res.tokens,
        nextPrediction: res.next_prediction,
        promptLen: res.prompt_len,
        selectedIdx: lastNonTpl,
        logitBias,
        pushes,
        traceId: res.trace_id,
        isDemoMode: false,
        nLayers: res.n_layers,
      });
      setStatusMessage(
        res.truncated
          ? `Tail-traced trailing ${res.n_tokens} tokens (offset #${res.traced_offset + 1}) across ${res.n_layers} layers in ${Math.round(res.elapsed_ms)} ms.`
          : `Traced ${res.n_tokens} tokens across ${res.n_layers} layers in ${Math.round(res.elapsed_ms)} ms.`,
      );
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "Trace failed.");
    } finally {
      setIsTracing(false);
    }
  }, [liveReady, pushUndo, prompt, chat, system, thinking, pushes, registerBranch, activeBranchId, logitBias]);

  const handleBranchAlt = useCallback(
    (targetIdx: number, alt: TopCandidate, stepOnly = false) => {
      if (isStreaming) return;
      const label = stepOnly ? `+ “${bare(alt.str)}”` : `“${bare(alt.str)}”`;

      if (isDemoMode || !liveReady) {
        pushUndo(`branch ${label}`);
        setIsDemoMode(true);
        const branched = branchDemoTokens(tokens, targetIdx, alt, stepOnly);
        const nextPred = buildDemoNextPrediction(branched);
        setTokens(branched);
        setNextPrediction(nextPred);
        setSelectedIdx(targetIdx);
        setInspectionCache({});
        setContrastCache({});
        setSpotlight(null);
        registerBranch({
          id: `demo-br-${Date.now()}`,
          parentId: activeBranchId,
          label,
          forkIdx: targetIdx,
          createdAt: Date.now(),
          chat,
          system,
          thinking,
          prompt,
          tokens: branched,
          nextPrediction: nextPred,
          promptLen,
          selectedIdx: targetIdx,
          logitBias,
          pushes,
          traceId: PAD_DEMO_TRACE_ID,
          isDemoMode: true,
          nLayers,
        });
        setStatusMessage(
          stepOnly
            ? `Appended “${bare(alt.str)}” at word #${targetIdx + 1} (demo mode).`
            : `Branched at word #${targetIdx + 1} → “${bare(alt.str)}” (demo mode).`,
        );
        return;
      }

      const prefix = tokens.slice(0, targetIdx);
      const prev = prefix[prefix.length - 1];
      const branchedTok: PadToken = {
        idx: targetIdx,
        id: alt.id,
        str: alt.str,
        role: prev?.in_thought ? "thought" : "answer",
        is_template: false,
        in_thought: Boolean(prev?.in_thought),
        decision_pos: targetIdx > 0 ? targetIdx - 1 : null,
        prob: alt.prob,
        logit: alt.logit,
        entropy: tokens[targetIdx]?.entropy ?? nextPrediction?.entropy ?? null,
        surprisal: alt.prob > 0 ? Number((-Math.log2(alt.prob)).toFixed(2)) : null,
        rank: 1,
        top_k: tokens[targetIdx]?.top_k ?? [alt],
      };
      const prefixTokens = [...prefix, branchedTok];
      const prefixIds = prefixTokens.map((t) => t.id);

      if (stepOnly) {
        pushUndo(`append ${label}`);
        setTraceId(null);
        setInspectionCache({});
        setContrastCache({});
        setInspectionError(null);
        setContrastError(null);
        setTokens(prefixTokens);
        setNextPrediction(null);
        setSelectedIdx(targetIdx);
        void runLiveTrace(prefixIds, promptLen, `step-${Date.now()}`, label, targetIdx);
        return;
      }

      void runGeneration({
        prefixTokenIds: prefixIds,
        prefixTokens,
        pLen: promptLen,
        branchLabel: label,
        forkIdx: targetIdx,
      });
    },
    [
      isStreaming,
      isDemoMode,
      liveReady,
      pushUndo,
      tokens,
      nextPrediction,
      registerBranch,
      activeBranchId,
      chat,
      system,
      thinking,
      prompt,
      promptLen,
      logitBias,
      pushes,
      nLayers,
      runLiveTrace,
      runGeneration,
    ],
  );

  const handleCompareWhyNot = useCallback((tokenIdx: number, altId: number) => {
    setSelectedIdx(tokenIdx);
    setContrastAltId(altId);
    setActiveTab("contrast");
  }, []);

  const handleSpotlightNeuron = useCallback(
    async (layer: number, n: number, name?: string | null) => {
      if (isStreaming || isTracing) return;
      setOverlay("neuron_spotlight");
      if (isDemoMode) {
        setSpotlight(buildDemoNeuronTrace(tokens, layer, n, name));
        return;
      }
      if (!traceId || traceId === PAD_DEMO_TRACE_ID) return;
      try {
        const res = await fetchPadNeuronTrace(traceId, layer, n);
        setSpotlight(res);
      } catch (err) {
        setStatusMessage(err instanceof Error ? err.message : "Neuron trace failed.");
      }
    },
    [isStreaming, isTracing, isDemoMode, traceId, tokens],
  );

  const handleResetDemo = useCallback(() => {
    stopModeRef.current = "discard";
    genAbortRef.current?.abort();
    pushUndo("reset demo");
    const fresh = makeInitialDemo();
    setIsDemoMode(true);
    setChat(true);
    setThinking(true);
    setSystem(PAD_DEMO_SYSTEM);
    setPrompt(PAD_DEMO_PROMPT);
    setTokens(fresh.tokens);
    setNextPrediction(fresh.nextPrediction);
    setPromptLen(PAD_DEMO_PROMPT_LEN);
    setNLayers(PAD_DEMO_N_LAYERS);
    setTraceId(PAD_DEMO_TRACE_ID);
    setSelectedIdx(PAD_DEMO_DEFAULT_IDX);
    setInspectionCache({});
    setContrastCache({});
    setSpotlight(null);
    setAttentionLayer(PAD_DEMO_N_LAYERS - 1);
    setBranches([fresh.rootBranch]);
    setActiveBranchId("root");
    setStatusMessage("Reset to Pride & Prejudice 60-layer Thinking Microscope demo.");
  }, [pushUndo]);

  const handleExportJson = useCallback(() => {
    const payload: PadExport = {
      version: 2,
      exported_at: new Date().toISOString(),
      chat,
      system,
      thinking,
      prompt,
      sampling,
      logitBias,
      pushes,
      tokens,
      nextPrediction,
      promptLen,
      nLayers,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `theodolite-mind-pad-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }, [chat, system, thinking, prompt, sampling, logitBias, pushes, tokens, nextPrediction, promptLen, nLayers]);

  const handleImportJson = useCallback(
    async (file: File) => {
      try {
        const txt = await file.text();
        const data = JSON.parse(txt) as Partial<PadExport>;
        if (!Array.isArray(data.tokens)) throw new Error("Invalid Mind Pad JSON (missing tokens).");
        pushUndo("import JSON");
        setChat(Boolean(data.chat ?? true));
        setSystem(typeof data.system === "string" ? data.system : "");
        setThinking(Boolean(data.thinking ?? false));
        setPrompt(typeof data.prompt === "string" ? data.prompt : "");
        if (data.sampling) setSampling({ ...DEFAULT_SAMPLING, ...data.sampling });
        if (data.logitBias) setLogitBias(data.logitBias);
        if (Array.isArray(data.pushes)) setPushes(data.pushes);
        setTokens(data.tokens);
        setNextPrediction(data.nextPrediction ?? null);
        setPromptLen(typeof data.promptLen === "number" ? data.promptLen : 0);
        setNLayers(typeof data.nLayers === "number" ? data.nLayers : PAD_DEMO_N_LAYERS);
        setSelectedIdx(data.tokens.length > 0 ? data.tokens.length - 1 : null);
        setTraceId(null);
        setIsDemoMode(true);
        setInspectionCache({});
        setContrastCache({});
        setStatusMessage(`Imported ${data.tokens.length} tokens from ${file.name}.`);
      } catch (err) {
        setStatusMessage(err instanceof Error ? err.message : "Could not import JSON file.");
      }
    },
    [pushUndo],
  );

  const handleRequestPeekInspection = useCallback(
    (tokenIdx: number) => {
      if (isStreaming || isTracing) return;
      if (inspectionCacheRef.current[tokenIdx]) return;
      if (isDemoMode) {
        setInspectionCache((prev) => ({
          ...prev,
          [tokenIdx]: buildDemoInspection(tokens, nextPrediction, tokenIdx, rankBy, nLayers),
        }));
        return;
      }
      if (!traceId || traceId === PAD_DEMO_TRACE_ID) return;
      const key = `${traceId}:${tokenIdx}:${rankBy}`;
      if (peekInFlightRef.current.has(key)) return;
      peekInFlightRef.current.add(key);
      fetchPadToken(tokenIdx, { traceId, topNeurons: 24, rankBy })
        .then((insp) => {
          setInspectionCache((prev) => (prev[tokenIdx] ? prev : { ...prev, [tokenIdx]: insp }));
        })
        .catch(() => {
          // ignore transient hover peek errors
        })
        .finally(() => {
          peekInFlightRef.current.delete(key);
        });
    },
    [isStreaming, isTracing, isDemoMode, traceId, tokens, nextPrediction, rankBy, nLayers],
  );

  const activeContrast = contrastKey ? contrastCache[contrastKey] ?? null : null;

  return (
    <Page route={route} folio="folio ix · mind pad">
      {/* Editorial Hero */}
      <section aria-labelledby="pad-title" className="pad-hero">
        <div className="row-between" style={{ gap: 16, flexWrap: "wrap", alignItems: "flex-start" }}>
          <div style={{ flex: "1 1 560px", minWidth: 0 }}>
            <p className="h-sec">ix · thinking microscope · mikupad-style j-space &amp; attribution pad</p>
            <h1 id="pad-title" className="h-title" style={{ marginTop: 4 }}>
              The Mind Pad
            </h1>
            <p className="lede" style={{ marginTop: 6, color: "var(--muted)", fontSize: 19.5 }}>
              Hover any word to peek at competing odds and branch instantly; click any word—or the{" "}
              <strong style={{ color: "var(--ink)" }}>+ next ?</strong> ghost token—to dissect its concept phases,{" "}
              <strong style={{ color: "var(--ink)" }}>Why A over B?</strong> logit attribution, active neurons, and
              attention. Toggle <strong style={{ color: "var(--ink)" }}>Free run (until stop)</strong> or click{" "}
              <strong style={{ color: "var(--ink)" }}>Continue</strong> to let the model write for as long as it wants.
            </p>
          </div>

          <div className="pad-mode-badge" role="status" aria-live="polite">
            {isDemoMode ? (
              <span className="pad-badge-demo">
                60-layer demo mode
                {liveReady
                  ? ` · live server ready (${status?.stand_in ? "CPU stand-in" : status?.model_id}, ${status?.n_layers}L)`
                  : " · connect server for live runs"}
              </span>
            ) : (
              <span className="pad-badge-live">
                Live · {status?.stand_in ? "CPU stand-in" : status?.model_id ?? "Gemma-4"} · {nLayers} layers
                {status?.active_vault_edits ? ` · ${status.active_vault_edits} vault edits` : ""}
              </span>
            )}
          </div>
        </div>

        <Rubric style={{ marginTop: 8 }}>
          Target-token aligned: clicking “forces” explains why “forces” won right after “letter”—matching the quick-peek
          popover and the right microscope identically. Use ← / → to step words or Ctrl+Z to undo a branch.
        </Rubric>
      </section>

      <ControlsBar
        chat={chat}
        onChatChange={setChat}
        thinking={thinking}
        onThinkingChange={setThinking}
        system={system}
        onSystemChange={setSystem}
        showSystem={showSystem}
        onToggleSystem={() => setShowSystem((v) => !v)}
        isStreaming={isStreaming}
        isTracing={isTracing}
        canContinue={tokens.length > 0}
        onGenerate={() => void runGeneration({})}
        onContinue={handleContinue}
        onStepOne={() => {
          const hasLiveTokens = tokens.length > 0 && !isDemoMode;
          if (hasLiveTokens) {
            const base =
              tokens[tokens.length - 1]?.is_stop ? tokens.slice(0, -1) : tokens;
            void runGeneration({
              maxTokens: 1,
              unbounded: false,
              prefixTokenIds: base.map((t) => t.id),
              prefixTokens: base,
              pLen: promptLen,
              branchLabel: "Step +1",
            });
          } else {
            void runGeneration({ maxTokens: 1, unbounded: false, branchLabel: "Step +1" });
          }
        }}
        onStop={handleStop}
        onInspectText={() => void handleInspectText()}
        onResetDemo={handleResetDemo}
        canUndo={undoStack.length > 0}
        canRedo={redoStack.length > 0}
        undoCount={undoStack.length}
        redoCount={redoStack.length}
        onUndo={handleUndo}
        onRedo={handleRedo}
        onExportJson={handleExportJson}
        onImportJson={(f) => void handleImportJson(f)}
        sampling={sampling}
        onSamplingChange={(patch) => setSampling((s) => ({ ...s, ...patch }))}
        logitBias={logitBias}
        biasLabels={biasLabels}
        onSetBias={(tid, val, label) => {
          setLogitBias((prev) => {
            const next = { ...prev };
            if (val === 0) delete next[tid];
            else next[tid] = Math.max(-20, Math.min(20, val));
            return next;
          });
          if (label) setBiasLabels((prev) => ({ ...prev, [tid]: label }));
        }}
        onClearBiases={() => setLogitBias({})}
        pushes={pushes}
        onAddPush={(p) => setPushes((prev) => [...prev, p])}
        onRemovePush={(idx) => setPushes((prev) => prev.filter((_, i) => i !== idx))}
        onClearPushes={() => setPushes([])}
        nLayers={nLayers}
        overlay={overlay}
        onOverlayChange={setOverlay}
        spotlight={spotlight}
        onClearSpotlight={() => {
          setSpotlight(null);
          setOverlay("confidence");
        }}
      />

      {statusMessage ? (
        <p className="status-line" role="status" aria-live="polite" style={{ margin: "8px 0 0" }}>
          {statusMessage}
        </p>
      ) : null}

      <div className="pad-split">
        <ManuscriptCanvas
          chat={chat}
          prompt={prompt}
          onPromptChange={setPrompt}
          tokens={tokens}
          nextPrediction={nextPrediction}
          selectedIdx={selectedIdx}
          onSelectIdx={(idx) => {
            setSelectedIdx(idx);
            setContrastAltId(null);
          }}
          onBranchAlt={handleBranchAlt}
          onCompareWhyNot={handleCompareWhyNot}
          overlay={overlay}
          nLayers={nLayers}
          spotlight={spotlight}
          attentionHighlightPos={attentionHighlightPos}
          attentionWeights={activeTab === "attention" && attention ? attention.mean_weights : null}
          isStreaming={isStreaming}
          streamedCount={streamedCount}
          inspectionCache={inspectionCache}
          onRequestPeekInspection={handleRequestPeekInspection}
          branches={branches}
          activeBranchId={activeBranchId}
          onSelectBranch={handleSelectBranch}
        />

        <ThinkingMicroscope
          tokens={tokens}
          nextPrediction={nextPrediction}
          selectedIdx={selectedIdx}
          onSelectIdx={(idx) => {
            setSelectedIdx(idx);
            setContrastAltId(null);
          }}
          inspection={selectedInspection}
          inspectionLoading={inspectionLoading}
          inspectionError={inspectionError}
          nLayers={nLayers}
          activeTab={activeTab}
          onTabChange={setActiveTab}
          onBranchAlt={handleBranchAlt}
          logitBias={logitBias}
          onBumpBias={(tid, delta, label) => {
            setLogitBias((prev) => {
              const cur = prev[tid] ?? 0;
              const nextVal = Math.max(-20, Math.min(20, cur + delta));
              const next = { ...prev };
              if (nextVal === 0) delete next[tid];
              else next[tid] = nextVal;
              return next;
            });
            setBiasLabels((prev) => ({ ...prev, [tid]: label }));
          }}
          rankBy={rankBy}
          onRankByChange={handleRankByChange}
          onSpotlightNeuron={(layer, n, name) => void handleSpotlightNeuron(layer, n, name)}
          onPushNeuron={(layer, n, dose) => {
            setPushes((prev) => [...prev, { layer, neuron: n, mode: "add", dose }]);
            setStatusMessage(
              `Queued ${dose > 0 ? `+${dose}` : dose} push on L${layer + 1} N${n} for the next generation.`,
            );
          }}
          contrastAltId={effectiveContrastAltId}
          onSelectContrastAltId={setContrastAltId}
          contrast={activeContrast}
          contrastLoading={contrastLoading}
          contrastError={contrastError}
          attentionLayer={attentionLayer}
          onAttentionLayerChange={setAttentionLayer}
          attention={attention}
          attentionLoading={attentionLoading}
          onAttentionHoverPos={setAttentionHighlightPos}
        />
      </div>
    </Page>
  );
};
