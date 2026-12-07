import React, { useEffect, useId, useMemo, useRef, useState } from "react";
import { bare, pct } from "../../lib/words";
import { padOverlayVisual } from "./overlays";
import type {
  BranchRecord,
  NeuronTraceResult,
  NextPrediction,
  PadOverlayMode,
  PadToken,
  PadTokenInspection,
  TopCandidate,
} from "./types";

interface ManuscriptCanvasProps {
  chat: boolean;
  prompt: string;
  onPromptChange: (v: string) => void;
  tokens: PadToken[];
  nextPrediction: NextPrediction | null;
  selectedIdx: number | null; // 0..T-1 for existing tokens, T for "+ next ?" ghost token
  onSelectIdx: (idx: number) => void;
  onBranchAlt: (targetIdx: number, alt: TopCandidate, stepOnly?: boolean) => void;
  onCompareWhyNot: (tokenIdx: number, altId: number) => void;
  overlay: PadOverlayMode;
  nLayers: number;
  spotlight: NeuronTraceResult | null;
  attentionHighlightPos: number | null;
  attentionWeights: number[] | null;
  isStreaming: boolean;
  streamedCount: number;
  inspectionCache: Record<number, PadTokenInspection>;
  onRequestPeekInspection: (tokenIdx: number) => void;
  branches: BranchRecord[];
  activeBranchId: string;
  onSelectBranch: (id: string) => void;
}

type CanvasChunk =
  | { kind: "template"; id: string; items: PadToken[] }
  | { kind: "prompt"; id: string; items: PadToken[] }
  | { kind: "thought"; id: string; items: PadToken[] }
  | { kind: "answer"; id: string; items: PadToken[] };

function groupChunks(tokens: PadToken[]): CanvasChunk[] {
  const chunks: CanvasChunk[] = [];
  for (const tok of tokens) {
    const kind: CanvasChunk["kind"] = tok.is_template
      ? "template"
      : tok.in_thought || tok.role === "thought"
        ? "thought"
        : tok.role === "prompt"
          ? "prompt"
          : "answer";
    const last = chunks[chunks.length - 1];
    if (last && last.kind === kind) {
      last.items.push(tok);
    } else {
      chunks.push({ kind, id: `${kind}-${tok.idx}`, items: [tok] });
    }
  }
  return chunks;
}

const spBare = (s: string | null | undefined) => bare(s?.replace(/\u2581/g, " "));

/**
 * Splits a token string into leading whitespace (rendered outside the interactive highlight so
 * prose spacing stays natural) and visible glyph face (with ZERO horizontal padding so multi-piece
 * BPE words like "Pre"+"judice" or "Eliz"+"abeth" sit seamlessly flush without mid-word gaps).
 */
function splitTokenFace(tok: PadToken): {
  leadSpace: string;
  face: string;
  endsNewline: boolean;
  isContinuationPiece: boolean;
} {
  if (tok.is_stop) {
    return {
      leadSpace: " ",
      face: tok.str || "<turn|>",
      endsNewline: false,
      isContinuationPiece: false,
    };
  }
  const raw = tok.str;
  const endsNewline = raw.endsWith("\n");
  const hasLeadSpace = /^[ \t\u2581]/.test(raw);
  const leadSpace = hasLeadSpace ? " " : "";
  const stripped = raw
    .replace(/^[ \t\u2581]+/, "")
    .replace(/\u2581/g, " ")
    .replace(/\n+$/, "");
  if (!stripped) {
    return {
      leadSpace: endsNewline ? "" : " ",
      face: endsNewline ? "↵" : "␣",
      endsNewline,
      isContinuationPiece: false,
    };
  }
  const isContinuationPiece =
    !hasLeadSpace &&
    !tok.is_template &&
    /^[\p{L}\p{N}]/u.test(stripped);

  return {
    leadSpace,
    face: stripped.replace(/\n/g, "↵\n"),
    endsNewline,
    isContinuationPiece,
  };
}

export const ManuscriptCanvas: React.FC<ManuscriptCanvasProps> = ({
  chat,
  prompt,
  onPromptChange,
  tokens,
  nextPrediction,
  selectedIdx,
  onSelectIdx,
  onBranchAlt,
  onCompareWhyNot,
  overlay,
  nLayers,
  spotlight,
  attentionHighlightPos,
  attentionWeights,
  isStreaming,
  streamedCount,
  inspectionCache,
  onRequestPeekInspection,
  branches,
  activeBranchId,
  onSelectBranch,
}) => {
  const popoverId = useId();
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const closeTimerRef = useRef<number | null>(null);

  const [peekIdx, setPeekIdx] = useState<number | null>(null);
  const [promptCollapsed, setPromptCollapsed] = useState(false);
  const [showSubwordCuts, setShowSubwordCuts] = useState(false);
  const [expandedTemplates, setExpandedTemplates] = useState<Record<string, boolean>>({});
  const [collapsedThoughts, setCollapsedThoughts] = useState<Record<string, boolean>>({});

  const clearCloseTimer = () => {
    if (closeTimerRef.current != null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  };

  const closePopoverNow = () => {
    clearCloseTimer();
    const el = popoverRef.current as (HTMLDivElement & { hidePopover?: () => void }) | null;
    if (el && typeof el.hidePopover === "function") {
      try {
        if (el.matches(":popover-open")) el.hidePopover();
      } catch {
        // ignore
      }
    }
    setPeekIdx(null);
  };

  const openPeek = (tokenIdx: number) => {
    clearCloseTimer();
    setPeekIdx(tokenIdx);
    onRequestPeekInspection(tokenIdx);
    const el = popoverRef.current as (HTMLDivElement & { showPopover?: () => void }) | null;
    if (el && typeof el.showPopover === "function") {
      try {
        if (!el.matches(":popover-open")) el.showPopover();
      } catch {
        // ignore
      }
    }
  };

  const scheduleClosePeek = () => {
    clearCloseTimer();
    closeTimerRef.current = window.setTimeout(() => {
      closePopoverNow();
    }, 220);
  };

  useEffect(() => () => clearCloseTimer(), []);

  const chunks = useMemo(() => groupChunks(tokens), [tokens]);
  const visibleTokenCount = useMemo(
    () => tokens.filter((t) => !t.is_template).length,
    [tokens],
  );

  // Target-token aligned Quick-Peek lookup: peekIdx === tokens.length means "+ next ?" ghost token
  const isPeekNext = peekIdx != null && peekIdx === tokens.length;
  const peekTok = peekIdx != null && !isPeekNext ? tokens[peekIdx] ?? null : null;
  const peekPrevTok = peekIdx != null && peekIdx > 0 ? tokens[peekIdx - 1] ?? null : null;
  const peekInsp = peekIdx != null ? inspectionCache[peekIdx] ?? null : null;

  const peekAlts: TopCandidate[] = useMemo(() => {
    if (peekInsp?.top_k?.length) return peekInsp.top_k;
    if (isPeekNext && nextPrediction?.top_k?.length) return nextPrediction.top_k;
    if (peekTok?.top_k?.length) return peekTok.top_k;
    return [];
  }, [peekInsp, isPeekNext, nextPrediction, peekTok]);

  const peekProb = isPeekNext
    ? (peekAlts[0]?.prob ?? null)
    : (peekInsp?.chosen_token?.prob ?? peekTok?.prob ?? null);
  const peekEntropy = isPeekNext
    ? (peekInsp?.entropy ?? nextPrediction?.entropy ?? null)
    : (peekInsp?.entropy ?? peekTok?.entropy ?? null);
  const peekTopNeuron = isPeekNext
    ? (nextPrediction?.top_neuron ?? null)
    : (peekTok?.top_neuron ?? null);

  // 3-station J-space glimpse from inspection phases/layers, or instant trace j_glimpse
  const jGlimpse = useMemo(() => {
    if (peekInsp) {
      if (peekInsp.phases.length >= 2) {
        return peekInsp.phases.slice(-3).map((ph) => ({
          tag: `L${ph.start_layer}–${ph.end_layer}`,
          word: ph.top_word,
        }));
      }
      if (peekInsp.layers.length > 0) {
        const L = peekInsp.layers.length;
        const pts = Array.from(
          new Set([Math.max(0, Math.round(L * 0.35) - 1), Math.max(0, Math.round(L * 0.7) - 1), L - 1]),
        );
        return pts.map((i) => ({
          tag: `L${peekInsp.layers[i].layer_1based}`,
          word: peekInsp.layers[i].jpp_top[0]?.str ?? "",
        }));
      }
    }
    const rawGlimpse = isPeekNext ? nextPrediction?.j_glimpse : peekTok?.j_glimpse;
    if (rawGlimpse && rawGlimpse.length > 0) {
      return rawGlimpse.slice(0, 3).map((g) => ({
        tag: `L${g.layer_1based}`,
        word: g.str,
      }));
    }
    return [];
  }, [peekInsp, isPeekNext, nextPrediction, peekTok]);

  const renderTokenButton = (tok: PadToken, prevInChunk: PadToken | null) => {
    const isSelected = selectedIdx === tok.idx;
    const isAnchored = peekIdx === tok.idx;
    const vis = padOverlayVisual(tok, overlay, nLayers, spotlight);
    const { leadSpace, face, endsNewline, isContinuationPiece } = splitTokenFace(tok);

    const attnW =
      attentionWeights && tok.idx < attentionWeights.length ? attentionWeights[tok.idx] : null;
    const isAttnHovered = attentionHighlightPos === tok.idx;
    const attnStyle: React.CSSProperties =
      attnW != null && attnW > 0.035
        ? {
            boxShadow: `inset 0 -3px 0 rgba(46, 74, 125, ${Math.min(0.9, attnW * 2.4).toFixed(2)})`,
          }
        : {};

    const anchorStyle = isAnchored
      ? ({ anchorName: "--pad-tok-anchor" } as React.CSSProperties)
      : undefined;

    const showCut =
      showSubwordCuts &&
      isContinuationPiece &&
      prevInChunk != null &&
      !prevInChunk.is_template &&
      !prevInChunk.str.endsWith("\n");

    return (
      <React.Fragment key={`${tok.idx}-${tok.id}`}>
        {leadSpace}
        <button
          type="button"
          className={[
            "pad-tok",
            `pad-tok-${tok.role}`,
            isSelected ? "is-selected" : "",
            isAttnHovered ? "is-attn-focus" : "",
            tok.is_stop ? "is-stop" : "",
            tok.is_template ? "is-template-tok" : "",
            showCut ? "is-subword-cut" : "",
          ]
            .filter(Boolean)
            .join(" ")}
          style={{
            background: vis.background,
            borderBottomColor: vis.underlineColor,
            color: vis.color,
            ...attnStyle,
            ...anchorStyle,
          }}
          aria-pressed={isSelected}
          aria-label={`Word ${tok.idx + 1}: ${spBare(tok.str)}${tok.prob != null ? `, ${(tok.prob * 100).toFixed(1)} percent` : ""}`}
          onClick={() => onSelectIdx(tok.idx)}
          onMouseEnter={() => openPeek(tok.idx)}
          onMouseLeave={scheduleClosePeek}
        >
          {face}
        </button>
        {endsNewline ? <br /> : null}
      </React.Fragment>
    );
  };

  const nextTop = nextPrediction?.top_k?.[0] ?? null;
  const isNextSelected = selectedIdx === tokens.length;
  const isNextAnchored = peekIdx === tokens.length;

  return (
    <div className="pad-left-pane">
      {/* Collapsible Prompt Composer */}
      <div className="pad-composer">
        <div className="row-between" style={{ marginBottom: 6 }}>
          <label htmlFor="pad-prompt-input" className="label-sc" style={{ fontSize: 14 }}>
            {chat ? "prompt (chat turn)" : "raw completion text"}
          </label>
          <button
            type="button"
            className="btn-link"
            style={{ minHeight: 28, padding: 0 }}
            onClick={() => setPromptCollapsed((v) => !v)}
          >
            {promptCollapsed ? "expand prompt" : "collapse prompt"}
          </button>
        </div>
        {!promptCollapsed ? (
          <textarea
            id="pad-prompt-input"
            className="pad-textarea"
            rows={3}
            value={prompt}
            onChange={(e) => onPromptChange(e.target.value)}
            placeholder={
              chat
                ? "Ask Gemma-4 anything, then click Generate, Continue, or Step +1…"
                : "Enter raw text to continue or Inspect Text…"
            }
          />
        ) : (
          <p className="muted italic" style={{ margin: 0, fontSize: 16 }}>
            “{prompt.slice(0, 120)}
            {prompt.length > 120 ? "…" : ""}”
          </p>
        )}
      </div>

      {/* Visual Branch History Ribbon */}
      {branches.length > 0 ? (
        <div className="pad-branch-ribbon" role="region" aria-label="Branch history">
          <span className="label-sc" style={{ fontSize: 13 }}>
            branches
          </span>
          <div className="pad-branch-trail">
            {branches.map((br, i) => {
              const active = br.id === activeBranchId;
              return (
                <React.Fragment key={br.id}>
                  {i > 0 ? (
                    <span aria-hidden="true" className="pad-branch-arrow">
                      →
                    </span>
                  ) : null}
                  <button
                    type="button"
                    className={`pad-branch-pill${active ? " is-active" : ""}`}
                    aria-pressed={active}
                    onClick={() => onSelectBranch(br.id)}
                    title={br.forkIdx != null ? `Branched at word #${br.forkIdx + 1}` : "Initial manuscript"}
                  >
                    {br.label}
                  </button>
                </React.Fragment>
              );
            })}
          </div>
        </div>
      ) : null}

      {/* Seamless Manuscript Card */}
      <div className="pad-stream-card" role="region" aria-label="Interactive token manuscript">
        <div className="row-between pad-stream-head">
          <div style={{ display: "flex", alignItems: "baseline", gap: 12, flexWrap: "wrap" }}>
            <span className="h-sec">manuscript</span>
            <span className="num muted" style={{ fontSize: 14 }}>
              {visibleTokenCount} words{tokens.length > visibleTokenCount ? ` (+${tokens.length - visibleTokenCount} template)` : ""}
              {isStreaming ? ` · Writing… ${streamedCount} token${streamedCount === 1 ? "" : "s"} — click Stop anytime` : ""}
            </span>
          </div>

          <label className="pad-subword-toggle">
            <input
              type="checkbox"
              checked={showSubwordCuts}
              onChange={(e) => setShowSubwordCuts(e.target.checked)}
            />
            <span>show subword cuts</span>
          </label>
        </div>

        {tokens.length === 0 ? (
          <p className="muted italic" style={{ padding: "24px 0", margin: 0 }}>
            No words yet. Click <strong>Generate</strong>, <strong>Continue</strong>, <strong>Step +1</strong>, or <strong>Inspect Text</strong> above.
          </p>
        ) : (
          <div className="pad-token-flow">
            {chunks.map((chunk) => {
              if (chunk.kind === "template") {
                const isOpen = Boolean(expandedTemplates[chunk.id]);
                return (
                  <span key={chunk.id} className="pad-template-group">
                    <button
                      type="button"
                      className="pad-template-pill"
                      aria-expanded={isOpen}
                      onClick={() =>
                        setExpandedTemplates((prev) => ({ ...prev, [chunk.id]: !prev[chunk.id] }))
                      }
                      title="Toggle hidden chat-template control tokens"
                    >
                      template ({chunk.items.length}) {isOpen ? "▾" : "▸"}
                    </button>
                    {isOpen ? (
                      <span className="pad-template-expanded">
                        {chunk.items.map((t, i) => renderTokenButton(t, i > 0 ? chunk.items[i - 1] : null))}
                      </span>
                    ) : null}
                  </span>
                );
              }

              if (chunk.kind === "thought") {
                const isCollapsed = Boolean(collapsedThoughts[chunk.id]);
                return (
                  <div key={chunk.id} className="pad-thought-block">
                    <div className="pad-thought-head">
                      <span className="kicker">inner thought · &lt;|channel&gt;thought</span>
                      <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                        <span className="muted num" style={{ fontSize: 13 }}>
                          {chunk.items.length} words
                        </span>
                        <button
                          type="button"
                          className="btn-link"
                          style={{ minHeight: 24, padding: 0, fontSize: 13.5 }}
                          aria-expanded={!isCollapsed}
                          onClick={() =>
                            setCollapsedThoughts((prev) => ({ ...prev, [chunk.id]: !prev[chunk.id] }))
                          }
                        >
                          {isCollapsed ? "expand thought" : "collapse"}
                        </button>
                      </div>
                    </div>
                    {!isCollapsed ? (
                      <div className="pad-thought-body">
                        {chunk.items.map((t, i) => renderTokenButton(t, i > 0 ? chunk.items[i - 1] : null))}
                      </div>
                    ) : (
                      <p className="muted italic" style={{ margin: 0, fontSize: 15.5 }}>
                        {chunk.items
                          .map((t) => t.str.replace(/\u2581/g, " "))
                          .join("")
                          .trim()
                          .slice(0, 90)}
                        …
                      </p>
                    )}
                  </div>
                );
              }

              if (chunk.kind === "prompt") {
                return (
                  <div key={chunk.id} className="pad-prompt-block">
                    <span className="pad-role-badge">prompt</span>
                    <span className="pad-prompt-text">
                      {chunk.items.map((t, i) => renderTokenButton(t, i > 0 ? chunk.items[i - 1] : null))}
                    </span>
                  </div>
                );
              }

              return (
                <span key={chunk.id} className="pad-answer-flow">
                  {chunk.items.map((t, i) => renderTokenButton(t, i > 0 ? chunk.items[i - 1] : null))}
                </span>
              );
            })}

            {/* Interactive "+ next ?" Ghost Token at the end of the manuscript */}
            {nextPrediction && nextTop && !isStreaming ? (
              <>
                {" "}
                <button
                  type="button"
                  className={`pad-ghost-next${isNextSelected ? " is-selected" : ""}`}
                  style={
                    isNextAnchored
                      ? ({ anchorName: "--pad-tok-anchor" } as React.CSSProperties)
                      : undefined
                  }
                  aria-pressed={isNextSelected}
                  aria-label={`Next predicted word: ${spBare(nextTop.str)} (${pct(nextTop.prob)}). Hover to append or click to inspect.`}
                  onClick={() => onSelectIdx(tokens.length)}
                  onMouseEnter={() => openPeek(tokens.length)}
                  onMouseLeave={scheduleClosePeek}
                >
                  <span className="pad-ghost-plus">+ next:</span>{" "}
                  <span>“{spBare(nextTop.str)}”</span>{" "}
                  <span className="num muted">{pct(nextTop.prob)}</span>{" "}
                  <span className="pad-ghost-q">?</span>
                </button>
              </>
            ) : null}
          </div>
        )}
      </div>

      {/* Native Popover API Quick-Peek (CSS Anchor Positioned; plain button group, no role="menu") */}
      <div
        id={popoverId}
        ref={popoverRef}
        popover="auto"
        className="pad-peek-popover"
        onMouseEnter={clearCloseTimer}
        onMouseLeave={scheduleClosePeek}
      >
        {peekIdx != null && (peekTok || isPeekNext) ? (
          <div className="pad-peek-inner">
            <div className="row-between" style={{ gap: 10 }}>
              <div style={{ display: "flex", alignItems: "baseline", gap: 7, minWidth: 0, flexWrap: "wrap" }}>
                <span className="num muted" style={{ fontSize: 13 }}>
                  {isPeekNext ? "Next (+1)" : `#${peekIdx + 1}`}
                </span>
                <strong style={{ fontSize: 19 }}>
                  “{spBare(isPeekNext ? nextTop?.str ?? "" : peekTok?.str ?? "")}”
                </strong>
                {peekPrevTok && !peekPrevTok.is_template ? (
                  <span className="muted italic" style={{ fontSize: 14 }}>
                    after “{spBare(peekPrevTok.str)}”
                  </span>
                ) : null}
                {peekTok?.in_thought ? <span className="pad-mini-tag">thought</span> : null}
              </div>
              <span className="num muted" style={{ fontSize: 13.5, whiteSpace: "nowrap" }}>
                {peekProb != null ? `${(peekProb * 100).toFixed(1)}%` : "start"}
                {peekEntropy != null ? ` · H ${peekEntropy.toFixed(2)}b` : ""}
              </span>
            </div>

            {peekAlts.length > 0 ? (
              <div className="pad-peek-sec">
                <div className="label-sc" style={{ fontSize: 12.5 }}>
                  {isPeekNext ? "click a candidate to append 1 word" : "top 5 alternatives (click to branch here)"}
                </div>
                <div className="pad-peek-alts">
                  {peekAlts.slice(0, 5).map((alt, i) => {
                    const isCurrent = !isPeekNext && peekTok != null && (alt.id === peekTok.id || alt.str === peekTok.str);
                    return (
                      <button
                        key={`${alt.id}-${i}`}
                        type="button"
                        className={`pad-peek-alt-btn${isCurrent || (isPeekNext && i === 0) ? " is-chosen" : ""}`}
                        onClick={() => {
                          onBranchAlt(peekIdx, alt, isPeekNext);
                          closePopoverNow();
                        }}
                      >
                        <span>“{spBare(alt.str)}”</span>
                        <span className="num muted">{pct(alt.prob)}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ) : null}

            {jGlimpse.length > 0 ? (
              <div className="pad-peek-sec">
                <div className="label-sc" style={{ fontSize: 12.5 }}>
                  j-space glimpse
                </div>
                <div className="pad-peek-glimpse num">
                  {jGlimpse.map((g, idx) => (
                    <span key={g.tag}>
                      {idx > 0 ? " → " : ""}
                      <span className="muted">{g.tag}</span> “{spBare(g.word)}”
                    </span>
                  ))}
                </div>
              </div>
            ) : peekTok?.crystallization_layer != null ? (
              <div className="pad-peek-sec num" style={{ fontSize: 13.5 }}>
                <span className="muted">Crystallized at</span> L{peekTok.crystallization_layer}
                {peekTok.ffn_share != null
                  ? ` · ${Math.round(peekTok.ffn_share * 100)}% FFN / ${Math.round((1 - peekTok.ffn_share) * 100)}% Attn`
                  : ""}
              </div>
            ) : null}

            {peekTopNeuron ? (
              <div className="pad-peek-sec">
                <div className="label-sc" style={{ fontSize: 12.5 }}>
                  top neuron
                </div>
                <div style={{ fontSize: 14 }}>
                  <span className="mono">
                    L{peekTopNeuron.layer_1based} N{peekTopNeuron.n}
                  </span>{" "}
                  <span className={peekTopNeuron.face > 0 ? "gilt-text" : "lapis"}>
                    {peekTopNeuron.face > 0 ? "+" : "−"}
                    {(peekTopNeuron.write_size ?? peekTopNeuron.score).toFixed(2)}
                  </span>
                  {peekTopNeuron.label ? (
                    <span className="muted"> · {peekTopNeuron.label}</span>
                  ) : peekTopNeuron.words?.length ? (
                    <span className="muted"> · {peekTopNeuron.words.slice(0, 3).join(", ")}</span>
                  ) : null}
                </div>
              </div>
            ) : null}

            <div className="pad-peek-foot">
              {peekAlts.length >= 2 ? (
                <button
                  type="button"
                  className="btn-link"
                  style={{ minHeight: 28, padding: 0, fontSize: 14 }}
                  onClick={() => {
                    const chosenId = isPeekNext ? peekAlts[0].id : peekTok?.id;
                    const runner = peekAlts.find((a) => a.id !== chosenId) ?? peekAlts[1];
                    if (runner) {
                      onCompareWhyNot(peekIdx, runner.id);
                      closePopoverNow();
                    }
                  }}
                >
                  Why not “{spBare((peekAlts.find((a) => a.id !== (isPeekNext ? peekAlts[0].id : peekTok?.id)) ?? peekAlts[1]).str)}”?
                </button>
              ) : (
                <span />
              )}
              <button
                type="button"
                className="btn-link"
                style={{ minHeight: 28, padding: 0, fontSize: 14 }}
                onClick={() => {
                  onSelectIdx(peekIdx);
                  closePopoverNow();
                }}
              >
                Pin in microscope →
              </button>
            </div>
          </div>
        ) : null}
      </div>
    </div>
  );
};
