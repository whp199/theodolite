import React, { useMemo, useState } from "react";
import { href } from "../../router";
import { bare as rawBare, pct } from "../../lib/words";
import { ContrastPanel } from "./ContrastPanel";
import { EmergenceSvg } from "./EmergenceSvg";
import { TrajectorySvg } from "./TrajectorySvg";
import type {
  AttentionResult,
  ContrastResult,
  MicroscopeTab,
  NeuronRankBy,
  NextPrediction,
  PadToken,
  PadTokenInspection,
  TopCandidate,
} from "./types";

const bare = (s: string | null | undefined) => rawBare(s?.replace(/\u2581/g, " "));

interface ThinkingMicroscopeProps {
  tokens: PadToken[];
  nextPrediction: NextPrediction | null;
  selectedIdx: number | null;
  onSelectIdx: (idx: number) => void;
  inspection: PadTokenInspection | null;
  inspectionLoading: boolean;
  inspectionError: string | null;
  nLayers: number;
  activeTab: MicroscopeTab;
  onTabChange: (tab: MicroscopeTab) => void;
  onBranchAlt: (targetIdx: number, alt: TopCandidate, stepOnly?: boolean) => void;
  logitBias: Record<number, number>;
  onBumpBias: (tokenId: number, delta: number, label: string) => void;
  rankBy: NeuronRankBy;
  onRankByChange: (r: NeuronRankBy) => void;
  onSpotlightNeuron: (layer: number, n: number, name?: string | null) => void;
  onPushNeuron: (layer: number, n: number, dose: number) => void;
  contrastAltId: number | null;
  onSelectContrastAltId: (altId: number) => void;
  contrast: ContrastResult | null;
  contrastLoading: boolean;
  contrastError: string | null;
  attentionLayer: number;
  onAttentionLayerChange: (layer: number) => void;
  attention: AttentionResult | null;
  attentionLoading: boolean;
  onAttentionHoverPos: (pos: number | null) => void;
}

const TABS: { id: MicroscopeTab; label: string }[] = [
  { id: "alternatives", label: "Alternatives & Branch" },
  { id: "contrast", label: "Why A over B?" },
  { id: "ascent", label: "J-Space Ascent" },
  { id: "neurons", label: "Active Neurons" },
  { id: "attention", label: "Attention" },
];

type BandFilter = "all" | "late" | "mid" | "early" | "single";

export const ThinkingMicroscope: React.FC<ThinkingMicroscopeProps> = ({
  tokens,
  nextPrediction,
  selectedIdx,
  onSelectIdx,
  inspection,
  inspectionLoading,
  inspectionError,
  nLayers,
  activeTab,
  onTabChange,
  onBranchAlt,
  logitBias,
  onBumpBias,
  rankBy,
  onRankByChange,
  onSpotlightNeuron,
  onPushNeuron,
  contrastAltId,
  onSelectContrastAltId,
  contrast,
  contrastLoading,
  contrastError,
  attentionLayer,
  onAttentionLayerChange,
  attention,
  attentionLoading,
  onAttentionHoverPos,
}) => {
  const [selectedLayer1, setSelectedLayer1] = useState<number | null>(null);
  const [bandFilter, setBandFilter] = useState<BandFilter>("all");
  const [faceFilter, setFaceFilter] = useState<"all" | "pos" | "neg">("all");
  const [selectedHead, setSelectedHead] = useState<number | "mean">("mean");

  const isNext = selectedIdx != null && selectedIdx === tokens.length;
  const tok = selectedIdx != null && !isNext ? tokens[selectedIdx] ?? null : null;
  const prevTok = selectedIdx != null && selectedIdx > 0 ? tokens[selectedIdx - 1] ?? null : null;

  const chosenStr =
    inspection?.chosen_token?.str ??
    (isNext ? nextPrediction?.top_k?.[0]?.str ?? "" : tok?.str ?? "");
  const chosenId =
    inspection?.chosen_token?.id ??
    (isNext ? nextPrediction?.top_k?.[0]?.id ?? null : tok?.id ?? null);
  const chosenProb =
    inspection?.chosen_token?.prob ??
    (isNext ? nextPrediction?.top_k?.[0]?.prob ?? null : tok?.prob ?? null);
  const chosenRank = inspection?.chosen_token?.rank ?? tok?.rank ?? 1;
  const entropy =
    inspection?.entropy ?? (isNext ? nextPrediction?.entropy ?? null : tok?.entropy ?? null);

  const topAlts = useMemo(() => {
    if (inspection?.top_k?.length) return inspection.top_k;
    if (isNext && nextPrediction?.top_k?.length) return nextPrediction.top_k;
    if (tok?.top_k?.length) return tok.top_k;
    return [];
  }, [inspection, isNext, nextPrediction, tok]);

  const maxAltProb = useMemo(
    () => Math.max(0.01, ...topAlts.map((c) => c.prob)),
    [topAlts],
  );

  // Prev / Next stepping skips hidden template tokens smoothly while allowing stepping onto "+ next ?"
  const prevInspectableIdx = useMemo(() => {
    if (selectedIdx == null) return null;
    for (let i = selectedIdx - 1; i >= 1; i--) {
      if (!tokens[i]?.is_template) return i;
    }
    return selectedIdx > 0 ? selectedIdx - 1 : null;
  }, [selectedIdx, tokens]);

  const nextInspectableIdx = useMemo(() => {
    if (selectedIdx == null) return null;
    for (let i = selectedIdx + 1; i < tokens.length; i++) {
      if (!tokens[i]?.is_template) return i;
    }
    if (nextPrediction && selectedIdx < tokens.length) return tokens.length;
    return null;
  }, [selectedIdx, tokens, nextPrediction]);

  const filteredNeurons = useMemo(() => {
    const all = inspection?.neurons ?? [];
    const cutLate = Math.max(1, Math.round(nLayers * 0.67));
    const cutEarly = Math.max(1, Math.round(nLayers * 0.34));
    return all.filter((n) => {
      if (faceFilter === "pos" && n.face < 0) return false;
      if (faceFilter === "neg" && n.face > 0) return false;
      if (bandFilter === "single" && selectedLayer1 != null) return n.layer_1based === selectedLayer1;
      if (bandFilter === "late") return n.layer_1based >= cutLate;
      if (bandFilter === "mid") return n.layer_1based > cutEarly && n.layer_1based < cutLate;
      if (bandFilter === "early") return n.layer_1based <= cutEarly;
      return true;
    });
  }, [inspection, faceFilter, bandFilter, selectedLayer1, nLayers]);

  const activeAttentionWeights = useMemo(() => {
    if (!attention) return [];
    if (selectedHead === "mean") return attention.mean_weights;
    const h = attention.top_heads.find((r) => r.head === selectedHead);
    return h ? h.weights : attention.mean_weights;
  }, [attention, selectedHead]);

  const sortedAttentionRows = useMemo(() => {
    return activeAttentionWeights
      .map((w, pos) => ({ pos, w, tok: tokens[pos] }))
      .filter((r) => r.tok != null)
      .sort((a, b) => b.w - a.w);
  }, [activeAttentionWeights, tokens]);

  const handleTabKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const idx = TABS.findIndex((t) => t.id === activeTab);
    if (e.key === "ArrowRight") {
      e.preventDefault();
      onTabChange(TABS[(idx + 1) % TABS.length].id);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      onTabChange(TABS[(idx - 1 + TABS.length) % TABS.length].id);
    }
  };

  if (selectedIdx == null || (!tok && !isNext)) {
    return (
      <aside className="pad-right-pane" aria-label="Thinking Microscope inspector">
        <div className="pad-empty">
          <p className="h-sec">thinking microscope</p>
          <p className="muted italic" style={{ marginTop: 8 }}>
            Click any word in the manuscript—or the <strong>+ next ?</strong> ghost token—to dissect why the model
            chose it across all {nLayers} layers.
          </p>
        </div>
      </aside>
    );
  }

  return (
    <aside className="pad-right-pane" aria-label="Thinking Microscope inspector">
      {/* Crystal-Clear Header */}
      <div className="pad-insp-head">
        <div className="row-between" style={{ gap: 10 }}>
          <span className="h-sec">
            {isNext ? "next prediction (+1)" : `word #${selectedIdx + 1}`}
            {tok?.in_thought ? " · inner thought" : ""}
          </span>
          <div className="pad-step-btns">
            <button
              type="button"
              className="btn-ghost pad-btn-xs"
              disabled={prevInspectableIdx == null}
              onClick={() => prevInspectableIdx != null && onSelectIdx(prevInspectableIdx)}
            >
              ← prev
            </button>
            <button
              type="button"
              className="btn-ghost pad-btn-xs"
              disabled={nextInspectableIdx == null}
              onClick={() => nextInspectableIdx != null && onSelectIdx(nextInspectableIdx)}
            >
              next →
            </button>
          </div>
        </div>

        <h2 className="pad-insp-title">
          {isNext ? (
            <>
              top guess <span className="red">“{bare(chosenStr)}”</span>
            </>
          ) : (
            <>
              chose <span className="red">“{bare(chosenStr)}”</span>
            </>
          )}
          {prevTok ? (
            <>
              {" "}
              <span className="muted" style={{ fontWeight: 400 }}>
                after
              </span>{" "}
              <span className="pad-prev-word">“{bare(prevTok.str)}”</span>
            </>
          ) : null}
        </h2>

        <div className="pad-insp-meta num">
          {chosenProb != null ? <span>{(chosenProb * 100).toFixed(1)}%</span> : <span>start token</span>}
          {entropy != null ? (
            <>
              <span aria-hidden="true" className="muted">·</span>
              <span>H {entropy.toFixed(2)} bits</span>
            </>
          ) : null}
          {chosenProb != null ? (
            <>
              <span aria-hidden="true" className="muted">·</span>
              <span>#{chosenRank}</span>
            </>
          ) : null}
          {inspection?.crystallization_layer != null ? (
            <>
              <span aria-hidden="true" className="muted">·</span>
              <span>crystallized L{inspection.crystallization_layer}</span>
            </>
          ) : null}
        </div>
      </div>

      {/* Plain-English Synthesis + Concept Phase Ribbon */}
      {inspectionLoading ? (
        <p className="status-line" style={{ margin: 0 }}>
          Reading {nLayers}-layer J-space ascent and firing neurons…
        </p>
      ) : inspectionError ? (
        <p className="error-line" role="alert" style={{ margin: 0 }}>
          {inspectionError}
        </p>
      ) : inspection ? (
        <div className="pad-synthesis-card">
          <p className="pad-synthesis-text">{inspection.thought_summary}</p>

          {inspection.phases.length > 0 ? (
            <div className="pad-phase-ribbon" aria-label="Concept phases across layers">
              {inspection.phases.map((ph, idx) => {
                const ffnPct = Math.round(ph.mean_ffn_share * 100);
                return (
                  <button
                    key={`${ph.start_layer}-${ph.end_layer}`}
                    type="button"
                    className={`pad-phase-chip band-${ph.trust_band}`}
                    title={ph.summary}
                    onClick={() => {
                      setSelectedLayer1(Math.round((ph.start_layer + ph.end_layer) / 2));
                      onTabChange("ascent");
                    }}
                  >
                    <div className="pad-phase-top">
                      <span className="mono">
                        L{ph.start_layer}–{ph.end_layer}
                      </span>
                      <span className={`pad-band-dot band-${ph.trust_band}`} aria-hidden="true" />
                    </div>
                    <div className="pad-phase-word">“{bare(ph.top_word)}”</div>
                    <div className="pad-phase-bar" aria-label={`${ffnPct}% FFN, ${100 - ffnPct}% Attention`}>
                      <span style={{ width: `${100 - ffnPct}%`, background: "var(--lapis)" }} />
                      <span style={{ width: `${ffnPct}%`, background: "var(--gilt)" }} />
                    </div>
                    <span className="pad-phase-meta num">
                      {ffnPct >= 52 ? `${ffnPct}% FFN` : `${100 - ffnPct}% Attn`}
                      {idx < inspection.phases.length - 1 ? " →" : ""}
                    </span>
                  </button>
                );
              })}
            </div>
          ) : null}
        </div>
      ) : null}

      {/* Vault-style Accessible Tablist (NO aria-controls per tabs guidance!) */}
      <div
        role="tablist"
        aria-label="Thinking Microscope views"
        className="pad-tablist"
        onKeyDown={handleTabKeyDown}
      >
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            aria-selected={activeTab === t.id}
            tabIndex={activeTab === t.id ? 0 : -1}
            className="pad-tab"
            onClick={() => onTabChange(t.id)}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* Tab Body */}
      <div role="tabpanel" className="pad-tab-body">
        {/* TAB 1: Alternatives & Branch */}
        {activeTab === "alternatives" ? (
          <div>
            <div className="row-between" style={{ marginBottom: 8 }}>
              <span className="muted italic" style={{ fontSize: 14.5 }}>
                {isNext
                  ? "Click any candidate to append 1 word, or ask “Why not?” to see what favored the top guess."
                  : "Bars scale relative to the #1 candidate. Click to branch here, or click “Why not?” to dissect."}
              </span>
            </div>

            {topAlts.length === 0 ? (
              <p className="muted italic">No alternative odds recorded for this token.</p>
            ) : (
              <ol className="pad-alt-list">
                {topAlts.slice(0, 10).map((cand, i) => {
                  const isChosen = cand.id === chosenId || (!isNext && cand.str === chosenStr && i === 0);
                  const relWidth = Math.max(2, Math.round((cand.prob / maxAltProb) * 100));
                  const curBias = logitBias[cand.id] ?? 0;

                  return (
                    <li key={`${cand.id}-${i}`} className={`pad-alt-row${isChosen ? " is-chosen" : ""}`}>
                      <button
                        type="button"
                        className="pad-alt-btn"
                        onClick={() => onBranchAlt(selectedIdx, cand, isNext)}
                        title={
                          isNext
                            ? `Append “${bare(cand.str)}” as the next word`
                            : `Branch manuscript here with “${bare(cand.str)}”`
                        }
                      >
                        <span className="pad-alt-bar" style={{ width: `${relWidth}%` }} aria-hidden="true" />
                        <span className="pad-alt-word">
                          <span className="num muted" style={{ fontSize: 12.5, marginRight: 6 }}>
                            #{i + 1}
                          </span>
                          <strong>“{bare(cand.str)}”</strong>
                          {isChosen ? <span className="pad-chosen-tag">{isNext ? "top" : "chosen"}</span> : null}
                        </span>
                        <span className="pad-alt-metrics num">
                          <span>{(cand.prob * 100).toFixed(1)}%</span>
                          <span className="muted mono" style={{ fontSize: 12 }}>
                            {cand.logit.toFixed(2)}
                          </span>
                        </span>
                      </button>

                      <div className="pad-alt-actions">
                        {!isChosen ? (
                          <button
                            type="button"
                            className="btn-ghost pad-btn-2xs pad-whynot-btn"
                            onClick={() => {
                              onSelectContrastAltId(cand.id);
                              onTabChange("contrast");
                            }}
                            title={`Dissect why “${bare(chosenStr)}” beat “${bare(cand.str)}”`}
                          >
                            why not?
                          </button>
                        ) : null}
                        <button
                          type="button"
                          className="btn-ghost pad-btn-2xs"
                          onClick={() => onBumpBias(cand.id, 2, bare(cand.str))}
                          title="Add +2 logit bias"
                        >
                          +bias
                        </button>
                        <button
                          type="button"
                          className="btn-ghost pad-btn-2xs"
                          onClick={() => onBumpBias(cand.id, -2, bare(cand.str))}
                          title="Add −2 logit bias"
                        >
                          −bias
                        </button>
                        {curBias !== 0 ? (
                          <span className={`num mono ${curBias > 0 ? "gilt-text" : "lapis"}`} style={{ fontSize: 12 }}>
                            {curBias > 0 ? `+${curBias}` : curBias}
                          </span>
                        ) : null}
                      </div>
                    </li>
                  );
                })}
              </ol>
            )}
          </div>
        ) : null}

        {/* TAB 2: Why A over B? Contrast Attribution */}
        {activeTab === "contrast" ? (
          <ContrastPanel
            chosenId={chosenId}
            chosenStr={chosenStr}
            candidates={topAlts}
            selectedAltId={contrastAltId}
            onSelectAltId={onSelectContrastAltId}
            contrast={contrast}
            loading={contrastLoading}
            error={contrastError}
            onSpotlightNeuron={onSpotlightNeuron}
            onPushNeuron={onPushNeuron}
          />
        ) : null}

        {/* TAB 3: J-Space Ascent */}
        {activeTab === "ascent" ? (
          <div className="pad-ascent-panel">
            {inspection && inspection.layers.length > 0 ? (
              <>
                <EmergenceSvg
                  layers={inspection.layers}
                  chosenStr={chosenStr}
                  runnerTokens={inspection.runner_tokens}
                  crystallizationLayer={inspection.crystallization_layer}
                  selectedLayer1={selectedLayer1}
                  onSelectLayer1={(l1) => setSelectedLayer1(l1)}
                />

                <TrajectorySvg
                  layers={inspection.layers}
                  selectedLayer1={selectedLayer1}
                  onSelectLayer1={(l1) => setSelectedLayer1(l1)}
                />

                <div className="pad-ladder-card">
                  <div className="row-between" style={{ marginBottom: 6 }}>
                    <span className="h-sub">layer waterfall (click any layer to filter neurons)</span>
                    <span className="muted num" style={{ fontSize: 13 }}>
                      <span className="lapis">■</span> Attn / <span className="gilt-text">■</span> FFN
                    </span>
                  </div>
                  <div className="pad-ladder-list">
                    {inspection.layers.map((lr) => {
                      const ffnPct = Math.round(lr.ffn_share * 100);
                      const isSel = selectedLayer1 === lr.layer_1based;
                      return (
                        <button
                          key={lr.layer}
                          type="button"
                          className={`pad-ladder-row${isSel ? " is-selected" : ""}${lr.trust_band === "unvalidated" ? " is-unvalidated" : ""}`}
                          onClick={() => {
                            setSelectedLayer1(lr.layer_1based);
                            setBandFilter("single");
                            onTabChange("neurons");
                          }}
                          title={`Click to filter Active Neurons to layer ${lr.layer_1based}`}
                        >
                          <span className="mono pad-ladder-l">
                            L{lr.layer_1based}
                            {lr.is_global ? " ✦" : ""}
                          </span>
                          <span className={`pad-band-dot band-${lr.trust_band}`} aria-hidden="true" />
                          <span className="pad-ladder-words">
                            <span className="pad-ladder-w1">“{bare(lr.jpp_top[0]?.str ?? "")}”</span>
                            {lr.jpp_top.slice(1, 3).map((c, ci) => (
                              <span key={ci} className="muted">
                                “{bare(c.str)}”
                              </span>
                            ))}
                          </span>
                          <span className="pad-split-bar" title={`${100 - ffnPct}% Attn / ${ffnPct}% FFN`}>
                            <span style={{ width: `${100 - ffnPct}%`, background: "var(--lapis)" }} />
                            <span style={{ width: `${ffnPct}%`, background: "var(--gilt)" }} />
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              </>
            ) : (
              <p className="muted italic">No layer ascent readings available for this position.</p>
            )}
          </div>
        ) : null}

        {/* TAB 4: Active Neurons */}
        {activeTab === "neurons" ? (
          <div>
            <div className="pad-neuron-controls">
              <div className="pad-btn-cluster" role="group" aria-label="Neuron ranking method">
                <span className="label-sc" style={{ fontSize: 12.5 }}>
                  rank by
                </span>
                <button
                  type="button"
                  className="btn-ghost pad-btn-xs"
                  aria-pressed={rankBy === "write"}
                  onClick={() => onRankByChange("write")}
                >
                  write strength
                </button>
                <button
                  type="button"
                  className="btn-ghost pad-btn-xs"
                  aria-pressed={rankBy === "score"}
                  onClick={() => onRankByChange("score")}
                >
                  activation score
                </button>
              </div>

              <div className="pad-btn-cluster" role="group" aria-label="Layer band filter">
                {(
                  [
                    ["all", "all layers"],
                    ["late", "upper"],
                    ["mid", "mid"],
                    ["early", "early"],
                  ] as const
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    className="btn-ghost pad-btn-xs"
                    aria-pressed={bandFilter === id}
                    onClick={() => setBandFilter(id)}
                  >
                    {label}
                  </button>
                ))}
                {bandFilter === "single" && selectedLayer1 != null ? (
                  <button
                    type="button"
                    className="btn-ghost pad-btn-xs"
                    aria-pressed={true}
                    onClick={() => {
                      setBandFilter("all");
                      setSelectedLayer1(null);
                    }}
                  >
                    L{selectedLayer1} ×
                  </button>
                ) : null}
              </div>

              <div className="pad-btn-cluster" role="group" aria-label="Pole face filter">
                {(
                  [
                    ["all", "both poles"],
                    ["pos", "+ pole"],
                    ["neg", "− pole"],
                  ] as const
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    className="btn-ghost pad-btn-xs"
                    aria-pressed={faceFilter === id}
                    onClick={() => setFaceFilter(id)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {filteredNeurons.length === 0 ? (
              <p className="muted italic">No firing neurons match the current layer/pole filter.</p>
            ) : (
              <ul className="pad-neuron-list">
                {filteredNeurons.map((nf) => {
                  const metric = rankBy === "write" ? nf.write_size : nf.score;
                  const maxMetric = Math.max(
                    0.5,
                    ...filteredNeurons.map((x) => (rankBy === "write" ? x.write_size : x.score)),
                  );
                  const barPct = Math.min(100, Math.round((Math.abs(metric) / maxMetric) * 100));

                  return (
                    <li key={`${nf.layer}-${nf.n}-${nf.face}`} className="pad-neuron-card">
                      <div className="row-between" style={{ gap: 8 }}>
                        <div style={{ display: "flex", alignItems: "center", gap: 7, flexWrap: "wrap" }}>
                          <span className="mono" style={{ fontWeight: 500 }}>
                            L{nf.layer_1based} N{nf.n}
                          </span>
                          <span className={`pad-face-badge ${nf.face > 0 ? "is-pos" : "is-neg"}`}>
                            {nf.face > 0 ? "+ pole" : "− pole"}
                          </span>
                          {nf.label_held_back ? (
                            <span
                              className="pad-gate-badge"
                              title={nf.label_hold_reason ?? "Held back by label gate below layer 41"}
                            >
                              label gated
                            </span>
                          ) : null}
                          {nf.label_source === "on_the_fly" || nf.label_source === "live" ? (
                            <span className="pad-fly-badge" title="Computed directly from weights on the fly">
                              on-the-fly
                            </span>
                          ) : null}
                        </div>

                        <span className="num muted" style={{ fontSize: 13.5 }}>
                          write <strong>{nf.write_size.toFixed(2)}</strong> · score {nf.score.toFixed(2)} · act{" "}
                          {nf.act.toFixed(2)}
                        </span>
                      </div>

                      <div className="pad-score-track">
                        <div
                          className={`pad-score-fill ${nf.face > 0 ? "is-pos" : "is-neg"}`}
                          style={{ width: `${barPct}%` }}
                        />
                      </div>

                      {nf.name ? (
                        <div style={{ fontSize: 16, fontWeight: 500, color: "var(--ink)" }}>{nf.name}</div>
                      ) : null}

                      <div className="pad-neuron-words">
                        {nf.lens_words.length > 0 ? (
                          <div className="pad-word-row">
                            <span className="label-sc" style={{ fontSize: 12 }}>
                              J++
                            </span>
                            <span>{nf.lens_words.slice(0, 6).map((w) => `“${bare(w)}”`).join(" · ")}</span>
                          </div>
                        ) : null}
                        {nf.eye_words.length > 0 ? (
                          <div className="pad-word-row">
                            <span className="label-sc" style={{ fontSize: 12 }}>
                              Eye
                            </span>
                            <span className="muted">
                              {nf.eye_words.slice(0, 5).map((w) => `“${bare(w)}”`).join(" · ")}
                            </span>
                          </div>
                        ) : null}
                        {nf.steer_words.length > 0 ? (
                          <div className="pad-word-row">
                            <span className="label-sc" style={{ fontSize: 12 }}>
                              Steer
                            </span>
                            <span className="muted">
                              {nf.steer_words.slice(0, 5).map((w) => `“${bare(w)}”`).join(" · ")}
                            </span>
                          </div>
                        ) : null}
                        {nf.census_words.length > 0 ? (
                          <div className="pad-word-row">
                            <span className="label-sc" style={{ fontSize: 12 }}>
                              Census
                            </span>
                            <span className="muted">
                              {nf.census_words.slice(0, 5).map((w) => `“${bare(w)}”`).join(" · ")}
                            </span>
                          </div>
                        ) : null}
                      </div>

                      {nf.note ? (
                        <p className="muted italic" style={{ margin: 0, fontSize: 14 }}>
                          {nf.note}
                        </p>
                      ) : null}

                      <div className="pad-neuron-actions">
                        <button
                          type="button"
                          className="btn-ghost pad-btn-xs"
                          onClick={() => onSpotlightNeuron(nf.layer, nf.n, nf.name)}
                        >
                          spotlight in text
                        </button>
                        <button
                          type="button"
                          className="btn-ghost pad-btn-xs"
                          onClick={() => onPushNeuron(nf.layer, nf.n, nf.face > 0 ? 4 : -4)}
                        >
                          push +
                        </button>
                        <button
                          type="button"
                          className="btn-ghost pad-btn-xs"
                          onClick={() => onPushNeuron(nf.layer, nf.n, nf.face > 0 ? -4 : 4)}
                        >
                          push −
                        </button>
                        <a href={href.atlas(nf.layer_1based, nf.n)} style={{ fontSize: 14.5, marginLeft: "auto" }}>
                          open in atlas →
                        </a>
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        ) : null}

        {/* TAB 5: Attention */}
        {activeTab === "attention" ? (
          <div className="stack" style={{ gap: 12 }}>
            <div className="row-between" style={{ gap: 10 }}>
              <label className="pad-attn-select">
                <span className="label-sc" style={{ fontSize: 13 }}>
                  layer
                </span>
                <select
                  className="pad-select num"
                  value={attentionLayer}
                  onChange={(e) => {
                    onAttentionLayerChange(Number(e.target.value));
                    setSelectedHead("mean");
                  }}
                >
                  {Array.from({ length: nLayers }, (_, l) => {
                    const l1 = l + 1;
                    const isG = l1 % 6 === 0;
                    return (
                      <option key={l} value={l}>
                        L{l1}
                        {isG ? " ✦ global" : ""}
                      </option>
                    );
                  })}
                </select>
              </label>

              {attention ? (
                <span className="num muted" style={{ fontSize: 13.5 }}>
                  {attention.n_heads} heads · {attention.is_global ? "global attention" : "local window"} · hover row to
                  highlight source
                </span>
              ) : null}
            </div>

            {attentionLoading ? (
              <p className="status-line" style={{ margin: 0 }}>
                Computing attention weights at L{attentionLayer + 1}…
              </p>
            ) : attention ? (
              <>
                <div className="pad-attn-heads" role="group" aria-label="Select attention head">
                  <button
                    type="button"
                    className="btn-ghost pad-btn-xs"
                    aria-pressed={selectedHead === "mean"}
                    onClick={() => setSelectedHead("mean")}
                  >
                    mean (all heads)
                  </button>
                  {attention.top_heads.map((h) => {
                    const peakTok = tokens[h.peak_pos];
                    return (
                      <button
                        key={h.head}
                        type="button"
                        className="btn-ghost pad-btn-xs"
                        aria-pressed={selectedHead === h.head}
                        onClick={() => setSelectedHead(h.head)}
                      >
                        H{h.head} → “{bare(peakTok?.str ?? `#${h.peak_pos + 1}`)}” ({pct(h.peak_weight)})
                      </button>
                    );
                  })}
                </div>

                <ol className="pad-attn-list" onMouseLeave={() => onAttentionHoverPos(null)}>
                  {sortedAttentionRows.slice(0, 28).map((row) => (
                    <li
                      key={row.pos}
                      className="pad-attn-row"
                      onMouseEnter={() => onAttentionHoverPos(row.pos)}
                      onClick={() => onSelectIdx(row.pos)}
                    >
                      <span className="mono muted" style={{ fontSize: 12.5 }}>
                        #{row.pos + 1}
                      </span>
                      <span className="pad-attn-tok">
                        “{bare(row.tok.str)}”
                        {row.tok.is_template ? <span className="muted"> (tpl)</span> : null}
                      </span>
                      <span className="pad-attn-bar-wrap">
                        <span
                          className="pad-attn-bar-fill"
                          style={{ width: `${Math.min(100, Math.round(row.w * 240))}%` }}
                        />
                      </span>
                      <span className="num muted" style={{ fontSize: 13, textAlign: "right" }}>
                        {pct(row.w)}
                      </span>
                    </li>
                  ))}
                </ol>
              </>
            ) : (
              <p className="muted italic">Select a token to inspect where attention looked when deciding it.</p>
            )}
          </div>
        ) : null}
      </div>
    </aside>
  );
};
