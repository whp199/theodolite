import React, { useMemo, useState } from "react";
import { href } from "../../router";
import { bare as rawBare, signed } from "../../lib/words";
import type { ContrastNeuronRow, ContrastResult, TopCandidate } from "./types";

const bare = (s: string | null | undefined) => rawBare(s?.replace(/\u2581/g, " "));

interface ContrastPanelProps {
  chosenId: number | null;
  chosenStr: string;
  candidates: TopCandidate[];
  selectedAltId: number | null;
  onSelectAltId: (altId: number) => void;
  contrast: ContrastResult | null;
  loading: boolean;
  error: string | null;
  onSpotlightNeuron: (layer: number, n: number, name?: string | null) => void;
  onPushNeuron: (layer: number, n: number, dose: number) => void;
}

const ContrastNeuronCard: React.FC<{
  row: ContrastNeuronRow;
  maxPush: number;
  side: "chosen" | "alt";
  onSpotlightNeuron: (layer: number, n: number, name?: string | null) => void;
  onPushNeuron: (layer: number, n: number, dose: number) => void;
}> = ({ row, maxPush, side, onSpotlightNeuron, onPushNeuron }) => {
  const barPct = Math.min(100, Math.round((Math.abs(row.logit_push) / Math.max(0.05, maxPush)) * 100));
  const words = row.lens_words.length > 0 ? row.lens_words : row.eye_words;

  return (
    <li className="pad-contrast-ncard">
      <div className="row-between" style={{ gap: 6 }}>
        <span className="mono" style={{ fontSize: 13 }}>
          L{row.layer_1based} N{row.n}{" "}
          <span className={row.face > 0 ? "gilt-text" : "lapis"}>{row.face > 0 ? "+" : "−"}</span>
        </span>
        <span className={`num ${side === "chosen" ? "red" : "lapis"}`} style={{ fontWeight: 600, fontSize: 14 }}>
          {signed(row.logit_push, 2)}
        </span>
      </div>

      <div className="pad-cpush-track">
        <div
          className={`pad-cpush-fill ${side === "chosen" ? "is-chosen" : "is-alt"}`}
          style={{ width: `${barPct}%` }}
        />
      </div>

      {row.name ? <div className="pad-cneuron-name">{row.name}</div> : null}

      <div className="pad-cneuron-words">
        {words.length > 0 ? (
          <span>{words.slice(0, 5).map((w) => `“${bare(w)}”`).join(" · ")}</span>
        ) : (
          <span className="muted italic">no readout words</span>
        )}
        {row.label_held_back ? (
          <span className="pad-gate-badge" title={row.label_hold_reason ?? "Held back by label gate"}>
            label gated
          </span>
        ) : null}
        {row.label_source === "on_the_fly" || row.label_source === "live" ? (
          <span className="pad-fly-badge" title="Computed directly from weights on the fly">
            on-the-fly
          </span>
        ) : null}
      </div>

      <div className="pad-cneuron-actions">
        <button
          type="button"
          className="btn-ghost pad-btn-2xs"
          onClick={() => onSpotlightNeuron(row.layer, row.n, row.name)}
        >
          spotlight
        </button>
        <button
          type="button"
          className="btn-ghost pad-btn-2xs"
          onClick={() => onPushNeuron(row.layer, row.n, row.face > 0 ? 4 : -4)}
          title="Add +4 activation push"
        >
          push +
        </button>
        <button
          type="button"
          className="btn-ghost pad-btn-2xs"
          onClick={() => onPushNeuron(row.layer, row.n, row.face > 0 ? -4 : 4)}
          title="Add −4 suppression push"
        >
          push −
        </button>
        <a href={href.atlas(row.layer_1based, row.n)} className="pad-atlas-mini">
          atlas →
        </a>
      </div>
    </li>
  );
};

export const ContrastPanel: React.FC<ContrastPanelProps> = ({
  chosenId,
  chosenStr,
  candidates,
  selectedAltId,
  onSelectAltId,
  contrast,
  loading,
  error,
  onSpotlightNeuron,
  onPushNeuron,
}) => {
  const [hoverLayerIdx, setHoverLayerIdx] = useState<number | null>(null);

  const runners = useMemo(
    () => candidates.filter((c) => c.id !== chosenId).slice(0, 8),
    [candidates, chosenId],
  );

  const layers = contrast?.layers ?? [];
  const L = layers.length;

  const { maxBarAbs, maxCumAbs, totalAttn, totalFfn } = useMemo(() => {
    let mBar = 0.08;
    let mCum = 0.25;
    let sAttn = 0;
    let sFfn = 0;
    for (const r of layers) {
      mBar = Math.max(mBar, Math.abs(r.attn_delta), Math.abs(r.ffn_delta));
      mCum = Math.max(mCum, Math.abs(r.cum_jpp_logit_diff));
      sAttn += r.attn_delta;
      sFfn += r.ffn_delta;
    }
    return { maxBarAbs: mBar, maxCumAbs: mCum, totalAttn: sAttn, totalFfn: sFfn };
  }, [layers]);

  const W = 560;
  const H = 220;
  const padL = 38;
  const padR = 42;
  const padT = 22;
  const padB = 28;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const midY = padT + plotH / 2;
  const halfH = plotH / 2 - 4;

  const xCenter = (i: number) => (L <= 1 ? padL + plotW / 2 : padL + ((i + 0.5) / L) * plotW);
  const yBar = (v: number) => midY - (v / maxBarAbs) * halfH;
  const yCum = (v: number) => midY - (v / maxCumAbs) * halfH;

  const cumPath = useMemo(
    () =>
      layers
        .map((r, i) => `${i === 0 ? "M" : "L"}${xCenter(i).toFixed(1)},${yCum(r.cum_jpp_logit_diff).toFixed(1)}`)
        .join(" "),
    [layers, maxCumAbs, L],
  );

  const hoverRow = hoverLayerIdx != null ? layers[hoverLayerIdx] ?? null : null;

  const maxNeuronPush = useMemo(() => {
    const all = [...(contrast?.pro_chosen ?? []), ...(contrast?.pro_alt ?? [])];
    return Math.max(0.05, ...all.map((n) => Math.abs(n.logit_push)));
  }, [contrast]);

  if (runners.length === 0) {
    return (
      <p className="muted italic" style={{ margin: "12px 0" }}>
        No competing runner-up alternatives are recorded at this token position.
      </p>
    );
  }

  return (
    <div className="pad-contrast-panel">
      {/* Runner-up selector */}
      <div className="pad-contrast-picker">
        <span className="label-sc" style={{ fontSize: 13 }}>
          compare “{bare(chosenStr)}” against
        </span>
        <div className="pad-contrast-pills" role="group" aria-label="Select competing alternative token">
          {runners.map((cand) => {
            const active = (selectedAltId ?? runners[0].id) === cand.id;
            return (
              <button
                key={cand.id}
                type="button"
                className="btn-ghost pad-btn-xs"
                aria-pressed={active}
                onClick={() => onSelectAltId(cand.id)}
              >
                “{bare(cand.str)}” <span className="num muted">{(cand.prob * 100).toFixed(1)}%</span>
              </button>
            );
          })}
        </div>
      </div>

      {loading ? (
        <p className="status-line" style={{ margin: "12px 0" }}>
          Computing exact layer-by-layer and neuron logit attribution…
        </p>
      ) : error ? (
        <p className="error-line" role="alert" style={{ margin: "12px 0" }}>
          {error}
        </p>
      ) : contrast ? (
        <>
          {/* Headline balance strip */}
          <div className="pad-contrast-head">
            <div className="pad-contrast-pair num">
              <strong className="red">“{bare(contrast.chosen.str)}”</strong>{" "}
              <span className="muted">({(contrast.chosen.prob * 100).toFixed(1)}%)</span>
              {" vs "}
              <strong className="lapis">“{bare(contrast.alt.str)}”</strong>{" "}
              <span className="muted">({(contrast.alt.prob * 100).toFixed(1)}%)</span>
              {" · "}
              <span>net gap {signed(contrast.logit_gap, 2)} logits</span>
            </div>
            <div className="pad-contrast-sums num">
              <span className="lapis">Attn {signed(totalAttn, 2)}</span>
              <span aria-hidden="true" className="muted">·</span>
              <span className="gilt-text">FFN {signed(totalFfn, 2)}</span>
            </div>
          </div>

          <p className="pad-contrast-summary">{contrast.summary}</p>

          {/* Diverging Layer-by-Layer Attribution SVG */}
          <div className="pad-chart-card">
            <div className="row-between" style={{ marginBottom: 4 }}>
              <span className="h-sub">direct logit push across layers 1..{L}</span>
              <span className="muted num" style={{ fontSize: 13 }}>
                + above zero favors “{bare(contrast.chosen.str)}” · − favors “{bare(contrast.alt.str)}”
              </span>
            </div>

            <svg
              viewBox={`0 0 ${W} ${H}`}
              className="pad-svg"
              role="img"
              aria-label={`Direct logit attribution comparing ${bare(contrast.chosen.str)} versus ${bare(contrast.alt.str)} across ${L} layers`}
              onMouseLeave={() => setHoverLayerIdx(null)}
            >
              {/* Subtle top/bottom tint */}
              <rect x={padL} y={padT} width={plotW} height={plotH / 2} fill="rgba(143, 43, 30, 0.025)" />
              <rect x={padL} y={midY} width={plotW} height={plotH / 2} fill="rgba(46, 74, 125, 0.025)" />

              {/* Zero baseline */}
              <line x1={padL} x2={padL + plotW} y1={midY} y2={midY} stroke="var(--control)" strokeWidth="1.2" />

              {/* Left axis labels (per-layer delta) */}
              <text x={padL - 5} y={padT + 8} textAnchor="end" className="pad-svg-axis">
                +{maxBarAbs.toFixed(2)}
              </text>
              <text x={padL - 5} y={midY + 3.5} textAnchor="end" className="pad-svg-axis">
                0
              </text>
              <text x={padL - 5} y={padT + plotH - 2} textAnchor="end" className="pad-svg-axis">
                −{maxBarAbs.toFixed(2)}
              </text>

              {/* Right axis labels (cumulative J++ margin) */}
              <text x={padL + plotW + 5} y={padT + 8} textAnchor="start" className="pad-svg-axis" fill="var(--rubric)">
                +{maxCumAbs.toFixed(1)}
              </text>
              <text x={padL + plotW + 5} y={midY + 3.5} textAnchor="start" className="pad-svg-axis" fill="var(--rubric)">
                0
              </text>
              <text x={padL + plotW + 5} y={padT + plotH - 2} textAnchor="start" className="pad-svg-axis" fill="var(--rubric)">
                −{maxCumAbs.toFixed(1)}
              </text>

              {/* Direction labels */}
              <text x={padL + 6} y={padT + 11} className="pad-svg-zone" fill="var(--rubric)">
                ↑ toward “{bare(contrast.chosen.str)}”
              </text>
              <text x={padL + 6} y={padT + plotH - 5} className="pad-svg-zone" fill="var(--lapis)">
                ↓ toward “{bare(contrast.alt.str)}”
              </text>

              {/* Per-layer Attention (lapis) & FFN (gilt) diverging bars */}
              {layers.map((r, i) => {
                const slotW = plotW / Math.max(1, L);
                const barW = Math.max(1.8, slotW * 0.38);
                const cx = xCenter(i);
                const aY = yBar(r.attn_delta);
                const fY = yBar(r.ffn_delta);
                const isHov = hoverLayerIdx === i;
                return (
                  <g key={`c-${r.layer}`}>
                    {isHov ? (
                      <rect
                        x={cx - slotW / 2}
                        y={padT}
                        width={slotW}
                        height={plotH}
                        fill="rgba(160, 122, 46, 0.14)"
                      />
                    ) : null}
                    <rect
                      x={cx - barW - 0.3}
                      y={Math.min(midY, aY)}
                      width={barW}
                      height={Math.max(0.6, Math.abs(aY - midY))}
                      fill="var(--lapis)"
                      opacity={isHov ? 1 : 0.82}
                    />
                    <rect
                      x={cx + 0.3}
                      y={Math.min(midY, fY)}
                      width={barW}
                      height={Math.max(0.6, Math.abs(fY - midY))}
                      fill="var(--gilt)"
                      opacity={isHov ? 1 : 0.85}
                    />
                    <rect
                      x={cx - slotW / 2}
                      y={padT}
                      width={Math.max(4, slotW)}
                      height={plotH}
                      fill="transparent"
                      style={{ cursor: "pointer" }}
                      onMouseEnter={() => setHoverLayerIdx(i)}
                    />
                  </g>
                );
              })}

              {/* Cumulative J++ Logit Margin Curve */}
              <path d={cumPath} fill="none" stroke="var(--rubric)" strokeWidth="2.1" pointerEvents="none" />

              {/* Hover dot on cumulative curve */}
              {hoverLayerIdx != null && hoverRow ? (
                <circle
                  cx={xCenter(hoverLayerIdx)}
                  cy={yCum(hoverRow.cum_jpp_logit_diff)}
                  r="3.8"
                  fill="var(--rubric)"
                  stroke="var(--vellum)"
                  strokeWidth="1.2"
                  pointerEvents="none"
                />
              ) : null}

              {/* X-axis ticks */}
              {Array.from(new Set([0, Math.floor((L - 1) * 0.33), Math.floor((L - 1) * 0.66), L - 1])).map((i) => (
                <text key={`cx-${i}`} x={xCenter(i)} y={H - 5} textAnchor="middle" className="pad-svg-axis">
                  L{layers[i]?.layer_1based ?? i + 1}
                </text>
              ))}
            </svg>

            <div className="pad-chart-footer">
              <div className="pad-chart-legend">
                <span className="pad-key">
                  <span className="pad-swatch" style={{ background: "var(--lapis)", borderColor: "var(--lapis)" }} />
                  Attention Δ
                </span>
                <span className="pad-key">
                  <span className="pad-swatch" style={{ background: "var(--gilt)", borderColor: "var(--gilt)" }} />
                  FFN Δ
                </span>
                <span className="pad-key">
                  <span className="pad-line-swatch" style={{ borderTop: "2.2px solid var(--rubric)" }} />
                  Cum J++ margin
                </span>
              </div>

              {hoverRow ? (
                <span className="num muted" style={{ fontSize: 13.5 }}>
                  L{hoverRow.layer_1based}
                  {hoverRow.is_global ? " ✦" : ""}: Attn {signed(hoverRow.attn_delta, 3)} · FFN{" "}
                  {signed(hoverRow.ffn_delta, 3)} · Cum {signed(hoverRow.cum_jpp_logit_diff, 2)}
                </span>
              ) : null}
            </div>
          </div>

          {/* Side-by-side Top Pro-A vs Top Pro-B Neurons */}
          <div className="pad-contrast-cols">
            <div className="pad-contrast-col">
              <h4 className="h-sub" style={{ color: "var(--rubric)", marginBottom: 8 }}>
                top pro-“{bare(contrast.chosen.str)}” neurons
              </h4>
              {contrast.pro_chosen.length === 0 ? (
                <p className="muted italic" style={{ fontSize: 14.5 }}>
                  No strong pro-chosen neurons recorded.
                </p>
              ) : (
                <ul className="pad-contrast-nlist">
                  {contrast.pro_chosen.slice(0, 8).map((row) => (
                    <ContrastNeuronCard
                      key={`proA-${row.layer}-${row.n}`}
                      row={row}
                      maxPush={maxNeuronPush}
                      side="chosen"
                      onSpotlightNeuron={onSpotlightNeuron}
                      onPushNeuron={onPushNeuron}
                    />
                  ))}
                </ul>
              )}
            </div>

            <div className="pad-contrast-col">
              <h4 className="h-sub" style={{ color: "var(--lapis)", marginBottom: 8 }}>
                top pro-“{bare(contrast.alt.str)}” neurons
              </h4>
              {contrast.pro_alt.length === 0 ? (
                <p className="muted italic" style={{ fontSize: 14.5 }}>
                  No strong pro-alternative neurons recorded.
                </p>
              ) : (
                <ul className="pad-contrast-nlist">
                  {contrast.pro_alt.slice(0, 8).map((row) => (
                    <ContrastNeuronCard
                      key={`proB-${row.layer}-${row.n}`}
                      row={row}
                      maxPush={maxNeuronPush}
                      side="alt"
                      onSpotlightNeuron={onSpotlightNeuron}
                      onPushNeuron={onPushNeuron}
                    />
                  ))}
                </ul>
              )}
            </div>
          </div>
        </>
      ) : null}
    </div>
  );
};
