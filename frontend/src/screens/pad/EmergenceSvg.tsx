import React, { useMemo, useState } from "react";
import { bare as rawBare, pct } from "../../lib/words";
import type { LayerReading } from "./types";

const bare = (s: string | null | undefined) => rawBare(s?.replace(/\u2581/g, " "));

interface EmergenceSvgProps {
  layers: LayerReading[];
  chosenStr: string;
  runnerTokens: { id: number; str: string }[];
  crystallizationLayer: number | null;
  selectedLayer1: number | null;
  onSelectLayer1: (layer1: number) => void;
}

export const EmergenceSvg: React.FC<EmergenceSvgProps> = ({
  layers,
  chosenStr,
  runnerTokens,
  crystallizationLayer,
  selectedLayer1,
  onSelectLayer1,
}) => {
  const [lensMode, setLensMode] = useState<"jpp" | "eye">("jpp");
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const W = 540;
  const H = 196;
  const padL = 36;
  const padR = 14;
  const padT = 18;
  const padB = 28;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const L = layers.length;

  const xFor = (i: number) => (L <= 1 ? padL + plotW / 2 : padL + (i / (L - 1)) * plotW);
  const yFor = (p: number) => padT + (1 - Math.max(0, Math.min(1, p))) * plotH;

  const { chosenPath, runner1Path, runner2Path, unvalEndX, rankEndX } = useMemo(() => {
    const mk = (vals: number[]) =>
      vals.map((v, i) => `${i === 0 ? "M" : "L"}${xFor(i).toFixed(1)},${yFor(v).toFixed(1)}`).join(" ");

    const cVals = layers.map((lr) => (lensMode === "jpp" ? lr.chosen_jpp_prob : lr.chosen_eye_prob));
    const r1Vals = layers.map((lr) => lr.runners_jpp_prob[0] ?? 0);
    const r2Vals = layers.map((lr) => lr.runners_jpp_prob[1] ?? 0);

    const lastUnval = layers.reduce((acc, lr, i) => (lr.trust_band === "unvalidated" ? i : acc), -1);
    const lastRank = layers.reduce((acc, lr, i) => (lr.trust_band === "ranking_only" ? i : acc), -1);

    return {
      chosenPath: mk(cVals),
      runner1Path: mk(r1Vals),
      runner2Path: mk(r2Vals),
      unvalEndX: lastUnval >= 0 ? xFor(lastUnval) : padL,
      rankEndX: lastRank >= 0 ? xFor(lastRank) : lastUnval >= 0 ? xFor(lastUnval) : padL,
    };
  }, [layers, lensMode, L]);

  const activeIdx =
    hoverIdx != null
      ? hoverIdx
      : selectedLayer1 != null
        ? Math.max(0, Math.min(L - 1, selectedLayer1 - 1))
        : null;
  const activeLayer = activeIdx != null ? layers[activeIdx] : null;

  const crystIdx =
    crystallizationLayer != null && crystallizationLayer >= 1 && crystallizationLayer <= L
      ? crystallizationLayer - 1
      : null;

  if (L === 0) return null;

  return (
    <div className="pad-chart-card">
      <div className="row-between" style={{ marginBottom: 6 }}>
        <span className="h-sub">word emergence across {L} layers</span>
        <div className="pad-btn-cluster" role="group" aria-label="Readout lens toggle">
          <button
            type="button"
            className="btn-ghost pad-btn-xs"
            aria-pressed={lensMode === "jpp"}
            onClick={() => setLensMode("jpp")}
          >
            J++ lens
          </button>
          <button
            type="button"
            className="btn-ghost pad-btn-xs"
            aria-pressed={lensMode === "eye"}
            onClick={() => setLensMode("eye")}
          >
            naked eye
          </button>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="pad-svg"
        role="img"
        aria-label={`Probability emergence of ${bare(chosenStr)} across ${L} layers`}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {/* Shaded trust bands */}
        {unvalEndX > padL ? (
          <rect x={padL} y={padT} width={unvalEndX - padL} height={plotH} fill="rgba(160, 122, 46, 0.07)" />
        ) : null}
        {rankEndX > unvalEndX ? (
          <rect x={unvalEndX} y={padT} width={rankEndX - unvalEndX} height={plotH} fill="rgba(46, 74, 125, 0.05)" />
        ) : null}

        {/* Band labels */}
        {unvalEndX - padL > 52 ? (
          <text x={(padL + unvalEndX) / 2} y={padT + 11} textAnchor="middle" className="pad-svg-zone">
            unvalidated
          </text>
        ) : null}
        {rankEndX - unvalEndX > 48 ? (
          <text x={(unvalEndX + rankEndX) / 2} y={padT + 11} textAnchor="middle" className="pad-svg-zone">
            ranking
          </text>
        ) : null}
        {padL + plotW - rankEndX > 52 ? (
          <text x={(rankEndX + padL + plotW) / 2} y={padT + 11} textAnchor="middle" className="pad-svg-zone">
            validated
          </text>
        ) : null}

        {/* Horizontal gridlines */}
        {[0, 0.25, 0.5, 0.75, 1].map((g) => (
          <g key={g}>
            <line
              x1={padL}
              x2={padL + plotW}
              y1={yFor(g)}
              y2={yFor(g)}
              stroke="var(--hair-faint)"
              strokeWidth="1"
            />
            <text x={padL - 5} y={yFor(g) + 3.5} textAnchor="end" className="pad-svg-axis">
              {Math.round(g * 100)}%
            </text>
          </g>
        ))}

        {/* Crystallization marker */}
        {crystIdx != null ? (
          <g>
            <line
              x1={xFor(crystIdx)}
              x2={xFor(crystIdx)}
              y1={padT}
              y2={padT + plotH}
              stroke="var(--rubric)"
              strokeWidth="1"
              strokeDasharray="3 3"
              opacity="0.7"
            />
            <text x={Math.min(padL + plotW - 34, xFor(crystIdx) + 4)} y={padT + plotH - 4} className="pad-svg-axis" fill="var(--rubric)">
              cryst L{crystallizationLayer}
            </text>
          </g>
        ) : null}

        {/* Runner curves (J++ mode) */}
        {lensMode === "jpp" ? (
          <>
            <path d={runner2Path} fill="none" stroke="var(--gilt)" strokeWidth="1.4" strokeDasharray="2 3" opacity="0.85" />
            <path d={runner1Path} fill="none" stroke="var(--lapis)" strokeWidth="1.6" strokeDasharray="5 3" opacity="0.92" />
          </>
        ) : null}

        {/* Chosen curve */}
        <path d={chosenPath} fill="none" stroke="var(--rubric)" strokeWidth="2.2" />

        {/* Global attention diamonds along baseline */}
        {layers.map((lr, i) =>
          lr.is_global ? (
            <path
              key={`g-${lr.layer}`}
              d={`M${xFor(i).toFixed(1)},${(padT + plotH + 4).toFixed(1)} l2.6,2.6 l-2.6,2.6 l-2.6,-2.6 Z`}
              fill="var(--lapis)"
              opacity="0.7"
            />
          ) : null,
        )}

        {/* Active hover / selection indicator */}
        {activeIdx != null && activeLayer ? (
          <g>
            <line
              x1={xFor(activeIdx)}
              x2={xFor(activeIdx)}
              y1={padT}
              y2={padT + plotH}
              stroke="var(--ink)"
              strokeWidth="1"
              opacity="0.35"
            />
            <circle
              cx={xFor(activeIdx)}
              cy={yFor(lensMode === "jpp" ? activeLayer.chosen_jpp_prob : activeLayer.chosen_eye_prob)}
              r="3.8"
              fill="var(--rubric)"
              stroke="var(--vellum)"
              strokeWidth="1.2"
            />
          </g>
        ) : null}

        {/* X axis ticks */}
        {Array.from(new Set([0, Math.floor((L - 1) * 0.33), Math.floor((L - 1) * 0.66), L - 1])).map((i) => (
          <text key={`x-${i}`} x={xFor(i)} y={H - 5} textAnchor="middle" className="pad-svg-axis">
            L{layers[i]?.layer_1based ?? i + 1}
          </text>
        ))}

        {/* Invisible hit targets for hover & click */}
        {layers.map((lr, i) => {
          const step = plotW / Math.max(1, L);
          return (
            <rect
              key={`hit-${lr.layer}`}
              x={xFor(i) - step / 2}
              y={padT}
              width={Math.max(4, step)}
              height={plotH}
              fill="transparent"
              style={{ cursor: "pointer" }}
              onMouseEnter={() => setHoverIdx(i)}
              onClick={() => onSelectLayer1(lr.layer_1based)}
            />
          );
        })}
      </svg>

      {/* Legend + live readout strip */}
      <div className="pad-chart-footer">
        <div className="pad-chart-legend">
          <span className="pad-key">
            <span className="pad-line-swatch" style={{ borderTop: "2.2px solid var(--rubric)" }} />
            “{bare(chosenStr)}”
          </span>
          {lensMode === "jpp" && runnerTokens[0] ? (
            <span className="pad-key">
              <span className="pad-line-swatch" style={{ borderTop: "1.8px dashed var(--lapis)" }} />
              “{bare(runnerTokens[0].str)}”
            </span>
          ) : null}
          {lensMode === "jpp" && runnerTokens[1] ? (
            <span className="pad-key">
              <span className="pad-line-swatch" style={{ borderTop: "1.8px dotted var(--gilt)" }} />
              “{bare(runnerTokens[1].str)}”
            </span>
          ) : null}
          <span className="pad-key muted">
            <span className="lapis">◆</span> global attn
          </span>
        </div>

        {activeLayer ? (
          <span className="num muted" style={{ fontSize: 13.5 }}>
            L{activeLayer.layer_1based}: top “{bare((lensMode === "jpp" ? activeLayer.jpp_top[0]?.str : activeLayer.eye_top[0]?.str) ?? "")}” · chosen{" "}
            {pct(lensMode === "jpp" ? activeLayer.chosen_jpp_prob : activeLayer.chosen_eye_prob)} ·{" "}
            {Math.round(activeLayer.ffn_share * 100)}% FFN
          </span>
        ) : null}
      </div>
    </div>
  );
};
