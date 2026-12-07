import React from "react";
import { bare as rawBare } from "../../lib/words";
import type { LayerReading } from "./types";

const bare = (s: string | null | undefined) => rawBare(s?.replace(/\u2581/g, " "));

interface TrajectorySvgProps {
  layers: LayerReading[];
  selectedLayer1: number | null;
  onSelectLayer1: (layer1: number) => void;
}

export const TrajectorySvg: React.FC<TrajectorySvgProps> = ({
  layers,
  selectedLayer1,
  onSelectLayer1,
}) => {
  const L = layers.length;
  if (L === 0) return null;

  const W = 540;
  const H = 172;
  const padX = 28;
  const padY = 20;
  const plotW = W - padX * 2;
  const plotH = H - padY * 2;

  const px = (x: number) => padX + ((Math.max(-1, Math.min(1, x)) + 1) / 2) * plotW;
  const py = (y: number) => padY + ((1 - Math.max(-1, Math.min(1, y))) / 2) * plotH;

  const stations = Array.from(
    new Set([0, Math.floor((L - 1) * 0.33), Math.floor((L - 1) * 0.66), L - 1]),
  );

  const colorAt = (i: number) => {
    const frac = i / Math.max(1, L - 1);
    if (frac < 0.34) return "#9E9281";
    if (frac < 0.72) return "#A07A2E";
    return "#8F2B1E";
  };

  return (
    <div className="pad-chart-card">
      <div className="row-between" style={{ marginBottom: 6 }}>
        <span className="h-sub">2d j-space path (pca projection)</span>
        <span className="muted italic" style={{ fontSize: 13.5 }}>
          early (muted) → mid (gilt) → final (rubric) · click any layer node
        </span>
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="pad-svg"
        role="img"
        aria-label={`2D J-space path across ${L} layers`}
      >
        {/* Crosshair axes */}
        <line x1={padX} x2={W - padX} y1={H / 2} y2={H / 2} stroke="var(--hair-faint)" strokeWidth="1" />
        <line x1={W / 2} x2={W / 2} y1={padY} y2={H - padY} stroke="var(--hair-faint)" strokeWidth="1" />

        {/* Colored segments */}
        {layers.slice(0, -1).map((lr, i) => {
          const next = layers[i + 1];
          return (
            <line
              key={`seg-${lr.layer}`}
              x1={px(lr.j2d[0])}
              y1={py(lr.j2d[1])}
              x2={px(next.j2d[0])}
              y2={py(next.j2d[1])}
              stroke={colorAt(i)}
              strokeWidth="2"
              strokeLinecap="round"
            />
          );
        })}

        {/* Layer nodes */}
        {layers.map((lr, i) => {
          const cx = px(lr.j2d[0]);
          const cy = py(lr.j2d[1]);
          const isSel = selectedLayer1 === lr.layer_1based;
          const isKey = stations.includes(i);
          return (
            <g
              key={`node-${lr.layer}`}
              style={{ cursor: "pointer" }}
              onClick={() => onSelectLayer1(lr.layer_1based)}
            >
              <circle
                cx={cx}
                cy={cy}
                r={isSel ? 5.2 : isKey ? 3.8 : lr.is_global ? 3 : 2}
                fill={isSel ? "var(--rubric)" : lr.is_global ? "var(--lapis)" : colorAt(i)}
                stroke={isSel || isKey ? "var(--vellum)" : "none"}
                strokeWidth="1.2"
              >
                <title>
                  L{lr.layer_1based}: “{bare(lr.jpp_top[0]?.str ?? "")}” ({Math.round(lr.ffn_share * 100)}% FFN)
                </title>
              </circle>
              {isKey ? (
                <text
                  x={cx}
                  y={cy - 8}
                  textAnchor="middle"
                  className="pad-svg-axis"
                  fill="var(--ink)"
                >
                  L{lr.layer_1based}
                </text>
              ) : null}
            </g>
          );
        })}
      </svg>
    </div>
  );
};
