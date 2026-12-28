/**
 * Lower-Layer Input-Side Natural-Firing Census (`natural_firing_4c`, layers 1–30 / L0–L29) for `#/vault`.
 *
 * Exports:
 * - `VaultNaturalFiringSection`: embedded directly inside the Vault's `find` tab whenever the user picks a layer
 *   in 1–30 (where J++ output-side lens labels are held back by the label gate).
 * - `NaturalFiringTabPanel`: dedicated `#/vault` tab (`natural firing`) with an interactive 30-layer bar strip,
 *   per-layer or all-30-layer search (substring & regex), significance & face filters, inline neuron inspector,
 *   and causal audit statistics.
 */
import React, { useEffect, useState } from "react";
import { Apparatus, Rubric } from "../../components/kit";
import {
  NfCausalAuditBlock,
  NfNeuronDetailCard,
  NfPassBadges,
  NfTrackBadge,
} from "../../components/NaturalFiringBadges";
import { href } from "../../router";
import {
  fmtPct,
  fmtQEmp,
  get,
  type NfFilterMode,
  type NfLayersReply,
  type NfNeuronReply,
  type NfSearchReply,
  type NfSortMode,
  type NfUnitRow,
  type NfUnitsReply,
} from "../atlas/api";
import { chipStyle, FaceMark, smallCaps } from "./bits";
import { useVaultUi } from "./ui";

const NF_GRID = "54px 118px 82px minmax(0, 1fr) 92px 86px 96px 146px";

interface InspectorState {
  layer: number;
  n: number;
  loading: boolean;
  data: NfNeuronReply | null;
  error: string | null;
}

const InlineNeuronDrawer: React.FC<{
  inspected: InspectorState;
  onClose: () => void;
}> = ({ inspected, onClose }) => (
  <div className="nf-vault-drawer" role="region" aria-label={`Input-Side Natural-Firing detail for layer ${inspected.layer + 1} neuron ${inspected.n}`}>
    <div className="row-between" style={{ marginBottom: 8 }}>
      <div className="row" style={{ gap: 10, alignItems: "center", flexWrap: "wrap" }}>
        <strong className="num" style={{ fontSize: 19 }}>
          Layer {inspected.layer + 1} · Neuron {inspected.n}
        </strong>
        <a href={href.atlas(inspected.layer + 1, inspected.n)} className="btn-link" style={{ fontSize: 15 }}>
          open in Atlas ↗
        </a>
        <a href={href.neuron(inspected.layer + 1, inspected.n)} className="btn-link" style={{ fontSize: 15 }}>
          neuron folio ↗
        </a>
      </div>
      <button type="button" className="btn-link" onClick={onClose}>
        close detail
      </button>
    </div>
    {inspected.loading ? (
      <p className="muted" style={{ margin: 0, fontSize: 16 }}>
        Reading Input-Side Natural-Firing record…
      </p>
    ) : inspected.error ? (
      <p className="error-line" style={{ margin: 0 }}>
        {inspected.error}
      </p>
    ) : inspected.data ? (
      <NfNeuronDetailCard data={inspected.data} />
    ) : null}
  </div>
);

const NfVaultTable: React.FC<{
  rows: NfUnitRow[];
  showLayer: boolean;
  selectedKey: string | null;
  onInspect: (layer: number, n: number) => void;
}> = ({ rows, showLayer, selectedKey, onInspect }) => (
  <div style={{ overflowX: "auto", paddingBottom: 4 }}>
    <div style={{ minWidth: 960 }} role="table" aria-label="Input-Side Natural-Firing census neurons">
      <div
        role="row"
        style={{
          display: "grid",
          gridTemplateColumns: NF_GRID,
          gap: "0 14px",
          alignItems: "end",
          paddingBottom: 8,
          borderBottom: "1px solid var(--hair)",
          ...smallCaps(14),
          lineHeight: 1.3,
        }}
      >
        <span role="columnheader">rank</span>
        <span role="columnheader">neuron</span>
        <span role="columnheader">face</span>
        <span role="columnheader">input-side firing pattern</span>
        <span role="columnheader">blind 4-choice</span>
        <span role="columnheader">margin</span>
        <span role="columnheader">q_emp</span>
        <span role="columnheader">badges</span>
      </div>
      {rows.map((r) => {
        const active = selectedKey === `${r.layer}:${r.n}`;
        return (
          <div
            key={r.key}
            role="row"
            className={`nf-vault-row${active ? " active" : ""}`}
            style={{
              display: "grid",
              gridTemplateColumns: NF_GRID,
              gap: "0 14px",
              alignItems: "start",
              padding: "12px 6px",
              borderBottom: "1px solid var(--hair-faint)",
              cursor: "pointer",
            }}
            onClick={() => onInspect(r.layer, r.n)}
          >
            <span role="cell" className="num" style={{ fontSize: 16, color: "var(--gilt-text)" }}>
              #{r.rank.toLocaleString()}
            </span>
            <div role="cell" style={{ display: "flex", flexDirection: "column", lineHeight: 1.3 }}>
              <button
                type="button"
                className="btn-link num"
                style={{ fontSize: 17, textAlign: "left", padding: 0 }}
                onClick={(e) => {
                  e.stopPropagation();
                  onInspect(r.layer, r.n);
                }}
              >
                {showLayer ? `L${r.layer + 1} N${r.n}` : `neuron ${r.n}`}
              </button>
              <span className="num" style={{ fontSize: 13.5, color: "var(--muted)" }}>
                <a
                  href={href.atlas(r.layer + 1, r.n)}
                  onClick={(e) => e.stopPropagation()}
                  style={{ color: "inherit" }}
                >
                  Atlas ↗
                </a>
                {" · "}
                <a
                  href={href.neuron(r.layer + 1, r.n, r.sign === "+" ? 1 : -1)}
                  onClick={(e) => e.stopPropagation()}
                  style={{ color: "inherit" }}
                >
                  folio
                </a>
              </span>
            </div>
            <div role="cell" style={{ display: "flex", alignItems: "center", gap: 6, paddingTop: 2 }}>
              <FaceMark face={r.sign === "+" ? 1 : -1} />
              <span style={{ fontSize: 15 }}>{r.face}</span>
            </div>
            <div role="cell" style={{ fontSize: 16.5, lineHeight: 1.45, color: "var(--ink)", minWidth: 0 }}>
              {r.name ? <strong style={{ marginRight: 6 }}>{r.name}</strong> : null}
              {r.pattern}
            </div>
            <span role="cell" className="num" style={{ fontSize: 16 }}>
              {r.own_right}/{r.n_items}
              <span style={{ display: "block", fontSize: 13, color: "var(--muted)" }}>{fmtPct(r.accuracy, 0)}</span>
            </span>
            <span role="cell" className="num" style={{ fontSize: 16 }}>
              {r.own_margin.toFixed(2)}
            </span>
            <span role="cell" className="num" style={{ fontSize: 15.5 }}>
              {fmtQEmp(r.q_emp)}
            </span>
            <div role="cell">
              <NfPassBadges row={r} />
            </div>
          </div>
        );
      })}
    </div>
  </div>
);

/** Embedded section shown inside `#/vault` → `find` whenever the chosen layer is 1–30 (L0–L29). */
export const VaultNaturalFiringSection: React.FC<{ layer: number }> = ({ layer }) => {
  const [qInput, setQInput] = useState("");
  const [qDebounced, setQDebounced] = useState("");
  const [regex, setRegex] = useState(false);
  const [filter, setFilter] = useState<NfFilterMode>("all");
  const [face, setFace] = useState<"both" | "pos" | "neg">("both");
  const [sort, setSort] = useState<NfSortMode>("q_emp");
  const [reply, setReply] = useState<NfUnitsReply | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [inspected, setInspected] = useState<InspectorState | null>(null);

  useEffect(() => {
    const t = window.setTimeout(() => setQDebounced(qInput), 220);
    return () => window.clearTimeout(t);
  }, [qInput]);

  useEffect(() => {
    setInspected(null);
  }, [layer]);

  const fetchPage = async (offset: number, append: boolean, signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    try {
      const res = await get<NfUnitsReply>(
        "/api/atlas/census/natural_firing/units",
        {
          layer,
          q: qDebounced.trim() || undefined,
          regex: regex ? "true" : undefined,
          filter,
          face,
          sort,
          offset,
          limit: 50,
        },
        signal,
      );
      setReply((prev) => (append && prev ? { ...res, offset: 0, rows: [...prev.rows, ...res.rows] } : res));
    } catch (e) {
      if ((e as Error)?.name === "AbortError") return;
      setError((e as Error).message || "Could not load Input-Side Natural-Firing census.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const ctl = new AbortController();
    void fetchPage(0, false, ctl.signal);
    return () => ctl.abort();
  }, [layer, qDebounced, regex, filter, face, sort]); // eslint-disable-line react-hooks/exhaustive-deps

  const inspectNeuron = async (l: number, n: number) => {
    setInspected({ layer: l, n, loading: true, data: null, error: null });
    try {
      const d = await get<NfNeuronReply>("/api/atlas/census/natural_firing/neuron", { layer: l, n });
      setInspected({ layer: l, n, loading: false, data: d, error: null });
    } catch (e) {
      setInspected({ layer: l, n, loading: false, data: null, error: (e as Error).message });
    }
  };

  return (
    <section
      aria-labelledby="vault-nf-section-head"
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 16,
        paddingTop: 22,
        borderTop: "1px solid var(--hair)",
      }}
    >
      <div className="row-between" style={{ flexWrap: "wrap", gap: 10 }}>
        <div className="row" style={{ gap: 10, alignItems: "center", flexWrap: "wrap" }}>
          <h3 className="h-sub" id="vault-nf-section-head" style={{ margin: 0 }}>
            layer {layer + 1} · validated lower-layer census
          </h3>
          <NfTrackBadge />
        </div>
        {reply?.available ? (
          <span className="num" style={{ fontSize: 15, color: "var(--muted)" }}>
            {reply.matched.toLocaleString()} matching · {reply.total.toLocaleString()} named union in layer {layer + 1}
          </span>
        ) : null}
      </div>

      <Rubric style={{ maxWidth: 820, margin: 0 }}>
        Below layer 41 the J++ output lens is held back by the label gate. For layers 1–30 (L0–L29), Theodolite’s{" "}
        <strong>Input-Side Natural-Firing</strong> census (<code>natural_firing_4c</code>) records what input contexts
        make each neuron fire on unseen corpus text — blind 4-choice judged and counterfactually audited. Click any row
        for its full record and layer causal audit.
      </Rubric>

      {reply?.stale ? (
        <p className="error-line" style={{ margin: 0 }}>
          {reply.stale}
        </p>
      ) : null}

      {reply?.summary ? <NfCausalAuditBlock summary={reply.summary} /> : null}

      <div className="row" style={{ gap: 10, flexWrap: "wrap", alignItems: "center" }}>
        <input
          type="text"
          className="input-line"
          aria-label={`Search layer ${layer + 1} Input-Side Natural-Firing patterns`}
          placeholder={regex ? "regex over pattern (e.g. \\bYork\\b)" : `search layer ${layer + 1} patterns, neuron #, or name…`}
          value={qInput}
          onChange={(e) => setQInput(e.target.value)}
          style={{ flex: "1 1 260px", maxWidth: 440, fontSize: 17 }}
        />
        <button
          type="button"
          className={`nf-regex-btn${regex ? " on" : ""}`}
          aria-pressed={regex}
          title="Toggle regular expression search"
          onClick={() => setRegex((v) => !v)}
        >
          .* regex
        </button>
        <div role="group" aria-label="Significance filter" style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          {(
            [
              ["all", "union"],
              ["emp_q05", "emp q≤0.05"],
              ["margin_fdp05", "margin fdp05"],
              ["both", "both"],
            ] as const
          ).map(([v, label]) => (
            <button
              key={v}
              type="button"
              aria-pressed={filter === v}
              onClick={() => setFilter(v)}
              style={chipStyle(filter === v, { fontSize: 14.5, padding: "4px 10px" })}
            >
              {label}
            </button>
          ))}
        </div>
        <div role="group" aria-label="Face filter" style={{ display: "flex", gap: 4 }}>
          {(
            [
              ["both", "±"],
              ["pos", "+"],
              ["neg", "−"],
            ] as const
          ).map(([v, label]) => (
            <button
              key={v}
              type="button"
              aria-pressed={face === v}
              onClick={() => setFace(v)}
              style={chipStyle(face === v, { fontSize: 14.5, padding: "4px 10px" })}
            >
              {label}
            </button>
          ))}
        </div>
        <select
          className="atlas-select"
          aria-label="Sort neurons"
          value={sort}
          onChange={(e) => setSort(e.target.value as NfSortMode)}
          style={{ fontSize: 15 }}
        >
          <option value="q_emp">sort: q_emp</option>
          <option value="margin">sort: margin</option>
          <option value="accuracy">sort: accuracy</option>
          <option value="neuron">sort: neuron #</option>
        </select>
      </div>

      {error ? <p className="error-line">{error}</p> : null}
      {inspected ? <InlineNeuronDrawer inspected={inspected} onClose={() => setInspected(null)} /> : null}

      {loading && !reply ? (
        <p className="muted" style={{ fontSize: 16 }}>
          Reading layer {layer + 1} Input-Side Natural-Firing census…
        </p>
      ) : reply && !reply.available ? (
        <p className="muted" style={{ fontSize: 16 }}>
          Input-Side Natural-Firing census data is not enabled on this server instance.
        </p>
      ) : reply && reply.rows.length ? (
        <>
          <NfVaultTable
            rows={reply.rows}
            showLayer={false}
            selectedKey={inspected ? `${inspected.layer}:${inspected.n}` : null}
            onInspect={(l, n) => void inspectNeuron(l, n)}
          />
          {reply.has_more ? (
            <div>
              <button
                type="button"
                className="btn-ghost"
                disabled={loading}
                onClick={() => void fetchPage(reply.rows.length, true)}
              >
                {loading ? "loading…" : `load more (${(reply.matched - reply.rows.length).toLocaleString()} remaining)`}
              </button>
            </div>
          ) : null}
        </>
      ) : (
        <p className="muted" style={{ fontSize: 16 }}>
          No neurons matched that filter in layer {layer + 1}.
        </p>
      )}
    </section>
  );
};

/** Standalone `#/vault` tab (`natural firing`) for browsing and searching all 30 lower layers L0–L29. */
export const NaturalFiringTabPanel: React.FC = () => {
  const ui = useVaultUi();
  const layer = Math.max(0, Math.min(29, ui.nfLayer - 1));
  const [scope, setScope] = useState<"layer" | "all">("layer");
  const [overview, setOverview] = useState<NfLayersReply | null>(null);
  const [qInput, setQInput] = useState("");
  const [qDebounced, setQDebounced] = useState("");
  const [regex, setRegex] = useState(false);
  const [filter, setFilter] = useState<NfFilterMode>("all");
  const [face, setFace] = useState<"both" | "pos" | "neg">("both");
  const [sort, setSort] = useState<NfSortMode>("q_emp");
  const [layerReply, setLayerReply] = useState<NfUnitsReply | null>(null);
  const [searchReply, setSearchReply] = useState<NfSearchReply | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [inspected, setInspected] = useState<InspectorState | null>(null);

  useEffect(() => {
    let live = true;
    get<NfLayersReply>("/api/atlas/census/natural_firing/layers")
      .then((d) => live && setOverview(d))
      .catch(() => undefined);
    return () => {
      live = false;
    };
  }, []);

  useEffect(() => {
    const t = window.setTimeout(() => setQDebounced(qInput), 220);
    return () => window.clearTimeout(t);
  }, [qInput]);

  const fetchList = async (offset: number, append: boolean, signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    try {
      if (scope === "all") {
        if (!qDebounced.trim()) {
          setSearchReply(null);
          setLoading(false);
          return;
        }
        const res = await get<NfSearchReply>(
          "/api/atlas/census/natural_firing/search",
          {
            q: qDebounced.trim(),
            regex: regex ? "true" : undefined,
            filter,
            face,
            offset,
            limit: 60,
          },
          signal,
        );
        setSearchReply((prev) =>
          append && prev ? { ...res, offset: 0, results: [...prev.results, ...res.results] } : res,
        );
      } else {
        const res = await get<NfUnitsReply>(
          "/api/atlas/census/natural_firing/units",
          {
            layer,
            q: qDebounced.trim() || undefined,
            regex: regex ? "true" : undefined,
            filter,
            face,
            sort,
            offset,
            limit: 60,
          },
          signal,
        );
        setLayerReply((prev) => (append && prev ? { ...res, offset: 0, rows: [...prev.rows, ...res.rows] } : res));
      }
    } catch (e) {
      if ((e as Error)?.name === "AbortError") return;
      setError((e as Error).message || "Could not query Input-Side Natural-Firing census.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const ctl = new AbortController();
    void fetchList(0, false, ctl.signal);
    return () => ctl.abort();
  }, [scope, layer, qDebounced, regex, filter, face, sort]); // eslint-disable-line react-hooks/exhaustive-deps

  const inspectNeuron = async (l: number, n: number) => {
    setInspected({ layer: l, n, loading: true, data: null, error: null });
    try {
      const d = await get<NfNeuronReply>("/api/atlas/census/natural_firing/neuron", { layer: l, n });
      setInspected({ layer: l, n, loading: false, data: d, error: null });
    } catch (e) {
      setInspected({ layer: l, n, loading: false, data: null, error: (e as Error).message });
    }
  };

  const layers = overview?.layers ?? [];
  const maxQ05 = Math.max(1, ...layers.map((x) => x.yield_whole?.emp_q05_count ?? 0));
  const activeRows = scope === "all" ? (searchReply?.results ?? []) : (layerReply?.rows ?? []);
  const hasMore = scope === "all" ? !!searchReply?.has_more : !!layerReply?.has_more;
  const remaining =
    scope === "all"
      ? (searchReply?.total ?? 0) - activeRows.length
      : (layerReply?.matched ?? 0) - activeRows.length;

  return (
    <section
      role="tabpanel"
      id="panel-firing"
      aria-labelledby="tab-firing"
      style={{ paddingTop: 34, display: "flex", flexDirection: "column", gap: 26 }}
    >
      <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        <div className="row" style={{ gap: 12, alignItems: "center", flexWrap: "wrap" }}>
          <h2 className="h-sec" style={{ margin: 0 }}>
            ii · lower-layer input-side natural-firing census (layers 1–30)
          </h2>
          <NfTrackBadge />
        </div>
        {overview?.available ? (
          <p className="num" style={{ margin: 0, fontSize: 17, color: "var(--muted)" }}>
            <strong style={{ color: "var(--ink)" }}>{overview.n_layers}</strong> layers (L0–L29) ·{" "}
            <strong style={{ color: "var(--ink)" }}>{overview.total_emp_q05.toLocaleString()}</strong> emp q≤0.05 ·{" "}
            <strong style={{ color: "var(--ink)" }}>{overview.total_margin_fdp05.toLocaleString()}</strong> margin
            fdp05 ·{" "}
            <strong style={{ color: "var(--ink)" }}>{overview.total_named_union.toLocaleString()}</strong> named union
          </p>
        ) : null}
        <Rubric style={{ maxWidth: 820, margin: 0 }}>
          In Gemma-4-31B’s first thirty layers, single-neuron output pushes rarely shift the final vocabulary directly.
          Instead, this census reads <strong>what input context makes each neuron fire</strong> on unseen corpus text
          (4-choice blind-judged against same-token near-misses, calibrated against 2,048 deranged nulls, and audited
          with counterfactual texts). Output-side push results live on layers 31–60 in the Atlas.
        </Rubric>
      </div>

      {layers.length ? (
        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          <div className="row-between">
            <span style={{ ...smallCaps(14) }}>yield across layers 1–30 (click a bar to inspect that layer)</span>
            <span className="num" style={{ fontSize: 14, color: "var(--muted)" }}>
              selected: layer {layer + 1} (L{layer})
            </span>
          </div>
          <div className="atlas-depth many" role="group" aria-label="Lower-layer Input-Side Natural-Firing yield by layer">
            {layers.map((s, i) => {
              const q05 = s.yield_whole?.emp_q05_count ?? 0;
              const union = s.yield_whole?.named_union_count ?? q05;
              const on = scope === "layer" && s.layer === layer;
              const numbered = i === 0 || i === layers.length - 1 || (s.layer + 1) % 5 === 0 || on;
              return (
                <button
                  key={s.layer}
                  type="button"
                  className={`nf${on ? " on" : ""}`}
                  title={`Layer ${s.layer + 1} (L${s.layer}): ${q05.toLocaleString()} emp q≤0.05 (${fmtPct(s.yield_whole?.emp_q05_of_layer)}), ${union.toLocaleString()} union · audit fire ${fmtPct(s.causality_audit?.fire_rate)} vs quiet ${fmtPct(s.causality_audit?.quiet_fire_rate)}`}
                  onClick={() => {
                    setScope("layer");
                    ui.set({ nfLayer: s.layer + 1 });
                    setInspected(null);
                  }}
                >
                  <span className="bar" style={{ height: `${Math.round(4 + 34 * (q05 / maxQ05))}px` }} />
                  <span className="no">{numbered ? s.layer + 1 : "\u00a0"}</span>
                </button>
              );
            })}
          </div>
        </div>
      ) : null}

      <div className="row" style={{ gap: 10, flexWrap: "wrap", alignItems: "center" }}>
        <div role="group" aria-label="Search scope" style={{ display: "flex", gap: 6 }}>
          <button
            type="button"
            aria-pressed={scope === "layer"}
            onClick={() => setScope("layer")}
            style={chipStyle(scope === "layer", { fontSize: 15, padding: "5px 12px" })}
          >
            layer {layer + 1}
          </button>
          <button
            type="button"
            aria-pressed={scope === "all"}
            onClick={() => setScope("all")}
            style={chipStyle(scope === "all", { fontSize: 15, padding: "5px 12px" })}
          >
            all layers 1–30
          </button>
        </div>

        <input
          type="text"
          className="input-line"
          aria-label="Search Input-Side Natural-Firing pattern descriptions"
          placeholder={
            scope === "all"
              ? regex
                ? "regex across all 30 layers (e.g. \\bNew York\\b)"
                : "search across all 200,928 lower-layer descriptions (e.g. New York, citations, Python)…"
              : regex
                ? `regex in layer ${layer + 1}…`
                : `filter layer ${layer + 1} patterns, neuron #, or name…`
          }
          value={qInput}
          onChange={(e) => setQInput(e.target.value)}
          style={{ flex: "1 1 280px", fontSize: 17 }}
        />

        <button
          type="button"
          className={`nf-regex-btn${regex ? " on" : ""}`}
          aria-pressed={regex}
          onClick={() => setRegex((v) => !v)}
        >
          .* regex
        </button>

        <div role="group" aria-label="Significance filter" style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          {(
            [
              ["all", "union"],
              ["emp_q05", "emp q≤0.05"],
              ["margin_fdp05", "margin fdp05"],
              ["both", "both"],
            ] as const
          ).map(([v, label]) => (
            <button
              key={v}
              type="button"
              aria-pressed={filter === v}
              onClick={() => setFilter(v)}
              style={chipStyle(filter === v, { fontSize: 14.5, padding: "4px 10px" })}
            >
              {label}
            </button>
          ))}
        </div>

        <div role="group" aria-label="Face filter" style={{ display: "flex", gap: 4 }}>
          {(
            [
              ["both", "±"],
              ["pos", "+"],
              ["neg", "−"],
            ] as const
          ).map(([v, label]) => (
            <button
              key={v}
              type="button"
              aria-pressed={face === v}
              onClick={() => setFace(v)}
              style={chipStyle(face === v, { fontSize: 14.5, padding: "4px 10px" })}
            >
              {label}
            </button>
          ))}
        </div>

        {scope === "layer" ? (
          <select
            className="atlas-select"
            aria-label="Sort neurons"
            value={sort}
            onChange={(e) => setSort(e.target.value as NfSortMode)}
            style={{ fontSize: 15 }}
          >
            <option value="q_emp">sort: q_emp</option>
            <option value="margin">sort: margin</option>
            <option value="accuracy">sort: accuracy</option>
            <option value="neuron">sort: neuron #</option>
          </select>
        ) : null}
      </div>

      {scope === "all" && !qDebounced.trim() ? (
        <div className="row" style={{ gap: 8, flexWrap: "wrap", alignItems: "center" }}>
          <span style={{ fontSize: 15, color: "var(--muted)" }}>try searching across all 30 layers:</span>
          {["New York", "citations", "Python", "French", "quotation", "scientific"].map((term) => (
            <button
              key={term}
              type="button"
              onClick={() => setQInput(term)}
              style={chipStyle(false, { fontSize: 15, fontStyle: "italic", padding: "4px 12px" })}
            >
              “{term}”
            </button>
          ))}
        </div>
      ) : null}

      {scope === "layer" && layerReply?.summary ? <NfCausalAuditBlock summary={layerReply.summary} /> : null}
      {error ? <p className="error-line">{error}</p> : null}
      {inspected ? <InlineNeuronDrawer inspected={inspected} onClose={() => setInspected(null)} /> : null}

      {loading && !activeRows.length ? (
        <p className="muted" style={{ fontSize: 16 }}>
          Reading Input-Side Natural-Firing census…
        </p>
      ) : scope === "all" && !qDebounced.trim() ? (
        <p className="muted" style={{ fontSize: 16 }}>
          Type a concept above (or click an example chip) to search all 200,928 lower-layer pattern descriptions at
          once, or switch back to “layer {layer + 1}” to browse its ranked list.
        </p>
      ) : activeRows.length ? (
        <>
          <div className="row-between">
            <h3 className="h-sub" style={{ margin: 0 }}>
              {scope === "all" ? `matches across layers 1–30` : `layer ${layer + 1} · ranked natural-firing neurons`}
            </h3>
            <span className="num" style={{ fontSize: 15, color: "var(--muted)" }}>
              {scope === "all"
                ? `showing ${activeRows.length.toLocaleString()} of ${(searchReply?.total ?? 0).toLocaleString()} matches`
                : `showing ${activeRows.length.toLocaleString()} of ${(layerReply?.matched ?? 0).toLocaleString()} (${(layerReply?.total ?? 0).toLocaleString()} union)`}
            </span>
          </div>
          <NfVaultTable
            rows={activeRows}
            showLayer={scope === "all"}
            selectedKey={inspected ? `${inspected.layer}:${inspected.n}` : null}
            onInspect={(l, n) => void inspectNeuron(l, n)}
          />
          {hasMore ? (
            <div>
              <button
                type="button"
                className="btn-ghost"
                disabled={loading}
                onClick={() => void fetchList(activeRows.length, true)}
              >
                {loading ? "loading…" : `load more (${remaining.toLocaleString()} remaining)`}
              </button>
            </div>
          ) : null}
        </>
      ) : (
        <p className="muted" style={{ fontSize: 16 }}>
          No neurons matched that query.
        </p>
      )}

      <Apparatus title="lower-layer natural-firing census (natural_firing_4c)" label="Apparatus for lower-layer natural-firing census">
        <dl className="dl">
          <dt>track &amp; scope</dt>
          <dd>
            <span className="mono-wrap">natural_firing_4c</span> (kit <span className="mono-wrap">nf-2</span>):
            Input-Side Natural-Firing across layers 1–30 (0-indexed L0–L29) of{" "}
            <span className="mono-wrap">google/gemma-4-31B-it-qat-w4a16-ct</span>. Distinct from the L30–L59 Output-Side
            Push census (<span className="mono-wrap">track: &quot;push&quot;</span>).
          </dd>
          <dt>judging &amp; calibration</dt>
          <dd>
            Each eligible neuron face is described from training-half passages (<span className="mono-wrap">doc_h0</span>)
            and blind 4-choice judged on unseen document-disjoint passages (<span className="mono-wrap">doc_h1</span>)
            paired against 3 same-token quiet near-misses. Empirical FDR (<span className="mono-wrap">q_emp</span>) and
            margin FDP (<span className="mono-wrap">margin_fdp05</span>) are calibrated against 2,048 deranged same-layer
            nulls.
          </dd>
          <dt>counterfactual audit</dt>
          <dd>
            128 faces per layer are audited with model-generated firing, quiet near-miss, and other-face counterfactual
            texts (<span className="mono-wrap">behind_3ctx</span> on L0–L22, <span className="mono-wrap">written_long</span>{" "}
            on L23–L29), verifying that descriptions predict causal input activation well above quiet near-misses.
          </dd>
        </dl>
      </Apparatus>
    </section>
  );
};
