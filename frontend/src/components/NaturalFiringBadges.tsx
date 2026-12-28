/**
 * Shared editorial badges, layer causal-audit summary, and neuron detail card for the
 * Lower-Layer Input-Side Natural-Firing Census (`natural_firing_4c`, L0–L29 / page layers 1–30).
 *
 * Reused across `#/atlas` (LeftPanel, CensusTab, DetailsTab) and `#/vault` (FindPanel, NaturalFiringPanel)
 * so Input-Side Natural-Firing is always visually distinct from Output-Side Push (L30–L59) while
 * honoring Theodolite's vellum/ink/rubric/gilt/lapis typography and Rubrics/Apparatus toggle.
 */
import React from "react";
import { IfApparatus, Rubric } from "./kit";
import {
  fmtPct,
  fmtQEmp,
  type NfLayerSummary,
  type NfNeuronReply,
  type NfUnitRow,
} from "../screens/atlas/api";

export const NfTrackBadge: React.FC<{ compact?: boolean }> = ({ compact = false }) => (
  <span
    className="nf-badge input"
    title="Input-Side Natural-Firing census (natural_firing_4c, L0–L29): describes what input context makes a neuron fire on corpus text — not what pushing it writes at the output"
  >
    {compact ? "Input-Side Firing" : "Input-Side Natural-Firing"}
  </span>
);

export const PushTrackBadge: React.FC<{ compact?: boolean }> = ({ compact = false }) => (
  <span
    className="nf-badge push"
    title="Output-Side Push census (L30–L59): words the model wrote more often when this neuron was pushed"
  >
    {compact ? "Output-Side Push" : "Output-Side Push"}
  </span>
);

export const NfPassBadges: React.FC<{
  row: Pick<NfUnitRow, "pass_emp_q05" | "pass_margin_fdp05" | "pass_emp_q10" | "pass_acc_fdp05">;
  compact?: boolean;
}> = ({ row, compact = false }) => (
  <span className="nf-badge-group">
    {row.pass_emp_q05 ? (
      <span className="nf-badge q05" title="Passes empirical Benjamini-Hochberg FDR q <= 0.05 against 2,048 deranged same-layer nulls">
        emp q≤0.05
      </span>
    ) : null}
    {row.pass_margin_fdp05 ? (
      <span className="nf-badge margin" title="Passes 2,048-control empirical margin FDP <= 0.05">
        margin fdp05
      </span>
    ) : null}
    {!compact && row.pass_acc_fdp05 ? (
      <IfApparatus>
        <span className="nf-badge acc" title="Passes 2,048-control empirical accuracy FDP <= 0.05">
          acc fdp05
        </span>
      </IfApparatus>
    ) : null}
  </span>
);

export const NfCausalAuditBlock: React.FC<{
  summary: NfLayerSummary | null | undefined;
  compact?: boolean;
}> = ({ summary, compact = false }) => {
  if (!summary) return null;
  const ca = summary.causality_audit ?? {};
  const cond = summary.causality_cond_whole_q05 ?? {};
  const yw = summary.yield_whole ?? {};
  const jw = summary.judge_whole ?? {};
  const cfg = summary.config ?? {};
  const prov = summary.provenance;
  const modeLabel =
    ca.mode === "behind_3ctx"
      ? "behind_3ctx (counterfactual endings behind 3 contexts)"
      : ca.mode === "written_long"
        ? "written_long (3+3 full-length counterfactuals)"
        : (ca.mode ?? cfg.causal_mode ?? "counterfactual audit");
  const wilcoxon =
    ca.wilcoxon_fire_gt_quiet_p != null
      ? ca.wilcoxon_fire_gt_quiet_p < 1e-3
        ? ca.wilcoxon_fire_gt_quiet_p.toExponential(1)
        : ca.wilcoxon_fire_gt_quiet_p.toFixed(4)
      : "—";

  return (
    <div className="nf-audit-block">
      <div className="nf-audit-bar">
        <span>
          <strong>Layer {summary.layer + 1} yield</strong>:{" "}
          <span className="num">{(yw.emp_q05_count ?? 0).toLocaleString()}</span> emp q≤0.05 (
          {fmtPct(yw.emp_q05_of_layer)}) ·{" "}
          <span className="num">{(yw.margin_fdp05_count ?? 0).toLocaleString()}</span> margin fdp05 ·{" "}
          <span className="num">{(yw.named_union_count ?? 0).toLocaleString()}</span> union
        </span>
        {ca.faces ? (
          <span>
            <strong>Causal audit</strong> ({ca.mode ?? cfg.causal_mode ?? "audit"}, {ca.faces} faces): fire{" "}
            <span className="num">{fmtPct(ca.fire_rate)}</span> vs quiet{" "}
            <span className="num">{fmtPct(ca.quiet_fire_rate)}</span>
            {cond.pass_emp_q05 ? (
              <>
                {" "}
                · among emp q≤0.05: <span className="num">{fmtPct(cond.pass_emp_q05.fire_rate)}</span> fire vs{" "}
                <span className="num">{fmtPct(cond.pass_emp_q05.quiet_rate)}</span> quiet (pair win{" "}
                <span className="num">{fmtPct(cond.pass_emp_q05.pair_win)}</span>)
              </>
            ) : null}
          </span>
        ) : null}
      </div>

      <IfApparatus>
        <div className="nf-apparatus-box">
          {!compact ? (
            <table className="atlas-dtable">
              <thead>
                <tr>
                  <th style={{ textAlign: "left" }}>layer {summary.layer + 1} audit &amp; judging metric</th>
                  <th className="num">value</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>blind 4-choice accuracy (own vs 2,048 deranged nulls)</td>
                  <td className="num">
                    {fmtPct(jw.own_share)} vs {fmtPct(jw.null_share)} (lead +{fmtPct(jw.own_minus_null)})
                  </td>
                </tr>
                <tr>
                  <td>strict near-miss accuracy (own vs null) · margin AUC</td>
                  <td className="num">
                    {fmtPct(jw.strict_own_share)} vs {fmtPct(jw.strict_null_share)} · AUC{" "}
                    {jw.margin_auc != null ? jw.margin_auc.toFixed(3) : "—"}
                  </td>
                </tr>
                <tr>
                  <td>eligible faces (≥8 held-out items) · null q≤0.05 rate</td>
                  <td className="num">
                    {(summary.faces_ge8 ?? 0).toLocaleString()} / {(summary.total_neurons ?? 21504).toLocaleString()} · null{" "}
                    {fmtPct(yw.null_q05_rate, 2)}
                  </td>
                </tr>
                <tr>
                  <td>counterfactual mode · mean fire / quiet / other rel</td>
                  <td className="num">
                    {modeLabel} · {ca.mean_fire_rel?.toFixed(3) ?? "—"} / {ca.mean_quiet_rel?.toFixed(3) ?? "—"} /{" "}
                    {ca.mean_other_rel?.toFixed(3) ?? "—"}
                  </td>
                </tr>
                <tr>
                  <td>paired fire &gt; quiet · Wilcoxon p · clean 2/3 &amp; 0 quiet</td>
                  <td className="num">
                    {fmtPct(ca.paired_fire_gt_quiet_rate)} · p={wilcoxon} · {fmtPct(ca.clean_2of3_0quiet_rate)}
                  </td>
                </tr>
                {cond.pass_emp_q05 && cond.fail_emp_q05 ? (
                  <tr>
                    <td>conditional audit: pass emp q≤0.05 (n={cond.pass_emp_q05.n}) vs fail (n={cond.fail_emp_q05.n})</td>
                    <td className="num">
                      fire {fmtPct(cond.pass_emp_q05.fire_rate)} vs {fmtPct(cond.fail_emp_q05.fire_rate)} · pair win{" "}
                      {fmtPct(cond.pass_emp_q05.pair_win)} vs {fmtPct(cond.fail_emp_q05.pair_win)}
                    </td>
                  </tr>
                ) : null}
              </tbody>
            </table>
          ) : (
            <p className="muted atlas-small" style={{ margin: "4px 0 0" }}>
              Judging: {fmtPct(jw.own_share)} own vs {fmtPct(jw.null_share)} null (margin AUC{" "}
              {jw.margin_auc?.toFixed(3) ?? "—"}, strict lead +{fmtPct(jw.strict_lead)}). Audit ({modeLabel}): paired
              fire&gt;quiet {fmtPct(ca.paired_fire_gt_quiet_rate)}, Wilcoxon p={wilcoxon}, mean rel{" "}
              {ca.mean_fire_rel?.toFixed(2) ?? "—"} vs quiet {ca.mean_quiet_rel?.toFixed(2) ?? "—"} vs other{" "}
              {ca.mean_other_rel?.toFixed(2) ?? "—"}, own holds ≥{cfg.min_rel ?? 0.5}:{" "}
              {fmtPct(ca.own_holds_ge_minrel)}.
            </p>
          )}
          <p className="muted atlas-small" style={{ margin: "4px 0 0" }}>
            track <code>natural_firing_4c</code> · kit {summary.kit_version ?? "nf-2"} · regime{" "}
            {cfg.regime ?? "—"} · ctx_before {cfg.ctx_before ?? "—"} · judge prefix{" "}
            <code>{summary.judge_prefix ?? "Answer:"}</code>
            {prov?.card ? ` · verified on ${prov.card}${prov.exact_match ? " (exact spot-check)" : ""}` : ""}
          </p>
        </div>
      </IfApparatus>
    </div>
  );
};

export const NfNeuronDetailCard: React.FC<{
  data: NfNeuronReply;
  compact?: boolean;
  showRubric?: boolean;
}> = ({ data, compact = false, showRubric = true }) => {
  const faces = data.faces ?? [];
  return (
    <div className="nf-card">
      <div className="nf-card-head">
        <NfTrackBadge />
        <span className="muted atlas-small">
          Layer {data.layer + 1} (L{data.layer}) · Neuron {data.n} · track <code>natural_firing_4c</code>
        </span>
      </div>

      {data.stale ? (
        <p className="red atlas-small" style={{ margin: "4px 0" }}>
          {data.stale}
        </p>
      ) : null}

      {showRubric ? (
        <Rubric style={{ fontSize: compact ? 14 : 15, margin: "4px 0 8px" }}>
          Describes <strong>what input context makes this neuron fire</strong> on unseen corpus text (blind 4-choice
          judged against same-token near-misses and calibrated against 2,048 deranged same-layer nulls). This is an
          input-side firing description — not an output-side push effect.
        </Rubric>
      ) : null}

      {faces.length ? (
        <div className="nf-faces-list">
          {faces.map((fc) => (
            <div key={fc.key} className={`atlas-face-box ${fc.sign === "+" ? "up" : "down"} nf-face-card`}>
              <div className="nf-face-top">
                <span className={`atlas-sgn ${fc.sign === "+" ? "up" : "down"}`}>
                  {fc.sign === "+" ? "+ face (pos)" : "− face (neg)"}
                </span>
                <span className="muted atlas-small num">
                  #{fc.rank.toLocaleString()} of {data.n_layer_named.toLocaleString()} · <code>{fc.key}</code>
                </span>
                <NfPassBadges row={fc} compact={compact} />
              </div>

              <blockquote className="nf-pattern">{fc.pattern}</blockquote>

              <div className="nf-metrics num">
                <span>
                  <span className="nf-mlab">blind 4-choice</span>{" "}
                  <strong>
                    {fc.own_right}/{fc.n_items}
                  </strong>{" "}
                  ({fmtPct(fc.accuracy, 0)})
                </span>
                <span>
                  <span className="nf-mlab">margin</span> <strong>{fc.own_margin.toFixed(2)}</strong>
                </span>
                <span>
                  <span className="nf-mlab">q_emp</span> <strong>{fmtQEmp(fc.q_emp)}</strong>
                </span>
                {fc.n_strict > 0 ? (
                  <span>
                    <span className="nf-mlab">strict near-miss</span>{" "}
                    <strong>
                      {fc.strict_right}/{fc.n_strict}
                    </strong>
                  </span>
                ) : null}
                <IfApparatus>
                  <span className="muted">
                    <span className="nf-mlab">q_nom</span> {fmtQEmp(fc.q_nom)}
                  </span>
                </IfApparatus>
              </div>

              {fc.causal_audit_sample ? (
                <div className="nf-sample-audit atlas-small">
                  <strong>Direct counterfactual audit sample</strong>: fire{" "}
                  <span className="num">
                    {fc.causal_audit_sample.fire_ge_half}/{fc.causal_audit_sample.n_fire}
                  </span>{" "}
                  ≥0.5× (mean rel <span className="num">{fc.causal_audit_sample.mean_fire_rel?.toFixed(2) ?? "—"}</span>)
                  · quiet{" "}
                  <span className="num">
                    {fc.causal_audit_sample.quiet_ge_half}/{fc.causal_audit_sample.n_quiet}
                  </span>{" "}
                  ≥0.5× (mean rel <span className="num">{fc.causal_audit_sample.mean_quiet_rel?.toFixed(2) ?? "—"}</span>)
                  · other mean rel{" "}
                  <span className="num">{fc.causal_audit_sample.mean_other_rel?.toFixed(2) ?? "—"}</span>
                </div>
              ) : null}
            </div>
          ))}
        </div>
      ) : (
        <p className="muted atlas-small" style={{ margin: "6px 0" }}>
          Neuron {data.n} at layer {data.layer + 1} did not pass the layer’s Input-Side Natural-Firing threshold (
          <code>emp_q ≤ 0.05</code> or <code>margin_fdp05</code>; {data.n_layer_named.toLocaleString()} neurons in this
          layer did). Its live activations, lens, and passages remain available in the other tabs.
        </p>
      )}

      <NfCausalAuditBlock summary={data.layer_summary} compact={compact} />
    </div>
  );
};
