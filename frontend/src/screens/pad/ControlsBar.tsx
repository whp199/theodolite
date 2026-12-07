import React, { useRef, useState } from "react";
import { PAD_OVERLAY_MODES } from "./overlays";
import type {
  NeuronTraceResult,
  PadOverlayMode,
  PadPush,
  SamplingSettings,
} from "./types";

const LENGTH_PRESETS = [48, 128, 256, 512] as const;

interface ControlsBarProps {
  chat: boolean;
  onChatChange: (v: boolean) => void;
  thinking: boolean;
  onThinkingChange: (v: boolean) => void;
  system: string;
  onSystemChange: (v: string) => void;
  showSystem: boolean;
  onToggleSystem: () => void;
  isStreaming: boolean;
  isTracing: boolean;
  canContinue: boolean;
  onGenerate: () => void;
  onContinue: () => void;
  onStepOne: () => void;
  onStop: () => void;
  onInspectText: () => void;
  onResetDemo: () => void;
  canUndo: boolean;
  canRedo: boolean;
  undoCount: number;
  redoCount: number;
  onUndo: () => void;
  onRedo: () => void;
  onExportJson: () => void;
  onImportJson: (file: File) => void;
  sampling: SamplingSettings;
  onSamplingChange: (patch: Partial<SamplingSettings>) => void;
  logitBias: Record<number, number>;
  biasLabels: Record<number, string>;
  onSetBias: (tokenId: number, value: number, label?: string) => void;
  onClearBiases: () => void;
  pushes: PadPush[];
  onAddPush: (p: PadPush) => void;
  onRemovePush: (idx: number) => void;
  onClearPushes: () => void;
  nLayers: number;
  overlay: PadOverlayMode;
  onOverlayChange: (m: PadOverlayMode) => void;
  spotlight: NeuronTraceResult | null;
  onClearSpotlight: () => void;
}

export const ControlsBar: React.FC<ControlsBarProps> = ({
  chat,
  onChatChange,
  thinking,
  onThinkingChange,
  system,
  onSystemChange,
  showSystem,
  onToggleSystem,
  isStreaming,
  isTracing,
  canContinue,
  onGenerate,
  onContinue,
  onStepOne,
  onStop,
  onInspectText,
  onResetDemo,
  canUndo,
  canRedo,
  undoCount,
  redoCount,
  onUndo,
  onRedo,
  onExportJson,
  onImportJson,
  sampling,
  onSamplingChange,
  logitBias,
  biasLabels,
  onSetBias,
  onClearBiases,
  pushes,
  onAddPush,
  onRemovePush,
  onClearPushes,
  nLayers,
  overlay,
  onOverlayChange,
  spotlight,
  onClearSpotlight,
}) => {
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [newPushLayer, setNewPushLayer] = useState("51");
  const [newPushNeuron, setNewPushNeuron] = useState("5313");
  const [newPushDose, setNewPushDose] = useState("4");
  const [newBiasId, setNewBiasId] = useState("");
  const [newBiasVal, setNewBiasVal] = useState("-5");
  const fileRef = useRef<HTMLInputElement | null>(null);

  const biasEntries = Object.entries(logitBias);
  const activeOverlay = PAD_OVERLAY_MODES.find((o) => o.id === overlay) ?? PAD_OVERLAY_MODES[0];
  const recipeCount = biasEntries.length + pushes.length;

  return (
    <section aria-label="Mind Pad controls" className="pad-controls">
      {/* Row 1: Primary generation & history toolbar */}
      <div className="pad-toolbar">
        <div className="pad-btn-cluster">
          <button
            type="button"
            className="btn-primary pad-btn-main"
            onClick={onGenerate}
            disabled={isStreaming || isTracing}
            title={
              sampling.unbounded
                ? "Generate from the prompt until natural stop (<turn|>/<eos>) or Stop"
                : `Generate up to ${sampling.max_new_tokens} tokens from the prompt`
            }
          >
            {isStreaming ? "generating…" : "generate"}
          </button>
          <button
            type="button"
            className="btn-ghost pad-btn-sm pad-btn-continue"
            onClick={onContinue}
            disabled={isStreaming || isTracing || !canContinue}
            title={
              sampling.unbounded
                ? "Continue seamlessly from the current tokens until the model stops or you click Stop"
                : `Continue seamlessly from the current tokens (up to ${sampling.max_new_tokens} more tokens)`
            }
          >
            continue
          </button>
          <button
            type="button"
            className="btn-ghost pad-btn-sm"
            onClick={onStepOne}
            disabled={isStreaming || isTracing}
            title="Append one token and trace"
          >
            step +1
          </button>
          <button
            type="button"
            className={`btn-ghost pad-btn-sm${isStreaming ? " pad-btn-stop" : ""}`}
            onClick={onStop}
            disabled={!isStreaming}
            title="Stop generation immediately and trace what has been written so far"
          >
            stop
          </button>
          <button
            type="button"
            className={`btn-ghost pad-btn-sm pad-freerun-btn${sampling.unbounded ? " is-active" : ""}`}
            aria-pressed={sampling.unbounded}
            disabled={isStreaming}
            onClick={() => onSamplingChange({ unbounded: !sampling.unbounded })}
            title="Let Generate and Continue write continuously until the model emits <turn|>/<eos> or you click Stop"
          >
            free run (until stop)
          </button>
          <button
            type="button"
            className="btn-ghost pad-btn-sm"
            onClick={onInspectText}
            disabled={isStreaming || isTracing}
            title="Run one forward trace over the current prompt text without generating"
          >
            {isTracing ? "tracing…" : "inspect text"}
          </button>
          <button
            type="button"
            className="btn-ghost pad-btn-sm"
            onClick={onResetDemo}
            disabled={isStreaming}
          >
            reset demo
          </button>
        </div>

        <div className="pad-btn-cluster">
          <button
            type="button"
            className="btn-ghost pad-btn-sm"
            aria-pressed={chat}
            onClick={() => onChatChange(!chat)}
            disabled={isStreaming}
            title="Wrap prompt in Gemma-4 chat template"
          >
            chat {chat ? "on" : "off"}
          </button>
          <button
            type="button"
            className="btn-ghost pad-btn-sm"
            aria-pressed={thinking}
            onClick={() => onThinkingChange(!thinking)}
            disabled={isStreaming || !chat}
            title="Enable <|channel>thought reasoning block"
          >
            thinking {thinking && chat ? "on" : "off"}
          </button>
          <button
            type="button"
            className="btn-ghost pad-btn-sm"
            aria-pressed={showSystem}
            onClick={onToggleSystem}
            disabled={!chat}
          >
            system
          </button>
          <button
            type="button"
            className="btn-ghost pad-btn-sm"
            aria-pressed={drawerOpen}
            onClick={() => setDrawerOpen((v) => !v)}
          >
            sampling &amp; steering
            {recipeCount > 0 ? <span className="pad-count-pill">{recipeCount}</span> : null}
          </button>
        </div>

        <div className="pad-btn-cluster pad-cluster-end">
          <button
            type="button"
            className="btn-ghost pad-btn-sm"
            onClick={onUndo}
            disabled={!canUndo || isStreaming}
            title="Undo last branch (Ctrl+Z)"
          >
            ↶ {undoCount > 0 ? undoCount : ""}
          </button>
          <button
            type="button"
            className="btn-ghost pad-btn-sm"
            onClick={onRedo}
            disabled={!canRedo || isStreaming}
            title="Redo branch (Ctrl+Shift+Z)"
          >
            ↷ {redoCount > 0 ? redoCount : ""}
          </button>
          <button type="button" className="btn-ghost pad-btn-sm" onClick={onExportJson}>
            export
          </button>
          <button
            type="button"
            className="btn-ghost pad-btn-sm"
            onClick={() => fileRef.current?.click()}
            disabled={isStreaming}
          >
            import
          </button>
          <input
            ref={fileRef}
            type="file"
            accept="application/json"
            className="visually-hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onImportJson(f);
              e.target.value = "";
            }}
          />
        </div>
      </div>

      {/* Collapsible system prompt */}
      {showSystem && chat ? (
        <div className="pad-system-box">
          <label htmlFor="pad-system-input" className="label-sc" style={{ fontSize: 13.5 }}>
            system instruction
          </label>
          <textarea
            id="pad-system-input"
            className="pad-textarea"
            rows={2}
            value={system}
            onChange={(e) => onSystemChange(e.target.value)}
            placeholder="Optional system instruction for chat mode…"
          />
        </div>
      ) : null}

      {/* Sampling, Logit Bias & Neuron Push drawer */}
      {drawerOpen ? (
        <div className="pad-drawer">
          <div className="pad-drawer-grid">
            <div className="pad-drawer-col">
              <p className="h-sub" style={{ marginBottom: 8 }}>
                decoding parameters
              </p>
              <div className="pad-btn-cluster" style={{ marginBottom: 8 }}>
                <button
                  type="button"
                  className="btn-ghost pad-btn-xs"
                  aria-pressed={sampling.mode === "greedy"}
                  onClick={() => onSamplingChange({ mode: "greedy" })}
                >
                  greedy (T=0)
                </button>
                <button
                  type="button"
                  className="btn-ghost pad-btn-xs"
                  aria-pressed={sampling.mode === "sampled"}
                  onClick={() => onSamplingChange({ mode: "sampled" })}
                >
                  sampled
                </button>
              </div>
              <div className="pad-btn-cluster" role="group" aria-label="Generation length preset" style={{ marginBottom: 8 }}>
                <span className="label-sc" style={{ fontSize: 12 }}>
                  length
                </span>
                {LENGTH_PRESETS.map((n) => (
                  <button
                    key={n}
                    type="button"
                    className="btn-ghost pad-btn-xs num"
                    aria-pressed={!sampling.unbounded && sampling.max_new_tokens === n}
                    onClick={() => onSamplingChange({ unbounded: false, max_new_tokens: n })}
                  >
                    {n}
                  </button>
                ))}
                <button
                  type="button"
                  className="btn-ghost pad-btn-xs"
                  aria-pressed={sampling.unbounded}
                  onClick={() => onSamplingChange({ unbounded: true })}
                >
                  Until stop
                </button>
              </div>
              <div className="pad-param-grid">
                <label className="pad-param">
                  <span>temp</span>
                  <input
                    type="number"
                    step="0.1"
                    min="0"
                    max="2"
                    disabled={sampling.mode === "greedy"}
                    value={sampling.temperature}
                    onChange={(e) => onSamplingChange({ temperature: Number(e.target.value) || 0.7 })}
                  />
                </label>
                <label className="pad-param">
                  <span>top_k</span>
                  <input
                    type="number"
                    step="1"
                    min="1"
                    max="256"
                    value={sampling.top_k}
                    onChange={(e) => onSamplingChange({ top_k: Math.max(1, Number(e.target.value) || 64) })}
                  />
                </label>
                <label className="pad-param">
                  <span>top_p</span>
                  <input
                    type="number"
                    step="0.05"
                    min="0.05"
                    max="1"
                    value={sampling.top_p}
                    onChange={(e) => onSamplingChange({ top_p: Math.min(1, Math.max(0.05, Number(e.target.value) || 0.95)) })}
                  />
                </label>
                <label className="pad-param">
                  <span>{sampling.unbounded ? "max tokens (free)" : "max tokens"}</span>
                  <input
                    type="number"
                    step="16"
                    min="1"
                    max="2048"
                    disabled={sampling.unbounded}
                    value={sampling.max_new_tokens}
                    onChange={(e) =>
                      onSamplingChange({
                        unbounded: false,
                        max_new_tokens: Math.min(2048, Math.max(1, Number(e.target.value) || 48)),
                      })
                    }
                  />
                </label>
                <label className="pad-param">
                  <span>presence pen.</span>
                  <input
                    type="number"
                    step="0.1"
                    min="-2"
                    max="2"
                    value={sampling.presence_penalty}
                    onChange={(e) => onSamplingChange({ presence_penalty: Number(e.target.value) || 0 })}
                  />
                </label>
                <label className="pad-param">
                  <span>seed</span>
                  <input
                    type="number"
                    placeholder="auto"
                    value={sampling.seed ?? ""}
                    onChange={(e) =>
                      onSamplingChange({ seed: e.target.value.trim() === "" ? null : Number(e.target.value) })
                    }
                  />
                </label>
              </div>
            </div>

            <div className="pad-drawer-col">
              <div className="row-between" style={{ marginBottom: 8 }}>
                <p className="h-sub">logit biases</p>
                {biasEntries.length > 0 ? (
                  <button type="button" className="btn-link" style={{ minHeight: 28, padding: 0 }} onClick={onClearBiases}>
                    clear all
                  </button>
                ) : null}
              </div>
              {biasEntries.length === 0 ? (
                <p className="muted italic" style={{ margin: "0 0 8px", fontSize: 14.5 }}>
                  Use +bias / −bias in the Alternatives tab, or add a token ID below.
                </p>
              ) : (
                <ul className="pad-chip-list">
                  {biasEntries.map(([tid, val]) => (
                    <li key={tid} className="pad-recipe-chip num">
                      <span>
                        {biasLabels[Number(tid)] ? `“${biasLabels[Number(tid)]}” ` : ""}
                        <span className="mono">#{tid}</span>{" "}
                        <strong className={val > 0 ? "gilt-text" : "lapis"}>
                          {val > 0 ? `+${val}` : val}
                        </strong>
                      </span>
                      <button
                        type="button"
                        className="pad-chip-x"
                        aria-label={`Remove bias on token ${tid}`}
                        onClick={() => onSetBias(Number(tid), 0)}
                      >
                        ×
                      </button>
                    </li>
                  ))}
                </ul>
              )}
              <div className="pad-mini-form">
                <input
                  type="number"
                  placeholder="token id"
                  aria-label="Token ID for logit bias"
                  value={newBiasId}
                  onChange={(e) => setNewBiasId(e.target.value)}
                />
                <input
                  type="number"
                  step="1"
                  min="-20"
                  max="20"
                  placeholder="bias"
                  aria-label="Bias strength"
                  value={newBiasVal}
                  onChange={(e) => setNewBiasVal(e.target.value)}
                />
                <button
                  type="button"
                  className="btn-ghost pad-btn-xs"
                  onClick={() => {
                    const tid = parseInt(newBiasId, 10);
                    const val = parseFloat(newBiasVal);
                    if (Number.isFinite(tid) && tid >= 0 && Number.isFinite(val) && val !== 0) {
                      onSetBias(tid, Math.max(-20, Math.min(20, val)));
                      setNewBiasId("");
                    }
                  }}
                >
                  add bias
                </button>
              </div>
            </div>

            <div className="pad-drawer-col">
              <div className="row-between" style={{ marginBottom: 8 }}>
                <p className="h-sub">live neuron pushes</p>
                {pushes.length > 0 ? (
                  <button type="button" className="btn-link" style={{ minHeight: 28, padding: 0 }} onClick={onClearPushes}>
                    clear all
                  </button>
                ) : null}
              </div>
              {pushes.length === 0 ? (
                <p className="muted italic" style={{ margin: "0 0 8px", fontSize: 14.5 }}>
                  Click Push + / − on any neuron card to steer the next generation.
                </p>
              ) : (
                <ul className="pad-chip-list">
                  {pushes.map((p, i) => (
                    <li key={`${p.layer}-${p.neuron}-${i}`} className="pad-recipe-chip num">
                      <span className="mono">
                        L{p.layer + 1} N{p.neuron ?? "*"}
                      </span>
                      <span className={p.dose >= 0 ? "gilt-text" : "lapis"}>
                        {p.dose >= 0 ? `+${p.dose}` : p.dose}
                      </span>
                      <button
                        type="button"
                        className="pad-chip-x"
                        aria-label={`Remove push on layer ${p.layer + 1} neuron ${p.neuron}`}
                        onClick={() => onRemovePush(i)}
                      >
                        ×
                      </button>
                    </li>
                  ))}
                </ul>
              )}
              <div className="pad-mini-form">
                <input
                  type="number"
                  min="1"
                  max={nLayers}
                  placeholder="layer"
                  aria-label="1-based layer number"
                  value={newPushLayer}
                  onChange={(e) => setNewPushLayer(e.target.value)}
                />
                <input
                  type="number"
                  min="0"
                  placeholder="neuron"
                  aria-label="Neuron index"
                  value={newPushNeuron}
                  onChange={(e) => setNewPushNeuron(e.target.value)}
                />
                <input
                  type="number"
                  step="0.5"
                  placeholder="dose"
                  aria-label="Push dose"
                  value={newPushDose}
                  onChange={(e) => setNewPushDose(e.target.value)}
                />
                <button
                  type="button"
                  className="btn-ghost pad-btn-xs"
                  onClick={() => {
                    const l1 = Math.max(1, Math.min(nLayers, parseInt(newPushLayer, 10) || 1));
                    const nIdx = parseInt(newPushNeuron, 10);
                    const dose = parseFloat(newPushDose);
                    if (Number.isFinite(nIdx) && nIdx >= 0 && Number.isFinite(dose) && dose !== 0) {
                      onAddPush({ layer: l1 - 1, neuron: nIdx, mode: "add", dose });
                    }
                  }}
                >
                  add push
                </button>
              </div>
            </div>
          </div>
        </div>
      ) : null}

      {/* Row 2: Overlay Ribbon + Legend */}
      <div className="pad-overlay-row">
        <div className="pad-overlay-pills" role="group" aria-label="Manuscript color overlay">
          <span className="label-sc" style={{ fontSize: 13.5, marginRight: 2 }}>
            overlay
          </span>
          {PAD_OVERLAY_MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              className="btn-ghost pad-btn-xs"
              aria-pressed={overlay === m.id}
              onClick={() => onOverlayChange(m.id)}
            >
              {m.label}
            </button>
          ))}
        </div>

        <div className="pad-legend">
          {spotlight && overlay === "neuron_spotlight" ? (
            <span className="pad-spotlight-pill">
              <span className="mono">
                L{spotlight.layer_1based} N{spotlight.n}
              </span>
              {spotlight.name ? <span>{spotlight.name}</span> : null}
              <button
                type="button"
                className="pad-chip-x"
                onClick={onClearSpotlight}
                aria-label="Clear neuron spotlight"
              >
                ×
              </button>
            </span>
          ) : null}
          {activeOverlay.legend.map((sw) => (
            <span key={sw.label} className="pad-legend-item">
              <span className="pad-swatch" style={{ background: sw.color }} aria-hidden="true" />
              <span>{sw.label}</span>
            </span>
          ))}
        </div>
      </div>
    </section>
  );
};
