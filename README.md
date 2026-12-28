<p align="center">
  <img src="docs/readme/frontispiece.png" width="100%"
       alt="The opening page of Theodolite: the title begun with an engraved initial T, and sixty stacked rings with the path of one word winding up through them, labelled with what a lens makes of it at a few of its layers.">
</p>

<p align="center">
  <em>Non-destructive weight editing, a live J-space thinking microscope, and a 1.29M-neuron atlas for Gemma-4-31B-it — all on one 32 GB GPU.</em>
</p>

<p align="center">
  <sub>Gemma-4-31B-it &nbsp;◆&nbsp; 60 layers &nbsp;◆&nbsp; 1,290,240 MLP neurons &nbsp;◆&nbsp; 5,376 dimensions &nbsp;◆&nbsp; 262,144 word-pieces</sub>
</p>

<p align="center">
  <a href="#60-layer-census--dataset--quick-access">Dataset &amp; Report</a> ·
  <a href="#levelling--weight-space-editing">Levelling</a> ·
  <a href="#mind-pad--live-thinking-microscope">Mind Pad</a> ·
  <a href="#the-atlas--census">The Atlas</a> ·
  <a href="#the-instrument--vault">The Instrument</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#documentation">Docs</a> ·
  <a href="#how-to-cite">Cite</a>
</p>

<p align="center">
  <sub><b>60/60 Census Complete (1,290,240 MLP neurons):</b> <b>30/30 upper Push layers (L30–L59)</b> (<a href="https://github.com/whp199/theodolite/issues/1">Issue #1</a>) · <b>30/30 lower Natural-Firing layers (L0–L29)</b> (<a href="https://github.com/whp199/theodolite/issues/13">Issue #13</a> · 175,156 named at an estimated ≤5% false share · 25/25 volunteer layers bit-exact) · <a href="docs/CENSUS_REPORT.md">Technical Report</a> · <a href="https://huggingface.co/datasets/anon135/theodolite-gemma4-31b-census">HF Dataset</a></sub>
</p>

---

**Theodolite** is an interactive interpretability workbench and learning aid for **Gemma-4-31B-it** (4-bit QAT on a single 32 GB GPU, plus a zero-GPU CPU stand-in). Every page supports two simultaneous views toggled at the top: **Rubrics** (plain-English guidance for newcomers) and **The Apparatus** (formulas, raw values, sources, and full controls for researchers).

<p align="center">
  <img src="docs/readme/two-readings.png" width="100%"
       alt="Two ways to read Theodolite: rubrics in red italic for first-time readers, and the apparatus with formulas, raw values, and full controls for researchers.">
</p>

---

## 60-Layer Census — Dataset & Quick Access

All **60 layers (1,290,240 MLP neurons)** of `google/gemma-4-31B-it-qat-w4a16-ct` are now mapped in two separate tracks, each read against its own measured controls: **Input-Side Natural-Firing (`L0–L29`)**, *when a neuron fires* (`175,156` neurons named at `margin_fdp05`, with an estimated false share of at most `5%` in every layer; `185,579` at the looser `emp_q <= 0.05`; `61,440` null descriptions and `3,840` forward-pass audits), and **Output-Side Causal Push (`L30–L59`)**, *what pushing it writes* (`143,661` named neurons: `113,117` in `L30–L54` at `q <= 0.05` and `30,544` in `L55–L59` under the dual-control `U2` read). A name is a lead to check, not a proof: `37.6%` of the audited named neurons in `L0–L29` did not fire on any of three texts written from their description.

<p align="center">
  <img src="docs/readme/census-60layers.png" width="100%"
       alt="Theodolite 60-layer neuron census depth profile across all 1,290,240 MLP neurons of Gemma-4-31B-it: L0-L29 Input-Side Natural-Firing yield curve alongside L30-L59 Output-Side Causal Push yield curve, marking where the census changes method at L29/L30, regime/calibration bands, and key totals.">
</p>

- **Hugging Face Dataset (Apache-2.0 Parquet + Neuronpedia Export):** [`anon135/theodolite-gemma4-31b-census`](https://huggingface.co/datasets/anon135/theodolite-gemma4-31b-census) — all 6 subsets (`layer_manifest`, `lower_natural_firing`, `upper_push_units`, `lower_deranged_nulls`, `lower_causal_audits`, `neuronpedia_explanations`) with zero raw corpus text.
- **60-Layer Technical Report:** [`docs/CENSUS_REPORT.md`](docs/CENSUS_REPORT.md) — full 60-layer tables, why the two halves use different methods, forced `Answer:` prefix & deranged-null calibration, counterfactual audits, the volunteer verification protocol, and the indexing contract.
- **Zero-GPU Static Web Explorer:** [`docs/explorer/`](docs/explorer/) — browser-only DuckDB-WASM concept search across all 60 layers directly over the published Parquet files.
- **Python / Colab Quickstart:** [`examples/census_quickstart.ipynb`](examples/census_quickstart.ipynb) — load from Hugging Face via `datasets` / `duckdb`, search across `L0–L59`, and export PyTorch hooks or `llama.cpp` steering vectors.

---

## Levelling — Weight-Space Editing

**Levelling (`#/levelling`)** is Theodolite’s core weight-space workbench. Instead of transiently nudging activations, it applies content-addressed recipes across MLP and attention weight matrices (`down_proj`, `gate_proj`, `up_proj`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, including folded low-rank overlays on `down_proj` and `o_proj`), evaluates the edited model in the **same batched forward** as the untouched base, null rows, and matched control edits, logs every run into a SHA-256 hash-chained **Level Book** (with the adopted `trial-5` rule for trials of record), and leaves the base weights untouched. Verified edits export directly to **llama.cpp GGUF LoRA adapters**.

**Prefer guided help?** You do not need to know layer numbers or neuron indices. Open the built-in **LLM Scientist** directly inside `#/levelling` (or at `#/atlas/scientist`) — powered by Claude Code, Codex, Gemini / Antigravity, or local OpenAI-compatible servers — and let it search candidate neurons, quote GPU cost, run non-destructive Levelling comparisons, and explain Level Book results for you.

<p align="center">
  <img src="docs/readme/levelling.png" width="100%"
       alt="The Levelling page showing the live Readiness strip, the optional LLM Scientist guided-help panel with one-click starter prompts, and the four-stage Levelling pipeline.">
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/readme/levelling-briefs.png" alt="Starter Briefs gallery showing pronoun_pull, spider_legs_bleed, canary_null, and enumeration_loop above the interactive Driver and CLI command builder.">
      <p><b>Starter Briefs & CLI Builder.</b> Explore public benchmark briefs (with kept-back evaluation wordings protected) and generate ready-to-run commands for interactive web runs, Claude Code, Gemini CLI, Antigravity, Codex, or GGUF LoRA export.</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/readme/levelling-replay.png" alt="Offline model-free Level Book replay showing the 31B claim gate check ledger and a replayed Claim Sheet.">
      <p><b>Hash-Chained Level Book Replay.</b> Inspect live runs and verified 31B Claim Sheets completely offline with zero GPU memory — comparing effect size, near-miss harm, matched control edits, and cheaper prompt baselines.</p>
    </td>
  </tr>
</table>

*Full architecture, Claim Gate rules, trial-of-record history, and owner rulings: [docs/LEVELLING.md](docs/LEVELLING.md) · [ARCHITECTURE §7](ARCHITECTURE.md).*  
*First end-to-end 31B `trial-5` public reproducibility showcase (census-discovered neurons `L44 N13951`, `L53 N4299`, `L58 N18840` on `pronoun_pull`, offline Level Book hash-chain replay, bit-exact GGUF LoRA export, and live `llama-server` verification — honestly noting the `near_misses` ratio gate miss): [docs/LEVELLING_SHOWCASE.md](docs/LEVELLING_SHOWCASE.md).*

---

## Mind Pad — Live Thinking Microscope

**Mind Pad (`#/pad`)** is a Mikupad-inspired workspace that makes what the model is “thinking” transparent word by word. Stream completions with **Generate**, extend anytime with **Continue**, step token-by-token with **Step +1**, or toggle **Free run (until stop)** to let the model write as long as it wants. Hover any word to peek at competing probabilities and fork branches instantly, or click any word (and the **`+ next ?`** ghost token) to open the 60-layer microscope.

<p align="center">
  <img src="docs/readme/mind-pad.png" width="100%"
       alt="The Mind Pad showing streaming generation controls (Generate, Continue, Step +1, Free run until stop), overlay toggles, color-coded manuscript with Inner Thought span, 60-layer Concept Phases, and Alternatives & Branch.">
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/readme/mind-pad-contrast.png" alt="Why A over B? attribution chart across layers 1 to 60 comparing Attention and FFN direct logit pushes for forces vs changes, plus opposing top neurons.">
      <p><b>“Why A over B?” Logit Attribution.</b> Compare the chosen word against any runner-up across all 60 layers — separating Attention Δ vs. FFN Δ contributions, cumulative J++ margin, and the exact pro-A vs. pro-B neurons that decided the winner.</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/readme/mind-pad-neurons.png" alt="Active Neurons panel with Neuron Spotlight active on L51 N5313, highlighting positive and negative firing tokens across the prompt, thought span, and answer.">
      <p><b>Active Neurons & Neuron Spotlight.</b> Rank the top writing neurons at any token, inspect their J++, naked-eye, steer, and census words, spotlight where any neuron fires across the entire manuscript, or push it live.</p>
    </td>
  </tr>
</table>

*Also includes **J-Space Ascent**, **Attention** head views, per-token logit bias, branch trees with undo/redo, and a built-in 60-layer demo mode. Details in [docs/INSTRUMENT.md](docs/INSTRUMENT.md#mind-pad-pad).*

---

## The Atlas & Census

**The Atlas (`#/atlas`)** places all **1,290,240 feed-forward neurons** across 60 stacked sheets alongside an interactive **LLM Scientist** side panel. Open any neuron to inspect its J++ lens words, weight-link web, top firing passages, live 3-way push comparisons, and **Census** results (every neuron of a layer pushed against 2,048 random-direction controls).

<p align="center">
  <img src="docs/readme/atlas.png" width="100%"
       alt="The Atlas with neuron 17966 of layer 47 open: its J++ words and upstream/downstream web on the left, stacked layer sheets in the center, and its pushed census answers on the right.">
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/readme/atlas-census.png" alt="Layer 47 census rankings showing top neurons above random controls with their pushed words.">
      <p><b>Layer Census.</b> Neurons ranked by how strongly their pushed answers beat 2,048 random directions, with per-neuron <em>p</em> and FDR <em>q</em>.</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/readme/atlas-passages.png" alt="Top firing passages for neuron 17966 at layer 47 across two million word-pieces.">
      <p><b>Firing Passages.</b> Where each pole of a neuron fires hardest across two million word-pieces of web text and chat.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/readme/atlas-push.png" alt="Three-way push comparison on an ideal breakfast prompt: pushed up, unpushed baseline, and pushed down.">
      <p><b>Live Three-Voice Push.</b> Ask any question and read three answers side by side: pushed up, untouched, and pushed down.</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/readme/atlas-spread.png" alt="Spread map of layer 47 census answers clustered by question with pushed outliers highlighted.">
      <p><b>Census Spread.</b> 565,254 layer answers mapped by vocabulary — untouched clusters by question, steered answers fanning outward.</p>
    </td>
  </tr>
</table>

**Portable Steering Vectors:** Recipes discovered in the Atlas export directly as standalone `llama.cpp` control vectors ([Steering vectors 1](https://github.com/whp199/theodolite/releases/tag/steering-vectors-1) — **caring**, **contempt**, and **stage villain**):

```bash
llama-server -m gemma-4-31B-it-QAT-Q4_0.gguf --control-vector-scaled gemma4-31b-caring.gguf:1
```

*Full census status, layer-by-layer results, and steering recipe verification notes: [docs/ATLAS.md](docs/ATLAS.md) · [VOLUNTEERS.md](VOLUNTEERS.md) · [VOLUNTEERS_LOWER.md](VOLUNTEERS_LOWER.md).*

---

## The Instrument & Vault

Follow a single token rising through all 60 layers in **The Instrument (`#/instrument`)** — including exact, lens-free **Direct Logit Attribution** (`POST /api/instrument/dla` and Scientist `direct_logit_attribution`, bypassing base-fitted J++) — inspect per-layer attention vs. memory splits in **Layer Leaf**, dissect two-poled neurons in **Neuron Folio**, chart concepts in 3-word **Landmarks**, apply quiet-masked stream **Nudges**, and query/edit neurons in **The Vault (`#/vault`)**.

<p align="center">
  <img src="docs/readme/instrument.png" width="100%"
       alt="The Instrument showing sixty stacked rings with the path of a word rising from layer 1 to layer 60 beside the layer 36 leaf and its attention vs feed-forward split.">
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/readme/layer-leaf.png" alt="Layer 36 dial showing bearing, elevation, and J++ readout.">
      <p><b>Layer Leaf.</b> Bearing and elevation against three landmark words, plus what the model would say if stopped at that layer.</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/readme/neuron-folio.png" alt="Neuron folio showing a neuron's two faces, readers, and causal label check.">
      <p><b>Neuron Folio.</b> Both faces of a GeGLU neuron, downstream reader filaments, and a causal check of its label.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/readme/landmarks-frame.png" alt="Engraved armillary survey frame of three landmark words (she, he, it) with layer bearings.">
      <p><b>Landmarks Frame.</b> Three words form an order-free Löwdin frame to track directional trajectory and log-odds contrasts.</p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/readme/nudge-dial.png" alt="Strength dial for quiet-masked stream steering from 0.001x to 10x stream norm.">
      <p><b>Quiet-Masked Nudge.</b> Stream-scaled activation steering with fluent and collapse zones clearly marked.</p>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/readme/vault.png" width="100%"
       alt="The Vault catalogue of 1,290,240 neurons with layer dial and search interface.">
</p>

*Every page leaf by leaf and literature glossary: [docs/INSTRUMENT.md](docs/INSTRUMENT.md).*

---

## Quick Start

**Requirements:** Linux, Python 3.12 ([`uv`](https://github.com/astral-sh/uv)), Node 20+, and one 32 GB NVIDIA GPU (~22 GB disk for the 4-bit checkpoint + 6.4 GB for lenses) — or run on CPU with zero downloads using the stand-in below.

### 1. Install & Download Weights
```bash
uv venv --python 3.12 .venv
uv pip install -r pyproject.toml
# Runtime uses HF_HUB_OFFLINE=1, so download once first:
.venv/bin/hf download google/gemma-4-31B-it-qat-w4a16-ct
.venv/bin/hf download neuronpedia/jacobian-lens \
    gemma-4-31b/jpp/Salesforce-wikitext/gemma-4-31B_jpp_lens.pt \
    gemma-4-31b/jlens/Salesforce-wikitext/gemma-4-31B_jacobian_lens.pt
```

### 2. Build Frontend & Launch
```bash
(cd frontend && npm ci && npm run build)
.venv/bin/uvicorn backend.server:app --host 127.0.0.1 --port 8765 --timeout-graceful-shutdown 3
# Open http://127.0.0.1:8765/
```

### Try Without a GPU (CPU Stand-In)
```bash
.venv/bin/python scripts/atlas_stand_in.py --serve 8765
```

### Build Atlas Indexes & Census Layers *(stop the server first)*
```bash
.venv/bin/python scripts/atlas_build.py all                                        # words, ranges, wiring, layout
.venv/bin/python scripts/census_run.py --layer 45 --neurons all --unpacker compiled  # one layer's census (~13 h)
```

*Full setup (CPU/GGUF paths, Scientist backends, WebSockets, rented GPUs, repo layout): [docs/SETUP.md](docs/SETUP.md).*

---

## Research Caveats

This is research software — treat any single sighting as a lead, not a proof:
- **Base-fitted J++ lens:** Fitted on base `google/gemma-4-31B` and applied to instruct `Gemma-4-31B-it`. Reliable for comparative ordering from ~layer 21 upward, but noisy as a standalone next-word predictor.
- **Layer-41 label gate:** Neuron lens words are held back from main views below layer 41 or whenever J++ and the logit lens share none of their top 10 words (always inspectable inside the Apparatus).
- **Census calibration:** Uncalibrated layers are explicitly marked in the UI; 7 of 9 faults found in the first study’s audit are mended in the interface.

*Full audit table, methodological cautions, and AI provenance record: [docs/TRUST.md](docs/TRUST.md).*

---

## Documentation

| Guide | What’s inside |
|---|---|
| [docs/CENSUS_REPORT.md](docs/CENSUS_REPORT.md) | Complete 60-layer Gemma-4-31B-it technical report, tables, `L29`/`L30` asymmetry, calibration & causality audits |
| [docs/LEVELLING.md](docs/LEVELLING.md) · [docs/LEVELLING_SHOWCASE.md](docs/LEVELLING_SHOWCASE.md) | Weight-space Levelling architecture, Claim Gate, rulings & PR history, plus the 31B `trial-5` public reproducibility showcase & GGUF LoRA verification |
| [docs/INSTRUMENT.md](docs/INSTRUMENT.md) | Mind Pad, Instrument, Layer Leaf, Neuron Folio, Landmarks, Nudge, Vault, and literature glossary |
| [docs/ATLAS.md](docs/ATLAS.md) | The 1.29M-neuron Atlas, volunteer census layer-by-layer record, and steering vector checks |
| [docs/explorer/](docs/explorer/) · [examples/census_quickstart.ipynb](examples/census_quickstart.ipynb) | Zero-GPU browser explorer (DuckDB-WASM) and Python/Colab quickstart for the [HF Dataset](https://huggingface.co/datasets/anon135/theodolite-gemma4-31b-census) |
| [docs/SETUP.md](docs/SETUP.md) | Full installation, CPU/GGUF paths, Scientist backends, rented GPUs, and repository map |
| [docs/TRUST.md](docs/TRUST.md) | Instrument audit table, label gate, cautions, foundations, and AI provenance |
| [docs/FINDINGS.md](docs/FINDINGS.md) | Summary of the first study (full report in [experiments/REPORT.md](experiments/REPORT.md)) |
| [VOLUNTEERS.md](VOLUNTEERS.md) · [VOLUNTEERS_LOWER.md](VOLUNTEERS_LOWER.md) | Upper Push (`L30–L59`) and lower Natural-Firing (`L0–L29`) volunteer kits & verification protocols |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Tensor contracts, GGUF export, and backend specifications |
| [ROADMAP.md](ROADMAP.md) · [docs/ROADMAP_ARCHIVE.md](docs/ROADMAP_ARCHIVE.md) · [COMPUTE.md](COMPUTE.md) · [REFERENCES.md](REFERENCES.md) | Active priorities, historical archive, job costs, and bibliography |

---

## How to Cite

```bibtex
@software{juul_theodolite_2026,
  author  = {Juul, Eric},
  title   = {Theodolite: a 60-layer neuron atlas, calibrated census, and weight-editing instrument for Gemma-4-31B-it},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/whp199/theodolite}
}
```

See [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json) for structured software and dataset citation metadata. When using census layers, please credit the community volunteers listed on [the upper Push board](https://github.com/whp199/theodolite/issues/1) and [the lower Natural-Firing board](https://github.com/whp199/theodolite/issues/13) (`@Zlorthishen`, `ReimusArmpit`, `Kimi-chan`, `eigentactics`, and anonymous claim contributors) and cite the foundational work in [REFERENCES.md](REFERENCES.md).

**License & Provenance.** Licensed under **Apache License 2.0** ([`LICENSE`](LICENSE); third-party attributions and derived-file notes in [`NOTICE`](NOTICE)). AI assistance and provenance details are documented in [docs/TRUST.md](docs/TRUST.md#provenance-ai-assistance--foundations). Independent research, not affiliated with or endorsed by Google LLC.

<p align="center">
  <img src="docs/readme/cartouche.png" width="380"
       alt="An engraved maker's cartouche: Theodolite, made after Gurnee et al., Ayonrinde and Lindsey, Cammarata, and Hay, with the logit lens, linear CKA and activation steering, for Gemma-4-31B-it, MMXXVI.">
</p>
