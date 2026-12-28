# Roadmap

*Active priorities and open research/engineering work in Theodolite. Layers count **1–60** as on the pages (the code, census boards, and study reports count **0–59**, so board `L50` is page layer `51`). Job costs live in [`COMPUTE.md`](COMPUTE.md); the full fault table lives in [`docs/TRUST.md`](docs/TRUST.md).*

<sub>On 8 December 2026 the 3,320-line chronological record — R1–R4 lens refit trials, first-round build and 31B check details, layer-by-layer census and kit 1–8 calibration logs, CPU/GGUF benchmarks, and Levelling Phase 1–6 / PR 4–7 / `trial-3`–`trial-4` audit micro-decisions — was moved verbatim into [`docs/ROADMAP_ARCHIVE.md`](docs/ROADMAP_ARCHIVE.md). Every section below keeps its original anchor and links directly to its archive counterpart.</sub>

## Current Priorities

| Priority | Track | Current State | Next Concrete Step |
|---|---|---|---|
| **P0** | **Levelling: 31B trials & agent evaluations** ([§viii](#viii--a-weight-edit-read-against-the-base)) | `trial-5` adopted rule, attention `q/k/v/o_proj` edits, and folded low-rank `down_proj`/`o_proj` shipped & CPU-verified | Run first real 31B `trial-5` trial of record (owner reworded set), cross-card volunteer re-run, and Phase 6 agent driver studies |
| **Done** | **60-Layer Neuron Census (`L0–L59`)** ([§vi](#vi--the-atlas)) | **60/60 COMPLETE:** Upper Push (`L30–L59`) **30/30 complete**; Lower Natural-Firing (`L0–L29`) **30/30 complete** (`175,156` named at `margin_fdp05`, `185,579` at the looser `emp_q <= 0.05`, `25/25` volunteer layers bit-exact) | Published in [`docs/CENSUS_REPORT.md`](docs/CENSUS_REPORT.md) & [HF Dataset](https://huggingface.co/datasets/anon135/theodolite-gemma4-31b-census); next: deepen pattern-test controls & cross-layer search |
| **P1** | **Lens-free attribution & instruct lens bar** ([§i](#i--the-lens-the-largest-fault-left)) | Exact lens-free **Direct Logit Attribution (DLA)** shipped in Instrument & Scientist; no J++ refit passed R2–R4 | Use DLA to bypass base-fitted J++ (Fault 9); hold any future instruct lens to R4's non-function-word S6 gate |
| **P1** | **Neuron label & pattern-test validation** ([§ii](#ii--neuron-labels), [§vi](#vi--the-atlas)) | Passages index built on 31B; blind & written pattern tests piloted; census rollouts compressed (`100 GB -> 28 GB`) | Validate stored-passage input labels (Fault 7); add same-topic near-miss controls & page UI for pattern tests |
| **P2** | **Instrument defaults & screenshot refresh** ([§iii](#iii--smaller-pieces-now-built)–[§v](#v--loose-ends-from-the-first-round)) | All four interface default mends shipped | Measure `frame_fnw` & write-ranked threads; check E3 `μ` per-layer drift; retake pre-mend screenshots in [`docs/INSTRUMENT.md`](docs/INSTRUMENT.md) |
| **P2** | **CPU & GGUF parity** ([§vii](#vii--the-cpu-and-gguf)) | 15 GGUF unpackers, `int4mm` CPU fast path, and `--unpacker compiled` (0.12–0.13 s/tok on 5090) shipped | Run `scripts/compare_int4mm.py` canary on CPU; run CPU/K-quant sweeps; mend CUDA-only memory calls in `engine_runtime.py` |

---

## i · the lens, the largest fault left

The J++ lens was fitted on base `google/gemma-4-31B` (bf16) and is read here on instruct 4-bit QAT (`cos 0.15–0.33` against the model's average pronoun gradients across layers 31–59; [docs/TRUST.md](docs/TRUST.md), fault 9). R1 refitted an instruct lens (usable at 5 layers, kept off-repo), and three pre-registered serving trials — **R2**, **R3** (J++ recipe on 4-bit QAT), and **R4** (640 fresh prompts with a non-function-word S6 gate) — served nothing: R1's layer-56 lead lay in function-word targets (`+0.015` over the naked eye without them).

- **Shipped workaround — lens-free Direct Logit Attribution:** `backend/dla.py` (`POST /api/instrument/dla`), the collapsible **Direct Logit Attribution (lens-free)** panel in `#/instrument` (linked from Layer Leaf), Scientist tool `direct_logit_attribution`, and Mind Pad's *"Why A over B?"* attribute next-token logit gaps directly through `fn_w ⊙ (W_U[target] − W_U[foil]) / rms(h_final)` with exact Gemma-4 `layer_scalar` carry products and zero J++ involvement ([`docs/INSTRUMENT.md`](docs/INSTRUMENT.md#direct-logit-attribution-lens-free)).
- **Open for any future instruct lens:** Chat-text or larger-prompt refits remain untested, and whether an instruct lens improves neuron labels is untested (E45). Any future candidate must satisfy errata E47/E49/E50 (re-validate the label gate, keep caution at layers 11–30, confirm contrasts at 31–50, require agreement at 51–59) and pass R4's non-function-word S6 gate.
- *Verbatim R1–R4 trial logs, deviations, and `it-second-reading` notes:* [`docs/ROADMAP_ARCHIVE.md §i`](docs/ROADMAP_ARCHIVE.md#i--the-lens-the-largest-fault-left).

---

## ii · neuron labels

The study's four conditions under which the joined instrument earns its keep ([`experiments/REPORT.md`](experiments/REPORT.md) §3.3, erratum E47):

| | Condition | Current Status |
|---|---|---|
| **1** | Input-grounded labels from firing passages | **Built, unvalidated.** Stored on 31B over 2,000,054 word-pieces; Fault 7 stays open until a test validates passage labels. |
| **2** | Output labels trusted only from layer 41 up | **Done.** Held back below layer 41 in main views; inspectable in the Apparatus (`label_check`). |
| **3** | Output label counts only when J++ and naked eye agree | **Done.** Shares 0 of top 10 → held back (`N1G_recorded_label_checks.json`: 46 of the sighting's 75 labelled faces and 98 of the vault's 240 rows are held back). |
| **4** | Causal spot-check per label | **In part.** Single-label `causal_check` / `causal_spot_check` built and verified on 31B; whole-band sweep (pages 41–59) has no resumable driver yet. |

- **Open:**
  - Validate stored-passage input labels against held-out firing behavior (closing Fault 7).
  - Track neuron formation across training (no intermediate Gemma 4 31B checkpoints exist; base vs. instruct requires base checkpoint + GPU).
  - *Done:* Vault field notes (`DESCRIBE POLE` reading server-backed `field_notes.json` / `field_book.json`) are shipped.
- *Full label-gate cuts and build record:* [`docs/ROADMAP_ARCHIVE.md §ii`](docs/ROADMAP_ARCHIVE.md#ii--neuron-labels).

---

## iii · smaller pieces, now built

Shipped and verified: Landmarks log-odds contrasts (`contrasts`, `contrast_backgrounds`), Vault heard edits & live example (L60 N7830), bare-text thinking switch (`think_bare="none"`), local-only loopback & origin guards (`backend/local_only.py`), paired/peak/Benjamini–Hochberg hypothesis tests, unified server field book, upstream drive in Neuron Folio (verified on 31B: 94–95% sign agreement on strong firings), and Scientist name/note proposals.

- **Open:**
  - Confirm Landmarks contrast readings with an instruct lens and diagnose per-layer drift against E3's `μ` ([`E3_background_mu_check.json`](experiments/results/E3_background_mu_check.json)).
  - Test Vault `UPDATE`/`INSERT` causally beyond the single spider-legs example (the study tested only `DELETE`).
  - Test upstream drive at weak firings, below top-3 leads, and against activation-matched nulls.
  - Check start-mark dominance in hypothesis peak tests and cross-call multiple-testing guidance.
- *Full build and 31B verification logs:* [`docs/ROADMAP_ARCHIVE.md §iii`](docs/ROADMAP_ARCHIVE.md#iii--smaller-pieces-now-built).

---

## iv · the server’s defaults, and the interface’s

The server preserves its original defaults for backwards compatibility; the interface sends the mended defaults for all four remediated faults:

| Fault | Server default | Interface default | Status / Open check |
|---|---|---|---|
| **1** (Nudge collapse) | 5 layers, scale 650 | `direction="fnw"`, `mask_quiet`, `spare_bos`, `0.01 × ‖h‖` | Shipped on Nudge page |
| **3** (Frame order) | Gram–Schmidt on raw rows | `frame_squaring="lowdin"` on raw rows | **Open:** measure `frame_fnw` (weighted rows) before enabling by default |
| **4** (Thread score C) | Score `C` | `thread_score="direct"` | **Open:** measure direct-path accuracy among write-ranked neurons |
| **8** (Pole ranking) | By `\|a\|` | `pole_ranking="write"` | Shipped (in E3, top 15 writers & top 15 by `\|a\|` covered 10–41% at layers 21, 31, 41, 51 and 59; 70–74% at layers 3 and 11) |

- *Full default background:* [`docs/ROADMAP_ARCHIVE.md §iv`](docs/ROADMAP_ARCHIVE.md#iv--the-servers-defaults-and-the-interfaces).

---

## v · loose ends from the first round

- **Prospective label-gate cut:** Holding back `<= 1/10` shared words improved precision in N1's sample (`85%` vs. `77%`), but needs an out-of-sample test before tightening from `0/10`.
- **Instrument screenshots:** Views in [`docs/INSTRUMENT.md`](docs/INSTRUMENT.md) were captured before the mended defaults and label gate and want retaking from a live sighting.
- *Full notes (including resolved `REFERENCES.md` §H links):* [`docs/ROADMAP_ARCHIVE.md §v`](docs/ROADMAP_ARCHIVE.md#v--loose-ends-from-the-first-round).

---

## vi · the atlas

- **Upper Push Census (`L30–L59`, page layers 31–60) — COMPLETE (30/30):** All 30 upper layers are done and accepted ([`volunteers/BOARD.md`](volunteers/BOARD.md) · [Issue #1](https://github.com/whp199/theodolite/issues/1)), including Kit 8 (`L55–L59`) under dual-control `U2` rollout validation. All 60 layers have the steer lens and stored passages.
- **Lower Natural-Firing Census (`L0–L29`, page layers 1–30) — COMPLETE (30/30 done):** Push census stays shut on `L0–L29` after the layer-gap kill-pilots ([`ANSWER.md`](experiments/results/census_layer_gap/ANSWER.md)). The separate input-side `natural_firing_4c` census (kits `nf-1`/`nf-2`, zero raw corpus text, `5.3–9.4 MB` bundles) is **30/30 complete** across all `645,120` lower-half neurons: **`175,156`** named at `margin_fdp05` (estimated false share at most `5%` in every layer), `185,579` at the looser `emp_q <= 0.05` (estimated `2.6–8.7%` false; union `200,928`, intersection `159,807`), calibrated against `61,440` deranged nulls and `3,840` counterfactual forward-pass audits (`30/30` layers `p <= 7.3e-8`), in `561.43` GPU-h with **25/25** volunteer RTX 5090 layers matching home bits bit-for-bit ([`volunteers/NF_BOARD.md`](volunteers/NF_BOARD.md) · [Issue #13](https://github.com/whp199/theodolite/issues/13) · [`docs/CENSUS_REPORT.md`](docs/CENSUS_REPORT.md) · [HF Dataset](https://huggingface.co/datasets/anon135/theodolite-gemma4-31b-census)).
- **Shipped — Seekable `.jsonl.zst` Rollout Compression:** `backend/census_store.py` + `scripts/compress_census_runs.py` transparently compress rollout `.jsonl` files into multi-frame standard Zstandard (`.jsonl.zst` + `.jsonl.zst.idx`, 100% `zstd -d` and `.jsonl` backwards-compatible), shrinking `atlas_data/census/runs/` on all 30 upper 31B layers from **100 GB → 28 GB** (saving **~72.1 GiB**, `3.69×` lossless) with **~5.9–6.7 ms** median per-neuron lookup latency ([`docs/ATLAS.md`](docs/ATLAS.md#seekable-census-rollout-compression-jsonlzst)).
- **Open:**
  - Pattern tests: add same-topic near-miss controls, expose written/blind tests in the web UI, expand stored events per face, and build firing-mode clustering.
  - Wiring & census calibration: decide whether to add a resting operating point for wiring `model=use`, decide whether L37 stays in `DOSES_CALIBRATED`, measure cross-card census drift, and build a pooled/larger-control per-row null for cross-layer census search.
  - Scientist sandbox hardening: add a real-CLI check script for Codex, tighten cross-account guards on macOS / Vite proxy, and test live models against CLI reach refusals.
- *Verbatim calibration ladders, kit 1–8 trials, layer-by-layer census figures, pattern-test pilots, wiring checks, and gap kill-pilots:* [`docs/ROADMAP_ARCHIVE.md §vi`](docs/ROADMAP_ARCHIVE.md#vi--the-atlas).

---

## vii · the CPU and GGUF

Shipped and timed on 31B: torch unpackers for 15 GGUF types (bit-exact with `gguf-py`), `GGUFRuntime` + `make_runtime()`, `int4mm` CPU kernel (0.45–1.5 s/tok on QAT Q4_0 / Q4_K_M / UD-Q4_K_XL with resident layers), and `--unpacker compiled` (0.12–0.13 s/tok on RTX 5090; `verify_optics.py` passed on QAT Q4_0).

- **Open:**
  - Verify whether an official Google QAT Q4_0 GGUF matches the safetensors checkpoint bit-for-bit (lmstudio's is a distinct quantisation).
  - Run `scripts/compare_int4mm.py` canary on CPU against local QAT Q4_0 / Q4_K_M files.
  - Run CPU/K-quant sweeps, compare Q4_0 vs. checkpoint sightings, mend CUDA-only memory calls in `backend/engine_runtime.py`, and recalibrate CPU memory estimates.
  - Optional later work: GPU/CPU layer split (`-ngl`) and non-31B Gemma 4 architectures (26B-A4B MoE, E2B/E4B per-layer embeddings, shared KV).
- *Full CPU & GPU GGUF logs:* [`docs/ROADMAP_ARCHIVE.md §vii`](docs/ROADMAP_ARCHIVE.md#vii--the-cpu-and-gguf).

---

## viii · a weight edit read against the base

Shipped and 31B card-checked across Phases 1–6: non-destructive weight-edit kernel (`backend/weight_edits.py`, `backend/levelling.py`), CPU `weight_reader.py`, `bwrap` Agent's Door, Claim Gate (`level_briefs.py`, `level_claim.py`), dedicated `#/levelling` workbench + 5 LLM Scientist tools, trials of record (`level_trial.py`), llama.cpp LoRA export (`level_export.py`), volunteer re-run kits (`level_rerun.py`), cheaper-knob arms, and Claude Code / Codex / Gemini CLI / Antigravity (`agy`) drivers ([`docs/LEVELLING.md`](docs/LEVELLING.md)).

- **Shipped in the Section 2 upgrade (CPU-verified):**
  - **Attention projection edits & folded low-rank overlays:** Expanded `weight_edits.py`, `levelling.py`, `level_routes.py`, Scientist tools, and `#/levelling` to cover all 7 projections (`down_proj`, `gate_proj`, `up_proj`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, handling GQA widths, `attention_k_eq_v` missing `v_proj`, and per-head/whole-linear norm guards) plus folded low-rank overlays (`_memit_lowrank_overlays`) on `down_proj` and `o_proj`.
  - **Adopted `trial-5` rule preset:** Unblocks trials of record from `trial-3`'s structural impossibility on high-norm neurons via metric-span loudness-ratio matching (`loudness_ratio_min = 0.5`) plus a dual dominance test (both raw directed effect and loudness-normalized selectivity at `p_fw <= alpha`). Default via `scripts/levelling_trial.py register --rule trial-5`; legacy strict `--rule trial-3` preserved; un-adopted `trial-4` remains refused in `level_trial.py` and `level_export.py`.
- **Open — 31B runs & owner decisions:**
  - **First `trial-5` trial of record & cross-card re-run:** Run on 31B with an owner-written private reworded set, run a volunteer re-run kit on a second card class, and test exported LoRA adapters (`down_proj`, `gate_proj`, `up_proj`, GGUF-compiled) live in `llama.cpp`.
  - **Phase 6 agent evaluations on 31B:** Run the ruling's two-family cold-driver test, commit a fresh-session rebuild record, and run live agent drivers on the blinded planted-fault benchmark.
  - **Pending owner rulings:** Whether to adopt `propose_repair` in blinded sessions; whether to accept `agy`'s three fixed tools (`agy_fixed_tools_accepted`) and settle PR 7 CLI/telemetry/pin defaults; whether to make starter-brief forced answers base-likely (currently under the kernel item gate on 31B); direction-equivalence edge cases across scale/add/dose; and whether to keep or remove the two refused historical `trial-4` registration folders.
  - **Still not built:** Embedding and norm weight edits; fine-tuned LoRA adapters as a cheaper-knob arm; gradient-based edit discovery.
- *Verbatim Phase 1a–6 build/card-check logs, PR 4–7 review rounds (a)–(at), 22-draw known-answer variance log, and itemized owner decisions:* [`docs/ROADMAP_ARCHIVE.md §viii`](docs/ROADMAP_ARCHIVE.md#viii--a-weight-edit-read-against-the-base).
