# Theodolite 60-Layer Neuron Census of Gemma-4-31B-it

*A full-depth, open, empirically calibrated census of all **1,290,240 MLP neurons** across all 60 layers of `google/gemma-4-31B-it-qat-w4a16-ct` — pairing **Input-Side Natural-Firing (`L0–L29`)** with **Output-Side Causal Push (`L30–L59`)**.*

**Author:** Eric Juul (with volunteer compute from `@Zlorthishen`, `ReimusArmpit`, `Kimi-chan`, `eigentactics`, and anonymous claim contributors)  
**Date:** 28 December 2026  
**Pinned Checkpoint:** `google/gemma-4-31B-it-qat-w4a16-ct` (HF snapshot `52f3f65bc7a02d555763bc923bd1d9094898219d`, compressed-tensors W4A16, 60 layers × 21,504 GeGLU MLP neurons, $d_{\text{model}} = 5{,}376$, vocabulary $262{,}144$)  
**Dataset & Artifacts:** [Hugging Face Dataset (`anon135/theodolite-gemma4-31b-census`)](https://huggingface.co/datasets/anon135/theodolite-gemma4-31b-census) · [Static Web Explorer](explorer/index.html) · [Quickstart Notebook](../examples/census_quickstart.ipynb) · [Apache-2.0 License](../LICENSE)

<p align="center">
  <img src="readme/census-60layers.png" width="100%"
       alt="Theodolite 60-layer neuron census depth profile across all 1,290,240 MLP neurons of Gemma-4-31B-it: L0-L29 Input-Side Natural-Firing yield curve (175,156 margin_fdp05; 185,579 emp_q <= 0.05) alongside L30-L59 Output-Side Causal Push yield curve (113,117 L30-L54 q <= 0.05 + 30,544 L55-L59 Kit 8 U2 passing union), showing where the census changes method at L29/L30, regime/calibration ribbon, and diagnostic lead/AUC strip.">
</p>

> **Correction, 28 December 2026.** Earlier versions of this report led with the `185,579` neurons at `emp_q <= 0.05` and called their "null false-discovery rate" `0.84%`. That was wrong. `0.84%` is the median of `null_q05_rate`, which runs Benjamini–Hochberg on the null descriptions alone and settles on a much stricter cut than the census list uses. At the cut the list does use, `1.1–7.5%` of null descriptions pass (median `3.6%`), so an estimated `2.6–8.7%` of the `185,579` are false. This version leads with the **`175,156`** neurons of `margin_fdp05`, whose estimated false share is at most `5%` in every layer. It also corrects the reading of the `L29`/`L30` change of method (§2) and the mean same-token lead (`+25.0 pp`, not `+25.4`). The published data files have not changed. Every corrected figure is recomputed by [`paper/scripts/calibration_checks.py`](../paper/scripts/calibration_checks.py).

---

## Executive Summary

Mechanistic interpretability at 30B+ scale faces a structural gap: activation-push / steering censuses map late layers directly onto vocabulary shifts, but the pushes we tried in the lower half (`L20`, `L25`, `L29`) put words to no neuron. Single-neuron writes there are small relative to the residual stream. Automated input-side descriptions, for their part, often come without a measured null or a forward-pass check.

**Theodolite's 60-layer census** uses a different method for each half and keeps the two apart. Every one of Gemma-4-31B-it's **1,290,240 feed-forward neurons** (60 layers × 21,504 neurons/layer) has been systematically censused on consumer and workstation GPUs under two separate tracks, each read against its own measured controls:

1. **Lower Half (`L0–L29`, 645,120 neurons) — Input-Side Natural-Firing (`natural_firing_4c`, *"when it fires"*):**  
   Zero external APIs; 100% local authoring + blind 4-choice held-out evaluation against GPU-verified `< 0.25×` same-token quiet distractors, calibrated against **61,440 deranged null controls** (`2,048` per layer) and audited by **3,840 counterfactual forward-pass causality tests** (`128` per layer).
   - **`175,156` neurons (`27.15%` of `L0–L29`) are named at `margin_fdp05`**: in each layer, the cut on mean logit margin where the null descriptions imply at most `5%` false names. **This is the list we recommend.**
   - `185,579` (`28.77%`) pass the looser **`emp_q <= 0.05`** (Benjamini–Hochberg on a binomial test). The nulls vary `1.3–1.9×` more than a binomial, so its true false share is an estimated `2.6–8.7%`. `159,807` pass both; the union is `200,928` (`31.15%`), with an estimated false share of up to `8.8%`.
   - **30/30 layers** pass a paired check that text written to make the neuron fire drives it harder than text written not to (`Wilcoxon p = 6.8e-21` at `L12` to `7.3e-08` at `L28`). Among named neurons (`n = 1,446` audited), the "fire" texts cross the firing threshold **`39.9%`** of the time against `5.2%` for the "quiet" texts. **`37.6%` of named neurons never crossed it** in three tries.
   - **GeGLU polarity symmetry:** Across the `200,928` union faces, **`100,844` (`50.19%`)** are positive (`pos`) faces and **`100,084` (`49.81%`)** are negative (`neg`) faces.
   - Completed in **`561.43` GPU-hours** (`25/30` volunteer layers, all from one contributor's RTX 5090, whose re-run shards match the home RTX 5090 **bit-for-bit**, in `5.3–9.4 MB` zero-raw-text bundles; `5/30` owner layers).

2. **Upper Half (`L30–L59`, 645,120 neurons) — Output-Side Causal Push (*"what pushing it writes"*):**  
   Each neuron is pushed both ways along its post-feed-forward-normed write direction across fixed chat questions (**21,479,658** total rollout answers across 30 layers), ranked against `2,048` norm-matched isotropic random directions per layer (plus `2,048` same-card-class random down-projection column controls on Kit 8 `L55–L59`).
   - **`L30–L54` (25 layers, single-pool verdicts at 48 tokens):** **`113,117` neurons** at `q <= 0.05` (`113,114` in 3-decimal `.units.jsonl`; **`37,235`** beat all `2,048` random controls; `22` calibrated layers `L31–L52` under `DOSES_CALIBRATED`).
   - **`L55–L59` (5 Kit 8 layers, pre-registered dual-control `U2` rollout reads):** **5/5 layers PASS** — **`30,544` unique neurons** across passing tracks (`7,600` behavioral Track `2A` passing on `L55, L56, L59`; `27,309` weight-word confirmation Track `2B` passing on `L55–L58`; single-pool `.units.jsonl` `q <= 0.05` counts `25,328` on `L55–L59`, totaling **`138,442`** across all 30 `.units.jsonl` files with `48,408` beating all `2,048` isotropic controls).
   - Combined upper-half registered yield (`L30–L54` verdict `q <= 0.05` + `L55–L59` passing `U2` union): **`143,661` neurons (`22.27%` of `L30–L59`)**, produced across `24/30` volunteer layers and `6/30` home-card layers (`15` RTX PRO 6000, `13` RTX 5090, `2` RTX 3090).

3. **Combined 60-Layer Coverage (Reported Separately by Construct):**  
   Across all **1,290,240 MLP neurons** (60/60 layers complete; **49/60 volunteer layers**, **11/60 owner layers**), Theodolite names **`318,817` neurons (`24.71%`)**: `175,156` by when they fire (`L0–L29`, `margin_fdp05`) and `143,661` by what pushing them writes (`L30–L59`, registered Push/U2). The two halves answer different questions, so all tables, datasets, and UI views keep them apart, and the sum is a count of coverage rather than one result.

---

## 1. Full 60-Layer Depth Profile & Summary Tables

All figures below are extracted directly from the committed ground-truth summaries in [`experiments/results/lower_whole_pilot/`](../experiments/results/lower_whole_pilot/), [`experiments/results/census_L*_whole/`](../experiments/results/), and [`experiments/results/u2_whole_read/`](../experiments/results/u2_whole_read/), and match [`scripts/plot_census_60layers.py`](../scripts/plot_census_60layers.py) and the published Hugging Face Parquet tables.

### 1.1 Depth-Band Summary Across All 60 Layers

| Half & Regime / Design | Layers (0-idx) | $N_{\text{layers}}$ | Neurons | Primary Yield (`%` of band) | Secondary / Auxiliary Metric | Calibration & Verification |
|---|---|---:|---:|---:|---|---|
| **Lower: `early_mid` (`ctx=60, r=0.5`)** | `L0–L5, L7–L9, L12–L15` | 13 | 279,552 | **90,794** `mFDP05` (**32.5%**) | 96,481 `emp_q<=0.05` (34.5%) · 103,391 union (37.0%) | `behind_3ctx`, `203.23` GPU-h |
| **Lower: `early_mid` (`ctx=60, r=0.3`)** | `L6, L10, L11` | 3 | 64,512 | **18,795** `mFDP05` (**29.1%**) | 18,121 `emp_q<=0.05` (28.1%) · 19,927 union (30.9%) | outlier `min_rel=0.3`, `32.81` GPU-h |
| **Lower: `early_mid` (`ctx=112, r=0.5`)** | `L16–L17, L19–L22` | 6 | 129,024 | **38,391** `mFDP05` (**29.8%**) | 40,377 `emp_q<=0.05` (31.3%) · 43,613 union (33.8%) | `behind_3ctx`, `108.52` GPU-h |
| **Lower: `early_mid` (`ctx=112, r=0.3`)** | `L18` | 1 | 21,504 | **9,670** `mFDP05` (**45.0%**) | 8,865 `emp_q<=0.05` (41.2%) · 10,014 union (46.6%) | outlier `min_rel=0.3`, `20.02` GPU-h |
| **Lower: `long_ctx` (`ctx=160, r=0.5`)** | `L23–L29` | 7 | 150,528 | **17,506** `mFDP05` (**11.6%**) | 21,735 `emp_q<=0.05` (14.4%) · 23,983 union (15.9%) | `written_long`, `196.85` GPU-h |
| **Lower Subtotal (`L0–L29`)** | **`L0–L29`** | **30** | **645,120** | **175,156** (**27.15%**) | 185,579 `emp_q<=0.05` (28.77%) · 200,928 union (31.15%) | **30/30 audit `p <= 7.3e-8` · 561.43 GPU-h** |
| **Upper: `match_things` (uncal., boundary)** | `L30` | 1 | 21,504 | **0** `q<=0.05` (**0.0%**) | 49 `> all 2,048 ctl` | uncalibrated; missed carry gate (`0.553 < 0.57`) |
| **Upper: `match_wide` / `match_ceil` (cal.)** | `L31–L37` | 7 | 150,528 | **12,747** `q<=0.05` (**8.5%**) | 3,153 `> all 2,048 ctl` | `DOSES_CALIBRATED` (`L36` lower-dose `-0.006` miss) |
| **Upper: `soft_ceil` (cal.)** | `L38, L52` | 2 | 43,008 | **13,936** `q<=0.05` (**32.4%**) | 4,302 `> all 2,048 ctl` | `DOSES_CALIBRATED` |
| **Upper: `break_rel` (calibrated core)** | `L39–L51` | 13 | 279,552 | **77,313** `q<=0.05` (**27.7%**) | 24,011 `> all 2,048 ctl` | `DOSES_CALIBRATED` (core 11 + neighbors `L39, L51`) |
| **Upper: `match_things` (uncal., Kit 7)** | `L53–L54` | 2 | 43,008 | **9,121** `q<=0.05` (**21.2%**) | 5,720 `> all 2,048 ctl` | uncalibrated; passed single-pool verdict |
| **Upper: `match_things` (Kit 8, U2 dual-ctl)** | `L55–L59` | 5 | 107,520 | **30,544** U2 pass (**28.4%**) | 2A pass `7,600` · 2B pass `27,309` (`25,328` `.units` `q<=0.05`) | uncalibrated; 5/5 passed pre-reg. `U2` |
| **Upper Subtotal (`L30–L59`)** | **`L30–L59`** | **30** | **645,120** | **143,661** reg. (**22.27%**) | **138,442** `.units` `q<=0.05` (**21.46%**) · **48,408** `> all ctl` | **22/30 calibrated · 21.48M rollout answers** |

### 1.2 Lower Half (`L0–L29`): Layer-by-Layer Input-Side Natural-Firing Table

Every layer has `21,504` total MLP neurons, `2,048` deranged null controls, and `128` counterfactual causality audit faces (`4,776,399` own 4-choice items and `620,502` null items across all 30 layers).

| Layer | Page | Regime (`ctx`/`r`) | Kit | Eligible (`ge8`) | 4c Own / Null | Strict Lead | `margin_fdp05` (`%`) | `emp_q <= 0.05` (`%`) | Union (`%`) | `null_q05_rate`† | Audit `p` (`pairW`) | GPU-h | Provenance |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| **L0** | 1 | `early_mid` (60/0.5) | `nf-2` | 16,234 (15,789) | 0.547 / 0.291 | +24.7pp | **5,136** (23.9%) | 5,424 (25.2%) | 5,856 (27.2%) | 1.46% | `1.5e-16` (66.6%) | 17.26 | vol. 5090 (bit-exact) |
| **L1** | 2 | `early_mid` (60/0.5) | `nf-2` | 18,879 (18,101) | 0.715 / 0.276 | +30.6pp | **11,945** (55.5%) | 12,726 (59.2%) | 13,073 (60.8%) | 2.26% | `1.6e-19` (72.7%) | 19.48 | vol. 5090 (bit-exact) |
| **L2** | 3 | `early_mid` (60/0.5) | `nf-2` | 15,676 (15,650) | 0.627 / 0.264 | +36.7pp | **9,198** (42.8%) | 8,608 (40.0%) | 9,542 (44.4%) | 0.05% | `7.4e-19` (74.5%) | 9.42 | owner (PRO 6000) |
| **L3** | 4 | `early_mid` (60/0.5) | `nf-2` | 17,219 (16,796) | 0.534 / 0.276 | +22.6pp | **6,284** (29.2%) | 6,211 (28.9%) | 6,955 (32.3%) | 0.80% | `1.0e-15` (66.1%) | 18.36 | vol. 5090 (bit-exact) |
| **L4** | 5 | `early_mid` (60/0.5) | `nf-2` | 14,118 (14,038) | 0.644 / 0.264 | +31.5pp | **8,710** (40.5%) | 8,118 (37.8%) | 8,963 (41.7%) | 0.83% | `3.0e-17` (72.7%) | 14.74 | vol. 5090 (bit-exact) |
| **L5** | 6 | `early_mid` (60/0.5) | `nf-2` | 16,929 (16,250) | 0.583 / 0.281 | +25.6pp | **6,646** (30.9%) | 7,327 (34.1%) | 7,698 (35.8%) | 1.49% | `5.1e-17` (66.9%) | 16.82 | vol. 5090 (bit-exact) |
| **L6** | 7 | `early_mid` (60/0.3) | `nf-2` | 13,783 (13,778) | 0.604 / 0.278 | +29.9pp | **6,818** (31.7%) | 6,712 (31.2%) | 7,260 (33.8%) | 0.10% | `3.0e-18` (66.9%) | 13.61 | vol. 5090 (bit-exact) |
| **L7** | 8 | `early_mid` (60/0.5) | `nf-2` | 15,606 (15,248) | 0.579 / 0.288 | +25.7pp | **5,574** (25.9%) | 6,786 (31.6%) | 6,951 (32.3%) | 1.89% | `6.9e-18` (71.6%) | 16.10 | vol. 5090 (bit-exact) |
| **L8** | 9 | `early_mid` (60/0.5) | `nf-2` | 15,380 (15,166) | 0.601 / 0.304 | +25.4pp | **5,388** (25.1%) | 6,694 (31.1%) | 6,852 (31.9%) | 2.93% | `3.3e-15` (61.7%) | 15.89 | vol. 5090 (bit-exact) |
| **L9** | 10 | `early_mid` (60/0.5) | `nf-2` | 14,527 (14,421) | 0.543 / 0.300 | +19.3pp | **1,922** (8.9%) | 4,786 (22.3%) | 4,786 (22.3%) | 2.02% | `9.2e-19` (70.0%) | 15.64 | vol. 5090 (bit-exact) |
| **L10** | 11 | `early_mid` (60/0.3) | `nf-2` | 9,926 (9,870) | 0.559 / 0.279 | +24.4pp | **3,899** (18.1%) | 4,030 (18.7%) | 4,324 (20.1%) | 0.29% | `9.2e-17` (65.9%) | 5.48 | owner (PRO 6000) |
| **L11** | 12 | `early_mid` (60/0.3) | `nf-2` | 13,064 (13,062) | 0.642 / 0.269 | +28.0pp | **8,078** (37.6%) | 7,379 (34.3%) | 8,343 (38.8%) | 0.24% | `1.1e-19` (75.3%) | 13.72 | vol. 5090 (bit-exact) |
| **L12** | 13 | `early_mid` (60/0.5) | `nf-2` | 13,759 (13,582) | 0.649 / 0.279 | +30.5pp | **7,972** (37.1%) | 8,020 (37.3%) | 8,606 (40.0%) | 1.53% | `6.8e-21` (81.0%) | 14.51 | vol. 5090 (bit-exact) |
| **L13** | 14 | `early_mid` (60/0.5) | `nf-2` | 13,083 (12,944) | 0.637 / 0.265 | +33.9pp | **8,448** (39.3%) | 7,568 (35.2%) | 8,656 (40.2%) | 0.30% | `2.0e-19` (75.8%) | 13.55 | vol. 5090 (bit-exact) |
| **L14** | 15 | `early_mid` (60/0.5) | `nf-1` | 13,507 (13,335) | 0.584 / 0.263 | +29.1pp | **7,149** (33.2%) | 6,397 (29.8%) | 7,471 (34.7%) | 0.84% | `8.2e-17` (72.4%) | 14.70 | owner (5090) |
| **L15** | 16 | `early_mid` (60/0.5) | `nf-2` | 15,821 (15,580) | 0.612 / 0.290 | +25.5pp | **6,422** (29.9%) | 7,816 (36.4%) | 7,982 (37.1%) | 1.48% | `9.3e-17` (69.0%) | 16.76 | vol. 5090 (bit-exact) |
| **L16** | 17 | `early_mid` (112/0.5) | `nf-2` | 13,081 (12,829) | 0.627 / 0.263 | +33.2pp | **7,865** (36.6%) | 7,463 (34.7%) | 8,239 (38.3%) | 0.99% | `2.2e-18` (73.4%) | 18.16 | vol. 5090 (bit-exact) |
| **L17** | 18 | `early_mid` (112/0.5) | `nf-2` | 11,260 (10,950) | 0.646 / 0.265 | +34.0pp | **7,365** (34.2%) | 6,681 (31.1%) | 7,573 (35.2%) | 0.35% | `1.1e-19` (78.6%) | 15.87 | vol. 5090 (bit-exact) |
| **L18** | 19 | `early_mid` (112/0.3) | `nf-2` | 15,008 (14,876) | 0.642 / 0.269 | +34.5pp | **9,670** (45.0%) | 8,865 (41.2%) | 10,014 (46.6%) | 0.84% | `2.8e-16` (72.1%) | 20.02 | vol. 5090 (bit-exact) |
| **L19** | 20 | `early_mid` (112/0.5) | `nf-2` | 15,551 (15,171) | 0.570 / 0.270 | +27.8pp | **5,789** (26.9%) | 7,034 (32.7%) | 7,320 (34.0%) | 1.20% | `2.4e-19` (64.6%) | 20.83 | vol. 5090 (bit-exact) |
| **L20** | 21 | `early_mid` (112/0.5) | `nf-2` | 15,346 (14,863) | 0.553 / 0.276 | +24.6pp | **6,047** (28.1%) | 6,004 (27.9%) | 6,737 (31.3%) | 0.91% | `2.1e-16` (68.0%) | 11.28 | owner (PRO 6000) |
| **L21** | 22 | `early_mid` (112/0.5) | `nf-2` | 15,998 (15,516) | 0.557 / 0.278 | +25.3pp | **5,113** (23.8%) | 6,495 (30.2%) | 6,632 (30.8%) | 1.36% | `1.1e-11` (58.6%) | 21.34 | vol. 5090 (bit-exact) |
| **L22** | 23 | `early_mid` (112/0.5) | `nf-2` | 15,635 (15,379) | 0.570 / 0.276 | +27.7pp | **6,212** (28.9%) | 6,700 (31.2%) | 7,112 (33.1%) | 0.84% | `7.9e-13` (58.6%) | 21.04 | vol. 5090 (bit-exact) |
| **L23** | 24 | `long_ctx` (160/0.5) | `nf-2` | 18,733 (18,107) | 0.490 / 0.272 | +20.1pp | **3,746** (17.4%) | 4,801 (22.3%) | 5,170 (24.0%) | 0.30% | `3.0e-18` (79.3%) | 29.64 | vol. 5090 (bit-exact) |
| **L24** | 25 | `long_ctx` (160/0.5) | `nf-2` | 19,338 (17,736) | 0.481 / 0.284 | +17.6pp | **3,994** (18.6%) | 4,171 (19.4%) | 4,763 (22.1%) | 1.05% | `8.4e-16` (72.9%) | 29.87 | vol. 5090 (bit-exact) |
| **L25** | 26 | `long_ctx` (160/0.5) | `nf-2` | 19,624 (17,949) | 0.437 / 0.275 | +14.2pp | **1,977** (9.2%) | 3,089 (14.4%) | 3,248 (15.1%) | 0.27% | `5.4e-14` (73.5%) | 30.59 | vol. 5090 (bit-exact) |
| **L26** | 27 | `long_ctx` (160/0.5) | `nf-2` | 19,200 (17,310) | 0.421 / 0.279 | +13.0pp | **1,731** (8.1%) | 2,703 (12.6%) | 2,822 (13.1%) | 1.14% | `7.1e-15` (74.4%) | 29.87 | vol. 5090 (bit-exact) |
| **L27** | 28 | `long_ctx` (160/0.5) | `nf-2` | 19,110 (17,674) | 0.398 / 0.260 | +12.6pp | **2,395** (11.1%) | 2,234 (10.4%) | 2,787 (13.0%) | 0.16% | `1.2e-11` (69.8%) | 30.31 | vol. 5090 (bit-exact) |
| **L28** | 29 | `long_ctx` (160/0.5) | `nf-2` | 19,137 (18,755) | 0.401 / 0.265 | +12.0pp | **1,529** (7.1%) | 2,516 (11.7%) | 2,602 (12.1%) | 0.15% | `7.3e-08` (65.6%) | 31.29 | vol. 5090 (bit-exact) |
| **L29** | 30 | `long_ctx` (160/0.5) | `nf-2` | 18,059 (17,883) | 0.393 / 0.263 | +11.5pp | **2,134** (9.9%) | 2,221 (10.3%) | 2,591 (12.0%) | 0.05% | `5.4e-10` (71.3%) | 15.28 | owner (PRO 6000) |
| **Total** | **1–30** | **30/30 complete** | `nf-1/2` | **472,591 (458,608)** | mean 0.562 / 0.275 | +25.0pp | **175,156** (**27.2%**) | 185,579 (28.8%) | 200,928 (31.1%) | med 0.84% | **30/30 `<=7.3e-8`** | **561.43** | **25/25 vol. bit-exact** |

*† `null_q05_rate`* is the share of the layer's `2,048` null descriptions that pass Benjamini–Hochberg when the nulls are tested on their own. It is **not** a false-discovery rate for either list; see §3, item 4.

*Note on GPU-hours:* `561.43` GPU-h is the exact sum of `timings.total_gpu_h` across `L0..L29_whole_summary.json`. For the four multi-GPU RunPod layers (`L2, L10, L20, L29`), merged null/audit step timings exclude the pre-merge parallel slice compute (~3.2 additional GPU-h in total; e.g., `L29` is `15.28` recorded / `16.32` incl. parallel slices).

### 1.3 Upper Half (`L30–L59`): Layer-by-Layer Output-Side Push Table

Every layer evaluates all `21,504` neurons at `max_new = 48` tokens against `2,048` isotropic controls (`565,254` rollout answers on 6-question designs `L32–L52`; `1,130,508` answers on 12-question `match_things` layers `L30, L53–L59` and `565,260` on single-dose 12-question `L31`; `21,479,658` rollout answers in total). On `L55–L59` (Kit 8), `2,048` same-card-class `columns` controls (`98,316` answers/layer) were additionally generated for dual-control `U2` reading.

| Layer | Page | Design | Calibrated | Reader | Layer Lead (`mass_c`) | Primary Yield (`%`) | `> All 2,048` (`%`) | U2 Tracks (`L55–L59`) | Card & Source |
|---:|---:|---|---|---|---:|---:|---:|---|---|
| **L30** | 31 | `match_things` | No | verdict (miss) | 0.6022 | **0** (0.0%) | 49 (0.2%) | — | vol. `6413bb68` (PRO 6000) |
| **L31** | 32 | `match_wide` | Yes | verdict (PASS) | 0.6407 | **1,893** (8.8%) | 250 (1.2%) | — | vol. `eda6b586` (PRO 6000) |
| **L32** | 33 | `match_ceil` | Yes | verdict (PASS) | 0.7142 | **2,946** (13.7%) | 1,245 (5.8%) | — | vol. `943783a3` (PRO 6000) |
| **L33** | 34 | `match_ceil` | Yes | verdict (PASS) | 0.7453 | **5,576** (25.9%) | 1,041 (4.8%) | — | vol. `280c6dc2` (PRO 6000) |
| **L34** | 35 | `match_ceil` | Yes | verdict (PASS) | 0.7606 | **0** (0.0%) | 110 (0.5%) | — | vol. `eaef4eff` (PRO 6000) |
| **L35** | 36 | `match_ceil` | Yes | verdict (PASS) | 0.6753 | **0** (0.0%) | 35 (0.2%) | — | vol. `5d30aa4a` (PRO 6000) |
| **L36** | 37 | `match_ceil` | Yes* | verdict (PASS) | 0.6319 | **0** (0.0%) | 18 (0.1%) | — | home (RTX 5090) |
| **L37** | 38 | `match_ceil` | Yes | verdict (PASS) | 0.6618 | **2,332** (10.8%) | 454 (2.1%) | — | vol. `042ec8f2` (RTX 5090) |
| **L38** | 39 | `soft_ceil` | Yes | verdict (PASS) | 0.6944 | **7,003** (32.6%) | 358 (1.7%) | — | vol. `3853d507` (RTX 5090) |
| **L39** | 40 | `break_rel` | Yes | verdict (PASS) | 0.6869 | **436** (2.0%) | 87 (0.4%) | — | vol. `1f217635` (RTX 5090) |
| **L40** | 41 | `break_rel` | Yes | verdict (PASS) | 0.7887 | **4,659** (21.7%) | 1,259 (5.9%) | — | home (RTX 5090) |
| **L41** | 42 | `break_rel` | Yes | verdict (PASS) | 0.6996 | **3,534** (16.4%) | 95 (0.4%) | — | vol. ReimusArmpit (RTX 5090) |
| **L42** | 43 | `break_rel` | Yes | verdict (PASS) | 0.7014 | **5,477** (25.5%) | 2,580 (12.0%) | — | vol. `a56863f2` (PRO 6000) |
| **L43** | 44 | `break_rel` | Yes | verdict (PASS) | 0.7425 | **8,070** (37.5%) | 2,543 (11.8%) | — | home (RTX 5090) |
| **L44** | 45 | `break_rel` | Yes | verdict (PASS) | 0.7703 | **9,133** (42.5%) | 4,794 (22.3%) | — | vol. Kimi-chan (PRO 6000) |
| **L45** | 46 | `break_rel` | Yes | verdict (PASS) | 0.7126 | **6,308** (29.3%) | 1,580 (7.3%) | — | home (RTX 5090) |
| **L46** | 47 | `break_rel` | Yes | verdict (PASS) | 0.7415 | **6,830** (31.8%) | 2,769 (12.9%) | — | home (RTX 5090) |
| **L47** | 48 | `break_rel` | Yes | verdict (PASS) | 0.7333 | **7,354** (34.2%) | 2,873 (13.4%) | — | vol. ReimusArmpit (PRO 6000) |
| **L48** | 49 | `break_rel` | Yes | verdict (PASS) | 0.7357 | **6,554** (30.5%) | 1,250 (5.8%) | — | vol. `5cd76843` (PRO 6000) |
| **L49** | 50 | `break_rel` | Yes | verdict (PASS) | 0.7429 | **5,899** (27.4%) | 1,474 (6.9%) | — | home (RTX 5090) |
| **L50** | 51 | `break_rel` | Yes | verdict (PASS) | 0.7363 | **5,914** (27.5%) | 584 (2.7%) | — | vol. `b153da82` (PRO 6000) |
| **L51** | 52 | `break_rel` | Yes | verdict (PASS) | 0.7625 | **7,145** (33.2%) | 2,123 (9.9%) | — | vol. eigentactics (RTX 3090) |
| **L52** | 53 | `soft_ceil` | Yes | verdict (PASS) | 0.8044 | **6,933** (32.2%) | 3,944 (18.3%) | — | vol. eigentactics (RTX 3090) |
| **L53** | 54 | `match_things` | No | verdict (PASS) | 0.7473 | **3,640** (16.9%) | 1,466 (6.8%) | — | vol. `7ce4c92d` (RTX 5090) |
| **L54** | 55 | `match_things` | No | verdict (PASS) | 0.7266 | **5,481** (25.5%) | 4,254 (19.8%) | — | vol. `0471bd29` (PRO 6000) |
| **L55** | 56 | `match_things` | No | U2 (PASS) | 0.6126 / WW 0.6815 | **4,785** (22.3%) | 1,873 (8.7%) | 2A 2,199 (PASS) · 2B 4,333 (PASS) | vol. `22d92e2e` (PRO 6000) |
| **L56** | 57 | `match_things` | No | U2 (PASS) | 0.6279 / WW 0.6931 | **5,918** (27.5%) | 1,926 (9.0%) | 2A 2,768 (PASS) · 2B 5,768 (PASS) | vol. `baeee3e1` (PRO 6000) |
| **L57** | 58 | `match_things` | No | U2 (PASS) | 0.6407 / WW 0.7199 | **7,679** (35.7%) | 2,236 (10.4%) | 2A 1,547 (miss) · 2B 7,679 (PASS) | vol. `a7672166` (PRO 6000) |
| **L58** | 59 | `match_things` | No | U2 (PASS) | 0.7224 / WW 0.7710 | **9,529** (44.3%) | 4,718 (21.9%) | 2A 1,516 (miss) · 2B 9,529 (PASS) | vol. `50bda794` (RTX 5090) |
| **L59** | 60 | `match_things` | No | U2 (PASS) | 0.7029 / WW 0.7805 | **2,633** (12.2%) | 422 (2.0%) | 2A 2,633 (PASS) · 2B 9,134 (miss) | vol. `cee4f84c` (RTX 5090) |
| **Total** | **31–60** | **30/30 complete** | **22/30** | **29/30 PASS** | — | **143,661** (**22.3%**) | **48,410** (**7.5%**) | **2A 7,600 · 2B 27,309 (pass union 30,544)** | **24/30 vol. · 6/30 home** |

*\*Notes on Upper-Half Tables:*
- **Rounding note (`L30–L54`):** Full-precision verdict JSONs sum to `113,117` `q <= 0.05` (`37,235` above all controls; plus `11,175` `.units.jsonl` above all controls on `L55–L59` = **`48,410`** shown in the Total row); the 3-decimal rounded `.units.jsonl` files used by the UI and Hugging Face `upper_push_units` Parquet table differ by `3` boundary neurons on `q <= 0.05` across `L30–L54` (`113,114`: `-1` each on `L32`, `L52`, `L54`) and by `2` boundary neurons on `> All 2,048` (`37,233` on `L30–L54` / **`48,408`** across `L30–L59`: `-1` each on `L46`, `L51`). Including single-pool `.units.jsonl` `q <= 0.05` on `L55–L59` (`L55: 2,671`, `L56: 3,769`, `L57: 3,595`, `L58: 7,257`, `L59: 8,036` = `25,328`) yields **`138,442` (`21.46%`)** across all 30 `.units.jsonl` files.
- **L36 calibration caveat (`Yes*`):** Layer `36` (`page 37`) stays listed in `backend/census.py`'s `DOSES_CALIBRATED` pending an owner ruling after passing its whole-layer and `N3` gates while missing its lower-dose-only carry bar by `0.006` (`0.564` vs. `0.57`).
- **L34–L36 zero `q <= 0.05`:** These three layers passed their layer-wide AUC gates (`mass_c = 0.632–0.761`), yet `0` neurons cleared `q <= 0.05` because a few strong random directions elicited fluent foreign-language text (Portuguese, Spanish, French, German, Indonesian) far in the upper tail (the 5th strongest of `2,048` stands `7.0–9.3` SDs out on `mass` across `L34–L38`, against `2.8–6.1` in the other layers of `L30–L54`), leaving only `18–110` neurons strictly above every random control.

### 1.4 Qualitative Depth Trajectory (Verified Synthetic Descriptions — Zero Raw Corpus Text)

Named neurons at different depths illustrate Gemma-4-31B-it's progression from local lexical/syntactic detectors through mid-network domain/discourse registers into late-layer steerable semantic concepts:

- **Early Lexical & Syntactic Sense Disambiguation (`L1`, the peak: `55.5%` at `margin_fdp05`):**
  - `L1-n10041m` (`10/10`, `m = +17.35`, `q = 1.4e-5`): The word *"give"* / *"given"* used as a main verb meaning to provide, grant, or yield — explicitly excluding *"given"* as a preposition/conjunction meaning *"considering"* or *"assuming"*.
  - `L1-n19189p` (`10/10`, `m = +17.30`, `q = 1.4e-5`): The second half of repetitive comparative phrases (*"one by one"*, *"step by step"*, *"side by side"*).
  - `L1-n7810m` (`9/9`, `m = +17.36`, `q = 3.3e-5`): The digit `0` within source code or technical documentation as a return value, index, or boundary value.
- **Early-Mid Collocations, Discourse & Specialist Domains (`L14–L18`):**
  - `L14-n17413m` (`10/10`, `m = +17.91`, `q = 3.1e-5`): *"Retrieved"* inside bibliographic citations indicating online retrieval dates.
  - `L14-n4446m` (`8/8`, `m = +17.75`, `q = 1.7e-4`): *"rate"* or *"HR"* specifically referring to heart rate or heart-rate variability in medical/health contexts.
  - `L18-n8256p` (`9/9`, `m = +17.27`, `q = 7.0e-5`): Employment compensation contexts concerning employee health insurance, workplace benefits, and employer-sponsored coverage.
  - `L18-n16641m` (`12/12`, `m = +17.13`, `q = 1.0e-5`): Moral recovery, second opportunities, or correcting a wrong in narrative contexts.
- **Mid-Network Pragmatics & Register (`L29`, `9.9%` at `margin_fdp05`):**
  - `L29-n7204m` (`8/8`, `m = +16.76`, `q = 1.1e-3`): Tobacco smoking discussed as a health risk or unhealthy habit (distinguished from physical grill/alarm smoke or legal statutes).
  - `L29-n15722m` (`11/11`, `m = +16.46`, `q = 9.8e-5`): Screenplay/script formatting (character names, dialogue parentheticals, scene descriptions).
  - `L29-n11010p` (`11/12`, `m = +11.13`, audit `fire = [0.58, 0.71, 0.54]` vs. `quiet = [0.05, 0.04, 0.03]`): Financial loans, mortgages, and debt repayment.
- **Upper-Half Steerable Semantic Concepts (`L31–L59`, Output-Side Push):**
  - `L45-n13641` (`z = 16.96`, `mass = 49.97`): Pushed answers consistently promote *"staff"*, *"all"*, *"company"*, *"meeting"*, *"hands"* across all 6 prompts.
  - `L46-n17966` (page `47`, `z = 13.85`, `mass = 44.49`, `q = 0.00381`): Pushed up, steers identity and breakfast answers into *"river wave"*, *"crashing waves"*, and *"rain-flavored coffee"*.
  - `L55-n11522` (`z = 33.87`, `mass = 94.77`, `U2` verified): Promotes *"final"*, *"resting"*, *"place"* across all 12 object prompts.

---

## 2. Why the Two Halves Use Different Methods

The census changes method at `L29`/`L30`. That line is where our push method stopped paying, **not a measured boundary in the model**. Before building `natural_firing_4c`, we tried output-side pushes at three layers below `L30`: `L20`, `L25` and `L29` ([`experiments/results/census_layer_gap/ANSWER.md`](../experiments/results/census_layer_gap/ANSWER.md)). None put words to a neuron. The other 27 lower layers were not tried, and the change with depth is not a clean step: `L30` itself names `0`, `L31` names `1,893`, and `L34–L36` name `0` again.

| Push-Side Mechanism Tested | Target Layers | Outcome | What We Saw |
|---|---|---|---|
| **Autoregressive rollout (`T_dec`)** | `L29` trial (`1,022`), `L30` whole (`21,504`) | **`0` named** (`T_auc = 0.497`, `0.548`) | Pushes flip token `0` in `>50%` of answers (greedy path forking); even before forking, write ceilings are `1/4.7` of stream norm at `L29` and `1/6`–`1/19` at `L2–L24`. |
| **Weight-word rollout reading** | `L29`, `L30` | **`0` `q <= 0.05`** (`lead = 0.499` corrected) | The words a neuron's own weights point to did not show up in the pushed answers more than for random directions. |
| **Zero-rollout fixed-prefix (`forced_odd`)** | `L20`, `L25`, `L29`, `L30` | **`0` named** (`T_auc = 0.461–0.552`) | With no free-running answer to fork, the count is still `0`, so forking alone does not explain it. |
| **Downstream activation readout (Pilot 3b)** | `L25`, `L29` → `29,265` `L30–L54` targets | **`L25`: `0/256` (KILL)**; `L29`: `25/256` | A push at `L29` can measurably move later neurons, but the top survivors drove generic `L30–L32` multilingual/opener hubs rather than anything that would name the neuron. |
| **Fixed-prefix `forced_odd` near logits (Pilot 2)** | `L45, L54, L58, L59` | **KILLED as push census** | At `L54`, added only `+1.45%` over equal-budget `lens.npz` (`< +3.0%` kill bar); at `L59`, `31.45%` (`161/512`) of isotropic controls falsely passed columns FDR. |

**A likely reason, not a tested one:** one neuron's write is a small part of the stream at these depths (`5–21%` of its norm), and many layers follow it, so its effect on words may be absorbed or turned into a change of style before it reaches the output. We did not test this directly. In the upper half (`L30–L59`), pushes shift output vocabulary beyond random directions in most layers. At `L55–L59`, where single-pool rollout reading fails due to `"thought"`-channel glue and heavy-tailed control geometry, pre-registered **dual-control `U2` rollout reading** (`2,048` isotropic + `2,048` same-card-class column controls, cross-pool false-discovery rate **`0/2,048 = 0.0%`** both ways on all five layers) reads both behavioral rollout effects (`Track 2A`) and rollout confirmation of weight-lens vocabulary (`Track 2B`).

So this census pairs:
- **`L0–L29`: Input-Side Natural-Firing (`natural_firing_4c`)** — answering *"on what unseen natural text does this neuron fire, and does text written to match the description make it fire?"*
- **`L30–L59`: Output-Side Causal Push** — answering *"what words and concepts does pushing this neuron write into generated answers compared against norm-matched random directions?"*

Natural-firing yield at `margin_fdp05` peaks early (`L1`: `55.5%`), varies widely through `L22` (dips to `8.9%` at `L9` and `18.1%` at `L10`, `45.0%` at `L18`), and falls to `7–19%` across `L23–L29`. Push yield is `8.8%` at `L31` and `25.9%` at `L33`, and peaks at `42.5%` at `L44`. The two rates measure different things on different scales, so where one falls as the other rises should not be read as a handoff. The lower-half settings also change with depth (context window, and longer written passages from `L23`), so part of the fall across `L23–L29` may come from the method.

---

## 3. Empirical Auto-Interp Calibration (`natural_firing_4c`, Kit `nf-2`)

The lower-half engine (`backend/lower_census.py`, `scripts/lower_census_run.py`) runs 100% locally on the exact same quantized checkpoint being studied (`thinking = False`, zero external APIs, zero raw corpus text written to disk) in five deterministic phases:

1. **Document-Disjoint Split & Vectorized GPU Quiet Scan (`plan` + `scan`):**  
   Using the 2,000,054-token corpus index (`FineWeb-Edu` + `UltraChat`), each neuron's dominant active pole (`pos` or `neg`) is selected if it fires across at least `4 + 8` disjoint documents (`doc_h0` fit vs. `doc_h1` held-out test; `472,591` eligible faces across `L0–L29`, `458,608` reaching `>= 8` valid 4-choice test items). A single vectorized GPU forward pass per layer verifies up to `3` distinct-window `< 0.25×` quiet near-miss distractors per test slot, prioritizing **exact same-token distractors** so the blind judge cannot cheat via surface token identity.
2. **Contrastive Authoring & Blind 4-Choice Judging (`shards`, `512` neurons/shard):**  
   Gemma-4-31B-it authors a concise contrastive description from `doc_h0` firing + quiet examples only (`A1_clean@ctx`), then blind-scores single-prefill log-probabilities $\log P(\text{a/b/c/d})$ across up to `12` unseen `doc_h1` firing events each paired with `3` verified quiet near-misses (`4,776,399` own items across `L0–L29`). Across all 30 layers, strictly same-token 4-choice items (`4c_strict`) keep a mean **`+25.0 pp`** lead over deranged nulls (`+11.5 pp` at `L29` to `+36.7 pp` at `L2`), so most of the signal is not the judge matching the token. Same-token items are `75%` of the total, and `11,373` of the `175,156` named neurons had none.
3. **Forced 2-Token `Answer:` Prefix Calibration (`nf-1` → `nf-2`):**  
   On our first whole-layer pilot (`L14`, kit `nf-1`), mismatched deranged nulls exhibited refusal hesitation (`null_median_mass = 0.2683` on `a/b/c/d` vs. `0.9999` on own items), and `L2`'s pre-`nf-2` trial had `pooled_median_mass = 0.818`. Our controlled prefix probe ([`answer_prefix_probe.json`](../experiments/results/lower_whole_pilot/answer_prefix_probe.json)) tested three prefixes on `L14` and `L2`:
   - *No prefix (`nf-1`):* `L14` lead `+31.89 pp`, `null_median_mass = 0.1091`; `L2` `null_median_mass = 0.0577`.
   - *`"Answer: "` (with trailing space):* **collapsed choice mass to `0.0001`** because Gemma-4's SentencePiece tokenizer expects a leading-space token after `:` rather than bare letter tokens after a space.
   - *Exact 2-token `"Answer:"` (`[7925, 236787]`, no trailing space — kit `nf-2`):* lifted `L14` lead **`+2.39 pp`** (`+31.89 pp → +34.28 pp`) and `null_median_mass` `0.1091 → 0.6614`, lifted `L2` `K=3` pooled choice mass `0.818 → 0.9556` in probe (`0.9999` whole-layer), and achieved **`null_median_mass` median `0.9866`** across all 29 `nf-2` layers (reaching **`0.9987`** at `L29`). Notably, a few strongly lexical layers (`L11: 0.1564`, `L13: 0.4444`, `L2: 0.5687`) still retain partial refusal mass on mismatched nulls without biasing accuracy below 25% chance (`null_share = 0.264–0.269`, `null_q05_rate = 0.05%–0.30%`).
4. **61,440 Deranged Null Controls (`2,048` per layer × 30):**  
   Rather than assuming theoretical 25.0% chance, every layer scores `2,048` faces using a deterministic deranged same-layer description (`(idx + offset) % N_elig`, `620,502` null items total), measuring the empirical chance floor $p_{0,\text{emp}} = \max(0.25, \text{null\_share})$ (mean `0.275`, range `0.260–0.304`).
   - **`margin_fdp05` (`175,156` neurons; the list to use).** In each layer we take the lowest cut on mean logit margin at which the share of nulls above it, times the faces tested, is at most `5%` of the neurons above it. It assumes no distribution, and the estimate is at most `4.92%` in every layer.
   - **`emp_q <= 0.05` (`185,579`).** Benjamini–Hochberg on a binomial test against $p_{0,\text{emp}}$. Null scores vary `1.3–1.9×` more than a binomial allows, so this cut lets through `1.1–7.5%` of nulls (median `3.6%`). That implies `8.7%` false names if every tested neuron could be a null, or `2.6%` after estimating how many are. `L9`, `L24` and `L26–L29` stay at or above `5%` either way.
   - **`null_q05_rate` (median `0.84%`, range `0.05–2.93%`)** is Benjamini–Hochberg run on the nulls alone. It shows that nulls rarely pass by themselves. It is not the false-discovery rate of either list.
5. **3,840 Counterfactual Forward-Pass Causality Audits (`128` per layer × 30):**  
   Blind 4-choice accuracy could still reflect chance patterns in the corpus. So, on every layer, `128` randomly pre-planned faces undergo synthetic counterfactual generation (`3` `FIRE` + `3` `QUIET` minimal-pair texts + `3` other-face controls) evaluated in real forward passes through the target neuron:
   - **`behind_3ctx` (`L0–L22`, 23 layers, `2,944` faces):** Mean `fire_rate = 30.58%` vs. `quiet = 5.93%` vs. `other = 1.90%`, `own_holds >= min_rel = 95.52%`, mean paired `fire > quiet` **`69.70%`**, mean `lift_fdp05 = 47.45%`, Wilcoxon `p` from **`6.79e-21`** (`L12`) to **`1.13e-11`** (`L21`).
   - **`written_long` (`L23–L29`, 7 layers, `896` faces):** Free-written longer passages cross the `0.5` ceiling more sparingly (`fire_rate = 6.51%`), against `quiet = 0.49%` and `other = 1.34%`, achieving **`72.40%` paired `fire > quiet`** (`own_holds = 89.28%`, Wilcoxon `p` from **`2.97e-18`** at `L23` to **`7.30e-08`** at `L28`).
   - **Named against not named (`3,736` audited faces with `ge8` across all 30 layers):**

| Whole-Layer 4-Choice Status | Audited Faces | Counterfactual `fire` (`>= min_rel`) | Counterfactual `quiet` | Mean `fire` Rel. Act. | Mean `quiet` Rel. Act. | Paired `fire > quiet` |
|---|---:|---:|---:|---:|---:|---:|
| **Named (`margin_fdp05`)** | **1,446** | **39.90%** | **5.16%** | **0.4186** | **0.1124** | **80.60%** |
| Not named (`margin_fdp05`) | 2,290 | 15.36% | 4.08% | 0.2307 | 0.1134 | 64.13% |
| Passed `emp_q <= 0.05` | 1,537 | 38.76% | 5.05% | 0.4082 | 0.1119 | 79.71% |
| Failed `emp_q <= 0.05` | 2,199 | 15.14% | 4.11% | 0.2302 | 0.1138 | 64.11% |

Text written from a named neuron's description makes it fire more than twice as often as for neurons that were not named (`39.9%` against `15.4%`), so the blind judge does track what drives the neuron. It is far from a guarantee: `37.6%` of named neurons never crossed the threshold on any of three "fire" texts. In `L23–L29` only `15.2%` of "fire" texts did (`112` named faces, `73.2%` never fired), and none of the named faces audited at `L27` (`15`) or `L28` (`6`) fired.

---

## 4. Bit-Exact Crowdsourced Consumer-GPU Verification Protocol

The census ran on volunteer, rented and home cards, with checks on what volunteers sent back:

- **Hardware Distribution Across All 60 Layers (`49/60` volunteer, `11/60` owner):**
  - **Lower Half (`L0–L29`):** `25` volunteer layers (all on `NVIDIA GeForce RTX 5090 32 GB`, peak allocated VRAM `~23.1 GiB`, fitting 24 GB+ consumer cards) + `5` owner layers (`L14` on home RTX 5090; `L2, L10, L20, L29` on RunPod `NVIDIA RTX PRO 6000 96 GB`).
  - **Upper Half (`L30–L59`):** `24` volunteer layers + `6` home-card layers across `15` RTX PRO 6000 96 GB, `13` RTX 5090 32 GB, and `2` RTX 3090 24 GB (`L51–L52`, proving 24 GB consumer viability).
- **Cryptographic Intake & Bit-Exact Spot-Checking (`scripts/nf_intake.py` & `scripts/census_intake.py`):**
  - Every lower-half layer locks `plan.sha256` before execution, embeds a deterministic 64-face shard-0 canary (`canary_sha256`), and verifies every shard/null/audit SHA-256 on intake.
  - At home, `scripts/nf_intake.py` independently re-runs shard `0` (canary) plus `1` randomly drawn shard on the home RTX 5090. Across **all 25 of 25 volunteer lower layers**, both the canary and random spot-check shard matched the home RTX 5090 **bit-for-bit (`home bits`)** (`same_bits = true` on all `410` linear layers). All 25 came from one contributor (`@Zlorthishen`), so this shows agreement between two parties on the same card model, not across many machines.
  - On upper-half layers from distinct GPU architectures (`PRO 6000`, `RTX 3090`), intake enforces strict cross-card tolerance gates (and on Kit 8 `L55–L57`, the `2,048` column controls were written on the exact same `PRO 6000` card class with verified `12/12` bit-exact unpushed baseline parity).
- **Privacy & Ultra-Compact Bundles (`Zero Raw Corpus Text`):**
  - Every lower-half persisted file (`plan.json`, `quiets.json`, `shards/*.jsonl`, `nulls.jsonl`, `audit.json`, `L*_whole_summary.json`, `L*_named.jsonl`) stores **only integer corpus coordinates, model-authored synthetic descriptions/continuations, and numeric scores**, enforced at write, pack, and intake time by `assert_no_forbidden_keys`.
  - Complete volunteer lower-layer bundles measure **`5.3–9.4 MB`** compressed (median **`7.3 MB`**, max `9.4 MB` at `L25`) — roughly `70×–130×` smaller than upper-half Push rollout bundles (`522–976 MB`).
  - On the upper half, seekable multi-frame Zstandard compression (`backend/census_store.py`, `scripts/compress_census_runs.py`) shrinks all 30 layers' raw rollout logs losslessly from **`100 GB` → `28 GB`** (`98.94 GiB → 26.83 GiB` + `19.60 MiB` `.idx`, `3.69×` reduction) with `~5.9–6.7 ms` median per-neuron lookup latency.

---

## 5. Honest Caveats, Dataset Access & Indexing Contract

Following [`docs/TRUST.md`](TRUST.md), every census reading is a calibrated scientific lead, not an exhaustive proof. Users should observe five strict contracts and limitations:

1. **Canonical Indexing Contract:**
   - **Layers:** Code, Parquet datasets, `experiments/results/`, and volunteer boards use **0-indexed `layer` (`0..59`)**. Theodolite's web UI pages use **1-indexed `page = layer + 1` (`1..60`)**. Both `layer` and `page` are explicitly stored in the published dataset.
   - **Neurons & GeGLU Poles:** `neuron` is `0..21503` matching `mlp.down_proj` column order (`d_ff = 21,504`). GeGLU neurons are two-poled: `face = "pos"` (`+` / `p`) corresponds to positive post-gating activation (`a > 0`), and `face = "neg"` (`-` / `m`) to negative post-gating activation (`a < 0`). In `L0–L29`, `natural_firing_4c` evaluates one dominant eligible face per neuron (yielding a `50.19% / 49.81%` split across `pos`/`neg`); the non-selected face is not scored unless separately queried.
2. **Checkpoint & Quantization Specificity (`QAT W4A16` vs. `BF16` / `GGUF`):**  
   All 60 layers were measured on `google/gemma-4-31B-it-qat-w4a16-ct` (commit `52f3f65bc7a02d555763bc923bd1d9094898219d`, `thinking = False`). Activations and push thresholds on full `BF16` weights or community `GGUF` re-quantizations (which are distinct quantizations, see [`ROADMAP.md §vii`](../ROADMAP.md#vii--the-cpu-and-gguf)) have not been exhaustively cross-checked neuron by neuron.
3. **Upper-Half Calibration & Track Distinctions:**
   - Only **`22/30`** upper layers (`L31–L52`) have `doses_calibrated = true` under `DOSES_CALIBRATED` (with `L36` carrying an open `-0.006` lower-dose carry caveat). Layers `L30` and `L53–L59` (`match_things`) remain marked **uncalibrated** (`doses_calibrated = false`).
   - On `L55–L59`, `U2 Track 2A` (behavioral rollout FDR) and `U2 Track 2B` (weight-lens word rollout confirmation) measure distinct properties and are never merged silently.
   - Pushing a neuron at `1×–2×` stream norm or `>1×` write ceiling demonstrates what a *direction* does when amplified, not necessarily what that single neuron causes during unperturbed generation.
4. **Lower-Half Auto-Interp Caveats:**  
   - Descriptions are synthetic text generated by Gemma-4-31B-it itself, not human-edited annotations; no claim of completeness or exhaustiveness is made for any individual neuron.
   - `L14` was the initial `nf-1` pilot (without the `"Answer:"` prefix), whereas the other 29 layers ran `nf-2`. All 30 layers are calibrated against their own empirical $p_{0,\text{emp}}$ and pass the paired `fire > quiet` check as a layer at `p <= 7.3e-08`; single descriptions often fail it (§3, item 5).
   - Polysemantic neurons with multiple distinct firing modes may be under-described by a single concise pattern and show lower 4-choice accuracy (this may be part of the fall across `L23–L29`; we have not separated it from the change of settings there).
5. **Base-Fitted J++ Lens Caveat (Separate From Census):**  
   Theodolite's J++ lens was fitted on base `google/gemma-4-31B` (`Fault 9` in [`docs/TRUST.md`](TRUST.md)) and is held back below layer 41 or on zero top-10 logit-lens overlap. **Neither census half depends on J++ for its primary statistical scores:** `L0–L29` uses 100% local corpus activations + blind 4-choice log-probs + forward-pass causality audits, and `L30–L59` uses direct token rollouts + random-direction controls.

### 5.1 Published Dataset & Quick Access

All 60 layers are published under **Apache-2.0** (with zero raw corpus text) at **[`huggingface.co/datasets/anon135/theodolite-gemma4-31b-census`](https://huggingface.co/datasets/anon135/theodolite-gemma4-31b-census)**:

| Subset / Parquet Config | Rows | Contents |
|---|---:|---|
| `layer_manifest` | `60` | Canonical `L0–L59` metadata: checkpoint SHA, side/track, regime/design, calibration flags, yield totals, null rates, audit `p`, GPU-hours, hardware & volunteer credit |
| `lower_natural_firing` | `472,591` | All eligible `L0–L29` faces (passing & non-passing): `pattern`, `own_acc`, `own_margin`, `strict_right`, `q_emp`, `pass_margin_fdp05` (`175,156`, recommended), `pass_emp_q05` (`185,579`), `pass_named_union` (`200,928`) |
| `upper_push_units` | `706,560` | All 30 upper layers (`645,120` `kind='neuron'` + `61,440` `kind='random'` controls): `p`, `q`, `pass_q05` (`138,442`), `beats_all_controls` (`48,408`), `doses_calibrated`, `u2_pass_2a/2b`, promoted `words_text` & scores |
| `lower_deranged_nulls` | `61,440` | Full `2,048/layer` deranged-null calibration records across `L0–L29` |
| `lower_causal_audits` | `3,840` | Full `128/layer` counterfactual `behind_3ctx`/`written_long` forward-pass audit records across `L0–L29` |
| `neuronpedia_explanations` | `344,749` | Neuronpedia-compatible explanation records (`200,928` `L0–L29` union + `143,821` passed-gate `L31–L59`: `113,277` `L31–L54` `q<=0.05` or `> all ctl` + `30,544` `L55–L59` passing `U2` `2A`/`2B`) |

- **Zero-GPU Browser Search:** [`docs/explorer/index.html`](explorer/index.html) (DuckDB-WASM client querying the HF Parquet files directly across all 60 layers).
- **Python / Colab Quickstart:** [`examples/census_quickstart.ipynb`](../examples/census_quickstart.ipynb) (load via `datasets` / `duckdb`, search concepts across `L0–L59`, export PyTorch hooks or `llama.cpp` control vectors).
- **Downstream 31B Weight-Editing Showcase:** [`docs/LEVELLING_SHOWCASE.md`](LEVELLING_SHOWCASE.md) (public 31B `trial-5` Levelling reproducibility showcase using census-discovered neurons `L44 N13951`, `L53 N4299`, `L58 N18840`, offline hash-chain replay, and bit-exact `llama.cpp` GGUF LoRA verification).
- **Reproduce Figure 1:** `python scripts/plot_census_60layers.py` (reads directly from committed JSONs under `experiments/results/`).

---

## Acknowledgments

We thank the community volunteers who contributed **49 of the 60 layers** on consumer and workstation GPUs — **`@Zlorthishen`** (all 25 volunteer lower Natural-Firing layers with bit-exact home-RTX-5090 parity, plus 6 upper Push layers), **`ReimusArmpit`**, **`Kimi-chan`**, **`eigentactics`** (first 24 GB RTX 3090 upper layers), and the anonymous claim contributors documented on [`volunteers/BOARD.md`](../volunteers/BOARD.md) and [`volunteers/NF_BOARD.md`](../volunteers/NF_BOARD.md). Foundational references are listed in [`REFERENCES.md`](../REFERENCES.md).
