# Exploratory 5-Layer Lower-Layer Input-Census Pilot (`L2, L14, L20, L26, L29`)

**Status:** `exploratory: true` · `registered: false` · `gates_nothing: true`  
**Script:** [`scripts/lower_layer_pattern_pilot.py`](../../../scripts/lower_layer_pattern_pilot.py)  
**Data:** [`pilot_results.json`](pilot_results.json), [`L2_pilot.json`](L2_pilot.json), [`L14_pilot.json`](L14_pilot.json), [`L20_pilot.json`](L20_pilot.json), [`L26_pilot.json`](L26_pilot.json), [`L29_pilot.json`](L29_pilot.json) (plus v1 truncation diagnostic [`L2_pilot_v1_thinking_bug.json`](L2_pilot_v1_thinking_bug.json))  
**Hardware & Runtime:** 100% local `google/gemma-4-31B-it-qat-w4a16-ct` (compiled W4A16 unpacker) on one home RTX 5090 · `6,492.6 s` (`108.2 min`) total across 5 layers (`120` fresh `doc_4_8` faces, disjoint from all `813` previously sampled `(layer, neuron)` pairs) · peak allocated VRAM `21.06 GiB` · zero external APIs · zero raw corpus text written to disk.

---

## 1. Executive Summary

Prior work killed all output-side ("push") approaches across the lower half (`L0–L29`) and showed that the local input-side baseline (`P3`, 2-choice `a/b`, `before=60`, positive-only authoring) stalled at `L20` (`15.6%` `BH q <= 0.10`, `G1` mass collapse, `G3` behind failure) while `L23–L29` had never been tested.

This exploratory 5-layer diagnostic pilot tested four targeted fixes across the full lower-half depth span (`L2, L14, L20, L26, L29`, `n=24` fresh faces/layer):

1. **Strict single-letter judge prompt (`C4_strict`)** completely eliminated the `G1` probability-mass failure across every layer (`pooled_median_mass = 0.979–1.000`, up from `0.036–0.11` in P3).
2. **4-choice blind near-miss judging (`a/b/c/d`: 1 firing + 3 GPU-verified `<0.25x` unseen `doc_h1` quiet decoys, chance `25%`) broke open ALL FIVE tested depths — including `L26` and `L29`, where 2-choice collapsed to `0.0%`:**
   - **`L2`:** `66.7%` (`16/24`) at `BH q <= 0.05` (`own 68.6%` vs `29.8%` null; strict same-token `66.5%` vs `27.8%`; vs empirical `p0=0.298`: `58.3%` `q <= 0.05`).
   - **`L14`:** `58.3%` (`14/24`) at `BH q <= 0.05` and **`70.8%` at `margin_fdp05`** (`own 61.8%` vs `28.6%` null; vs empirical `p0=0.286`: `58.3%` `q <= 0.05`, non-parametric `accFDP05 = 58.3%`).
   - **`L20`:** **`45.8%` at `BH q <= 0.10` / `41.7%` at `BH q <= 0.05`** (nearly 3× P3's `15.6%`; `own 50.0%` vs `26.3%` null; strict same-token `45.7%` vs `23.5%`; vs empirical `p0=0.263`: `45.8%` `q <= 0.10`, `25.0%` `q <= 0.05`).
   - **`L26`:** **`33.3%` (`8/24`) at `BH q <= 0.10` / `16.7%` at `BH q <= 0.05`** vs **`0.0%` on 2-choice** (`own 44.0%` vs `26.5%` null; strict same-token `40.2%` vs `27.1%`; **`0/72` deranged-null BH discoveries**; identical `33.3% / 16.7%` against empirical `p0=0.265`).
   - **`L29`:** **`29.2%` (`7/24`) at `BH q <= 0.05`** vs **`0.0%` on 2-choice** (`own 38.1%` vs `27.3%` null; strict same-token `36.4%` vs `26.6%`; **`0/72` deranged-null BH discoveries**; holds identically at **`29.2%` against empirical `p0=0.273`** AND **`29.2%` on non-parametric `accFDP05`**).
3. **Counterfactual causality cleanly separates `L0–L22` from `L23–L29` and validates that `4-choice` winners are real:**
   - **`L2, L14, L20`:** Multi-context `behind_3ctx` passes per-face empirical FDP (`lift_fdp05 = 50.0%, 33.3%, 41.7%`, `wilcoxon p = 2.6e-3, 1.5e-4, 4.8e-4`, `own_holds = 91.7%–100%`). Standalone `written` also hits `0.0%` quiet / `0.0%` other false fires (`lift_fdp05 = 45.8%` at `L2`, `33.3%` at `L20`).
   - **`L26, L29`:** Neurons transition to **long-context document/genre/discourse state** (`own_holds` at `before=112` drops to `62.5%` / `75.0%`). Short standalone sentences (`written`) fail completely (`fire = 1.4%`, `p > 0.63`), whereas `behind_3ctx` retains significant population causal lift (`L26 p = 1.4e-3`, `L29 p = 2.9e-3`) and concentrates sharply on `4-choice` winners (`L26 4c_PASS pair_win = 75%` vs `56%` fail; `L29 4c_PASS beh_fire = 19%`, `pair_win = 67%` vs `6%`, `43%` fail).
4. **Authoring ablation surprise:** Explicit CoT (`A2`) was **2× slower and slightly worse** than direct `thinking=False` authoring (`A0` / `A1`) on 4 of 5 layers — meaning `A0`/`A1` paired with 4-choice should be both **faster and at least as strong** as the `A2-4c` numbers reported here.

> **Scope boundary:** This opens `L0–L29` to a **100%-local Input-Side Natural-Firing Census ("when it fires")**, not an output-side push census ("what it pushes"). It must be labeled distinctly from `L30–L59`'s push census.

---

## 2. Full 5-Layer Blind Near-Miss Judging Ablation (`doc_h1` Unseen Documents)

All judging runs strictly on unseen `doc_h1` passages (`n=24` fresh `doc_4_8` faces/layer, `~9.5` items/face, `K=3` deranged same-layer pattern nulls on `A0@60`, `A2-2c`, `A2-4c`, and `A2-4c_strict`; `K=1` on `A0@112` and `A1`).

### 2.1 Authoring & Context-Window Comparison (2-Choice `a/b`, `p0 = 0.50`)

| Layer | `ctx` | `A0@60` (pos-only) | `A0@112` (judge ctx only) | `A1@ctx` (contrastive direct) | `A2@ctx` (contrastive CoT) | `A0@60` `mAUC` / `mFDP05` | `A2-2c` `q10` / `mFDP05` / `mass` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **L2** | 60 | **0.801** vs 0.524 (`+0.277`) | — | 0.783 vs 0.496 (`+0.288`) | 0.748 vs 0.512 (`+0.236`) | **0.890 / 62.5%** | 50.0% / 50.0% / 0.998 |
| **L14** | 60 | **0.765** vs 0.553 (`+0.211`) | — | 0.742 vs 0.557 (`+0.185`) | 0.756 vs 0.532 (`+0.223`) | 0.887 / **62.5%** | 41.7% / 58.3% / 0.999 |
| **L20** | 112 | 0.677 vs 0.549 (`+0.128`) | 0.677 vs 0.517 (`+0.160`) | **0.750** vs 0.509 (**`+0.241`**) | 0.728 vs 0.544 (`+0.184`) | 0.732 / 0.0% | 29.2% / 29.2% / 0.999 |
| **L26** | 112 | **0.681** vs 0.486 (`+0.194`) | 0.651 vs 0.506 (`+0.145`) | 0.630 vs 0.468 (`+0.162`) | 0.625 vs 0.491 (`+0.135`) | **0.852** / 0.0% (`58.3%` @FDP10) | **0.0%** / 0.0% / 1.000 |
| **L29** | 112 | 0.567 vs 0.506 (`+0.061`) | **0.593** vs 0.519 (`+0.074`) | 0.580 vs 0.506 (`+0.074`) | 0.571 vs 0.527 (`+0.045`) | 0.617 / 0.0% | **0.0%** / 0.0% / 1.000 |

**Key diagnostic takeaways from 2-choice:**
- **At `L20`, authoring (not judge context alone) drove the gain:** `A0@60` (`0.677`) → `A0@112` (`0.677`, `+0.0pp`) → `A1@112` (`0.750`, **`+7.3pp`**, lead `+0.241` vs `+0.128`). Contrastive `doc_h0` near-misses eliminated vague guesses (e.g., `L20-n14093p`: `A0` guessed *"before a line break"*, while `A1` nailed *"immediately preceding a date or a specific year"* → `9/10` on 4-choice).
- **At `L26` and `L29`, 2-choice at `n=10` hits a hard statistical wall (`0.0%` `BH q <= 0.10` across every authoring arm):** even when `A0@60` achieved `68.1%` accuracy and `mAUC = 0.852` (`p = 1.4e-7`) at `L26`, `8/10` gives `p = 0.0547` under `p0 = 0.50`, failing single-face `p < 0.05` and leaving `0%` after BH.
- **Explicit CoT (`A2`) can be dropped:** `A2` lost to `A1` on 4 of 5 layers (`L2, L20, L26, L29`) and took 2× longer (`130–236 s` vs `61–136 s`). Meanwhile `A0` (8 positives, no negatives) beat `A1` (6 positives + 3 negatives) at `L2, L14, L26` because `A1`'s prompt occasionally nudged it toward brittle orthographic rules (e.g., *"followed by a consonant"* at `L29-n13851m`, *"preceded by a newline"* at `L26-n1429p`) when 3 negatives lacked a clean surface contrast.

### 2.2 The Breakthrough: 4-Choice (`a/b/c/d`, `p0 = 0.25`) + Strict Empirical-Null Audits

| Layer | `A2-4c` Own vs Null (`+lead`) | `4c_strict` Own vs Null (`sameTok%`) | `q <= 0.10` / `q <= 0.05` (nom `0.25`) | Deranged Null `oth_q10` / `oth_q05` (`K=3`) | **Empirical-`p0` `q <= 0.10` / `q <= 0.05`** | **Non-Param `accFDP05` / `mFDP05`** | `mAUC` (`mwP`) | `mass` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **L2** | **0.686** vs 0.298 (`+0.388`) | **0.665** vs 0.278 (`85.8%`) | **66.7% / 66.7%** | `[0,1,1]` / `[0,1,1]` | **66.7% / 58.3%** (`p0=0.298`) | 29.2% / **45.8%** (`70.8%` @10) | 0.899 (`2.7e-9`) | 0.979 |
| **L14** | **0.618** vs 0.286 (`+0.332`) | **0.558** vs 0.279 (`75.0%`) | **58.3% / 58.3%** | `[0,0,1]` / `[0,0,1]` | **58.3% / 58.3%** (`p0=0.286`) | **58.3% / 70.8%** | 0.819 (`1.5e-6`) | 0.998 |
| **L20** | **0.500** vs 0.263 (`+0.237`) | **0.457** vs 0.235 (`80.2%`) | **45.8% / 41.7%** | `[1,5,0]` / **`[0,0,0]`** | **45.8% / 25.0%** (`p0=0.263`) | 0.0% / 0.0% (`29.2%` @10) | 0.814 (`2.3e-6`) | 0.992 |
| **L26** | **0.440** vs 0.265 (`+0.175`) | **0.402** vs 0.271 (`87.2%`) | **33.3% / 16.7%** | **`[0,0,0]` / `[0,0,0]`** | **33.3% / 16.7%** (`p0=0.265`) | 0.0% / 0.0% (`29.2%` @10) | 0.769 (`4.2e-5`) | 0.997 |
| **L29** | **0.381** vs 0.273 (`+0.108`) | **0.364** vs 0.266 (`90.5%`) | **29.2% / 29.2%** | **`[0,0,0]` / `[0,0,0]`** | **29.2% / 29.2%** (`p0=0.273`) | **29.2%** / 0.0% (`20.8%` @10) | 0.604 (`6.4e-2`) | 0.999 |

**Why 4-choice works mathematically:** At `n=10`, 2-choice (`p0=0.50`) requires `9/10` (`p=0.0107`; `8/10` fails at `p=0.0547`), whereas 4-choice (`p0=0.25`) gives `p=0.0197` at `6/10` (`p=0.0342` even against empirical `p0=0.28`) and `p=0.0035` at `7/10` (`p=0.0070` at `p0=0.28`). That boosts single-face statistical power dramatically at only `~0.6–1.0 s/face` extra prefill cost.

**Important null-calibration catch:** On `10%–25%` of items where `<3` same-token quiet decoys existed, `anywhere` fallback decoys nudged deranged-null accuracy slightly above `0.250` (`0.263–0.298`), and one `L20` null replicate hit `5/24` at `q <= 0.10` (`0/24` at `q <= 0.05`; on strictly same-token `4c_strict`, `L20` null accuracy dropped to `0.235` and `other_p05_rate` fell from `12.5%` to `2.2%`). Across all 5 layers, **testing BH `q <= 0.05` against `max(0.25, empirical_null_share)`** yields `0/24` null hits on `13/15` null replicates (`1/24` on `2/15`) while preserving `58.3% (L2)`, `58.3% (L14)`, `25.0% (L20)`, `16.7% (L26)`, and `29.2% (L29)`.

---

## 3. Counterfactual Causality & Validation of `L26–L29` Winners

### 3.1 Layer-Wide Counterfactual Results (`A2` Patterns, Unseen `doc_h1`, `K=3` Other-Face Nulls)

| Layer | `own_holds` (`ctx`) | `written` fire / quiet / oth | `written` `wilP` / `liftFDP05` | `behind_3ctx` fire / quiet / oth | `behind_3ctx` `pairW` / `wilP` / `liftFDP05` | **`4c_PASS` vs `4c_FAIL` (`behind_3ctx` fire / meanF / pairW)** |
|---:|---:|---:|---:|---:|---:|---|
| **L2** | **100.0%** | 0.236 / **0.000** / **0.000** | `3.2e-4` / **45.8%** | 0.319 / 0.042 / **0.000** | 0.569 / `2.6e-3` / **50.0%** | **PASS (16):** `0.38` / `0.342` / **`0.69`** vs FAIL (8): `0.21` / `0.165` / `0.33` |
| **L14** | **91.7%** | 0.097 / **0.000** / **0.000** | `8.8e-4` / 0.0% | 0.194 / 0.014 / 0.014 | 0.694 / **`1.5e-4`** / **33.3%** | **PASS (14):** `0.29` / `0.383` / **`0.86`** vs FAIL (10): `0.07` / `0.105` / `0.47` |
| **L20** | **91.7%** | 0.139 / **0.000** / **0.000** | `2.0e-4` / **33.3%** | 0.181 / 0.083 / 0.014 | 0.653 / **`4.8e-4`** / **41.7%** | **PASS (11):** `0.21` / `0.251` / **`0.67`** vs FAIL (13): `0.15` / `0.232` / `0.64` (wr `0.73` vs `0.46`) |
| **L26** | **62.5%** | 0.014 / 0.028 / 0.014 | `6.4e-1` / 0.0% | 0.097 / 0.042 / 0.028 | 0.625 / **`1.4e-3`** / 0.0% | **PASS (8):** `0.08` / `0.257` / **`0.75`** vs FAIL (16): `0.10` / `0.214` / `0.56` (`oh 0.65` vs `0.50`) |
| **L29** | **75.0%** | 0.014 / **0.000** / **0.000** | `7.7e-1` / 0.0% | 0.097 / 0.056 / 0.028 | 0.500 / **`2.9e-3`** / 0.0% | **PASS (7):** **`0.19`** / **`0.302`** / **`0.67`** vs FAIL (17): `0.06` / `0.183` / `0.43` |

### 3.2 What the Passing `L26` and `L29` Neurons Actually Are (Qualitative Audit)

Inspection of the passing `L26` (`8/24`, `q <= 0.06`) and `L29` (`7/24`, all `q <= 0.015`, `0/72` null hits) neurons explains the physics of the `L23–L29` transition completely:

- **Passing `L26` examples:**
  - `L26-n1429p` (`9/10`, `q=0.0007`): programming keywords/identifiers (`return`, `append`, `printf`) within indented source code.
  - `L26-n6539p` (`8/10`, `q=0.0033`, `bf=[0.31,0.27,0.37]` vs `bq=[0.16,0.13,0.09]`): verbs describing prevention, avoidance, or mitigation of negative outcomes.
  - `L26-n14438m` (`8/10`, `q=0.0033`, `bf=[0.39,0.10,0.46]` vs `bq=[0.11,0.02,0.02]`): noun serving as the object of a comparison (`like` / `as`).
  - `L26-n16848p` (`7/10`, `q=0.021`, `2c=9/10`): webpage navigational links, menu items, or UI labels (`Request Transcription`, `Related Articles`, `APA citation`).
  - `L26-n6740m` (`6/10`, `q=0.059`): first token of a model's affirmative/structured response (`Yes`, `Sure`, `Of course`).
- **Passing `L29` examples (all `q <= 0.0145`, `accFDP05` winners):**
  - `L29-n8805p` (`7/10`, `q=0.014`): tokens introducing an item/ingredient in a structured recipe list.
  - `L29-n14425p` (`7/10`, `q=0.014`, `bf=[0.11,0.72,0.62]` vs `bq=[0.02,0.40,0.12]`): common function words inside narrative/fantasy storytelling.
  - `L29-n15579m` (`6/8`, `q=0.0145`, `bf=[0.58,0.89,0.26]` vs `bq=[0.19,0.48,0.38]`): words within health, fitness, nutrition, or physical training contexts.
  - `L29-n20074p` (`7/10`, `q=0.014`, `2c=9/10`): professional sports teams (football/soccer), athletes, and competitions.
  - `L29-n16280m` (`7/10`, `q=0.014`, `2c=8/10`): distinct entry or cell value within a structured list, table, or formatted layout.
  - `L29-n21074m` (`7/10`, `q=0.014`): first token immediately following a chat turn boundary (`user` / `model`).
  - `L29-n816p` (`7/8`, `q=0.0092`): formal nouns in technical/academic/code contexts.

**Why `written` fails and `behind_3ctx` has residual `QUIET` activation at `L26–L29`:** These neurons read **document-level genre/domain/discourse state**. A 15-word standalone sentence (`written`) never builds enough document context (`own_holds` already falls to `62.5%` at `before=112` tokens!), while dropping only `12` tokens behind an already-soccer/already-storytelling `300`-token prefix leaves the residual stream in the same genre during `QUIET` (`mQ = 0.14–0.16`, vs `mO = 0.08–0.12` and `mF = 0.22–0.23`). Even so, `behind_3ctx` still beats `QUIET` and `OTHER` significantly (`p = 1.4e-3` at `L26`, `2.9e-3` at `L29`) and separates `4c_PASS` from `4c_FAIL` cleanly.

### 3.3 Engineering Lesson from v1 (`L2_pilot_v1_thinking_bug.json`)

In v1, native `thinking=True` hit its token cap on `24/24` authoring prompts, `24/24` `written` prompts, and `72/72` `behind_3ctx` prompts, burning `23 min` on `L2` alone, corrupting `5/24` patterns with mid-thought bullet fragments after forced `<channel|>`, and truncating `QUIET` texts off the end. Switching to `thinking=False` in v2 cut `L2` runtime from `2,030 s` to `1,387 s` and achieved **`120/120` clean pattern parses** and **`100%` (`72/72`) `written` and `behind_3ctx` parses** across all 5 layers.

---

## 4. Full Lower-Half (`L0–L29`) Eligibility, Yield, and GPU-Hour Projections

### 4.1 Neuron-Level `doc_4_8` Eligibility Across `L0–L29` (from `passages.d`, `21,504` neurons/layer)

- **Normal early/mid layers (`L0–L5, L7–L9, L12–L17, L19–L22`):** `52.5%–88.2%` (`11,293–18,961` neurons/layer) qualify at `min_rel=0.5`, rising to `73.8%–92.9%` at `min_rel=0.3`.
- **Outlier-extreme layers (`L6, L10, L11, L18`):** `ext_p90` spikes to `92–198`, dipping `min_rel=0.5` eligibility to `20.6%` (`L10`), `38.9%` (`L6`), `40.9%` (`L11`), and `45.3%` (`L18`). Relaxing to `min_rel=0.3` restores **`46.3%` (`L10`), `64.4%` (`L6`), `60.8%` (`L11`), and `70.1%` (`L18`)** (`76.8%–83.9%` using all stored top/sampled events).
- **Post-transition layers (`L23–L29`):** Median extremes drop ~10× (`15.25` at `L22` → `1.66–4.78` at `L23–L29`), jumping `min_rel=0.5` eligibility to **`87.3%–91.6%` (`18,774–19,696` neurons/layer)** (`91.9%–94.6%` at `min_rel=0.3`).

### 4.2 Projected Whole-Layer Yield & RTX 5090 Cost (Optimized Production Pipeline)

In this pilot, `verify_n_quiets_gpu` scanned one neuron at a time (`1.1–4.9 s/face`, which would be `~15–20 GPU-hours` per 15k faces). **For a full layer, `windows.npy` only contains `1,957` `doc_h1` windows total (`1M` tokens).** One batched pass of those `1,957` windows through layer `l` verifies quiet candidates for **all `21,504` neurons simultaneously in ~70 seconds (`0.02 GPU-hours`)** — a ~`1,000×` speedup over per-face verification.

Combining that single-pass quiet scan with direct authoring (`A0` or `A1`, `~2–4 s/face`, dropping CoT `A2`) and 4-choice prefill judging (`~1.6–2.4 s/face` for `own`, `+10%` or `K=1` deranged null):

| Layer | Eligible Neurons (`r=0.5`) | Pilot `4c` `q <= 0.10` / `q <= 0.05` | Projected Validated Neurons / Layer | RTX 5090 GPU-h (own + 10% null) | RTX 5090 GPU-h (own + full `K=1` null) |
|---:|---:|---:|---:|---:|---:|
| **L2** | 15,689 (`73.0%`) | 66.7% / 66.7% | **~10,460** (`48.6%` of layer) | ~18 h | ~26 h |
| **L14** | 13,532 (`62.9%`) | 58.3% / 58.3% | **~7,890** (`36.7%` of layer) | ~19 h | ~25 h |
| **L20** | 15,405 (`71.6%`) | 45.8% / 41.7% | **~6,420–7,060** (`30%–33%`) | ~22 h | ~32 h |
| **L26** | 19,272 (`89.6%`) | 33.3% / 16.7% | **~3,210–6,420** (`15%–30%`) | ~24 h | ~36 h |
| **L29** | 19,047 (`88.6%`) | 29.2% / 29.2% | **~5,560** (`25.8%` of layer) | ~20 h | ~30 h |

For comparison, the solved upper-half push census on `L59` (`u2_whole_read`) yielded **`2,633` named neurons (`12.2%`)** in ~`35–40` RTX 5090 GPU-hours. Every tested lower layer from `L2` to `L29` projects **higher whole-layer yield at lower GPU cost**, and shards cleanly into 500-neuron volunteer jobs.

---

## 5. Exploratory Polish Pilot Addendum (`L10@r03, L20@112, L26@160, L29@160`)

**Script:** [`scripts/lower_layer_polish_pilot.py`](../../../scripts/lower_layer_polish_pilot.py) · **Data:** [`../lower_layer_polish_pilot/polish_results.json`](../lower_layer_polish_pilot/polish_results.json) (`3,960 s`, peak VRAM `21.03 GiB`, zero fresh faces burned on `L20/L26/L29`, `24` fresh `min_rel=0.3` faces on `L10`).

| Layer (`ctx`, `r`) | Arm | 4c Own vs Null (`4c_strict`) | `q10` / `q05` / `empQ05` | `othQ05` | `mAUC` (`mwP`) | `mass` | Causality (`own_holds`, `pairW`, `wilP`) |
|---:|---|---:|---:|---:|---:|---:|---|
| **L10** (60, `0.3`) | `A0@60` | 0.473 vs 0.267 (`0.430` vs `0.280`) | 33.3% / 33.3% / 33.3% | `[0,0,0]` | 0.675 (`5.2e-3`) | 0.237 | — |
| **L10** (60, `0.3`) | **`A1_clean@60`** | **0.509** vs 0.266 (**`0.495`** vs `0.256`) | **50.0% / 41.7% / 41.7%** | **`[0,0,0]`** | **0.730** (`4.0e-4`) | **0.999** | `behind_3ctx`: `oh 100%`, `liftFDP05 37.5%`, `wilP 6.6e-3` |
| **L20** (112, `0.5`) | `A0@112` | 0.487 vs 0.299 (`0.446` vs `0.317`) | 41.7% / 41.7% / 29.2% | `[0,0,0]` | 0.778 (`2.5e-5`) | 0.992 | — |
| **L20** (112, `0.5`) | **`A1_clean@112`** | **0.560** vs 0.280 (**`0.522`** vs `0.283`) | **58.3% / 50.0% / 37.5%** | `[0,2,0]` | **0.837** (`4.1e-7`) | **1.000** | `written_long`: `oh 91.7%`, **`pairW 85.1%`**, `q/oth 0.0%`, `wilP 1.6e-5` |
| **L26** (160, `0.5`) | `A0@160` | **0.439** vs 0.265 (`0.402` vs `0.275`) | **30.4%** / 17.4% / 17.4% | `[0,0,0]` | **0.800** (`5.7e-6`) | 0.972 | `written_long`: **`oh 79.2%`** (was `62.5%`), **`pairW 66.7%` (`85.7%` on `4c_PASS`)**, `q/oth 0.0%`, `wilP 2.9e-3` |
| **L26** (160, `0.5`) | **`A1_clean@160`** | 0.430 vs 0.297 (`0.407` vs `0.304`) | 26.1% / **21.7% / 21.7%** | **`[0,0,0]`** | 0.651 (`1.4e-2`) | **0.999** | — |
| **L29** (160, `0.5`) | `A0@160` | 0.416 vs 0.296 (`0.401` vs `0.308`) | 20.8% / 16.7% / 4.2% | `[0,0,0]` | 0.705 (`1.4e-3`) | 0.985 | — |
| **L29** (160, `0.5`) | **`A1_clean@160`** | **0.446** vs 0.280 (**`0.415`** vs `0.291`) | **29.2%** / 8.3% / 8.3% | **`[0,0,0]`** | **0.766** (`5.1e-5`) | **1.000** | `written_long`: **`oh 83.3%`** (was `75.0%`), **`pairW 75.0%` (`85.7%` on `4c_PASS`, `mF 0.301` vs `mQ 0.076`)**, `q/oth 0.0%`, `wilP 1.3e-3` |

**Locked decisions flowing directly into [`experiments/results/in_use_4c_trial/prereg/RULES.md`](../in_use_4c_trial/prereg/RULES.md):**
1. **Lock `A1_clean@ctx` as the single direct author:** Won cleanly at `L10`, `L20`, and `L29`, beat `A0` on `empQ05` at `L26`, and held `pooled_median_mass = 0.999–1.000` everywhere (avoiding `A0`'s `[[...]]` bracket-echo collapse to `mass = 0.237` at `L10`).
2. **Lock `ctx_before = 160` for `L23–L29`:** Lifted `own_holds` (`62.5% → 79.2%` at `L26`, `75.0% → 83.3%` at `L29`) and lifted `L29` `mAUC` from `0.604` (`p = 6.4e-2`) to `0.766` (`p = 5.1e-5`).
3. **Lock `min_rel = 0.3` for outlier-extreme layers `{6, 10, 11, 18}`:** Validated on `L10` (`41.7%` `empQ05`, `0/72` null hits, `37.5%` `behind_3ctx` `lift_fdp05`).
4. **Lock regime-matched causality:** `behind_3ctx` for `L0–L22` (`33%–50%` per-face `lift_fdp05`) and `written_long` (`3+3` standalone 60–90 word minimal-pair paragraphs) for `L23–L29` (`0.0%` quiet/other false fires, `85.7%` paired FIRE > QUIET on `4c_PASS` faces, `4.0×–4.7×` activation ratio).

---

## 6. Next Step: Pre-Registered Confirmatory Trial (`in_use_4c_trial`)

The locked preregistration package is drafted and hashed for owner review under [`experiments/results/in_use_4c_trial/prereg/`](../in_use_4c_trial/prereg/RULES.md) (awaiting explicit owner approval before launching any confirmatory GPU pass).
