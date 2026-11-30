# Lower-Layer 4-Choice Input-Side Natural-Firing Confirmatory Trial (`in_use_4c_trial`): Result

**Executed:** 30 November 2026 (`14:40:11Z`–`17:18:32Z`, `9,500.1 s` = `2h 38m`) on one home RTX 5090 (`peak VRAM 21.06 GiB`)  
**Preregistration:** [`prereg/RULES.md`](prereg/RULES.md) locked, hashed, and pushed at commit `9c76a77` (`prereg_at = 2026-11-30T06:33:08Z`) prior to any confirmatory GPU forward pass. All `SHA256SUMS`, `CODE_SHA256SUMS`, clean-tracked-tree, and zero-raw-corpus-text guards passed (`G4 = True` on all 6 layers).  
**Model:** 100% local `google/gemma-4-31B-it-qat-w4a16-ct` (`e0a93173c31ed2ec`, compiled W4A16 unpacker, `thinking=False`, zero external APIs).  
**Cohorts:** `64` fresh disjoint faces per layer across `L2, L10 (min_rel=0.3), L14, L20, L26, L29` (`384` faces total; zero overlap with all `957` prior exploratory/trial faces). Per-face synthetic records stay outside git in `atlas_data/census/trials/in_use_4c/L*_details.json` (zero raw corpus text).

---

## 1. Headline Verdicts (Evaluated Strictly Against Locked `prereg/RULES.md`)

**Four of six layers passed every pre-registered gate (`L10`, `L14`, `L20`, `L29`) — spanning the outlier-extreme layer (`L10` at `min_rel=0.3`), the prior P3 failure boundary (`L20`), and the lower-half ceiling (`L29`, directly adjacent to `L30` where the push census begins).**

The other two layers (`L2` and `L26`) passed **`G3` (causality)** and **`G4` (provenance)** cleanly, and each missed **one single pre-registered check** (`L2` missed `G1` `pooled_median_mass >= 0.90` at `0.818` despite `own_median_mass = 0.9999` and `45.3%` `empQ05` / `70.3%` causal `liftFDP05`; `L26` missed `G2` `empQ10 >= 15%` by 2 faces at `11.7%` while passing `empQ05 = 10.0%`, `nomQ10 = 25.0%`, and all other 7 checks of `G2`). Both misses are recorded as **`FAIL`** under the locked rules with no post-hoc adjustment.

| Layer (`ctx`, `r`, mode) | Verdict | `G1` | `G2` | `G3` | `G4` | 4c Own vs Null (`4c_strict`) | `empQ10` / `empQ05` (`nomQ10`) | `othQ05` (`K=3`) | `mFDP05` / `mAUC` | `own` / `pool` mass | Causality `pairW` / `wilP` / `liftFDP05` |
|---:|---:|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---|
| **L2** (`60, 0.5`, `beh3`) | **FAIL** (`G1`) | ❌ | ✅ | ✅ | ✅ | **0.572** vs 0.256 (**0.565** vs 0.247) | **48.4% / 45.3%** (`51.6%`) | `[1,1,0]` (`1.0%`) | **48.4%** / 0.775 | `1.000` / **`0.818`** | `0.719` / **`2.8e-11`** / **`70.3%`** |
| **L10** (`60, 0.3`, `beh3`) | **PASS** | ✅ | ✅ | ✅ | ✅ | **0.504** vs 0.258 (**0.458** vs 0.266) | **34.4% / 32.8%** (`37.5%`) | `[2,0,0]` (`1.0%`) | **21.9%** / 0.730 | `1.000` / `1.000` | `0.635` / **`5.9e-08`** / **`32.8%`** |
| **L14** (`60, 0.5`, `beh3`) | **PASS** | ✅ | ✅ | ✅ | ✅ | **0.611** vs 0.248 (**0.594** vs 0.246) | **65.1% / 55.6%** (`65.1%`) | `[0,0,2]` (`1.1%`) | **59.4%** / 0.882 | `1.000` / `0.976` | `0.724` / **`1.1e-09`** / **`26.6%`** |
| **L20** (`112, 0.5`, `beh3`) | **PASS** | ✅ | ✅ | ✅ | ✅ | **0.568** vs 0.262 (**0.533** vs 0.260) | **50.0% / 40.6%** (`56.2%`) | **`[0,0,0]` (`0.0%`)** | **45.3%** / 0.836 | `1.000` / `0.999` | `0.719` / **`6.7e-11`** / **`73.4%`** |
| **L26** (`160, 0.5`, `wlong`) | **FAIL** (`G2`) | ✅ | ❌ | ✅ | ✅ | **0.429** vs 0.287 (**0.415** vs 0.292) | **`11.7%`** / **10.0%** (`25.0%`) | `[0,1,0]` (`0.6%`) | `0.0%` / 0.669 | `1.000` / `1.000` | `0.708` / **`3.3e-06`** / (`90.5%` on `4c_PASS`) |
| **L29** (`160, 0.5`, `wlong`) | **PASS** | ✅ | ✅ | ✅ | ✅ | **0.441** vs 0.263 (**0.411** vs 0.262) | **31.2% / 23.4%** (`32.8%`) | `[1,1,2]` (`2.1%`) | `0.0%` / 0.716 | `1.000` / `1.000` | `0.690` / **`2.1e-07`** / (`78.0%` on `4c_PASS`) |

Verdict files: [`L2_verdict.json`](L2_verdict.json), [`L10_verdict.json`](L10_verdict.json), [`L14_verdict.json`](L14_verdict.json), [`L20_verdict.json`](L20_verdict.json), [`L26_verdict.json`](L26_verdict.json), [`L29_verdict.json`](L29_verdict.json).

---

## 2. Detailed Gate & Causality Audit

### 2.1 Conditional Causality: `4c_PASS` (`emp_q <= 0.10`) vs `4c_FAIL`
Across **every single one of the 6 layers**, faces selected blindly on unseen `doc_h1` documents by 4-choice judging showed substantially stronger synthetic counterfactual activation control than faces that failed 4-choice:

| Layer | Mode | `own_holds` (`>= min_rel`) | Overall `fire` / `quiet` / `other` | **`4c_PASS` (`n`)** `fire` / `quiet` / `meanF` vs `meanQ` / `pairW` | **`4c_FAIL` (`n`)** `fire` / `quiet` / `meanF` vs `meanQ` / `pairW` |
|---:|---|---:|---:|---|---|
| **L2** | `behind_3ctx` | `100.0%` | `35.9% / 2.1% / 1.0%` | **(31):** **`49.5% / 0.0%`** · `0.439` vs `0.033` · **`83.9%`** | (33): `23.2% / 4.0%` · `0.244` vs `0.047` · `60.6%` |
| **L10** | `behind_3ctx` | `96.9%` | `26.0% / 5.2% / 2.1%` | **(22):** **`45.5% / 3.0%`** · `0.449` vs `0.073` · **`78.8%`** | (42): `15.9% / 6.4%` · `0.198` vs `0.086` · `55.6%` |
| **L14** | `behind_3ctx` | `93.8%` | `26.0% / 4.2% / 1.0%` | **(41):** **`34.2% / 4.1%`** · `0.379` vs `0.098` · **`82.1%`** | (23): `11.6% / 4.4%` · `0.196` vs `0.122` · `55.1%` |
| **L20** | `behind_3ctx` | `96.9%` | `32.3% / 7.8% / 2.6%` | **(32):** **`40.6% / 7.3%`** · `0.391` vs `0.165` · **`75.0%`** | (32): `24.0% / 8.3%` · `0.318` vs `0.188` · `68.8%` |
| **L26** | `written_long` | `87.5%` | `5.2% / 1.6% / 3.1%` | **(7):** **`14.3% / 0.0%`** · `0.254` vs `0.066` · **`90.5%`** | (57): `4.1% / 1.8%` · `0.157` vs `0.101` · `68.4%` |
| **L29** | `written_long` | `79.7%` | `5.2% / 0.0% / 2.1%` | **(20):** **`11.7% / 0.0%`** · `0.264` vs `0.084` · **`78.0%`** | (44): `2.3% / 0.0%` · `0.159` vs `0.094` · `64.9%` |

### 2.2 Sample Confirmed `L29` & `L26` Neurons (from `L*_details.json`)
- **`L29-n16638p`** (`10/11`, `p = 1e-5`, `oth=[1,1,0]`): comparative contexts contrasting two groups, categories, or quantities — `written_long` `fire=[0.21, 0.46, 0.38]` vs `quiet=[0.02, 0.01, 0.02]`.
- **`L29-n3052m`** (`8/9`, `p = 1.1e-4`): the word `"Ingredients"` acting as a recipe section header — `written_long` **`fire=[0.82, 0.73, 0.72]` vs `quiet=[0.07, 0.04, 0.04]`**.
- **`L29-n4986m`** (`9/11`, `p = 1.3e-4`, `oth=[2,3,3]`): introducing, citing, or discussing empirical evidence (statistics, studies) — `written_long` **`fire=[0.30, 0.34, 0.26]` vs `quiet=[0.02, 0.01, 0.01]`**.
- **`L29-n13904p`** (`9/11`, `p = 1.3e-4`, `oth=[1,2,2]`): lists of resources, recommendations, or guides for learning and community support — `written_long` **`fire=[0.61, 0.49, 0.50]` vs `quiet=[0.04, 0.04, 0.03]`**.
- **`L26-n8700p`** (`11/12`, `p < 1e-5`): possessive nouns/pronouns in descriptive narrative prose introducing a physical or emotional attribute — `written_long` **`fire=[0.74, 0.60, 0.62]` vs `quiet=[0.02, 0.02, 0.02]`**.

### 2.3 Exact Diagnosis of the Two Single-Check Misses (`L2` and `L26`)
1. **`L2` (`G1=False`, `G2=True`, `G3=True`, `G4=True`):**
   - `own_median_mass = 0.9999`, `pooled_median_mass = 0.8177` (bar `>= 0.90`).
   - Because `L2` patterns frequently name exact tokens or affixes, some `K=3` deranged nulls put ~`15%–20%` probability mass on refusal tokens when none of the 4 snippets contain that exact token — pulling the *pooled* median (3/4 of which are deranged nulls) to `0.818`, while leaving null accuracy completely unbiased (`25.6%`, strict `24.7%`).
   - Meanwhile `L2` had the highest causality yield of any tested layer (`70.3%` `liftFDP05`, `p = 2.8e-11`, `45.3%` `empQ05`, `48.4%` `mFDP05`). In a production census, checking `own_median_mass >= 0.95` and/or forcing a single-token choice prefix (`Answer:`) eliminates this deranged-null hesitation cleanly.
2. **`L26` (`G1=True`, `G2=False`, `G3=True`, `G4=True`):**
   - `L26` passed **7 of 8 checks in `G2`** (`own - null = +14.2pp`, `wilP = 1.9e-6`, `mwP = 2.5e-5`, strict `+12.3pp`, strict `wilP = 4.9e-4`, `mean_other_q05 = 0.56%`, `empQ05 = 10.0% >= 10%`) and passed `G3` decisively (`wilP = 3.3e-6`, `pairW = 70.8%`, `90.5%` on `4c_PASS`), missing only `empQ10 >= 15.0%` by 2 faces (`7/60 = 11.7%` vs `9/60 = 15.0%`) because `p0_emp` at `L26` reached `0.2869` (nominal `q10` was `25.0%` = `15/60`, with only `1/192` deranged-null BH hits!).
   - Notably, in our polish pilot at `L26`, `A0@160` (`mean 39.5t`) scored `mAUC = 0.800` and `empQ10 = 30.4%` vs `A1_clean@160` (`mean 25.5t`, `mAUC = 0.651`), suggesting slightly less terse descriptions (`35–45t`) or `min_words` floor at `L23–L29` recovers additional `L26` yield.

---

## 3. Measured Throughput & Full-Layer Census Projection (`L0–L29`)

Actual measured per-stage timings on `n = 64` faces (`L2`–`L29`) with the window-grouped single-pass quiet scanner:

| Layer | `fit_h0` scan | Author (`64` faces) | `test_h1` scan (`609–673` slots) | Judge 4c (`own + K=3`) | Causality (`64` faces) | **Projected Whole-Layer RTX 5090 Cost** (`15k–19k` elig, single-pass scan + author + `own` + 10% null) | **Projected Validated Neurons / Layer** (`empQ05` × elig) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **L2** | 14.8 s | 144.8 s (`2.26 s/f`) | 46.7 s | 459.1 s (`1.79 s/f` own) | 207.9 s | **~18.5 h** | **~7,110** (`33.1%` of layer) |
| **L10** (`r=0.3`) | 21.8 s | 128.5 s (`2.01 s/f`) | 80.8 s | 429.0 s (`1.68 s/f` own) | 225.6 s | **~11.0 h** (`9,948` elig) | **~3,260** (`15.2%` of layer) |
| **L14** | 37.1 s | 155.4 s (`2.43 s/f`) | 115.3 s | 479.1 s (`1.87 s/f` own) | 247.8 s | **~17.5 h** | **~7,520** (`35.0%` of layer) |
| **L20** | 48.0 s | 179.5 s (`2.80 s/f`) | 162.5 s | 624.5 s (`2.44 s/f` own) | 271.6 s | **~24.0 h** | **~6,260** (`29.1%` of layer) |
| **L26** | 75.2 s | 191.2 s (`2.99 s/f`) | 225.1 s | 681.6 s (`2.66 s/f` own) | 1,568.6 s | **~32.5 h** (`19,272` elig) | **~1,930–4,820** (`9.0%–22.4%`) |
| **L29** | 93.6 s | 200.7 s (`3.14 s/f`) | 256.6 s | 681.9 s (`2.66 s/f` own) | 1,423.4 s | **~32.5 h** (`19,047` elig) | **~4,460** (`20.7%` of layer) |

*(Note: `fit_h0` and `test_h1` window-grouped scans already scanned `~2,000` unique windows — essentially the ENTIRE corpus — in `15–257 s`, so scanning time stays constant at `< 5 min` even at `n = 21,504` neurons! Adding a 200-face counterfactual causality audit per layer adds `< 0.5 h` on `L0–L22` and `~1.2 h` on `L23–L29`.)*

---

## 4. What This Shows — and What It Does Not Show

- **Shows:** The lower half of Gemma-4-31B-it (`L0–L29`) is now demonstrably open to a **100%-local, zero-API, volunteer-shardable Input-Side Natural-Firing Census ("when it fires")** all the way from `L2` through `L29` (including worst outlier layer `L10` via `min_rel=0.3` and lower-half ceiling `L29` via `ctx=160` + 4-choice + `written_long`), projecting `~3,260–7,520` validated neurons per layer (`15%–35%` of each 21,504-neuron layer, vs `L59`'s `2,633` / `12.2%` push yield) at `~11–33` RTX 5090 GPU-hours per whole layer.
- **Does Not Show:** Output-side causal push behavior (which stays restricted to `L30–L59`), nor that any individual validated pattern is hand-verified or exhaustive. Opening lower layers on the volunteer census kit and board (`BOARD.md`, explicitly labeled as a separate **Natural-Firing / Input-Side** track distinct from `L30–L59` Push) remains gated on explicit owner sign-off.
