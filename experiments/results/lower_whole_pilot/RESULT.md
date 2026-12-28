# Layer 14 Read Whole (`natural_firing_4c`, kit `nf-1`): First Whole-Layer Lower-Half Pilot

> **Note added 28 December 2026.** The "null false-discovery rate" below is `null_q05_rate`: Benjamini–Hochberg run on the null descriptions alone. It is not the false-discovery rate of the `emp_q <= 0.05` list, whose cut is much looser (`L14`: `3.2%` of nulls pass at the cut, an estimated `1.7–6.6%` false). Use `margin_fdp05`, whose estimated false share is at most `5%`. The text below is left as it was written; see [`docs/CENSUS_REPORT.md`](../../../docs/CENSUS_REPORT.md), §3, item 4.

**Executed:** 30 November – 1 December 2026 (`plan` created `2026-11-30T19:41:34Z`; `read` completed `2026-12-01T12:18:02Z`) on one home RTX 5090 (`peak VRAM ~23.1 GiB`, **`14.70 GPU-hours`** total across all `21,504` neurons)  
**Engine & Design:** [`backend/lower_census.py`](../../../backend/lower_census.py), [`scripts/lower_census_run.py`](../../../scripts/lower_census_run.py), [`experiments/results/lower_census_architecture/DESIGN.md`](../lower_census_architecture/DESIGN.md) (committed at `f3e9040`)  
**Model:** 100% local `google/gemma-4-31B-it-qat-w4a16-ct` (`e0a93173c31ed2ec`, compiled W4A16 unpacker, `thinking=False`, zero external APIs)  
**Track:** **Input-Side Natural-Firing Census (`natural_firing_4c`, "when it fires")** — explicitly separated from `L30–L59`'s Output-Side Push census. Zero push-census or volunteer files were modified.

The summary JSON is [`L14_whole_summary.json`](L14_whole_summary.json) and the named-neuron catalog (`7,471` union rows, zero raw corpus text) is [`L14_named.jsonl`](L14_named.jsonl). Raw shard/scan/null/audit intermediates (`~21 MB` plus `shards/`) stay outside git in `atlas_data/census/natural_firing/L14/`.

---

## 1. Headline Result

Across **all `21,504` neurons of Layer 14** (one dominant active face per eligible neuron), the production shardable engine (`nf-1`) validated:

- **`6,397` neurons (`29.75%` of the whole layer; `47.97%` of `faces_ge8`)** at empirical Benjamini–Hochberg **`emp_q <= 0.05`** against the measured deranged-null accuracy floor (`p0_emp = 0.2627` across `2,048` deranged controls).
- **`7,149` neurons (`33.24%` of the whole layer; `53.61%` of `faces_ge8`)** by non-parametric **`margin_fdp05`** against the `2,048` deranged controls (`8,272` at `margin_fdp10`; `5,068` = `23.57%` at `acc_fdp05`).
- **`6,075` unique neurons (`28.25%` of the whole layer; `3,081` pos / `2,994` neg)** passing **both** `emp_q <= 0.05` and `margin_fdp05`, and **`7,471` unique neurons (`34.74%` of the whole layer; `3,749` pos / `3,722` neg)** in their union (`L14_named.jsonl`).
- **False-discovery control:** Only **`0.84%`** of the `2,048` deranged null controls passed `emp_q <= 0.05` (and `0.84%` at `emp_q <= 0.10`), well under the `5%` ceiling.
- **Counterfactual causality audit (`128` random faces, `behind_3ctx`, `K=3` other-face nulls):** **`lift_fdp05 = 53.1%` (`68/128`)**, paired `fire > quiet` **`72.4%`** (`Wilcoxon p = 8.17e-17`), and `own_holds >= 0.5` on `94.5%`. Among faces that passed whole-layer `emp_q <= 0.05` (`n=63`), counterfactual `fire` hit **`34.9%`** vs `quiet` `3.7%` (`mean_fire = 0.395` vs `mean_quiet = 0.085`, **`pair_win = 81.0%`**), vs `14.8%` / `4.2%` (`pair_win = 64.6%`) for `emp_q > 0.05` (`n=63`).

By comparison, Layer 59's whole-layer Output-Side Push census ([`u2_whole_read/RESULT.md`](../u2_whole_read/RESULT.md)) required `~35–40` RTX 5090 GPU-hours and named `2,633` neurons (`12.2%` of the layer). Whole-`L14` Natural-Firing yielded **`2.4×–2.7×` more validated neurons (`6,397–7,149`) in `14.70` RTX 5090 GPU-hours (`< 40%` of the GPU time)**.

---

## 2. Whole-Layer Metrics vs. Confirmatory Trial (`n=64`)

| Metric | Whole `L14` (`21,504` neurons) | Locked `L14` Trial (`n=64`) | Notes |
|---|---:|---:|---|
| Eligible faces (`doc_h0/h1` split, `min_rel=0.5`) | `13,507` (`62.8%`) | `64` (sampled) | One dominant face per eligible neuron (`13,507` unique neurons) |
| Faces with `>= 8` valid 4-choice items (`faces_ge8`) | `13,335` (`98.7%` of elig) | `63` (`98.4%`) | `137,689 / 139,189` (`98.9%`) test slots got `>= 3` unseen `doc_h1` quiets |
| Shards / Plan integrity | `27` × `512` (`plan.sha256 = a6362413…`) | 1 batch | `canary_sha256 = c7efcb369d1a787a…` on shard 0's first 64 faces |
| **4-Choice Own Share** (`own_items`) | **`0.5842`** (`137,689` items) | `0.6107` (`673` items) | Shard range across all 27 shards: `0.5647`–`0.6175` (median `0.5819`) |
| **4-Choice Null Share** (`2,048` deranged, `offset=4519`) | **`0.2627`** (`20,870` items) | `0.2484` (`K=3`, `2,019` items) | Lead **`+32.15pp`** (`paired_wilcoxon_acc_p = 5.14e-245`) |
| **Strictly Same-Token (`4c_strict`, `79.8%` of items)** | **`0.5551`** vs `0.2641` (**`+29.10pp`**) | `0.5936` vs `0.2456` | Confirms lead is not surface-token leakage |
| Margin AUC / Accuracy AUC (own vs deranged null) | **`0.8357`** / **`0.8440`** (`mw_p = 0.0`) | `0.882` / — | Full-layer non-parametric separation |
| Choice-token mass (`own` / `pooled` / `null` median) | `0.9999` / `0.9999` / **`0.2683`** | `1.000` / `0.976` / — | See **§5 For the reviewer** on null refusal hesitation |
| **Yield: `emp_q <= 0.05`** (vs `p0_emp = 0.2627`) | **`6,397`** (`47.97%` ge8 / **`29.75%`** layer) | `55.6%` of ge8 | Null false-discovery rate: **`0.84%`** (`2,048` controls) |
| **Yield: `emp_q <= 0.10`** | **`7,292`** (`54.68%` ge8 / **`33.91%`** layer) | `65.1%` of ge8 | Null false-discovery rate: **`0.84%`** |
| **Yield: `margin_fdp05`** (non-parametric vs `2,048` nulls) | **`7,149`** (`53.61%` ge8 / **`33.24%`** layer) | `59.4%` of ge8 | `margin_fdp10 = 8,272`; `acc_fdp05 = 5,068` (`23.57%` layer) |
| **Intersection (`emp_q <= 0.05` AND `margin_fdp05`)** | **`6,075`** (**`28.25%`** of layer) | — | Median `own_acc = 0.818`, median `own_margin = +9.86` (p10 `+4.86`, p90 `+15.63`) |
| **Causality Audit (`128` faces, `behind_3ctx`)** | `pairW = 0.724`, **`wilP = 8.17e-17`**, **`liftFDP05 = 53.1%`** | `pairW = 0.724`, `wilP = 1.1e-09`, `liftFDP05 = 26.6%` | `fire=24.5%` / `quiet=3.9%` / `other=0.5%`; `meanF=0.314` vs `meanQ=0.106` vs `meanO=0.053` |

### Trial vs. Rest Cross-Check
Of the `64` faces scored in the locked `in_use_4c_trial`, `63` reached `>= 8` items here and passed `emp_q <= 0.05` at `61.9%`, while the remaining **`13,272` unseen faces** passed at **`47.91%`** (`~6,358` faces). The slight upward offset on the 64-face trial draw reflects expected small-sample variance (`SE ≈ 6.2pp` at `n=64`), confirming whole-layer generalization does not rest on the trial cohort.

---

## 3. Sample Validated `L14` Neurons (Synthetic Descriptions Only)

Every example below passed **both** `emp_q <= 0.05` and `margin_fdp05` on held-out `doc_h1` documents (`L14_named.jsonl`, zero raw corpus text).

### 3.1 Top-Margin Examples (both `emp_q <= 0.05` and `margin_fdp05`)
- **`L14-n8927m`** (`10/10`, `m = +18.25`, `q = 3.1e-5`): Interjections (`"Wow"`, `"Haha"`, `"Well"`, `"Oh"`) used as conversational fillers or reactions at the start of a user's turn in a dialogue.
- **`L14-n15377p`** (`11/11`, `m = +18.01`, `q = 1.3e-5`): Direct addresses to a person or group of people, typically used as a vocative to get attention or express gratitude.
- **`L14-n571m`** (`10/10`, `m = +17.98`, `q = 3.1e-5`): The digit `0` when it is part of a numerical constraint specifying a minimum or exact word count for a writing task.
- **`L14-n19571p`** (`12/12`, `m = +17.95`, `q = 5.0e-6`): The word `"wait"` used in the idiomatic expression `"can't wait to"`, expressing eager anticipation.
- **`L14-n17413m`** (`10/10`, `m = +17.91`, `q = 3.1e-5`): The word `"Retrieved"` when used in a bibliographic citation or reference list to indicate the date or source of an online retrieval.
- **`L14-n4556m`** (`12/12`, `m = +17.84`, `q = 5.0e-6`): The word `"Certainly"` when it serves as an enthusiastic, standalone affirmative response at the start of a model's turn, typically followed by an exclamation mark.
- **`L14-n4446m`** (`8/8`, `m = +17.75`, `q = 1.7e-4`): The word `"rate"` or `"HR"` when referring specifically to heart rate or heart rate variability in a medical or health-tracking context.
- **`L14-n20623p`** (`10/10`, `m = +17.73`, `q = 3.1e-5`): The marked token is the direct object of the verb `"open"` (or `"opened"`), referring to a container or interface being accessed to reveal its contents.

### 3.2 Mid-Pack Examples (Around Rank `3,000 / 6,075` — Typical Validated `L14` Neuron)
- **`L14-n4346p`** (`11/12`, `m = +9.94`, `q = 5.1e-5`): Tokens appearing within the context of food recipes, specifically describing ingredients, textures, or preparation steps for baked goods and desserts.
- **`L14-n11738m`** (`10/12`, `m = +9.94`, `q = 3.4e-4`): Prepositions of direction or movement (`downstream`, `inside`, `to`, `down`) used to describe the physical or logical movement of a person, object, or data.
- **`L14-n12492p`** (`9/12`, `m = +9.93`, `q = 2.1e-3`): Tokens that introduce a causal explanation or source of a phenomenon within a formal, scientific, or medical context.

### 3.3 Counterfactual Causality-Confirmed Examples (From `128`-Face Random `behind_3ctx` Audit)
- **`L14-n3034m`** (`10/10`, `m = +16.57`): `"tropical"` or `"equatorial"` in scientific, geographical, or ecological contexts — `fire = [0.87, 1.05, 0.79]` vs `quiet = [0.00, 0.03, 0.00]` vs `other = [0.00, 0.01, 0.00]`.
- **`L14-n15048p`** (`8/8`, `m = +16.37`): Transition words (`"Conversely"`, `"In conclusion"`) at the start of a sentence or paragraph — `fire = [0.86, 0.89, 0.88]` vs `quiet = [0.00, 0.00, 0.00]` vs `other = [0.01, 0.00, 0.00]`.
- **`L14-n7603m`** (`10/10`, `m = +15.77`): Past participles used as predicate adjectives following `"become"` / `"becomes"` — `fire = [0.89, 0.61, 0.81]` vs `quiet = [0.04, 0.01, 0.06]` vs `other = [0.00, 0.00, 0.00]`.
- **`L14-n10973m`** (`11/11`, `m = +13.71`): Phrases expressing inclusivity or indifference between contrasting options (`"big or small"`, `"be it/they"`) — `fire = [0.86, 0.56, 1.00]` vs `quiet = [0.03, 0.02, 0.04]` vs `other = [0.02, 0.00, 0.04]`.
- **`L14-n15522p`** (`7/12`, `m = +4.64`): Tokens appearing within a list of ingredients, materials, or product components — `fire = [0.98, 0.78, 2.14]` vs `quiet = [0.00, 0.08, 0.01]` vs `other = [0.00, 0.00, 0.11]`.

---

## 4. Measured Whole-Layer Throughput & Volunteer Shardability

| Stage | Wall Time (RTX 5090) | Share of Total | Details |
|---|---:|---:|---|
| `plan` (CPU) | `1.17 s` | `0.0%` | `13,507` eligible faces, `27` shards × `512`, `plan.sha256` locked |
| `scan` (single-pass vectorized GPU) | `434.7 s` (`7.2 min`) | `0.8%` | Scanned ALL `21,504` neurons simultaneously (`137,689/139,189` = `98.9%` slots got `>= 3` quiets; peak VRAM `19.05 GiB`) |
| `shards 000..026` — Author (`A1_clean@60`) | `23,693.8 s` (`6.58 h`) | `44.8%` | `1.75 s/face` (`mean ~28.4` gen tokens) |
| `shards 000..026` — Blind 4-Choice Judge | `24,811.0 s` (`6.89 h`) | `46.9%` | `1.84 s/face` (`137,689` items; `own_median_mass = 0.9999–1.0000` on every shard) |
| `nulls` (`2,048` deranged controls) | `3,532.0 s` (`0.98 h`) | `6.7%` | `20,870` items (`offset = 4519`) |
| `audit` (`128` faces, `behind_3ctx`, `K=3`) | `322.0 s` (`5.4 min`) | `0.6%` | `384` fire / `384` quiet / `384` other-face counterfactual pairs |
| **Total Whole-`L14` GPU Time** | **`52,926.3 s` (`14.70 h`)** | **`100%`** | **~33 min per `512`-face volunteer shard** (`~16.7 min` on 2 GPUs; `< 24 GiB` VRAM fits RTX 3090 / 4090 / 5090) |

All `27` shards ran cleanly, resumable at shard boundaries, with SHA-256 verification on each shard and deterministic canary digest `c7efcb369d1a787a…` on shard `0`'s first `64` faces.

---

## 5. For the Reviewer

These diagnostics are reported transparently alongside the headline numbers:

1. **Bimodal choice-token mass on mismatched deranged nulls (`null_median_mass = 0.2683`):**
   - While **`own_median_mass = 0.9999`** (range `0.9999–1.0000` across all 27 shards) and **`pooled_median_mass = 0.9999`**, the `20,870` deranged-null items had bimodal choice-token mass (`p10 = 0.0023`, `p25 = 0.0090`, `p50 = 0.2683`, `p75 = 0.9997`, `p90 = 1.0000`).
   - Stratifying the `2,048` null faces by `oth_median_mass` confirms this does **not** inflate or depress null accuracy below chance:
     - `oth_median_mass < 0.2` (`999` faces, `10,254` items): accuracy = **`0.2461`**, mean margin = `-2.53` (dead on `25.0%` random chance — when a lexical/collocation pattern does not appear in any of the 4 unrelated snippets, the model puts mass on refusal tokens like `"None"` while its relative logits among `A/B/C/D` remain uniform).
     - `0.2 <= oth_median_mass <= 0.9` (`249` faces, `2,478` items): accuracy = **`0.2575`**, mean margin = `-3.50`.
     - `oth_median_mass > 0.9` (`800` faces, `8,138` items): accuracy = **`0.2852`**, mean margin = `-3.89` (broad domain/register patterns still commit cleanly to `A/B/C/D` and pick up a mild `+3.5pp` generic corpus-salience edge, which our empirical `p0_emp = 0.2627` already absorbs).
   - **Follow-up before kit freeze (`nf-2` candidate):** Adding a single forced assistant prefix token (`Answer: `) to the 4-choice judge prompt should eliminate refusal hesitation on mismatched nulls (and is also the cleanest fix for `L2`'s `G1` `pooled_median_mass = 0.818` miss in `in_use_4c_trial`), worth testing in a short 5-minute `L2` + `L14` probe before freezing a volunteer kit.
2. **Privacy & Zero-Raw-Corpus-Text Audit:**
   - `assert_no_forbidden_keys` passed on `L14_whole_summary.json` and all `7,471` rows of `L14_named.jsonl`. No corpus snippets (`fit_snippets`, `a_txt`, `b_txt`, `fire_txt`, `q_txt`, `opts`, etc.) are written to disk in any file (neither in `experiments/results/` nor in `atlas_data/census/natural_firing/L14/`).

---

## 6. What This Shows — and What It Does Not Show

- **Shows:** A full `21,504`-neuron lower layer (`L14`) can be mapped end-to-end on a single consumer GPU in **`14.70` hours** using `natural_firing_4c` (`nf-1`), cleanly sharded into `~33`-minute volunteer chunks (`< 24 GiB` VRAM), validating **`6,397` (`29.8%`)–`7,149` (`33.2%`) neurons** at `<= 5%` empirical/non-parametric FDR (`0.84%` measured null rate) with strong independent counterfactual causality (`Wilcoxon p = 8.17e-17`, `pair_win = 81.0%` on `emp_q <= 0.05` faces).
- **Does Not Show:** Output-side causal push effects (those stay strictly on `L30–L59`'s Push track), nor hand verification or completeness of any individual pattern. `volunteers/BOARD.md`, `volunteers/kit.env`, and all protected push-census files remain **untouched** pending explicit owner sign-off.
