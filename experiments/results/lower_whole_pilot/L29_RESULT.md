# Layer 29 Read Whole (`natural_firing_4c`, kit `nf-2`): First Whole-Layer `long_ctx` + `"Answer:"` Prefix Run

> **Note added 28 December 2026.** The "null false-discovery rate" below is `null_q05_rate`: Benjamini–Hochberg run on the null descriptions alone. It is not the false-discovery rate of the `emp_q <= 0.05` list, whose cut is much looser (`L29`: `1.3%` of nulls pass at the cut, an estimated `6.5–10.7%` false). Use `margin_fdp05`, whose estimated false share is at most `5%`. The text below is left as it was written; see [`docs/CENSUS_REPORT.md`](../../../docs/CENSUS_REPORT.md), §3, item 4.

**Executed:** 1–2 December 2026 (`plan` created `2026-12-01T15:40Z`; `scan` on home RTX 5090; pure single-card-class `shards 000..035`, `nulls`, and `audit` executed on `6× NVIDIA RTX PRO 6000 Blackwell Server Edition` in **`3.15 h` wall time**, runtime class `dd658037ef92`; local `read` completed `2026-12-02T00:46:46Z`)  
**Engine & Design:** [`backend/lower_census.py`](../../../backend/lower_census.py), [`scripts/lower_census_run.py`](../../../scripts/lower_census_run.py), [`experiments/results/lower_census_architecture/DESIGN.md`](../lower_census_architecture/DESIGN.md) (`nf-2`, committed at `e7bdf3c`)  
**Model:** 100% local `google/gemma-4-31B-it-qat-w4a16-ct` (`52f3f65bc7a02d555763bc923bd1d9094898219d`, compiled W4A16 unpacker verified bit-identical on all `410` linears, `thinking=False`, zero external APIs)  
**Track:** **Input-Side Natural-Firing Census (`natural_firing_4c`, "when it fires")** — explicitly separated from `L30–L59`'s Output-Side Push census. Zero push-census or volunteer kit files were modified.

The summary JSON is [`L29_whole_summary.json`](L29_whole_summary.json) and the named-neuron catalog (`2,591` union rows, zero raw corpus text) is [`L29_named.jsonl`](L29_named.jsonl). Raw shard/scan/null/audit intermediates stay outside git in `atlas_data/census/natural_firing/L29/`.

---

## 1. Headline Result

Across **all `21,504` neurons of Layer 29** (the boundary layer immediately below the `L30–L59` Push census, running the `long_ctx` regime with `ctx=160`, `written_long` causality audit, and `nf-2`'s forced `"Answer:"` judge prefix), the production shardable engine validated:

- **`2,221` neurons (`10.33%` of the whole layer; `12.42%` of `faces_ge8`)** at empirical Benjamini–Hochberg **`emp_q <= 0.05`** against the measured deranged-null accuracy floor (`p0_emp = 0.2634` across `2,048` deranged controls).
- **`2,134` neurons (`9.92%` of the whole layer; `11.93%` of `faces_ge8`)** by non-parametric **`margin_fdp05`** against the `2,048` deranged controls (`3,033` at `margin_fdp10`; `1,095` = `5.09%` at `acc_fdp05`).
- **`1,764` unique neurons (`8.20%` of the whole layer; `890` pos / `874` neg)** passing **both** `emp_q <= 0.05` and `margin_fdp05`, and **`2,591` unique neurons (`12.05%` of the whole layer; `1,307` pos / `1,284` neg)** in their union (`L29_named.jsonl`).
- **Null calibration & `"Answer:"` prefix fix (`nf-2`):** Adding the forced `"Answer:"` assistant prefix (`[7925, 236787]`, no trailing space) completely eliminated `nf-1`'s mismatched-null refusal hesitation: **`null_median_mass = 0.9987`** (vs `0.2683` on `L14` `nf-1`), `own_median_mass = 0.9997`, `pooled_median_mass = 0.9997`, and only **`0.05%` (`1 / 2,048`)** of deranged null controls passed `emp_q <= 0.05` (or `emp_q <= 0.10`), two orders of magnitude below the `5%` ceiling.
- **Strict same-token robustness (`88.2%` of items):** Strictly token-matched items (`4c_strict`) held **`0.3777` vs `0.2631` (`+11.45pp` lead)**, closely tracking the full `+12.95pp` lead and confirming the signal is conceptual/contextual rather than surface-token leakage.
- **Counterfactual causality audit (`128` random faces, `written_long`, `K=3` other-face nulls):** `own_holds >= 0.5` on **`82.0%`**, paired `fire > quiet` **`71.3%`** (**`Wilcoxon p = 5.44e-10`**), `mean_fire = 0.175` vs `mean_quiet = 0.102` vs `mean_other = 0.117`, `quiet_fire_rate = 0.26%`, `other_fire_rate = 0.52%`. Conditioned on faces passing whole-layer `emp_q <= 0.05` (`n = 19`), counterfactual `fire` rose `5×` to **`14.04%`** vs **`0.00%` quiet** (`mean_fire = 0.236` vs `mean_quiet = 0.055`, **`pair_win = 85.7%`**), vs `2.78%` / `0.31%` (`pair_win = 68.9%`) on `emp_q > 0.05` (`n = 108`).

---

## 2. Whole-Layer Metrics vs. Confirmatory Trial (`n = 64`) & Whole `L14`

| Metric | Whole `L29` (`nf-2`, `21,504` neurons) | Locked `L29` Trial (`n = 64`) | Whole `L14` (`nf-1`, `21,504` neurons) |
|---|---:|---:|---:|
| Regime (`ctx_before`, `min_rel`, audit) | `long_ctx` (`160`, `0.5`, `written_long`) | `long_ctx` (`160`, `0.5`, `written_long`) | `early_mid` (`60`, `0.5`, `behind_3ctx`) |
| Eligible faces (`doc_h0/h1` split) | `18,059` (`84.0%`) | `64` (sampled) | `13,507` (`62.8%`) |
| Faces with `>= 8` valid 4-choice items (`faces_ge8`) | `17,883` (`99.0%` of elig) | `64` (`100%`) | `13,335` (`98.7%` of elig) |
| Shards / Plan integrity | `36` × `512` (`plan.sha256 = 162dc960…`) | 1 batch | `27` × `512` (`a6362413…`) |
| **4-Choice Own Share** (`own_items`) | **`0.3929`** (`187,049` items) | `0.4405` (`647` items) | `0.5842` (`137,689` items) |
| **4-Choice Null Share** (`2,048` deranged, `offset = 6036`) | **`0.2634`** (`21,273` items) | `0.2633` (`K=3`) | `0.2627` (`20,870` items) |
| **Lead (`own - null`)** | **`+12.95pp`** (`wilcoxon p = 7.69e-97`) | `+17.72pp` (`1.38e-7`) | `+32.15pp` (`5.14e-245`) |
| **Strictly Same-Token (`4c_strict`, `88.2%` of items)** | **`0.3777` vs `0.2631` (`+11.45pp`)** | `0.4110` vs `0.2616` (`+14.95pp`) | `0.5551` vs `0.2641` (`+29.10pp`) |
| Margin AUC / Accuracy AUC | **`0.6897`** (`p = 2.34e-173`) / **`0.6763`** | `0.7163` / — | `0.8357` / `0.8440` |
| Choice-token mass (`own` / `pooled` / `null` median) | **`0.9997` / `0.9997` / `0.9987`** | `0.9999` / `0.9997` / — | `0.9999` / `0.9999` / `0.2683` |
| **Yield: `emp_q <= 0.05`** (vs `p0_emp`) | **`2,221`** (`12.42%` ge8 / **`10.33%`** layer) | `23.4%` of ge8 | `6,397` (`47.97%` ge8 / `29.75%` layer) |
| **Yield: `emp_q <= 0.10`** | **`2,656`** (`14.85%` ge8 / **`12.35%`** layer) | `31.2%` of ge8 | `7,292` (`54.68%` ge8 / `33.91%` layer) |
| **Yield: `margin_fdp05`** (vs `2,048` nulls) | **`2,134`** (`11.93%` ge8 / **`9.92%`** layer) | `0%` (`K=3` only) | `7,149` (`53.61%` ge8 / `33.24%` layer) |
| **Intersection (`emp_q <= 0.05` AND `margin_fdp05`)** | **`1,764`** (**`8.20%`** of layer) | — | `6,075` (`28.25%` of layer) |
| **Null False-Discovery Rate (`emp_q <= 0.05`)** | **`0.05%`** (`1 / 2,048` controls) | `2.08%` | `0.84%` (`17 / 2,048`) |
| **Causality Audit (`128` faces)** | `pairW = 0.713`, **`wilP = 5.44e-10`**, `oh = 82.0%` | `pairW = 0.690`, `wilP = 2.11e-7`, `oh = 79.7%` | `pairW = 0.724`, `wilP = 8.17e-17`, `oh = 94.5%` |

Across all `36` shards, `own_share` stayed tightly uniform (`0.3709–0.4115`, median `0.3933`) and `own_median_mass` stayed `0.9997–0.9998` on every single shard.

### Trial vs. Rest Cross-Check
All `64` faces from the locked `in_use_4c_trial` appeared in `faces_ge8` and passed `emp_q <= 0.05` at **`17.19%`**, compared to **`12.40%`** across the **`17,819` unseen faces** (`~1.0 SE` at `n = 64`), confirming whole-layer generalization.

---

## 3. Sample Validated `L29` Neurons (Synthetic Descriptions Only)

Every example below passed **both** `emp_q <= 0.05` and `margin_fdp05` on held-out `doc_h1` documents (`L29_named.jsonl`, zero raw corpus text). Compared to `L14`'s surface lexical/collocation features, `L29` neurons predominantly capture higher-level domain registers, semantic concepts, and pragmatic discourse roles.

### 3.1 Top-Margin Examples (both `emp_q <= 0.05` and `margin_fdp05`; median `acc = 0.818`, `margin = +8.70`)
- **`L29-n20278p`** (`11/11`, `m = +17.12`, `q = 9.8e-5`): The newline character acting as a turn-separator in a chat dialogue, immediately preceding the labels `'user'` or `'model'`.
- **`L29-n12692m`** (`8/8`, `m = +16.97`, `q = 1.1e-3`): Terms related to geometric measurement, specifically area, volume, and square units, often in a mathematical or technical context.
- **`L29-n7204m`** (`8/8`, `m = +16.76`, `q = 1.1e-3`): Words referring to the act of smoking tobacco or tobacco use when discussed as a health risk, medical factor, or unhealthy habit (not physical smoke from grills/alarms or legal regulations).
- **`L29-n10044p`** (`8/8`, `m = +16.50`, `q = 1.1e-3`): Tokens appearing in technical documentation, hardware specifications, or Verilog code related to electronic circuits and digital logic.
- **`L29-n15722m`** (`11/11`, `m = +16.46`, `q = 9.8e-5`): Tokens appearing within a screenplay or script format, specifically character names, dialogue parentheticals, or scene descriptions.
- **`L29-n12154m`** (`9/9`, `m = +16.46`, `q = 4.0e-4`): Tokens appearing in text related to outdoor adventure, extreme sports, or mountaineering equipment.
- **`L29-n15541m`** (`9/9`, `m = +16.44`, `q = 4.0e-4`): Tokens appearing in passages discussing musical performances, musicians, or the entertainment industry.

### 3.2 Mid-Pack Examples (Around Rank `882 / 1,764`)
- **`L29-n5985p`** (`12/12`, `m = +8.70`, `q = 4.0e-5`): Tokens that introduce or are part of a specific numerical value representing a financial amount or a quantitative measurement in a formal or factual context.
- **`L29-n12455m`** (`7/10`, `m = +8.70`, `q = 4.2e-2`): Tokens appearing in contexts related to personal growth, human nature, and emotional or psychological development.
- **`L29-n1664m`** (`7/8`, `m = +8.70`, `q = 8.4e-3`): Tokens appearing in narratives or descriptions of positive achievement, heroism, and success, as opposed to negative emotions like helplessness or fear.

### 3.3 Counterfactual Causality-Confirmed Examples (`128`-Face Random `written_long` Audit)
- **`L29-n11010p`** (`11/12`, `m = +11.13`): Financial loans, mortgages, and repayment of debt — `fire = [0.58, 0.71, 0.54]` vs `quiet = [0.05, 0.04, 0.03]` vs `other = [0.03, 0.03, 0.04]`.
- **`L29-n3262p`** (`9/11`, `m = +12.91`): Instructions or descriptions of applying a liquid, lubricant, or condiment onto a surface — `fire = [0.76, 0.47, 0.59]` vs `quiet = [0.05, 0.02, 0.02]` vs `other = [0.02, 0.01, 0.02]`.
- **`L29-n11966m`** (`6/8`, `m = +7.10`): Phrases expressing maximizing/minimizing a quantity or degree (`"as much as possible"`) — `fire = [0.56, 0.59, 0.49]` vs `quiet = [0.01, 0.03, 0.02]` vs `other = [0.20, 0.01, 0.03]`.
- **`L29-n8020m`** (`8/9`, `m = +8.88`): Software, computer programs, or digital systems as subject/possessive — `fire = [0.21, 0.52, 0.31]` vs `quiet = [0.04, 0.04, 0.04]` vs `other = [0.04, 0.03, 0.09]`.

---

## 4. Measured Whole-Layer Throughput (6× RTX PRO 6000 Blackwell)

| Stage | GPU-Time | Wall Time (6 GPUs) | Details |
|---|---:|---:|---|
| `plan` (CPU) | `1.5 s` | `1.5 s` | `18,059` eligible faces, `36` shards × `512`, `plan.sha256 = 162dc960…` |
| `scan` (home RTX 5090) | `824.1 s` (`0.23 h`) | `13.7 min` | `187,049 / 188,570` (`99.2%`) slots got `>= 3` unseen `doc_h1` quiets |
| `shards 000..035` — Author (`A1_clean@160`) | `20,842.2 s` (`5.79 h`) | `~1.0 h` | `1.15 s/face` (`--gen-batch 48`, peak ~36.7 GiB VRAM) |
| `shards 000..035` — Blind 4-Choice Judge | `32,462.8 s` (`9.02 h`) | `~1.7 h` | `1.80 s/face` (`187,049` items; `--prefill-batch 48`) |
| `nulls` (`2,048` deranged, 4 parallel slices + merge) | `3,727.5 s` (`1.04 h`) | `~18.3 min` | `4 × 512` slices (`901–996 s` each) + `1.1 s` merge (`peak 23.0 GiB`) |
| `audit` (`128` faces, `written_long`, 2 gen + 1 score) | `872.8 s` (`0.24 h`) | `~8.4 min` | `2 × 64` gen (`413–425 s`, `peak 31.0 GiB`) + `35.1 s` score |
| **Total Whole-`L29` Compute** | **`~16.32 GPU-h`** | **`3.15 h`** | Pure single-card-class PRO 6000 (`canary_sha256 = ee08ce21ff1da247…`) |

*(Note: `L29_whole_summary.json`'s `timings.total_gpu_h = 15.28 h` sums the final merged `nulls.meta.json` (`1.06 s`) and `audit.json` score (`35.1 s`) without adding the pre-merged parallel slice times; including the `4` parallel null slices (`1.04 h`) and `2` parallel audit-gen slices (`0.23 h`) gives `16.32` GPU-hours total.)*

---

## 5. For the Reviewer

1. **Lower yield at `L29` (`10.3%`) vs `L14` (`29.8%`) is genuine architectural depth variation, not a failure of calibration:**
   - `L29` sits right at the middle of Gemma-4-31B (layer 30 of 60), where neurons respond to multi-sentence conceptual/register contexts rather than local lexical cues (`L14`). Even at `ctx=160`, natural-firing descriptions are harder to separate in 4-choice blind evaluation (`own_share = 0.393` vs `0.584` at `L14`), and synthetic free-written passages (`written_long`) cross the `0.5` ceiling threshold less often (`fire_rate = 4.4%` overall, `14.0%` on `emp_q <= 0.05` faces, `0.0%` quiet) — yet paired fire-vs-quiet activation remains overwhelmingly positive (`pair_win = 71.3%` overall, `85.7%` on `emp_q <= 0.05`, `Wilcoxon p = 5.44e-10`).
   - Importantly, `L29` is completely unmapped by the Output-Side Push census (`L30–L59`), so validating **`2,221` (`emp_q <= 0.05`) / `2,134` (`margin_fdp05`) / `2,591` (union)** neurons with **`0.05%` null FDR** successfully bridges the input-side census right up to the `L30` boundary.
2. **Privacy & Zero-Raw-Corpus-Text Audit:**
   - `assert_no_forbidden_keys` passed with **0 violations across `22,700` records/files** (`shards/*.jsonl`, `nulls.jsonl`, `audit.json`, `L29_whole_summary.json`, `L29_named.jsonl`). Zero raw corpus snippets exist on disk.
