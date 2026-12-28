# Layers 2, 10, and 20 Read Whole (`natural_firing_4c`, kit `nf-2`): Full Lower-Half Regime Verification (`L0–L29`)

> **Note added 28 December 2026.** The "null false-discovery rate" below is `null_q05_rate`: Benjamini–Hochberg run on the null descriptions alone. It is not the false-discovery rate of the `emp_q <= 0.05` list, whose cut is much looser (`L2`: `3.5%` of nulls pass at the cut, an estimated `1.7–6.4%` false; `L10`: `3.2%` of nulls pass at the cut, an estimated `3.0–7.8%` false; `L20`: `3.8%` of nulls pass at the cut, an estimated `2.8–9.5%` false; `L14`: `3.2%` of nulls pass at the cut, an estimated `1.7–6.6%` false; `L29`: `1.3%` of nulls pass at the cut, an estimated `6.5–10.7%` false). Use `margin_fdp05`, whose estimated false share is at most `5%`. The text below is left as it was written; see [`docs/CENSUS_REPORT.md`](../../../docs/CENSUS_REPORT.md), §3, item 4.

**Executed:** 2 December 2026 on two `4× NVIDIA RTX PRO 6000 Blackwell Server Edition` pods (`Pod A`: `L2 + L10`, `Pod B`: `L20`, runtime class `dd658037ef92`, `compiled` W4A16 unpacker verified `same_bits=true` on all `410` linears, `thinking=False`, zero external APIs)  
**Engine & Kit:** [`backend/lower_census.py`](../../../backend/lower_census.py), [`scripts/lower_census_run.py`](../../../scripts/lower_census_run.py) (`nf-2`, forced `"Answer:"` judge prefix, commit `9bef3be`)  
**Track:** **Input-Side Natural-Firing Census (`natural_firing_4c`, "when it fires")** — explicitly separated from `L30–L59`'s Output-Side Push census.

Summary JSONs & zero-raw-text named catalogs:
- **Layer 2:** [`L2_whole_summary.json`](L2_whole_summary.json), [`L2_named.jsonl`](L2_named.jsonl) (`9,542` union rows)
- **Layer 10:** [`L10_whole_summary.json`](L10_whole_summary.json), [`L10_named.jsonl`](L10_named.jsonl) (`4,324` union rows)
- **Layer 20:** [`L20_whole_summary.json`](L20_whole_summary.json), [`L20_named.jsonl`](L20_named.jsonl) (`6,737` union rows)

---

## 1. Full 5-Layer Lower-Half Depth Curve (`L2, L10, L14, L20, L29` — All `107,520` Neurons Censused Whole)

Together with [`L14`](RESULT.md) (`nf-1`) and [`L29`](L29_RESULT.md) (`nf-2`), every lower-half regime across `L0–L29` (`early_mid c60/r0.5`, `early_mid c60/r0.3`, `early_mid c112/r0.5`, and `long_ctx c160/r0.5`) has now been **whole-layer validated** across all `21,504` neurons:

| Layer | Regime (`ctx`, `r`, audit) | Kit | Eligible (`faces_ge8`) | 4c Own / Null (`strict lead`) | `own` / `null` Mass | **`emp_q <= 0.05`** (`%` layer) | **`margin_fdp05`** (`%` layer) | Union (`%` layer) | Null `q<=0.05` | Causality Audit (`128`f) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **L2** | `early_mid` (`60`, `0.5`, `behind_3ctx`) | `nf-2` | `15,676` (`15,650`) | **`0.627` / `0.264`** (`+36.7pp`) | `1.000` / `0.569` | **`8,608`** (**`40.0%`**) | **`9,198`** (**`42.8%`**) | `9,542` (`44.4%`) | **`0.05%`** | `wilP = 7.4e-19`, `lift = 63.3%`, `oth = 0.0%`, `oh = 99.2%` |
| **L10** | `early_mid` (`60`, `0.3`, `behind_3ctx`) | `nf-2` | `9,926` (`9,870`) | **`0.559` / `0.279`** (`+24.4pp`) | `1.000` / `0.986` | **`4,030`** (**`18.7%`**; `40.8%` ge8) | **`3,899`** (**`18.1%`**) | `4,324` (`20.1%`) | **`0.29%`** | `wilP = 9.2e-17`, `lift = 36.7%`, `oh = 93.8%` |
| **L14** | `early_mid` (`60`, `0.5`, `behind_3ctx`) | `nf-1` | `13,507` (`13,335`) | **`0.584` / `0.263`** (`+29.1pp`) | `1.000` / `0.268` | **`6,397`** (**`29.8%`**) | **`7,149`** (**`33.2%`**) | `7,471` (`34.7%`) | `0.84%` | `wilP = 8.2e-17`, `lift = 53.1%`, `oh = 94.5%` |
| **L20** | `early_mid` (`112`, `0.5`, `behind_3ctx`) | `nf-2` | `15,346` (`14,863`) | **`0.553` / `0.276`** (`+24.6pp`) | `1.000` / `0.994` | **`6,004`** (**`27.9%`**) | **`6,047`** (**`28.1%`**) | `6,737` (`31.3%`) | `0.91%` | `wilP = 2.1e-16`, `lift = 45.3%`, `oh = 94.5%` |
| **L29** | `long_ctx` (`160`, `0.5`, `written_long`) | `nf-2` | `18,059` (`17,883`) | **`0.393` / `0.263`** (`+11.5pp`) | `1.000` / `0.999` | **`2,221`** (**`10.3%`**) | **`2,134`** (**`9.9%`**) | `2,591` (`12.1%`) | **`0.05%`** | `wilP = 5.4e-10`, `pairW = 71.3%` (`85.7%` on `q<=0.05`) |

Across these **5 anchor layers (`107,520` neurons)**, `natural_firing_4c` validated **`27,260` neurons at `emp_q <= 0.05`** (`28,427` at `margin_fdp05`, **`30,665` in the union**), with measured empirical null false-discovery rates of **`0.05%–0.91%`** (well under `5%`) and overwhelmingly significant independent counterfactual causality (`Wilcoxon p = 5.4e-10` to `7.4e-19`) at every single depth.

---

## 2. Per-Layer Highlights & Sample Validated Neurons (Zero Raw Corpus Text)

### 2.1 Layer 2 (`early_mid c60/r0.5`, `nf-2` — `8,608` `emp_q<=0.05` / `9,198` `margin_fdp05`)
- **Massive yield & G1 recovery:** `nf-2`'s forced `"Answer:"` prefix lifted `L2`'s `pooled_median_mass` from `0.818` (`nf-1` trial `G1` miss) to **`0.9999`** across `160,190` items (`null_median_mass = 0.5687`, `nullQ05 = 0.05%`, `1 / 2,048` controls!). Strict same-token lead (`+36.74pp`, `89.7%` of items) slightly **exceeded** overall lead (`+36.31pp`).
- **Causality audit (`128` faces, `behind_3ctx`):** `fire = 31.5%`, `quiet = 1.3%`, **`other = 0.0%`**, `pair_win = 74.5%` (**`83.6%` on `emp_q <= 0.05` faces**, where `fire = 46.6%` vs `quiet = 2.3%`!), `liftFDP05 = 63.3%`, `own_holds = 99.2%`.
- **Trial vs. rest:** `40.6%` on the 64 trial faces vs **`55.1%`** on the `15,586` unseen faces!
- **Sample validated neurons (both `emp_q <= 0.05` and `margin_fdp05`; `8,264` intersection = `38.4%` of layer):**
  - `L2-n8457m` (`8/8`, `m = +17.70`): The digit `'0'` appearing as the second digit of a year within a copyright notice.
  - `L2-n7623m` (`8/8`, `m = +17.48`): The word `"engine"` or `"string"` when used in the context of digital search, SEO, or programmatic search queries.
  - `L2-n4197p` (`10/10`, `m = +17.47`): The word `"of"` when it is part of the title of an academic journal.
  - `L2-n9817m` (`8/8`, `m = +17.41`): Words denoting a small quantity or duration (`part`, `piece`, `amount`, `lived`) when modified by `"small"` or `"short-"`.
  - **Audit-confirmed:** `L2-n6908p` (`9/10`, `m = +10.01`, `fire = [0.99, 0.98, 0.95]` vs `quiet = [0.00, 0.00, 0.00]`): The word `"be"` in `"there will be"` introducing a noun phrase.

### 2.2 Layer 10 (`early_mid c60/r0.3`, `nf-2` — `4,030` `emp_q<=0.05` / `3,899` `margin_fdp05`)
- **Outlier `min_rel = 0.3` regime verified whole-layer:** `L10` has fewer eligible neurons (`9,926` / `46.2%`, `20` shards) due to its activation-tail structure, yet **`40.8%`** of `faces_ge8` (`4,030` neurons = `18.7%` of the whole layer; `3,605` in intersection) passed `emp_q <= 0.05` with **`nullQ05 = 0.29%`** and `null_median_mass = 0.9861`.
- **Causality audit (`128` faces, `behind_3ctx`):** `fire = 21.9%`, `quiet = 5.5%`, `other = 3.1%`, `pair_win = 65.9%` (`75.8%` on `emp_q <= 0.05` faces), **`Wilcoxon p = 9.24e-17`**, `liftFDP05 = 36.7%`, `own_holds = 93.8%`.
- **Trial vs. rest:** `28.1%` on the 64 trial faces vs **`40.9%`** on the `9,806` unseen faces!
- **Sample validated neurons:**
  - `L10-n6821m` (`10/10`, `m = +17.42`): Words describing physical closeness, cozy fitting, or anatomical features of a face/nose (`snug`, `snuggle`, `nestled`, `snout`).
  - `L10-n18211p` (`8/8`, `m = +17.30`): Adjectives/adverbs describing firmness, strength, or unwavering commitment (`devout`, `stout`, `steadfast`, `resolutely`, `staunch`).
  - `L10-n6341m` (`8/8`, `m = +17.21`): Tokens appearing in texts discussing the history, geography, or archaeology of ancient Mesopotamia.
  - **Audit-confirmed:** `L10-n9985m` (`10/10`, `m = +16.28`, `fire = [0.62, 0.65, 0.55]` vs `quiet = [0.00, 0.00, 0.00]`): `"knee"` referring to the anatomical joint; `L10-n11152m` (`6/8`, `fire = [2.66, 0.76, 0.10]` vs `quiet = [0.03, 0.00, 0.00]`): formal/administrative public policy & healthcare administration texts.

### 2.3 Layer 20 (`early_mid c112/r0.5`, `nf-2` — `6,004` `emp_q<=0.05` / `6,047` `margin_fdp05`)
- **Mid-network `ctx=112` regime verified whole-layer:** Validated **`6,004` (`27.9%`)** at `emp_q <= 0.05` and **`6,047` (`28.1%`)** at `margin_fdp05` (`5,314` in intersection = `24.7%`; `6,737` union = `31.3%`), with `null_median_mass = 0.9938` and `nullQ05 = 0.91%`.
- **Causality audit (`128` faces, `behind_3ctx`):** `fire = 25.8%`, `quiet = 8.1%`, `other = 3.4%`, `pair_win = 68.0%` (`74.5%` on `emp_q <= 0.05` faces, where `fire = 34.8%`), **`Wilcoxon p = 2.07e-16`**, `liftFDP05 = 45.3%`, `own_holds = 94.5%`.
- **Trial vs. rest:** `39.7%` on the 63 trial faces vs **`40.4%`** on the `14,800` unseen faces (dead-on calibration!).
- **Sample validated neurons:**
  - `L20-n13334m` (`8/8`, `m = +17.29`): Texts discussing Eastern philosophy (Buddhism, Nyāya, Vedānta) or Islamic theology and history.
  - `L20-n5419p` (`9/9`, `m = +17.16`): Tokens appearing within the text of a screenplay or script format.
  - `L20-n16733p` (`9/9`, `m = +17.11`): Tokens within a bibliographic reference or citation immediately preceding or part of a URL.
  - **Audit-confirmed:** `L20-n10869p` (`9/10`, `fire = [1.02, 1.04, 0.85]` vs `quiet = [0.12, 0.05, 0.02]`): `"example"` in a placeholder email address; `L20-n17138m` (`9/10`, `fire = [0.95, 0.76, 0.78]` vs `other = [0.01, 0.01, 0.00]`): words expressing shock, amazement, or disbelief in narrative/conversation.

---

## 3. Privacy Audit & Throughput Summary

- **Zero raw corpus text verified across all three layers:** `assert_no_forbidden_keys` passed with **0 violations** on `L2` (`27,268` records/files), `L10` (`16,300`), and `L20` (`24,133`) — `67,701` records/files checked total.
- **PRO 6000 throughput (`--gen-batch 48 --prefill-batch 48`):**
  - `L2` (`31` shards, `ctx=60`): `~18.2 min/shard` (`~10.1` GPU-h total incl. 4-GPU null slices).
  - `L10` (`20` shards, `ctx=60`, `r=0.3`): `~16.6 min/shard` (`~6.2` GPU-h total incl. null slices).
  - `L20` (`30` shards, `ctx=112`): `~22.1 min/shard` (`~12.1` GPU-h total incl. null slices; `3.6 h` wall time on `4× PRO 6000`).
- **Volunteer Board Status (`Issue #13`):** With all four lower-half regimes (`c60/r0.5`, `c60/r0.3`, `c112/r0.5`, `c160/r0.5`) whole-layer verified across `L2`, `L10`, `L14`, `L20`, and `L29`, **all remaining `24` lower layers (`L0–L1, L3–L9, L11–L12, L15–L19, L21–L28`, with `L13` already running with Zlorthishen) are now `OPEN` on `whp199/theodolite#13`**. *(Note: `L26` had `emp_q10 = 11.7%` vs `15%` in its pre-`nf-2` trial — consistent with `L29`'s `12.4%` whole-layer `emp_q <= 0.10` rate — and is now opened under `nf-2`'s `long_ctx` regime.)*
