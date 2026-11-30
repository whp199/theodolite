# Lower-Layer 4-Choice Input-Side Natural-Firing Confirmatory Trial (`in_use_4c_trial`)

**Status:** Locked, hashed, and committed prior to running any confirmatory GPU forward pass (`prereg_at`, `SHA256SUMS`, `CODE_SHA256SUMS`).

## 1. Purpose & Scope Boundary
All output-side ("push") approaches have been killed across `L0–L29`. This trial tests whether a **100%-local, zero-API, volunteer-shardable input-side natural-firing protocol ("when it fires")** passes strict empirical-null and counterfactual-causality gates across the entire lower half — spanning early (`L2`), worst outlier-extreme (`L10` at `min_rel=0.3`), mid-early (`L14`), pre-transition (`L20`), post-transition (`L26`), and lower-half ceiling (`L29`, directly adjacent to `L30` where the push census begins).

## 2. Locked Design (`google/gemma-4-31B-it-qat-w4a16-ct`, Compiled W4A16 Unpacker)
- **Cohorts (`n = 64` fresh faces/layer, `384` total):** `faces_L{2,10,14,20,26,29}.txt`, strictly disjoint from all previously sampled `(layer, neuron)` pairs across `pattern_tests_pilot`, `probe1`, `probe3`, `in_use_pattern_trial`, `lower_layer_pattern_pilot`, and `lower_layer_polish_pilot` (`957` excluded pairs).
- **Locked Depth-Regime Schedule (`layer_config` in `scripts/in_use_4c_trial.py`):**
  - **`L0–L15` (`L2, L10, L14`):** `ctx_before = 60`, `drop_k = 8`, causality = `behind_3ctx`.
  - **`L16–L22` (`L20`):** `ctx_before = 112`, `drop_k = 12`, causality = `behind_3ctx`.
  - **`L23–L29` (`L26, L29`):** `ctx_before = 160`, `drop_k = 12`, causality = `written_long`.
  - **Outlier-extreme threshold (`min_rel`):** `0.3` for `{6, 10, 11, 18}` (testing `L10` here), `0.5` for all other layers.
- **Strict `<eos>` Document-Half Isolation (`doc_h0` fit vs `doc_h1` test):**
  - **Authoring (`doc_h0` ONLY):** Single locked direct contrastive author **`A1_clean@ctx`** (`AUTHOR_CLEAN_CONTRASTIVE_SYSTEM`, `thinking=False`, `max_new=88`) given up to `8` `doc_h0` positive firings plus up to `3` GPU-verified (`<0.25x`) same-token `doc_h0` quiet near-misses.
  - **Blind 4-Choice Near-Miss Judging (`doc_h1` ONLY):** Up to `n_test = 12` unseen `doc_h1` firing events per face (requiring `>= 8` valid items). For each item, `3` distinct-window `<0.25x` quiet decoys from `doc_h1` outside `own_docs` and `own_windows` are verified live via window-grouped `_StopAfterLayer(l)` (`phrase`/`before`/`after`/`token` prioritized; `anywhere` fallback only when `<3` same-token quiets exist, tracked via `same_token_all`). Single-prefill `log P(a/b/c/d)` (`FOUR_CHOICE_STRICT_SYSTEM`, `thinking=False`) scores own pattern against **`K = 3` deranged same-layer pattern nulls** (`192` null faces/layer).
  - **Regime-Matched Counterfactual Causality (`K = 3` other-face nulls = `192` null lifts/layer):**
    - **`early_mid` (`L2, L10, L14, L20`) — `behind_3ctx`:** 3 distinct unseen `doc_h1` contexts × (`1 FIRE + 1 QUIET` minimal-pair continuations, `max_new=104`, `thinking=False`) + `K = 3` deranged other-face `FIRE` continuations behind the same unseen contexts, plus `own_holds` retention check at `ctx_before`.
    - **`long_ctx` (`L26, L29`) — `written_long`:** `3 FIRE + 3 QUIET` standalone 60–90 word genre/context-rich minimal-pair paragraphs (`max_new=620`, `thinking=False`) + `K = 3` deranged other-face `FIRE` paragraphs, plus `own_holds` retention check at `ctx_before = 160` and conditional lift comparison between `4c_PASS` (`emp_q <= 0.10`) and `4c_FAIL` faces.

## 3. Pre-Registered Confirmatory Gates (Evaluated Independently per Layer)
Let `p0_emp = max(0.25, mean_other_share)` across the `K = 3` deranged nulls (`192` null faces/layer).

1. **`G1` (Judge Calibration & Coverage):**
   - `>= 90%` of the `64` faces achieve `>= 8` valid 4-choice items (`faces_ge8 >= 58`).
   - `pooled_median_mass >= 0.90` across all own and `K = 3` null 4-choice prefills.
2. **`G2` (Blind 4-Choice Yield & Empirical-Null Control):**
   - Pooled lead `own_share - mean_other_share >= 0.10`, paired face-level Wilcoxon `own_acc > mean_other_acc` `p <= 1e-3`, and log-odds margin Mann-Whitney `margin_mw_p <= 1e-3`.
   - Strict same-token subset (`4c_strict`, zero `anywhere` decoys): `strict_own_share - strict_mean_other_share >= 0.08` and `strict_wilcoxon_acc_p <= 0.01`.
   - False-discovery ceiling on deranged nulls: mean deranged-null `BH q <= 0.05` rate (under nominal `0.25`) `<= 3.0%`.
   - Empirical-null calibrated individual yield:
     - **`early_mid` (`L2, L10, L14, L20`):** `emp_q05_rate >= 20%` (`>= 13/64` faces passing `BH q <= 0.05` against `p0_emp`).
     - **`long_ctx` (`L26, L29`):** `emp_q10_rate >= 15%` (`>= 10/64` at `BH q <= 0.10` against `p0_emp`) **AND** at least `10%` (`>= 7/64`) passing a `<= 5%` FDR bar (`emp_q05_rate >= 0.10` OR `margin_fdp05_rate >= 0.10` OR `acc_fdp05_rate >= 0.10` against the `192` deranged nulls).
3. **`G3` (Counterfactual Causality Audit):**
   - **`early_mid` (`L2, L10, L14, L20`, `behind_3ctx`):** `own_holds_ge_minrel >= 0.85`, `mean_fire_rel > mean_quiet_rel` and `> mean_other_rel`, `wilcoxon_fire_gt_quiet_p <= 1e-3`, `quiet_fire_rate <= 0.10`, `other_fire_rate <= 0.05`, and per-face `lift_fdp05 >= 20%` (against `192` other-face null lifts).
   - **`long_ctx` (`L26, L29`, `written_long` `3+3`):** `own_holds_ge_minrel >= 0.70`, `mean_fire_rel > mean_quiet_rel` and `> mean_other_rel`, `paired_fire_gt_quiet_rate >= 0.60`, `wilcoxon_fire_gt_quiet_p <= 1e-3`, `quiet_fire_rate <= 0.05`, `other_fire_rate <= 0.05`, and `4c_PASS` (`emp_q <= 0.10`) faces show higher `mean_fire_rel - mean_quiet_rel` lift than `4c_FAIL` faces.
4. **`G4` (Provenance & Zero Corpus Leaks):**
   - Verified `SHA256SUMS` and `CODE_SHA256SUMS`, clean tracked git tree at execution time, and automated `assert_no_forbidden_keys` check ensuring zero raw corpus text is written to disk.

## 4. What a Pass Shows — and Does Not Show
- **Shows:** A 100%-local, volunteer-shardable input-side protocol authors plain-English natural-firing rules on unseen documents that outperform same-layer deranged pattern nulls at `<= 5%` empirical FDR and physically steer activations on synthetic minimal pairs across the passing layers (`L2` through `L29`, including outlier layer `L10` at `min_rel=0.3`).
- **Does Not Show:** Output-side causal push/steering behavior (which remains distinct and restricted to `L30–L59`), nor that any individual passing neuron's description is hand-verified or exhaustive. Opening any lower layer for a whole-layer natural-firing census on the volunteer kit still requires explicit owner sign-off after reading the trial verdict.
