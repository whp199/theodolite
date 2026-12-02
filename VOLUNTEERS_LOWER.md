# Take a Lower Layer (`L0–L29`): Natural-Firing Census (`natural_firing_4c`)

Theodolite runs **two explicitly separate censuses** of Gemma-4-31B-it (`google/gemma-4-31B-it-qat-w4a16-ct`):

1. **Upper Half (`L30–L59`) — Output-Side Push Census** ([`VOLUNTEERS.md`](VOLUNTEERS.md), [`volunteers/BOARD.md`](volunteers/BOARD.md), [Issue #1](https://github.com/whp199/theodolite/issues/1)): *"What does pushing this neuron write?"* Uses `scripts/volunteer/census.sh` and `CENSUS ...` lines.
2. **Lower Half (`L0–L29`) — Input-Side Natural-Firing Census** (this guide, [`volunteers/NF_BOARD.md`](volunteers/NF_BOARD.md), [Issue #13](https://github.com/whp199/theodolite/issues/13)): *"When does this neuron fire on unseen natural text?"* Uses `scripts/volunteer/nf_census.sh` and `CENSUS-NF ...` lines.

Why a separate method for `L0–L29`? In the lower half of the network, single-neuron output pushes wash out before reaching the logits ([`experiments/results/census_layer_gap/ANSWER.md`](experiments/results/census_layer_gap/ANSWER.md)). Instead, `natural_firing_4c` works 100% locally with zero external APIs:
1. **Plan & Single-Pass Vectorized Corpus Scan (`~7 min` total for all `21,504` neurons):** Splits each eligible neuron's natural firing events by document half (`doc_h0` fit vs. `doc_h1` held-out test) and GPU-verifies `< 0.25×` quiet near-miss distractors (preferring the exact same token).
2. **Sharded Authoring & Blind 4-Choice Judging (`512` neurons/shard, `~33 min/shard` on an RTX 5090):** Authors a contrastive natural-firing description from `doc_h0` only, then blind-scores `a/b/c/d` single-prefill log-probabilities (with kit `nf-2`'s forced 2-token `Answer:` assistant prefix, eliminating deranged-null refusal hesitation while lifting `L14` lead `+2.4pp` and lifting `L2` `K=3` pooled choice mass from `0.818` → `0.956`) on unseen `doc_h1` firing events vs. 3 verified quiet near-misses.
3. **Deranged-Null Calibration (`2,048` controls, `~55 min`):** Scores `2,048` mismatched same-layer descriptions on held-out slots to measure empirical chance (`p0_emp`) and non-parametric `5%` FDP thresholds.
4. **Counterfactual Causality Audit (`128` random faces, `~5–45 min`):** Generates synthetic minimal-pair `FIRE` vs. `QUIET` continuations (`behind_3ctx` on `L0–L22`, `written_long` on `L23–L29`) and measures real forward-pass activation lift on the target neuron.

On the first two whole-layer pilots:
- **Layer 14** (`early_mid`, `nf-1`, [`experiments/results/lower_whole_pilot/RESULT.md`](experiments/results/lower_whole_pilot/RESULT.md)): completed in **`14.70` RTX 5090 GPU-hours** (`peak VRAM 23.1 GiB`) and validated **`6,397` neurons (`29.8%` of the whole layer)** at `emp_q <= 0.05` and **`7,149` neurons (`33.2%`)** at `margin_fdp05` (`0.84%` null rate; `Wilcoxon p = 8.17e-17` on the 128-face counterfactual causality audit).
- **Layer 29** (`long_ctx`, `nf-2`, [`experiments/results/lower_whole_pilot/L29_RESULT.md`](experiments/results/lower_whole_pilot/L29_RESULT.md)): validated **`2,221` neurons (`10.3%` of the whole layer)** at `emp_q <= 0.05` and **`2,134` (`9.9%`)** at `margin_fdp05`, with `nf-2`'s forced `Answer:` prefix eliminating deranged-null hesitation (`null_median_mass = 0.9987`, **`null_q05_rate = 0.05%`**; `Wilcoxon p = 5.44e-10` on the 128-face `written_long` audit).

---

## Privacy & Bundle Size

- **Zero raw corpus text on disk or in bundles:** Every persisted file (`plan.json`, `quiets.json`, `shards/*.jsonl`, `nulls.jsonl`, `audit.json`) stores only integer corpus coordinates, synthetic model-authored descriptions/continuations, and numeric scores — enforced by `assert_no_forbidden_keys` at write time and pack time.
- **Tiny uploads (`< 5 MB`):** A complete whole-layer bundle `L<L>-natural_firing_4c-<claim>.tar` compresses to **`~3–5 MB`** (nearly 200× smaller than a Push-census bundle).

---

## Hardware & Reuse

- **Same GPU, CUDA, and Checkpoint as `VOLUNTEERS.md`:** One NVIDIA GPU with `>= 24 GB` VRAM (`>= 23,900 MiB` free; peak allocated `~23.1 GiB`), CUDA `13.0+`, Linux.
- **Already ran a Push layer (`L30–L59`)?** Point `--root` to the same `~/theodolite-census` folder — `nf_census.sh setup` reuses your existing `.venv` and `22 GB` Gemma-4-31B-it checkpoint automatically! You only need the `659 MB` `passages.d/` index and `3 MB` `vocab.json` under `~/theodolite-census/atlas_data/index/`.
- **Measured / Projected RTX 5090 Wall Time per Whole Layer:**
  - `L0–L15` (`ctx=60`, `behind_3ctx`): **`~10–15 h`** (`~10 h` on outlier `min_rel=0.3` layers `L6, L10, L11`; `14.7 h` measured on `L14`).
  - `L16–L22` (`ctx=112`, `behind_3ctx`): **`~20–24 h`**.
  - `L23–L29` (`ctx=160`, `written_long`): **`~26–32 h`**.

---

## Step-by-Step Volunteer Commands

```bash
# 1. Check GPU, free VRAM, CUDA, disk, and tools
scripts/volunteer/nf_census.sh check

# 2. Pick an OPEN layer on volunteers/NF_BOARD.md (or Issue #13) and reserve it
scripts/volunteer/nf_census.sh reserve 12 --name yourname
# Post the printed `CENSUS-NF RESERVE ...` line on https://github.com/whp199/theodolite/issues/13.

# 3. Set up (reuses ~/theodolite-census venv & Gemma-4 checkpoint if present)
scripts/volunteer/nf_census.sh setup

# 4. Run the shard-0 canary (plan + vectorized scan + shard 0)
scripts/volunteer/nf_census.sh canary 20

# 5. Run (or resume at any shard boundary) the full layer
scripts/volunteer/nf_census.sh run 20
# Post the printed `CENSUS-NF START ...` line.

# 6. Check progress anytime
scripts/volunteer/nf_census.sh status 20

# 7. Verify zero raw corpus text & pack into a <5 MB tar bundle
scripts/volunteer/nf_census.sh pack 20
# Upload the bundle and post the printed `CENSUS-NF DONE ...` line.
```

---

## How a Run Is Checked at Home (`scripts/nf_intake.py`)

1. **Manifest, Secret & Privacy Check:** Verifies claim secret, file SHA-256 hashes, `plan.sha256`, full shard/null/audit completeness, and runs `assert_no_forbidden_keys` on every single row.
2. **Home Spot-Check (`shard 0` canary + `1` randomly drawn shard):**
   - **Same card class (`home` bits — `canary_sha256` exact match):** Spot shards must match **bit-for-bit**.
   - **Other card class (`own` bits):** Spot shards must match within empirical tolerances (`|own_share diff| <= 0.04`, `median |margin diff| <= 0.75`, `own_median_mass >= 0.90`).
3. **Acceptance:** Accepted runs are read via `backend/lower_census.py` (`read_whole_layer`), producing `L<L>_whole_summary.json` and `L<L>_named.jsonl`, and marked `done` on [`volunteers/NF_BOARD.md`](volunteers/NF_BOARD.md).
