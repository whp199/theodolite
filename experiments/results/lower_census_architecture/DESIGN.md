# Lower-Layer Input-Side Natural-Firing Census Architecture (`natural_firing_4c`)

**Status:** Architecture specification & first whole-layer pilot blueprint (`L14` selected as the initial 21,504-neuron whole-layer pilot)  
**Grounded in:** Passed 6-layer confirmatory trial [`experiments/results/in_use_4c_trial/RESULT.md`](../in_use_4c_trial/RESULT.md) (`L10, L14, L20, L29` full `G1–G4` PASS; `L2` and `L26` `G3–G4` PASS)

---

## 1. Scientific Separation & Governance Boundaries

1. **Explicit Track Separation:**
   - **`L30–L59` (Existing Census):** Output-Side Causal Push (`match_things` / `u2_whole_read`, *"what a neuron pushes"*). Protected files (`backend/census.py`, `backend/census_volunteer.py`, `volunteers/*`, `atlas_data/census/runs/*`) remain **100% untouched**.
   - **`L0–L29` (New Census Track):** Input-Side Natural-Firing (`natural_firing_4c`, *"when a neuron fires"*). Lives in its own cleanly isolated module and storage namespace:
     - Engine: `backend/lower_census.py`
     - CLI Runner: `scripts/lower_census_run.py`
     - Unit & Parity Tests: `scripts/check_lower_census.py`
     - Storage: `atlas_data/census/natural_firing/L<L>/` (outside git)
     - Reports & Verdicts: `experiments/results/lower_whole_pilot/` (zero raw corpus text)
2. **Board & Volunteer Kit Integration Policy:**
   - Opening lower layers on `volunteers/BOARD.md` (clearly labeled under a separate **Natural-Firing (`L0–L29`)** section, never mixed into Push counts) and adding `natural_firing_4c` to `volunteers/kit.env` remains gated on explicit owner sign-off after reading the first whole-layer pilot (`L14`).
3. **Zero Raw Corpus Text on Disk:**
   - Every persisted file (`plan.json`, `quiets.json`, `shards/shard_*.jsonl`, `nulls.jsonl`, `audit.json`, `summary.json`, `named.jsonl`) stores **only integer `(win, at, sq, eq)` corpus coordinates, synthetic generated patterns/continuations, and numeric scores**, enforced by `assert_no_forbidden_keys` before every write.

---

## 2. Locked Depth-Regime Schedule (`L0–L29`)

| Depth Band | `ctx_before` | `drop_k` | Counterfactual Audit | `min_rel` |
|---|---:|---:|---|---:|
| **`L0–L15`** | `60` | `8` | `behind_3ctx` | `0.5` (`0.3` on outlier layers `{6, 10, 11}`) |
| **`L16–L22`** | `112` | `12` | `behind_3ctx` | `0.5` (`0.3` on outlier layer `{18}`) |
| **`L23–L29`** | `160` | `12` | `written_long` (`3+3`) | `0.5` |

- **Author:** Locked `A1_clean@ctx` (`AUTHOR_CLEAN_CONTRASTIVE_SYSTEM`, `thinking=False`, `max_new=88`, up to `8` `doc_h0` positives + up to `3` GPU-verified `<0.25x` same-token `doc_h0` quiet near-misses).
- **Blind Judge:** 4-choice (`a/b/c/d`) single-prefill `log P(a/b/c/d)` (`FOUR_CHOICE_STRICT_SYSTEM`, `thinking=False`) across up to `n_test = 12` unseen `doc_h1` firing events (`>= 8` required), prioritizing strictly same-token decoys (`same_token_all` logged on every item).
- **Note on `L2` `pooled_median_mass`:** On `L10–L29`, `FOUR_CHOICE_STRICT_SYSTEM` held `pooled_median_mass = 0.976–1.000` (`own_median_mass = 0.9999–1.000`). On `L2` (exact-token lexical layer), `own_median_mass` was `0.9999` while deranged-null hesitation pulled `pooled_median_mass` to `0.818` with zero accuracy bias (`25.6%` null). Before taking `L0–L5` whole, we can evaluate an optional 1-token `"Answer:"` assistant prefix on `L2` in a 3-minute diagnostic.

---

## 3. Five-Phase Whole-Layer & Volunteer-Shardable Architecture

To eliminate the `O(N_neurons × N_candidates)` quiet-verification bottleneck and allow clean volunteer sharding (`512` neurons/shard, ~`20 min/shard` on an RTX 5090), a whole layer runs in 5 resumable, cryptographically fingerprinted phases:

1. **Phase 0 — `plan` (CPU, ~15 s):**
   - Enumerates all `doc_4_8` eligible neurons of layer `l` (picking each neuron's best face deterministically and verifying `select_doc_events_multi(n_fit=8, n_test=12, n_behind=3)`).
   - Partitions eligible faces into deterministic shards (`default = 512` faces/shard), draws a deterministic **`2,048`-face deranged-null calibration subset** (matching `u2_whole_read`'s control pool: `±0.3%` SE on `p0_emp` and fine-grained empirical FDP resolution), and draws a **`128`-face counterfactual causality audit subset**.
   - Writes `plan.json` + `plan_sha256` (zero raw corpus text).
2. **Phase 1 — `scan` (GPU, ~2–5 min TOTAL for all `21,504` neurons):**
   - Uses vectorized `tok_char_len` length-matching on CPU (no `tok.decode` inside candidate search) to gather compact integer quiet candidates across `doc_h0` and `doc_h1`.
   - Runs **one vectorized window-grouped forward pass** over `doc_h0` windows (`<= 1,957`) and **one vectorized window-grouped forward pass** over `doc_h1` windows (`<= 1,957`) up to `_StopAfterLayer(l)` (single GPU gather + single CPU transfer per window), verifying up to `3` distinct-window `<0.25x` quiets for every slot of every eligible neuron simultaneously.
   - Writes `quiets.json` (integer coordinates + relative activations only, ~`10–15 MB`).
3. **Phase 2 — `shards` (GPU, resumable per `512`-face shard, ~`15–22 min/shard`):**
   - For each shard `s` (`--shard-start` .. `--shard-end` for parallel or volunteer execution):
     - Reconstructs fit/test snippet strings in RAM from `windows.npy` + `quiets.json`.
     - Authors `512` `A1_clean@ctx` patterns (`max_batch_tokens=5120`, `gen_batch=16`).
     - Scores `512` own patterns on all 4-choice `doc_h1` items (`max_batch_tokens=6144`, `prefill_batch=16`).
     - Atomically writes `shards/shard_{s:03d}.jsonl` (1 compact record per face, zero corpus text).
   - **Volunteer Verification Hook:** Shard `0`'s first `64` faces double as a deterministic canary batch (`canary_sha256`), enabling exact bit-for-bit verification for same-class cards and `log P` tolerance bars for other card classes, mirroring `backend/census_volunteer.py`.
4. **Phase 3 — `nulls` (GPU, ~`30–45 min` total for `2,048` deranged calibration faces):**
   - Scores the `2,048` pre-planned calibration faces with a deterministic deranged other neuron's authored pattern (`(idx + offset) % N_elig`), computing `p0_emp = max(0.25, null_share)`, `strict` null share, deranged-null `BH q <= 0.05` rate, and `2,048`-control empirical FDP (`accFDP` and `margin_fdp`).
5. **Phase 4 — `audit` (GPU, ~`10 min` on `L0–L22`, ~`45 min` on `L23–L29`):**
   - Runs the locked counterfactual causality audit (`behind_3ctx` or `written_long` `3+3`, `K=3` other-face nulls) on the `128` pre-planned audit faces, confirming causality and `4c_PASS > 4c_FAIL` lift at whole-layer scale.
6. **Phase 5 — `read` (CPU, ~3 s):**
   - Combines all shards, the `2,048` deranged nulls, and the `128`-face causality audit into:
     - `L<L>_whole_summary.json` (full metrics + cross-check of the `64` `in_use_4c_trial` faces vs the remaining `~13,468` faces),
     - `L<L>_named.jsonl` (every validated neuron passing `emp_q <= 0.05` and/or `margin_fdp05`, with pattern, scores, and `strict` audit flag).

---

## 4. First Whole-Layer Pilot Selection: Layer 14 (`L14`)

- **Why `L14`:** Passed all 4 confirmatory gates in `in_use_4c_trial` with the strongest blind separation (`own 61.1%` vs `24.8%`, `empQ05 = 55.6%`, `mFDP05 = 59.4%`, `mAUC = 0.882`, `behind_3ctx wilP = 1.1e-9`) and clean `ctx=60` throughput (`~13,532` eligible neurons = `27` shards of `512`).
- **Measured Budget Target on Home RTX 5090:** `~8–11 hours` total (`~3 min` corpus scan + `~4.5 h` authoring + `~4.0 h` own 4-choice + `~0.6 h` `2,048`-face nulls + `~0.2 h` `128`-face causality audit), checkpointed every `512` neurons (~`18 min/shard`).
- **Expected Yield:** `~7,000–7,500` validated natural-firing neurons (`~33%–35%` of all `21,504` neurons in `L14`), checked against `2,048` deranged controls and `128` counterfactual causality faces.
