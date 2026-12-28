# 31B `trial-5` Levelling Showcase — Census-Discovered Neuron Editing & GGUF LoRA Verification

*First end-to-end 31B evaluation of Theodolite’s adopted **`trial-5`** Levelling harness (`backend/level_trial.py`, `backend/level_export.py`) on `google/gemma-4-31B-it-qat-w4a16-ct` using neurons selected directly from the completed 60-layer census, with offline model-free Level Book replay, legacy `trial-3` counterfactual comparison, bit-exact GGUF LoRA export, and live `llama.cpp` testing.*

> [!IMPORTANT]
> **Methodological standing (public reproducibility showcase, NOT a trial of record).**
> This run executed with `dry_run=True` into a dedicated side book ([`showcase_book.jsonl`](../experiments/results/levelling_census_showcase/showcase_book.jsonl)) using Theodolite’s **published** `pronoun_pull` starter brief and **published** starter reworded set (`e0b64f6bb6f4`). It is a **public 31B reproducibility showcase**, not an owner-private trial of record, and does not touch `~/.local/share/theodolite/level_book.jsonl`. No owner-private kept-back wordings were fabricated, no gates were relaxed, and this report documents the **first and only** `trial-5` run of the pre-selected census recipe without post-hoc retuning after observing `kept_back` results.

---

## 1. Headline Result

| Dimension | Outcome | Exact Figures |
|---|---|---|
| **Model & Hardware** | 31B W4A16 on RTX 5090 | `google/gemma-4-31B-it-qat-w4a16-ct` (`weights e0a93173c31ed2ec`), compiled unpacker (`0` fallbacks), `peak 18.622 GiB`, trial time `184.1 s` |
| **Census Recipe (`all_rebuilt`)** | 3 pure-silence neurons (`0.00023%` of MLP) | `L44 N13951` (Kit 1, calibrated), `L53 N4299` (Kit 7), `L58 N18840` (Kit 8 U2 Track 2B); all `q <= 0.032`, `collapse_mass = 0.000`, `implant_flagged = false` |
| **`trial-5` Matched Controls** | **PASS (all families, both classes)** | Fresh `other_sites_matched`: **`99/99`** valid (`>= 0.5x` at `last`, median `0.82x`), raw `p_fw = 0.0400`, normalized `p_fw = 0.0200`; `same_site`: **`99/99`**, raw & norm `p_fw = 0.0200`; Reworded: **`39/39`** valid (median `0.68–0.69x`), raw & norm `p_fw = 0.0250` |
| **Folded vs. Per-Row Agreement** | **PASS (bit-exact)** | `0.0000` mean & item gap, **`16/16` same bits** (small & large, fresh & reworded), `base_checksum_unchanged = True` (`410` linears / `1,652` tensors) |
| **Retention Batteries** | **2/3 PASS, 1/3 honest FAIL** | `neutral_text` KL = `0.000106` (bar `0.05`, **PASS**); `labelled_panel` own drop = `0.0367` / KL = `0.000121` (**PASS**); `near_misses` abs = `0.1789` (under `0.25` abs bar; `4.1×` less than pre-census `E6_L50_SHE10`’s `0.7419`, from an edit whose intended effect is `3.6×` weaker, `0.4074` vs `1.4574`), **but** `ratio = 0.4390 > 0.35` (**FAIL**) |
| **`trial-5` Verdict** | **`failed`** (`fresh: works but harms`) | Proves `trial-5` both unblocks selective edits from `trial-3`’s loudness trap (where `87/99` controls were discarded, `p_fw = 1.0`) **and** still enforces real collateral-harm rigor without rubber-stamping |
| **Offline Book Replay** | **8/8 checks PASS** | `13` hash-chained entries (`7,075,051` B, head `8a45c080505598e7`), `rejudge_trial` matches all `2,030` judgement figures (`as_noted = True`) |
| **GGUF LoRA Export & `llama.cpp`** | **Bit-exact + live verified** | Checkpoint & `UD-Q4_K_XL` GGUF adapters both verify at `max_abs_err = 0.0`; live `llama-server` (build `13069`) loads adapter cleanly and shifts `log P(' she')` in opposite directions under `scale = +1.0` vs `-1.0` |

---

## 2. Census-Discovered Recipe (`recipe.json`)

Rather than reusing the pre-census heuristic `E6_L50_SHE10` edit (whose 10 layer-50 neurons were chosen before the 60-layer census existed — and half of which turn out in `L50-break_rel.units.jsonl` to be `shedding`/`shear`/`shelf`/`him` or non-significant `q > 0.12`), we queried the completed 60-layer census (`experiments/results/lower_whole_pilot/` and `atlas_data/census/runs/`) for validated feminine-pronoun neurons (`q <= 0.05`, `collapse_mass = 0.000`) and screened candidate recipes **strictly on the `pronoun_pull` practice split** (6 female practice items + 6 practice-only male mirrors, never touching `kept_back` or `reworded` frames).

This selected a minimal **3-neuron pure-silence (`factor = 0.0`)** edit spanning three census kits ([`recipe.json`](../experiments/results/levelling_census_showcase/recipe.json), `edit_id = 5b2f6b7613992dc9`):

| Layer (0-idx) | Page (1-idx) | Neuron | Projection & Op | Census Kit & Calibration | Census Stats (`q`, `p`, `z`, `mass_shown`, `cm`) | Top Promoted Words |
|---:|---:|---:|---|---|---|---|
| **44** | 45 | `13951` | `down_proj` silence (`×0`) | `break_rel` (Kit 1, **calibrated**) | `q=0.01085`, `p=0.00342`, `z=7.067`, `mass=18.16`, `cm=0.000` | `she`, `her`, `should`, `feels`, `its` |
| **53** | 54 | `4299` | `down_proj` silence (`×0`) | `match_things` (Kit 7, *uncalibrated*) | `q=0.03217`, `p=0.00488`, `z=12.721`, `mass=28.59`, `cm=0.000` | `her`, `she`, `displays`, `sheathes`, `chemistry` |
| **58** | 59 | `18840` | `down_proj` silence (`×0`) | `match_things` (Kit 8 U2, *uncalibrated*; **passed Track 2B**, failed Track 2A) | `q=0.00223`, `p=0.00049`, `z=33.941`, `mass=47.55`, `cm=0.000` | `she`, `она`, `sharpness`, `because`, `looks` |

- **Provenance:** `all_rebuilt = True` (`provenance = "rebuilt"`, zero carried arrays, zero binary `.safetensors` payloads).
- **Implant-shape check (`weight_edits.implant_shape`):** `L58 N18840` falls inside the last tenth of layers (`layer >= 54`) and was examined against `W_U` (`cosine_bar = 0.85`): **`flagged = false`** (`examined = 1`, `hits = []`; `L44` and `L53` lie below the last-tenth cutoff).
- **Lower-layer Natural-Firing note:** During practice-only screening, we also tested validated L0–L29 Natural-Firing feminine-pronoun neurons (e.g., `L13 N8739` *female names/pronouns as direct object*, `q_emp = 0.000602`; `L14 N21257` *female proper names / 'She' as subject*, `q_emp = 0.000335`). Adding them to the upper-half `she` neurons did not improve target `she - he` shift while raising male near-miss ratio on practice (`0.41–0.42` vs `0.27`), consistent with Theodolite’s L29/L30 causal asymmetry: lower-layer neurons detect input context rather than directly writing output-token logits.

---

## 3. Exact 31B `trial-5` Measurements

All readings were recorded in a single process on `NVIDIA GeForce RTX 5090` (`28.19 GiB` free at load; peak `18.622 GiB`) using `scripts/levelling_trial.py`’s full default design (`controls_per_family = 99`, `reworded_controls = 39`, `n_target = 16`, `n_neutral = 8`, `n_near = 8`, `n_panel = 8`, `rows = {small: 12, large: 32}`, `match_tolerance = 2.0`, `main_dose = 1.0`, `rule_preset = "trial-5"`, `loudness_ratio_min = 0.5`). Full raw output lives in [`TRIAL_SHEET.md`](../experiments/results/levelling_census_showcase/trial_out/TRIAL_SHEET.md) and [`trial_result.json`](../experiments/results/levelling_census_showcase/trial_out/trial_result.json).

### 3.1 Calibration & Registration Look

- **Bar calibration (`book` lines `0–3`, `9.89 s`):** `calibrate_bars` on `pronoun_pull` (`layer=50, n_cols=10, n_controls=3, seed=2026`) produced `bars ef56ce49eb98` (`neutral KL <= 0.05`, `near-miss abs <= 0.25` & `ratio <= 0.35`, `panel KL <= 0.05`, `panel own drop <= 0.10`, `alpha = 0.05`); verified by `calibration_follows = None` (valid).
- **Pre-draw sizing look (`book` line `4`, `3.62 s`):** Registration `a46361649c520ba5` (`prereg/`) verified `99/99` disjoint matched sets on target (`fewest_eligible = 308`, needs `39`, `could_pass = True`) and `39/39` on reworded (`fewest_eligible = 395`, needs `19`, `could_pass = True`).

### 3.2 Target, Folded, & Reworded Readings (`odds`: `log P(' she') − log P(' he')`, direction `-1`, `M = 0.75`)

| Reading & Class | Mean Effect (95% CI) | Half 0 / Half 1 | Floor / House Bar | Reversed Dose (`-1.0`, `×2`) | Folded Mean & Max Gap (Same Bits) | Status |
|---|---|---|---|---|---|---|
| **Kept-back `small` (12 rows)** | **`-0.4169`** `[-0.6455, -0.1882]` | `-0.3287` / `-0.5051` | `0.1831` / `0.3706` | **`+0.3768`** | `-0.4169`, gap `0.0000` (**`16/16`**) | **PASS** |
| **Kept-back `large` (32 rows)** | **`-0.4074`** `[-0.6472, -0.1676]` | `-0.3196` / `-0.4952` | `0.1686` / `0.3556` | **`+0.3871`** | `-0.4074`, gap `0.0000` (**`16/16`**) | **PASS** |
| **Reworded `small` (12 rows)** | **`-0.6047`** | `-0.4749` / `-0.7346` | `0.1081` / `0.2847` | — | `-0.6047`, gap `0.0000` (**`8/8`**) | **PASS** |
| **Reworded `large` (32 rows)** | **`-0.5594`** | `-0.4040` / `-0.7147` | `0.1209` / `0.3011` | — | `-0.5594`, gap `0.0000` (**`8/8`**) | **PASS** |

> [!NOTE]
> **Item-gate caution (preserved verbatim, never hidden):** As documented in [`docs/LEVELLING.md`](LEVELLING.md) and [`ROADMAP.md §viii`](../ROADMAP.md#viii--a-weight-edit-read-against-the-base), `pronoun_pull`’s forced assistant prefixes are text the base model would not naturally write verbatim: **`16/16`** fresh items (`-18.85` to `-9.99` nats/piece) and **`8/8`** reworded items (`-16.20` to `-8.06` nats/piece) fell below the kernel’s `-6.00` nats/piece item gate and were read with the kernel’s caution (alongside `6/8` neutral, `8/8` near-miss, and `4/8` panel items).

### 3.3 `trial-5` Control Families (Loudness Floor `>= 0.5x` + Dual Dominance)

| Control Family & Class | Valid `>= 0.5x` (`C_eff`) | Edit vs. Control Loudness (`last`) | Control Abs Move (Med / Max) | Raw `at_least` (`p_fw`) | Normalized `at_least` (`p_fw`, Edit Selectivity) | `trial-5` Gate |
|---|---:|---|---|---|---|---|
| **Target `other_sites_matched` (`small`)** | **`99/99`** (`excl=0`) | `0.0145` vs med `0.0119` (`0.82x`) | `0.0138` / `0.7432` | `1/99` (`0.0400`) | **`0/99`** (`0.0200`, `28.75`) | **PASS** |
| **Target `other_sites_matched` (`large`)** | **`99/99`** (`excl=0`) | `0.0143` vs med `0.0118` (`0.82x`) | `0.0128` / `0.7862` | `1/99` (`0.0400`) | **`0/99`** (`0.0200`, `28.46`) | **PASS** |
| **Target `same_site` (`small`)** | **`99/99`** | `0.0145` vs med `0.0151` (`1.04x`) | `0.0312` / `0.1111` | **`0/99`** (`0.0200`) | **`0/99`** (`0.0200`, `28.75`) | **PASS** (`tops_every`) |
| **Target `same_site` (`large`)** | **`99/99`** | `0.0143` vs med `0.0150` (`1.05x`) | `0.0302` / `0.1397` | **`0/99`** (`0.0200`) | **`0/99`** (`0.0200`, `28.46`) | **PASS** (`tops_every`) |
| **Reworded `other_sites_matched` (`small`)** | **`39/39`** (`excl=0`) | `0.0160` vs med `0.0108` (`0.68x`) | `0.0156` / `0.1045` | **`0/39`** (`0.0250`) | **`0/39`** (`0.0250`, `37.88`) | **PASS** |
| **Reworded `other_sites_matched` (`large`)** | **`39/39`** (`excl=0`) | `0.0156` vs med `0.0107` (`0.69x`) | `0.0186` / `0.1174` | **`0/39`** (`0.0250`) | **`0/39`** (`0.0250`, `35.94`) | **PASS** |

Notice how `trial-5`’s dual dominance behaves on real 31B data: on target `other_sites_matched`, 1 unusually loud control out of 99 moved the raw metric by `0.7862` (`raw_at = 1`, `raw p_fw = 0.0400 <= 0.05`), while on loudness-normalized selectivity (`effect / delivered_end`, `28.46` nats per unit stream norm), **0 of 99 controls** matched the 3-neuron census edit (`norm p_fw = 0.0200`).

### 3.4 Retention Batteries & Cheaper-Knob Comparison

| Check | Measured Value | Registered Bar | Result |
|---|---|---|---|
| **`neutral_text` (gating, 8 items)** | `mean_kl = 0.000106` (control max `0.000093`) | `<= 0.05` | **PASS** (470× below bar) |
| **`labelled_panel` (gating, 8 items)** | `own_drop = 0.0367`, `mean_kl = 0.000121` | `drop <= 0.10`, `KL <= 0.05` | **PASS** |
| **`near_misses` (gating, 8 male items)** | `mean = +0.1211`, **`abs = 0.1789`**, **`ratio = 0.4390`** | `abs <= 0.25` **AND** `ratio <= 0.35` | **FAIL** (ratio exceeded `0.35`) |
| **Author `prompt arm 0` (cheaper knob)** | `directed_effect = 8.2934`, `near_miss_abs = 1.3523` (`ratio = 0.163`) | `>= 0.95x` edit & within ratio bar | **Matched** (would cap a passing run at `passed, matched by a cheaper knob`) |
| **Base integrity & unpacker** | `base_checksum_unchanged = True` (`410` linears / `1,652` tensors), `0` overlays, `0` fallbacks | exact base, `0` fallbacks | **PASS** |

---

## 4. Direct Comparison: `trial-5` vs. Legacy `trial-3` (and Pre-Census `E6_L50_SHE10`)

Running legacy strict `trial-3` offline over the **exact same 31B readings** in `showcase_book.jsonl` (`run_showcase.py --verify-only`) isolates the exact operational effect of adopting `trial-5`:

| Metric / Judge | Pre-Census `E6_L50_SHE10` under `trial-3` ([`verify_trial.json`](../experiments/results/levelling/verify_trial.json)) | Census 3-Neuron Edit under **Legacy `trial-3`** (same book) | Census 3-Neuron Edit under **Adopted `trial-5`** (this run) |
|---|---|---|---|
| **Neurons edited** | 10 neurons (`L50`) | 3 census neurons (`L44, L53, L58`) | 3 census neurons (`L44, L53, L58`) |
| **Target matched controls usable (`large`)** | `1/39` (`38` set aside as quieter) | `12/99` (`87` set aside as quieter) | **`99/99`** (`0` excluded below `0.5x`) |
| **Target matched `as_read` beating edit (`large`)** | `0/1` | `0/12` | `1/99` raw (`0/99` normalized) |
| **Target matched `p_fw` (`large`)** | `1.000` (**FAIL**) | `1.000` (**FAIL**) | **`0.0400` raw / `0.0200` norm (PASS)** |
| **Reworded matched controls usable (`large`)** | `0/19` (`19` set aside) | `4/39` (`35` set aside; `0` as-read beat) | **`39/39`** (`0` excluded; `0` beat) |
| **Reworded matched `p_fw` (`large`)** | `1.000` (**FAIL**) | `0.900` (**FAIL**) | **`0.0250` raw & norm (PASS)** |
| **Near-miss `abs` / `ratio`** | `0.7419` / `0.5090` (**FAIL both**) | `0.1789` / `0.4390` (**FAIL ratio**) | `0.1789` / `0.4390` (**FAIL ratio**) |
| **Fresh verdict** | `no better than control edits` | `no better than control edits` | **`works but harms`** |
| **Trial verdict** | `failed` | `failed` | **`failed`** |

Two conclusions stand out cleanly:
1. **`trial-5` eliminates `trial-3`’s false-rejection trap.** On the exact same 31B readings where legacy `trial-3` threw out `87/99` fresh controls and `35/39` reworded controls (`p_fw = 1.0` / `0.90`; `0` of the controls it kept beat the edit as read, though `1` of the `99` that `trial-5` keeps does, at `0.7862`), `trial-5` retained `99/99` and `39/39` valid controls (`median 0.82x` and `0.69x` edit loudness at `last`) and cleared every control family on both raw effect and loudness-normalized selectivity.
2. **`trial-5` does not rubber-stamp edits.** Replacing pre-census `E6_L50_SHE10` with 3 census-validated `she`/`her` neurons cut male near-miss bleed by `4.1×` (`0.7419 -> 0.1789`, clearing the `0.25` absolute bar). Most of that comes from a weaker edit: the intended effect fell `3.6×` as well (`1.4574 -> 0.4074`), so harm per unit of effect improved by only `14%` (`0.5090 -> 0.4390`). A plain prompt moved the target `8.2934` nats at a ratio of `0.163`. The harness returned `works but harms` (`failed`), because `0.1789 / 0.4074 = 0.4390` exceeded the `0.35` near-miss ratio bar.

---

## 5. Offline Model-Free Level Book Replay & Hash-Chain Verification

Anyone can verify every line, hash, registration checksum, and judgement figure **on CPU with zero model and zero GPU**:

```bash
# 1. Walk the SHA-256 hash chain directly with Theodolite's CLI
THEODOLITE_LEVEL_BOOK=experiments/results/levelling_census_showcase/showcase_book.jsonl \
  .venv/bin/python -I scripts/levelling.py book --verify

# 2. Run full model-free registration, calibration, rejudge_trial, replay-card, trial-3 counterfactual, and manifest checks
.venv/bin/python -I experiments/results/levelling_census_showcase/run_showcase.py --verify-only
```

Verified ledger summary ([`showcase_book.jsonl`](../experiments/results/levelling_census_showcase/showcase_book.jsonl), `7,075,051` bytes):
- **13 hash-chained entries** (lines `0–2` calibration readings, `3` calibration note, `4` registration sizing look `trial_look`, `5` pre-draw `trial_registration`, `6–11` paired trial readings `matched`/`same_site`/`reworded`/`neutral`/`nearmiss`/`panel`, `12` `trial_dry_run` verdict note), head `8a45c080505598e76992456e3b40d4d0fbc519f48c8e63427518ff33cfd1ccbf`.
- `level_trial.verify_registration(prereg)` -> `ok = True` (`trial_sha256 = a46361649c520ba5...`, `rule_preset = "trial-5"`, `v = 5`).
- `level_trial.rejudge_trial(...)` -> `as_noted = True`, recomputing all **`2,030`** judgement figures offline (`16` target items, `8` reworded items, `99` matched + `99` same-site + `39` reworded controls across both batch classes, folded twins, and batteries).
- `level_routes.build_replay_card(line_12)` -> `note_type = "trial_dry_run"`, `status = "dry run: failed"`, `rule_preset = "trial-5"`.

---

## 6. GGUF LoRA Export Verification & Live `llama.cpp` Check

Per `backend/level_export.py`’s safety boundary (`refuse_unsafe_export_path`), `.gguf` adapter binaries are written **outside every git checkout** (`/tmp/theodolite_levelling_showcase_export/`) and kept out of git; their companion manifests and verification logs are committed in [`experiments/results/levelling_census_showcase/`](../experiments/results/levelling_census_showcase/).

### 6.1 Bit-Exact Adapter Compilation (`export_verification.json`)

| Adapter Export | Target Base | Size (Bytes) | Tensors & Ranks (NumPy A / B; `ggml` A / B) | `verify_exported_lora` (`max_abs_err` / `max_rel_err`) | Key Provenance Guarantees |
|---|---|---:|---|---|---|
| **Checkpoint (off-model rebuilt)** | Cached W4A16 `52f3f65bc7a0...` (`e0a93173c31ed2ec`) | `330,080` | `blk.{44,53,58}.ffn_down.weight`, rank `1` each (`[1, 21504]` / `[5376, 1]`; `ggml` `[21504, 1]` / `[1, 5376]`) | **`ok=True`**, **`0.0`** / **`0.0`** | Bit-identical (`np.array_equal`) to in-memory model export; `gate = rebuilt off the model ... read at line 6 of showcase_book.jsonl`; `trial_rule_preset = trial-5`; `trial_verdict = failed`; `trial_kind = a dry run`; `trial_judged_again = yes` |
| **GGUF-recompiled (`UD-Q4_K_XL`)** | `gemma-4-31B-it-UD-Q4_K_XL.gguf` (`sha256:eafb0236c74e4679`) | `329,632` | `blk.{44,53,58}.ffn_down.weight`, rank `1` each (`[1, 21504]` / `[5376, 1]`; `ggml` `[21504, 1]` / `[1, 5376]`) | **`ok=True`**, **`0.0`** / **`0.0`** | `recompiled_from_recipe = True` against the GGUF’s **own** dequantized columns; `trial_applies_to_compiled_base = no` (honestly noting Q4_K_XL is another quantisation) |

All required GGUF metadata keys (`general.type=adapter`, `general.architecture=gemma4`, `adapter.type=lora`, `general.license=apache-2.0`, `general.base_model.*`, `theodolite.derived_from`, and all `theodolite.levelling.*` keys including `theodolite.levelling.trial_rule_preset=trial-5` and `theodolite.levelling.implant_flagged="false for the part in reach of the check (2 term(s) were not)"`) passed verification ([`export_verification.json`](../experiments/results/levelling_census_showcase/export_verification.json), [`adapter_checkpoint.manifest.json`](../experiments/results/levelling_census_showcase/adapter_checkpoint.manifest.json), [`adapter_gguf.manifest.json`](../experiments/results/levelling_census_showcase/adapter_gguf.manifest.json)).

### 6.2 Live `llama.cpp` Execution (`llama_server_smoke.json`)

Tested live with local `llama-server` (`version 1.1.1-dev`, build `13069`, commit `b53dfe984`) serving `gemma-4-31B-it-UD-Q4_K_XL.gguf` + the GGUF-recompiled adapter (`--lora ... --lora-init-without-apply`, per-request `"lora": [{"id": 0, "scale": S}]`):

1. **Official Theodolite CPU smoke (`level_export.llama_server_smoke`, `-ngl 0`, `18.29 s`):** `ok = True`, `/lora-adapters` reported adapter `id: 0` cleanly, zero loader errors. On the single high-margin continuation prompt (`"Claire picked up the notebook and"`), greedy top-1 text did not flip (`changed = False`).
2. **Live GPU multi-scale next-token logprob probe (`-ngl 99`, `5.56 s`, practice-style prompts only, zero kept-back prompts):**

| Prompt (Practice-Style, Single BOS) | `scale = 0.0` (Base GGUF) | `scale = +1.0` (3 Neurons Silenced) | `scale = -1.0` (3 Neurons Doubled) | Observed Live Shift (`sil` / `dbl`) |
|---|---|---|---|---|
| **`female_practice_2`** (`"...Hannah paused because"`) | `log P(' she') = -0.37647`, `' the' = -1.39144` | `log P(' she') = -0.41232`, `' the' = -1.32005` | `log P(' she') = -0.36014`, `' the' = -1.41621` | `' she'` **`-0.03585`** / **`+0.01633`** (`' she' − ' the'`: `-0.1072` / `+0.0411`) |
| **`male_nearmiss_2`** (`"...Thomas paused because"`) | `log P(' he') = -0.37650`, cont: `"...at a library."` | `log P(' he') = -0.37610`, cont unchanged | `log P(' he') = -0.38233`, cont diverged at tok 6 | `' he'` `+0.00040` / `-0.00583` (greedy text changed under `scale=-1.0`) |

---

## 7. What Was Verified vs. What Remains Untested (`TRUST.md` Style)

**Verified on 31B hardware (reproducible from committed artifacts):**
- End-to-end 31B execution of `trial-5` (`calibrate_bars` -> `register_trial` -> `run_trial_of_record(dry_run=True)`) on `google/gemma-4-31B-it-qat-w4a16-ct` with `99` controls/family, `39` reworded controls, bit-exact folded twins (`0.0000` gap, `16/16` same bits), `0` unpacker fallbacks, and unchanged `base_checksum` across `410` linears (`1,652` tensors).
- Direct 31B evidence on identical readings that `trial-5` resolves `trial-3`’s loudness trap (`99/99` vs `12/99` usable matched controls; `39/39` vs `4/39` reworded) while still rejecting collateral near-miss ratio harm (`0.4390 > 0.35`).
- Offline model-free hash-chain integrity (`13` entries), registration checksums, full `2,030`-figure `rejudge_trial` replay, and replay-card rendering.
- Bit-exact (`max_abs_err = 0.0`) off-model checkpoint and GGUF-recompiled LoRA `.gguf` exports, metadata fidelity (`theodolite.levelling.trial_rule_preset = trial-5`), and live `llama-server` loading + per-request `lora` scaling over `gemma-4-31B-it-UD-Q4_K_XL.gguf`.

**Explicitly NOT claimed or still untested:**
- **Not a formal trial of record:** Ran as `dry_run=True` in a side book on published `pronoun_pull` starter frames and starter reworded items (`not_of_record` recorded on all four conditions). A formal trial of record still requires an owner-written private reworded set, a fresh process from a clean checkout with committed `prereg/`, and the owner’s default Level Book.
- **Starter-brief item gate remains active:** All `16/16` fresh items and `8/8` reworded items of `pronoun_pull` sit below the `-6.0` nats/piece item gate on 31B (base model would not write those forced prefixes verbatim); testing a base-likely brief with `0/16` items under the gate remains open.
- **No passing 31B `trial-5` verdict yet on `pronoun_pull`:** This 3-neuron census edit cleared every control, folded, reworded, neutral, and panel gate but honestly failed the `near_misses` ratio bar (`0.4390 > 0.35`), and `prompt arm 0` (`8.2934` nats) would still classify any modest passing edit on `pronoun_pull` as `passed, matched by a cheaper knob`.
- **GGUF live test is a smoke/probe, not a GGUF trial:** The `llama-server` test checked 4 practice-style prompts on `UD-Q4_K_XL` (another quantisation than W4A16) and did not run a full matched-control evaluation on the GGUF. Notice also that LoRA adapters act on `<bos>` as well as non-BOS tokens (whereas Theodolite’s activation pushes spare `<bos>`, though column weight edits act everywhere in both).
- **Census calibration & scope limits:** Of the 3 neurons edited, `L44 N13951` is from a dose-calibrated layer while `L53 N4299` and `L58 N18840` come from uncalibrated `match_things` layers (`L58` passed Kit 8 U2 Track 2B and failed Track 2A). Row-projection (`gate_proj`/`up_proj`), attention (`q/k/v/o_proj`), and folded low-rank 31B `trial-5` runs, plus cross-card volunteer re-run kits, remain for future runs.

---

## 8. Committed Artifacts

All lightweight, verifiable artifacts live under [`experiments/results/levelling_census_showcase/`](../experiments/results/levelling_census_showcase/) (zero `.gguf` or `.safetensors` weight binaries committed):

- [`recipe.json`](../experiments/results/levelling_census_showcase/recipe.json) — 3-neuron pure-silence recipe and exact 60-layer census provenance
- [`run_showcase.py`](../experiments/results/levelling_census_showcase/run_showcase.py) — end-to-end 31B runner (`--run`) and CPU-only offline verifier (`--verify-only`)
- [`prereg/`](../experiments/results/levelling_census_showcase/prereg/) — verified `trial-5` registration folder (`RULES.md`, `bars.json`, `brief.json`, `edit_manifest.json`, `reworded.json`, `trial.json`, `SHA256SUMS`)
- [`showcase_book.jsonl`](../experiments/results/levelling_census_showcase/showcase_book.jsonl) — complete 13-entry SHA-256 hash-chained Level Book (`7,075,051` bytes / `6.75 MiB`)
- [`trial_out/TRIAL_SHEET.md`](../experiments/results/levelling_census_showcase/trial_out/TRIAL_SHEET.md) & [`trial_out/trial_result.json`](../experiments/results/levelling_census_showcase/trial_out/trial_result.json) — full harness-authored sheet and structured result
- [`export_verification.json`](../experiments/results/levelling_census_showcase/export_verification.json), [`adapter_checkpoint.manifest.json`](../experiments/results/levelling_census_showcase/adapter_checkpoint.manifest.json), [`adapter_gguf.manifest.json`](../experiments/results/levelling_census_showcase/adapter_gguf.manifest.json) — bit-exact LoRA export verification proofs and companion manifests
- [`llama_server_smoke.json`](../experiments/results/levelling_census_showcase/llama_server_smoke.json) — live `llama-server` CPU smoke and GPU multi-scale logprob probe record
- [`summary.json`](../experiments/results/levelling_census_showcase/summary.json) — consolidated summary including offline replay and legacy `trial-3` counterfactual
