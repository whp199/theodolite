# Layers 55 and 56 Read Whole (`u2_whole_read`): Both Pass on Both Tracks (2A and 2B)

Layers 55 and 56's accepted volunteer runs (written on `NVIDIA RTX PRO 6000 Blackwell Server Edition`, card class `dd658037ef92`) were read once on 2 December 2026 under the locked registration in [`prereg/RULES.md`](prereg/RULES.md) (fixed 29 November 2026 at `19:20:13Z`, commits `2dcab13` and `f99b577`). Both runs hold all `21,504` neurons of their layer.

**Both Layer 55 and Layer 56 PASS every single registered gate on BOTH Track 2A (`U2-T_dec`) and Track 2B (`U2-Weight-Words`):**

- **Layer 55:** Track 2A names **`2,199` neurons (`10.23%`, bar `1,721` / `8.0%`)**; Track 2B names **`4,333` neurons (`20.15%`, bar `2,151` / `10.0%`)** → **WHOLE LAYER PASSES (`2a/2b`)**.
- **Layer 56:** Track 2A names **`2,768` neurons (`12.87%`, bar `1,721` / `8.0%`)**; Track 2B names **`5,768` neurons (`26.82%`, bar `2,151` / `10.0%`)** → **WHOLE LAYER PASSES (`2a/2b`)**.

Verdicts, named-neuron lists, and logs:
- Layer 55: [`L55_verdict.json`](L55_verdict.json), [`L55_named.json`](L55_named.json), [`L55_read.log`](L55_read.log)
- Layer 56: [`L56_verdict.json`](L56_verdict.json), [`L56_named.json`](L56_named.json), [`L56_read.log`](L56_read.log)

---

## 1. What Was Written & Read (Same Card Class + Exact `12/12` Baseline Parity)

Per [`prereg/RULES.md`](prereg/RULES.md) ("Which card writes the controls"), Layers 55 and 56 could not be read against home RTX 5090 columns controls because their volunteer runs were written on `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`bits=own`), whose unpushed answers differ from the home 5090 on 3/12 questions.

- **Accepted volunteer runs (`21,504` neurons + `2,048` isotropic controls, seed `7`, `census-kit-8`):**
  - **L55:** `L55-match_things.jsonl` (claim `22d92e2e`, `NVIDIA RTX PRO 6000 Blackwell`, accepted `2026-11-29T18:04:08Z`, bundle sha256 `3cb4a2d3…`).
  - **L56:** `L56-match_things.jsonl` (claim `baeee3e1`, `NVIDIA RTX PRO 6000 Blackwell`, accepted `2026-12-01T15:11:27Z`, bundle sha256 `8a2a525f…`).
- **Missing `2,048` columns controls (seed `23`), written on `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`dd658037ef92`)** from a clean git worktree at `census-kit-8` (`6384ba5`) using the exact `RULES.md` / `write_cols.sh` command (`--design match_things --neurons none --random-controls 2048 --control-kind columns --seed 23 --batch 64 --max-new 48 --unpacker compiled --no-rank`):
  - **Pre-run parity check:** Verified **`12/12` bit-for-bit exact unpushed baseline parity** (both `token_ids` and `logprob`) against Asynonymous's accepted `L55` and `L56` runs before launching full controls.
  - **L55 columns (`98,316` answers, `~2 h 16 min` on GPU 6):** `L55-match_things-whole-cols.jsonl` sha256 `30e7ec4adc99eef1…`, `.meta.json` sha256 `2f48e39a22f05734…`.
  - **L56 columns (`98,316` answers, `~2 h 15 min` on GPU 7):** `L56-match_things-whole-cols.jsonl` sha256 `5177b5935aa89e84…`, `.meta.json` sha256 `a188af814ca5c217…`.
- **The join & registered read:** `census.join_controls` accepted both pairs (`1,130,508` joined rows each; `12/12` unpushed answers bit-for-bit equal; identical weights, settings, and `jpp-base` lens). `LAYERS="55 56" bash experiments/results/u2_whole_read/prereg/read.sh` ran once locally from clean `main` (`e7bdf3c`) with `PYTHONHASHSEED=0` and both `SHA256SUMS` and `CODE_SHA256SUMS` verified (`677.3 s` for `L55`, `648.1 s` for `L56`).

Raw columns and joined `.jsonl` runs stay outside git in `atlas_data/census/trials/u2_whole/`.

---

## 2. Layer 55 Gates (Whole vs. Trial)

### Track 2A (`U2-T_dec`): **PASS**

| Gate | What it asks | Whole `L55` (`21,504`) | Bar | Trial (`1,022`) |
|---|---|---:|---:|---:|
| **G-Yield** | named against both kinds, covered (`N3`) | **`2,199` (`10.23%`)** | `1,721` (`8.0%`) | `94` (`9.2%`) |
| | bootstrap 10th percentile, vs columns / isotropic | `1,716` / `2,299` | `1,053` | `89` / `104` |
| | share covered (`N3`), vs columns / isotropic | `0.922` / `0.970` | `>= 0.50` | `0.919` / `0.973` |
| **G-CrossPool** | one control pool named against the other | `0` / `0` (`0.0%`) | `<= 2%` | `0` / `0` |
| **G-C4** | named on 8 training questions, vs columns | `2,498` | `842` | `83` |
| | share `p <= 0.05` on 4 unseen / AUC vs paired ctl | `0.933` / `0.949` | `>= 0.80` / `>= 0.85` | `1.000` / `0.989` |
| **G-Sanity** | baselines equal, runs whole, split check false names | yes, yes, `0` and `0` | `<= 1` | yes |

### Track 2B (`U2-Weight-Words`): **PASS**

| Gate | What it asks | Whole `L55` (`21,504`) | Bar | Trial (`1,022`) |
|---|---|---:|---:|---:|
| **G-WW-Lead** | AUC vs columns / isotropic (whole) | `0.682` / `0.687` | `>= 0.60` | `0.675` / `0.686` |
| | AUC vs columns / isotropic (half A; half B) | `0.666` / `0.671`; `0.659` / `0.663` | `>= 0.60` | — |
| | shuffled words AUC vs columns (vs iso reported) | `0.485` (`0.492`) | `0.47` to `0.53` | `0.477` |
| | halves' rank agreement (`rho_AB`) | `0.560` | `>= 0.50` | `0.793` |
| **G-WW-Yield** | named against both (`q <= 0.05`) | **`4,333` (`20.15%`)** | `2,151` (`10.0%`) | `177` (`17.3%`) |
| | cross-pool false rate, each way | `0` / `0` (`0.0%`) | `<= 2%` | `0` / `0` |

- **Trial-sample vs. rest (`L55`):** Track 2A named `110 / 1,022` trial neurons and `2,089 / 20,482` (**`10.20%`**) unseen neurons; Track 2B named `192 / 1,022` trial neurons and `4,141 / 20,482` (**`20.22%`**) unseen neurons. Each dose alone (2B) named `3,181` (lower) and `4,415` (upper).

---

## 3. Layer 56 Gates (Whole vs. Trial)

### Track 2A (`U2-T_dec`): **PASS**

| Gate | What it asks | Whole `L56` (`21,504`) | Bar | Trial (`1,022`) |
|---|---|---:|---:|---:|
| **G-Yield** | named against both kinds, covered (`N3`) | **`2,768` (`12.87%`)** | `1,721` (`8.0%`) | `134` (`13.1%`) |
| | bootstrap 10th percentile, vs columns / isotropic | `3,060` / `3,468` | `1,053` | `149` / `186` |
| | share covered (`N3`), vs columns / isotropic | `0.901` / `0.964` | `>= 0.50` | `0.864` / `0.962` |
| **G-CrossPool** | one control pool named against the other | `0` / `0` (`0.0%`) | `<= 2%` | `0` / `0` |
| **G-C4** | named on 8 training questions, vs columns | `3,829` | `842` | `200` |
| | share `p <= 0.05` on 4 unseen / AUC vs paired ctl | `0.969` / `0.975` | `>= 0.80` / `>= 0.85` | `0.975` / `0.985` |
| **G-Sanity** | baselines equal, runs whole, split check false names | yes, yes, `0` and `0` | `<= 1` | yes |

### Track 2B (`U2-Weight-Words`): **PASS**

| Gate | What it asks | Whole `L56` (`21,504`) | Bar | Trial (`1,022`) |
|---|---|---:|---:|---:|
| **G-WW-Lead** | AUC vs columns / isotropic (whole) | `0.693` / `0.693` | `>= 0.60` | `0.697` / `0.701` |
| | AUC vs columns / isotropic (half A; half B) | `0.679` / `0.680`; `0.674` / `0.668` | `>= 0.60` | — |
| | shuffled words AUC vs columns (vs iso reported) | `0.502` (`0.503`) | `0.47` to `0.53` | `0.506` |
| | halves' rank agreement (`rho_AB`) | `0.858` | `>= 0.50` | `0.638` |
| **G-WW-Yield** | named against both (`q <= 0.05`) | **`5,768` (`26.82%`)** | `2,151` (`10.0%`) | `307` (`30.0%`) |
| | cross-pool false rate, each way | `0` / `0` (`0.0%`) | `<= 2%` | `0` / `0` |

- **Trial-sample vs. rest (`L56`):** Track 2A named `149 / 1,022` trial neurons and `2,619 / 20,482` (**`12.79%`**) unseen neurons; Track 2B named `287 / 1,022` trial neurons and `5,481 / 20,482` (**`26.76%`**) unseen neurons. Each dose alone (2B) named `5,424` (lower) and `5,853` (upper).

---

## 4. Summary Across Whole-Layer U2 Reads So Far

| Layer | Card Class | Track 2A (`U2-T_dec`) | Track 2B (`U2-Weight-Words`) | Whole Verdict |
|---:|---|---|---|---|
| **L55** | RTX PRO 6000 (`own`) | **PASS** — `2,199` (`10.2%`) | **PASS** — `4,333` (`20.2%`) | **PASSES (`2a/2b`)** |
| **L56** | RTX PRO 6000 (`own`) | **PASS** — `2,768` (`12.9%`) | **PASS** — `5,768` (`26.8%`) | **PASSES (`2a/2b`)** |
| **L59** | RTX 5090 (`home`) | **PASS** — `2,633` (`12.2%`) | fail (`shuf_auc = 0.410`; reported only) | **PASSES (`2a`)** |

*(Remaining kit-8 whole-layer U2 reads: **`L58`** is accepted with `bits=home`, so its `2,048` columns controls can be written on the home RTX 5090 with `prereg/write_cols.sh` whenever desired; **`L57`** is currently running with Asynonymous on RTX PRO 6000. Per `RULES.md`, `volunteers/board.json` / `BOARD.md` were not modified by this read and await owner sign-off.)*
