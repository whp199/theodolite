# Layer 57 Read Whole (`u2_whole_read`): Passes on Track 2B (`5/5` Kit-8 Layers Pass)

Layer 57's accepted volunteer run (written on `NVIDIA RTX PRO 6000 Blackwell Server Edition`, card class `dd658037ef92`, claim `a7672166`, `@Asynonymous`) was read once on 3 December 2026 under the locked registration in [`prereg/RULES.md`](prereg/RULES.md) (fixed 29 November 2026 at `19:20:13Z`, commits `2dcab13` and `f99b577`). The run holds all `21,504` neurons of the layer.

**Layer 57 PASSES on Track 2B (`U2-Weight-Words`) — completing `5/5` whole-layer U2 PASS verdicts across all kit-8 layers (`L55–L59`): `7,679` neurons (`35.71%` of the whole layer) are named against both control pools (bar `2,151` / `10.0%`), with `AUC = 0.720 / 0.711`, `rho_AB = 0.678`, `shuf_auc = 0.499`, and `0 / 0` cross-pool false names.** Track 2A passes `G-CrossPool` (`0 / 0`), `G-C4` (`4,384` fit-named, `95.0%` `p <= 0.05` on 4 unseen questions, `0.955` AUC), and `G-Sanity`, and misses `G-Yield` narrowly (`1,547` = `7.19%` vs bar `1,721` / `8.0%`; its trial sat right on the bar at `82 / 1,022` = `8.02%`). Per [`prereg/RULES.md`](prereg/RULES.md), Layer 57 passes whole if either `2A` or `2B` passes → **WHOLE LAYER PASSES (`2b`)**.

The verdict is [`L57_verdict.json`](L57_verdict.json), the named neurons are in [`L57_named.json`](L57_named.json), and the read log is [`L57_read.log`](L57_read.log).

---

## 1. What Was Written & Read (Same Card Class + Exact `12/12` Baseline Parity)

Per [`prereg/RULES.md`](prereg/RULES.md) ("Which card writes the controls"), Layer 57's volunteer run was written on `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`bits=own`), so its `2,048` columns controls were written on the exact same card class (`dd658037ef92`):

- **Neurons + `2,048` isotropic controls (seed `7`, `census-kit-8`):** Accepted volunteer run `L57-match_things.jsonl` (claim `a7672166`, `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `bits=own`, spot-checked `3,840/3,840` answers with `first_piece = 99.24%`, `prefix_median = 48.0`, `|d log-prob| median = 0.0033`, `p99 = 0.122`, accepted `2026-12-03T06:40:06Z`, bundle sha256 `70fc66f1…`).
- **Missing `2,048` columns controls (seed `23`), written on `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`dd658037ef92`)** from a clean git worktree at `census-kit-8` (`6384ba5`) using the exact `RULES.md` / `write_cols.sh` command (`--layer 57 --design match_things --neurons none --random-controls 2048 --control-kind columns --seed 23 --batch 64 --max-new 48 --unpacker compiled --no-rank`):
  - **Pre-run and post-run parity checks:** Verified **`12/12` bit-for-bit exact unpushed baseline parity** (both `token_ids` and `logprob`) against accepted `L57-match_things.jsonl` before launching and in the completed `98,316`-row file.
  - **L57 columns (`98,316` answers, `2 h 14 min` at `12.35 answers/s`):** `L57-match_things-whole-cols.jsonl` sha256 `24416f70fccc0aa9…`, `.meta.json` sha256 `f50f724814374615…`.
- **The join & registered read:** `census.join_controls` accepted the pair (`1,130,508` joined rows; `12/12` unpushed answers bit-for-bit equal). `LAYERS=57 bash experiments/results/u2_whole_read/prereg/read.sh` ran once locally from clean `main` (`0e443db`) with `PYTHONHASHSEED=0` and both `SHA256SUMS` and `CODE_SHA256SUMS` verified (`595.87 s`).

Raw columns stay outside git in `atlas_data/census/trials/u2_whole/L57-match_things-whole-cols.jsonl`.

---

## 2. Track 2B (`U2-Weight-Words`): **PASS**

| Gate | What it asks | Whole `L57` (`21,504`) | Bar | Trial (`1,022`) |
|---|---|---:|---:|---:|
| **G-WW-Lead** | AUC vs columns / isotropic (whole) | `0.720` / `0.711` | `>= 0.60` | `0.729` / `0.734` |
| | AUC vs columns / isotropic (half A; half B) | `0.712` / `0.704`; `0.698` / `0.689` | `>= 0.60` | — |
| | shuffled words AUC vs columns (vs iso reported) | `0.499` (`0.486`) | `0.47` to `0.53` | `0.486` |
| | halves' rank agreement (`rho_AB`) | `0.678` | `>= 0.50` | `0.854` |
| **G-WW-Yield** | named against both (`q <= 0.05`) | **`7,679` (`35.71%`)** | `2,151` (`10.0%`) | `382` (`37.4%`) |
| | cross-pool false rate, each way | `0` / `0` (`0.0%`) | `<= 2%` | `0` / `0` |

- **Trial-sample vs. rest:** Track 2B named `370 / 1,022` trial neurons and **`7,309 / 20,482` (`35.68%`)** unseen neurons (`6,657` above max columns control; `mean_own = 0.0931` vs `0.00020` columns and `0.00047` isotropic). Each dose alone named `7,172` (lower) and `7,686` (upper).

---

## 3. Track 2A (`U2-T_dec`): Miss on `G-Yield` Only

| Gate | What it asks | Whole `L57` (`21,504`) | Bar | Trial (`1,022`) |
|---|---|---:|---:|---:|
| **G-Yield** | named against both kinds, covered (`N3`) | `1,547` (`7.19%`) — *miss* | `1,721` (`8.0%`) | `82` (`8.02%`) |
| | bootstrap 10th percentile, vs columns / isotropic | `1,258` / `2,951` | `1,053` | `85` / `148` |
| | share covered (`N3`), vs columns / isotropic | `0.765` / `0.822` | `>= 0.50` | `0.792` / `0.911` |
| **G-CrossPool** | one control pool named against the other | `0` / `0` (`0.0%`) | `<= 2%` | `0` / `0` |
| **G-C4** | named on 8 training questions, vs columns | `4,384` | `842` | `191` |
| | share `p <= 0.05` on 4 unseen / AUC vs paired ctl | `0.950` / `0.955` | `>= 0.80` / `>= 0.85` | `0.937` / `0.959` |
| **G-Sanity** | baselines equal, runs whole, split check false names | yes, yes, `0` and `0` | `<= 1` | yes |

- **Trial-sample vs. rest:** Track 2A named `78 / 1,022` trial neurons and `1,469 / 20,482` (`7.17%`) unseen neurons.

---

## 4. Complete Kit-8 Whole-Layer U2 Summary (`5/5` Complete — All `5/5` Passed)

| Layer | Card Class | Track 2A (`U2-T_dec`) | Track 2B (`U2-Weight-Words`) | Whole Verdict |
|---:|---|---|---|---|
| **L55** | RTX PRO 6000 (`own`) | **PASS** — `2,199` (`10.23%`) | **PASS** — `4,333` (`20.15%`) | **PASSES (`2a/2b`)** |
| **L56** | RTX PRO 6000 (`own`) | **PASS** — `2,768` (`12.87%`) | **PASS** — `5,768` (`26.82%`) | **PASSES (`2a/2b`)** |
| **L57** | RTX PRO 6000 (`own`) | miss (`1,547` / `7.19%`) | **PASS** — `7,679` (`35.71%`) | **PASSES (`2b`)** |
| **L58** | RTX 5090 (`home`) | miss (`1,516` / `7.05%`; reported only) | **PASS** — `9,529` (`44.31%`) | **PASSES (`2b`)** |
| **L59** | RTX 5090 (`home`) | **PASS** — `2,633` (`12.24%`) | miss (`shuf=0.410`; reported only) | **PASSES (`2a`)** |
