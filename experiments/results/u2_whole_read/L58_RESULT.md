# Layer 58 Read Whole (`u2_whole_read`): Passes on Track 2B (Its Trial's Track)

Layer 58's accepted volunteer run (written on `NVIDIA GeForce RTX 5090`, `bits=home`, claim `50bda794`, Zlorthishen) was read once on 2 December 2026 under the locked registration in [`prereg/RULES.md`](prereg/RULES.md) (fixed 29 November 2026 at `19:20:13Z`, commits `2dcab13` and `f99b577`). The run holds all `21,504` neurons of the layer.

**Layer 58 PASSES on Track 2B (`U2-Weight-Words`), the one track its trial passed: `9,529` neurons (`44.31%` of the whole layer) are named against both control pools (bar `2,151` / `10.0%`), with `rho_AB = 0.924`, `shuf_auc = 0.506`, and `0 / 0` cross-pool false names.** Track 2A misses `G-Yield` (`1,516` named = `7.05%` vs bar `1,721` / `8.0%`), mirroring its trial (`42/1,022`), and is reported only.

The verdict is [`L58_verdict.json`](L58_verdict.json), the named neurons are in [`L58_named.json`](L58_named.json), and the read log is [`L58_read.log`](L58_read.log).

---

## 1. What Was Written & Read

- **Neurons + `2,048` isotropic controls (seed `7`, `census-kit-8`):** Accepted volunteer run `L58-match_things.jsonl` (claim `50bda794`, `NVIDIA GeForce RTX 5090`, `bits=home`, spot-checked `3,840/3,840` bit-for-bit identical, accepted `2026-12-01T14:45:05Z`, bundle sha256 `f6c00765…`).
- **`2,048` columns controls (seed `23`), written alone on the home RTX 5090** via `prereg/write_cols.sh` from a clean `census-kit-8` (`6384ba5`) checkout: `98,316` answers in `~2 h 30 min` (`10.90 answers/s`). `L58-match_things-whole-cols.jsonl` sha256 `6aec75cd0a6f1193…`, `.meta.json` sha256 `19d5442d30fdd8da…`.
- **The join & registered read:** `census.join_controls` accepted the pair (`1,130,508` joined rows; `12/12` unpushed answers bit-for-bit equal). `LAYERS="58" bash experiments/results/u2_whole_read/prereg/read.sh` ran once (`604.5 s`, `PYTHONHASHSEED=0`, `SHA256SUMS` and `CODE_SHA256SUMS` all `OK`).

---

## 2. Track 2B (`U2-Weight-Words` — Deciding Track): **PASS**

| Gate | What it asks | Whole `L58` (`21,504`) | Bar | Trial (`1,022`) |
|---|---|---:|---:|---:|
| **G-WW-Lead** | AUC vs columns / isotropic (whole) | `0.771` / `0.757` | `>= 0.60` | `0.774` / `0.770` |
| | AUC vs columns / isotropic (half A; half B) | `0.758` / `0.746`; `0.748` / `0.739` | `>= 0.60` | — |
| | shuffled words AUC vs columns (vs iso reported) | `0.506` (`0.483`) | `0.47` to `0.53` | `0.496` |
| | halves' rank agreement (`rho_AB`) | `0.924` | `>= 0.50` | `0.842` |
| **G-WW-Yield** | named against both (`q <= 0.05`) | **`9,529` (`44.31%`)** | `2,151` (`10.0%`) | `483` (`47.3%`) |
| | cross-pool false rate, each way | `0` / `0` (`0.0%`) | `<= 2%` | `0` / `0` |

- **Trial-sample vs. rest:** Track 2B named `478 / 1,022` trial neurons and **`9,051 / 20,482` (`44.19%`)** unseen neurons. Each dose alone named `8,950` (lower) and `9,520` (upper).

---

## 3. Track 2A (`U2-T_dec` — Reported Only for Layer 58)

| Gate | What it asks | Whole `L58` (`21,504`) | Bar | Trial (`1,022`) |
|---|---|---:|---:|---:|
| **G-Yield** | named against both kinds, covered (`N3`) | `1,516` (`7.05%`) — *miss* | `1,721` (`8.0%`) | `42` (`4.1%`) — *miss* |
| | bootstrap 10th percentile, vs columns / isotropic | `1,467` / `5,262` | `1,053` | — |
| | share covered (`N3`), vs columns / isotropic | `0.573` / `0.855` | `>= 0.50` | — |
| **G-CrossPool** | one control pool named against the other | `0` / `0` (`0.0%`) | `<= 2%` | `0` / `0` |
| **G-C4** | named on 8 training questions, vs columns | `7,562` (`95.3%` / `0.964` AUC) | `842` (`0.80` / `0.85`) | — |
| **G-Sanity** | baselines equal, runs whole, split check | yes, yes, `0` and `0` | `<= 1` | yes |

---

## 4. Kit-8 Whole-Layer U2 Progress (`4/5` Complete — All `4/4` Passed)

| Layer | Card Class | Track 2A (`U2-T_dec`) | Track 2B (`U2-Weight-Words`) | Whole Verdict |
|---:|---|---|---|---|
| **L55** | RTX PRO 6000 (`own`) | **PASS** — `2,199` (`10.2%`) | **PASS** — `4,333` (`20.2%`) | **PASSES (`2a/2b`)** |
| **L56** | RTX PRO 6000 (`own`) | **PASS** — `2,768` (`12.9%`) | **PASS** — `5,768` (`26.8%`) | **PASSES (`2a/2b`)** |
| **L57** | RTX PRO 6000 (`own`) | *running (`a7672166`)* | *running* | *pending* |
| **L58** | RTX 5090 (`home`) | miss (`1,516`; reported only) | **PASS** — `9,529` (`44.3%`) | **PASSES (`2b`)** |
| **L59** | RTX 5090 (`home`) | **PASS** — `2,633` (`12.2%`) | miss (`shuf=0.410`; reported only) | **PASSES (`2a`)** |
