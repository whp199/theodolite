# Layer 59 read whole: it passes on its trial's track

Layer 59's volunteer run was read once on 29 November 2026, under the registration in [`prereg/RULES.md`](prereg/RULES.md)
(fixed at 19:20:13Z, commits 2dcab13 and f99b577, pushed before any columns control was written). The run holds all
21,504 neurons of the layer. **It passes on Track 2A, the one track its trial passed: 2,633 neurons (12.2%) are named
against both kinds of control, where the bar is 1,721 (8.0%).** Track 2B misses its lead gate, as it did at the trial,
and is reported only.

The verdict is [`L59_verdict.json`](L59_verdict.json), the named neurons are in [`L59_named.json`](L59_named.json), and
the read's own output is [`L59_read.log`](L59_read.log).

## What was read

- **The neurons and 2,048 isotropic controls (seed 7):** the volunteer's accepted run, `L59-match_things.jsonl`
  (anon cee4f84c, kit 8, the home card's bits, spot-checked bit for bit; bundle sha256 `c9050d8c…`).
- **2,048 columns controls (seed 23), written alone on the home 5090** by `prereg/write_cols.sh` from a clean worktree
  at `census-kit-8`: 98,316 answers, 19:20:55Z to 22:30:51Z. `L59-match_things-whole-cols.jsonl` has sha256
  `ebf36c1d…`, and its meta has sha256 `7dde3b74…`.
- **The join:** `census.join_controls` accepted the two runs: the same settings and weights, and 12 of 12 unpushed
  answers equal. That gives 1,130,508 joined rows.
- **The read:** `prereg/read.sh` ran once, 22:31:13Z to 22:41:04Z (588 s), from main at f99b577 with a clean tree,
  `PYTHONHASHSEED=0`, and both hash lists checked. The verdict records the same hashes.

The raw runs stay outside git, in `atlas_data/census/trials/u2_whole/` (the columns run and the joined run, 5.9 GB).

## Track 2A: the track that decides layer 59

| Gate | What it asks | Whole layer | Bar | Trial (1,022) |
|---|---|---:|---:|---:|
| G-Yield | named against both kinds, among covered neurons (N3) | **2,633 (12.2%)** | 1,721 (8.0%) | 112 (11.0%) |
| | bootstrap 10th percentile, against columns | 2,821 | 1,053 | 107 |
| | bootstrap 10th percentile, against isotropic | 6,501 | 1,053 | 270 |
| | share covered (inside controls' 6-covariate range), vs columns / isotropic | 0.737 / 0.890 | 0.50 | 0.706 / 0.887 |
| G-CrossPool | controls of one kind named against the other | 0 / 0 | ≤ 2% | 0 / 0 |
| G-C4 | named on the eight training questions, against columns | 3,919 | 842 | 328 |
| | share significant there / AUC against paired controls | 0.971 / 0.979 | 0.80 / 0.85 | 0.942 / 0.962 |
| G-Sanity | baselines equal, runs whole, split check (false names) | yes, yes, 0 and 0 | ≤ 1 | yes |

All four gates pass. With the trial's two count bars left as counts (50 and 40), the four gates also pass; RULES lists
this among the figures that are reported and decide nothing.

**The neurons the trial read, and the rest.** 118 of the trial's 1,022 neurons are named here; at the trial, against
its own controls, it named 112. Of the rest of the layer, 2,515 of 20,482 are named (12.3%), so the result does not
rest on the trial's neurons. All 20 of the trial's top 20 named neurons (the only part of its list it kept) are named
again.

## Track 2B: reported only for layer 59

| Gate | Whole layer | Bar | Trial |
|---|---:|---:|---:|
| G-WW-Lead: shuffled words against columns | **0.410** | 0.47 to 0.53 | 0.417 |
| G-WW-Lead: AUC against columns / isotropic | 0.781 / 0.656 | ≥ 0.60 | 0.776 / 0.647 |
| G-WW-Lead: halves' rank agreement | 0.952 | ≥ 0.50 | 0.958 |
| G-WW-Yield: named against both | 9,134 (42.5%) | 2,151 (10.0%) | 432 (42.3%) |
| G-WW-Yield: cross-pool, each way | 0 / 0 | ≤ 2% | 0 / 0 |

G-WW-Lead misses on the same figure as at the trial, so Track 2B fails. Each dose alone names 9,056 (lower) and 9,065
(upper). The shuffled words' AUC against the isotropic controls, reported only, is 0.182.

## What this shows, and what it does not

- **It shows** that layer 59, taken whole on a volunteer's card, reads on Track 2A as its 1,022-neuron trial did: about
  the same share named (12.2% against 11.0%), against 4,096 controls no reading had used, at a false-discovery rate of
  0.05 estimated from 2,048 controls of each kind.
- **It does not** make any one neuron's words true. A named neuron's words beat both control pools by the rule; they
  are not checked by hand.
- **Track 2B does not hold at layer 59,** at the trial or here. The note on the trial, that at 59 the controls begin to
  write their own lens words, still applies: the columns controls' own-word mass is 0.0055 here (0.0040 at the trial).

## For the reviewer

These figures decide nothing, but are worth a look:

- **The whole population sits slightly below the columns controls.** On the decision score, the AUC of all neurons
  against the columns controls is 0.452 (0.522 at the trial). Among the covered neurons that the gate counts (N3:
  inside the controls' six-covariate range) it is
  0.487 (0.430 at the trial). So the named neurons are a tail above the controls, not a shift of the whole layer. That
  was true at the trial for the gated set, and here it is true for all neurons as well. Against isotropic controls the
  AUC is 0.574 (0.545 at the trial). I have not found why the all-neuron figure moved. The columns controls were dosed
  as the trial's were: the same ceilings, and a read-gain ratio to the neurons of 0.999 (0.995 at the trial). The
  candidates are the new control draw (seed 23, 2,048 controls, against the trial's seed 21, 1,024) and the layer
  against its sample.
- **The shuffled-words AUC against isotropic controls is 0.182.** This is far from 0.5. The trial never computed it, so
  there is nothing to compare it with, and it gates nothing.

## The board

Layer 59's row in `volunteers/board.json`, `BOARD.md` and `board.png` now says it was read whole and
passed its trial's one track. The board is **not** published to issue #1: that waits for this to be merged. The
registration leaves what the board says to the owner.

## What comes next

- **55** has been accepted but cannot be read: it was run on its own card class (RTX PRO 6000), so home-written
  columns controls will not join it. It needs 2,048 columns controls written on its own card by the `census_run.py`
  command in `write_cols.sh`; the script itself refuses a layer whose bits are not home. Asking the volunteer is the
  owner's post.
- **56** is running on the same card class as 55, so it needs the same.
- **57** is open.
- **58** is reserved, and will be read on 2B.
