# Layers 55 to 59 read whole, as their dual-control trials were read: what is written, how it is read, what it decides

Fixed on 29 November 2026, before any columns control of a whole layer was written and before any U2 figure of a
whole layer was computed (`SHA256SUMS`, `CODE_SHA256SUMS`, `prereg_at`, `repo_commit` beside this file). The owner's
word was "Yes, register, run 59" (29 November), to the draft as it stood, with the decisions at the end as it
recommended them. Layers are counted from 0, as the board counts them: 55 here is page 56.

**Why.** Kit 8 opened layers 55 to 59 on trials that set each neuron against two kinds of random direction at once:
`columns` (a random mix of the layer's own write directions) and `isotropic` (the kit's control). Layers 55 and 59
came home and were accepted on 29 November. Every earlier layer was then read whole "the way its trial was read". For
these five that cannot be done yet:

- A kit 8 run holds every neuron and 2,048 **isotropic** controls. It holds no columns controls.
- `read_whole.sh` would read it with `things_read.py`, the single-control reader that layer 55 already failed under
  (the walk of 19 November). Its own comment says a confirmatory reading needs the paired columns run.
- The trial's reader (`scripts/u2_rollout_read.py`) expects 1,022 neurons written *with* the columns controls, and
  its second track builds tables of units by words that a whole layer does not fit in memory.

So this registers the missing pieces: the columns controls a whole layer is read against, the reader, and how each of
the trial's bars is carried to a whole layer.

## What exists, and what has been seen

- **Layer 55**: anon 22d92e2e, an RTX PRO 6000 Blackwell (a card class of its own), accepted 29 November 18:04Z.
- **Layer 59**: anon cee4f84c, an RTX 5090 (the home card's bits, spot-checked bit for bit), accepted 29 November 18:06Z.
- Both were ranked at acceptance (`census_intake.py accept`), as every layer is: each run's `.units.jsonl` and
  `.collapse.json` sit beside it, made from its neurons and its isotropic controls. Nobody has opened those rankings
  for this registration, and no U2 figure (a `T_dec`, a weight-word score, a gate) has been computed on either layer.
- Layers 56, 57 and 58 have not come home (56 running, 58 reserved, 57 open on 29 November).
- The reader below was run on the five **trials'** own files only, which were read on 26 and 27 November ("Checked
  before this was fixed").

## What is written: a layer's columns controls, alone

One run a layer, of controls alone, with the kit's own command at another kind and seed:

    census_run.py --layer <L> --design match_things --neurons none --random-controls 2048 \
        --control-kind columns --seed 23 --batch 64 --max-new 48 --unpacker compiled --no-rank

- **2,048 controls**, as many as the layer's isotropic controls: the two pools are the same size, as the trial's were
  (1,024 and 1,024), and each gives the same smallest p (1 in 2,049). 98,316 answers, about 2 h 45 min on the 5090.
- **Seed 23**, which no run has used. The trial's columns controls were seed 21: the same seed would draw the same
  1,024 directions the trial already read.
- **The kit's code**: a clean worktree at `census-kit-8` (`6384ba5`), the commit every kit 8 layer was written at.
- It is the pattern of layer 45's own-columns reading (30 October) and of the trials' isotropic runs: controls written
  alone and joined to the neurons by `census.join_controls`.

**Which card writes the controls.** `join_controls` refuses two runs whose twelve unpushed answers are not the same
bit for bit: "they were written another way, so their pushed answers do not compare". That rule is kept.

- **A layer the home card's bits wrote** (59; 58 if it comes home that way): the home card writes its columns
  controls (`write_cols.sh`).
- **A layer another card class wrote** (55; 56 when it comes): its columns controls must be written **on that card**.
  Layer 55's unpushed answers part from the home card's on three of the twelve questions (chair and vase from
  word-piece 27, money from 37, each at a near tie the kit's rules allow), so the join refuses the home card's
  controls for it. The pushed answers differ more widely than that: of the 3,840 spot-check answers the home card
  wrote again, 2,786 (72.6%) are the volunteer's word-piece for word-piece, about equally on every question (73.6% on
  those three, 72.2% on the other nine). Whether the other 27% move a reading's figures, or are noise that falls
  alike on neurons and controls, has not been measured. Until it is, the home card's columns are not set beside
  such a layer, and the layer is **not read** under this registration until its own card's columns exist. How they
  are got is the owner's decision (below).

## How a layer is read

`scripts/u2_whole_read.py`, once a layer, from a clean checkout, with Python's hash seed fixed (`read.sh`). It takes
the layer's run and its columns run, joins the neurons to the columns controls with `census.join_controls` (which
checks the settings, the weights, that both runs are whole, and the unpushed answers bit for bit) and ranks the
joined run for its collapse words, as the trial's reader did for its isotropic join. Then:

- **Track 2A** (the behavioural reading, `U2-T_dec`) is the trial's, function for function: `census_fdr.StreamedRun`,
  `eval_pair` and `out_of_sample_3way`, and the trial reader's `_build_subsets`, `_write_cross_pool_run` and
  `evaluate_track_2a`, with the same seeds (the layer's number against columns, plus 100 against isotropic), 50
  half-control splits and 200 bootstraps.
- **Track 2B** (the weight-word reading) is the trial's statistic, counted another way. Each unit's answers are scored
  on its own ten weight-lens words each way, fixed before reading (a neuron's from `lens.npz`, a control's read
  through the weights from its own direction), and the neurons a second time on another neuron's words (the trial's
  shuffle, the same draw). The trial's reader holds a table of every unit by every word; this one keeps only each
  unit's own ten. The per-word sums are float32 in the trial reader's order, and a unit's few words are then summed
  exactly.

**The bars.** A bar the trial set as a rate or a share is kept. A bar it set as a count of its 1,022 neurons is kept
as the same share of the neurons read, rounded up:

| gate | at the trial (1,022 neurons) | a whole layer (21,504) |
|---|---|---|
| 2A G-Yield: covered by both controls' ranges | at least 0.50 each | the same |
| 2A G-Yield: named against both (FDP at most 0.05, covered) | at least 82 (8.0%) | at least 1,721 (8.0%) |
| 2A G-Yield: the 10th percentile of 200 control bootstraps, each control | at least 50 (4.9%), none at zero | at least 1,053 (4.9%), none at zero |
| 2A G-CrossPool: one pool read as neurons against the other, each way | at most 0.02 named | the same |
| 2A G-C4: named on eight questions | at least 40 (3.9%) | at least 842 (3.9%) |
| 2A G-C4: of those, at p of 0.05 or under on the four unseen questions | at least 0.80 | the same |
| 2A G-C4: their lead over paired controls there | at least 0.85 | the same |
| 2A G-Sanity: unpushed answers the same, every answer there, half-control splits naming at most 1 | as written | the same (1,130,508 and 98,316 answers) |
| 2B G-WW-Lead: lead over each control, whole and each half | at least 0.60, six figures | the same |
| 2B G-WW-Lead: the shuffled words' lead over columns | 0.47 to 0.53 | the same |
| 2B G-WW-Lead: neurons' rank agreement between halves | at least 0.50 | the same |
| 2B G-WW-Yield: named against both (q at most 0.05) | at least 103 (10.0%) | at least 2,151 (10.0%) |
| 2B G-WW-Yield: one pool against the other, each way | at most 0.02 named | the same |

A layer whose run holds another number of neurons is read with the same shares of that number.

## What passes

A track passes when all its gates pass, as at the trial. **A whole layer passes when it passes a track its own trial
passed**; the other track is reported.

| layer | its trial passed | so its whole reading passes on |
|---|---|---|
| 55, 56, 57 | 2A and 2B | either |
| 58 | 2B (2A missed G-Yield, 42 named against 82) | 2B |
| 59 | 2A (2B missed G-WW-Lead: the shuffled words led columns by 0.417, outside 0.47 to 0.53) | 2A |

The trial's own rule was "either track". It is narrowed here because a track that failed at a layer's trial has not
been shown to work at that layer: at 59 the controls themselves begin to write their own lens words (the trial's
note), which is what broke 2B's null there, and a whole-layer pass on 2B alone would rest on that null.

**Reported, gating nothing:** each dose alone (2B); the shuffled words' lead over the isotropic controls; the gates
with the trial's two count bars left as counts (50 and 40); and how many of the named neurons are among the 1,022 the
trial read, beside the share named among the rest of the layer.

## What a pass shows, and does not

- **A pass** says the layer, taken whole on a volunteer's card, reads as its 1,022-neuron trial read on the home
  card: against controls no reading has used, and on the track that opened the layer.
- **It does not** make any single neuron's words true. A neuron is "named" at a false-discovery rate of 0.05 against
  each control pool, estimated from 2,048 controls.
- **A miss** is recorded as a miss. The layer's answers stay accepted (the intake judged the arithmetic, not the
  reading), and what the board and the pages say of it is the owner's word, as at layers 30 and 36.
- **Nothing here** opens or shuts a layer, changes `backend/census.py`, the kit or the board, or publishes anything.
  A layer is read once: the reader refuses a layer that has a verdict.

## Rough forecast

From the trials, as shares of 1,022 fresh neurons at each layer:

- **55**: 2A named 9.2% against a bar of 8.0%, a little over one sampling error of room; 2B named 17.3% against
  10.0%. Likely to pass on 2B, less surely on 2A. But 55 cannot be read until its own card's columns exist.
- **59**: one track only, 2A, 11.0% against 8.0%, about three sampling errors of room. Likely to pass, with
  the least to fall back on of the five.
- **56, 57, 58**: 2B at 30%, 37% and 47% against 10%. 57's 2A sat exactly on its bar (82 of 1,022).

A whole layer has 21 times the neurons and twice the controls, so its shares should sit near the trial's; nothing
measured says they must.

## Checked before this was fixed

`u2_whole_read.py --dry` reads any two runs without the hashes, into a folder of the caller's. Run on each trial's
own two files (the neurons with columns, the isotropic controls alone), it must give that trial's recorded verdict:
the same code path a whole layer takes, with the two kinds of control the other way round.

| trial | 2A named (trial, this reader) | 2A gates | 2B named (trial, this reader) | 2B gates | what differs |
|---|---|---|---|---|---|
| 55 | 94, 94 | the same four | 177, 177 | the same two | one reported count by 1 (66, 65) |
| 56 | 134, 134 | the same | 307, 307 | the same | 2A leads in the fourth decimal; 2B's lower dose alone names 277 for 280 (reported) |
| 57 | 82, 82 | the same | 382, 382 | the same | two half-control leads in the fourth decimal |
| 58 | 42, 42 (fails, as at the trial) | the same | 483, 483 | the same | fourth decimal; one reported count by 1 (419, 418) |
| 59 | 112, 112 | the same | 432, 432 (fails, as at the trial) | the same | fourth decimal (the largest 0.0009) |

Every gate, every pass and every count a gate reads is the trial's (run of 29 November, about 95 seconds a trial).
The small differences have two sources, neither this reader's own:

- **Track 2A: Python's hash order.** `census_fdr` numbers its words in the order Python's sets give them, and that
  order changes with each process's string hash seed. Reading one trial's files four times with four seeds moved
  leads by up to 0.0002 and one threshold in its fourth decimal; the named counts did not move (82 at 57 and 112 at
  59, each time). So the trials' recorded figures carry that much run-to-run noise. A whole layer is read with the
  seed fixed (`PYTHONHASHSEED=0`, set by `read.sh`; the reader refuses otherwise), and two such reads of one
  trial's files give the same verdict, figure for figure (trial 59, read twice on 29 November).
- **Track 2B: the order of a sum.** The trial's reader sums a unit's words inside a matrix product, whose order of
  adding is the linear-algebra library's; this reader adds them exactly. Units that tie can part differently.

Also checked, on the CPU and without any answer of 55 or 59:
- a whole layer's batch plan and a controls-alone plan write their unpushed answers in batches of the same shapes
  (64 and 61), which is what lets `join_controls` find them the same bit for bit;
- the trial reader's shuffle has a draw without a fixed point at 21,504 neurons (its second seed);
- `StreamedRun` loads a whole `match_things` layer (54, read on 22 November) in 73 seconds and 2 GB;
- the home card's controls-alone run at 59 from the trial (isotropic, 27 November) agrees with the volunteer's layer
  59 on every setting the join compares, on the weights, and on all twelve unpushed answers word-piece for
  word-piece, so a controls run written at home joins to that layer.

## What the owner decided

The draft put five decisions to the owner, each with a recommendation. "Yes, register, run 59" took them as
recommended:

1. **Layers another card wrote (55 now, 56 next)** are not read under this registration until their own card has
   written their columns controls: the volunteer runs the command above at `census-kit-8` (about two and a half
   hours on an RTX PRO 6000; the file is about 85 MB), and it is taken in by the join's bit-for-bit check against
   their own layer plus a home spot-check under their card class's bars. Asking is the owner's to do, and that intake
   step is not written. The other ways stay open, each needing an amendment or a registration of its own before it
   is used:
   - measure the cards against each other first: the home card writes some of the layer's own isotropic controls
     again (the same directions), the two copies are read against each other, and only if they stand as one pool are
     home-written columns used. That needs a rule for which card's unpushed answers a joined reading counts from;
   - leave such layers read against their isotropic controls alone, and say so on the board;
   - cut a kit 9 whose run writes both kinds of control, for layers not yet started.
2. **2,048 columns controls** a layer, not the trial's 1,024.
3. **The narrowed pass rule**: a track the layer's own trial passed, not the trial's "either track".
4. **The count bars as shares** (1,053 and 842 of 21,504), not the trial's counts (50 and 40).
5. **Layer 59 is written and read first**, alone, as the only layer that can be read today.

## What was fixed, and in what order

1. The reader and this folder's three files (this one, `read.sh`, `write_cols.sh`) were committed (`repo_commit`).
2. `CODE_SHA256SUMS` names the code a reading runs: the reader, the trial's reader `scripts/u2_rollout_read.py`,
   `backend/census_fdr.py`, `backend/census.py`, `backend/gap_stats.py` and `backend/label_gate.py`, at that commit.
   `SHA256SUMS` names this folder's files, `CODE_SHA256SUMS`, `prereg_at` and `repo_commit`.
3. Only then does `write_cols.sh` write a control: it checks `SHA256SUMS` first, and `read.sh` checks both lists.
