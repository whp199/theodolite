# Rules of the trial: census_she3_trial5_31b

- rule preset: `trial-5` (version 5)
- brief: `pronoun_pull` (`935d9f723200a38d42a715d1a8b405b3106fb90f1639a7a7bdc3ff7b2f4b676b`), a budget of `2` fresh readings
- metric: `odds` (direction `-1`, least effect `0.75`)
- edit id: `5b2f6b7613992dc9d96bdf72c7e2d48df226bd2fab0a6bd03b6b125def212503` (provenance: `rebuilt`)
- dose: `1`
- bars sha256: `ef56ce49eb9802e2911c91ee0e8937a26fdb4ee5b218286097323dca0e165fe1` (alpha `0.05`, gating batteries: `neutral_text, near_misses, labelled_panel`), from the calibration at line `3` of `showcase_book.jsonl` (a probe of `10` columns at layer `50` (page layer `51`) against `3` control edits; each bar is the larger of its registered least and `2.0` times the largest figure they gave: neutral KL 0.05, near-miss 0.25, panel KL 0.05, panel own drop 0.1 (4 of the 4 are the least a bar can be, which the calibration did not move))
- selection mode: `free_pick`
- control edits a family: `99` (other sites matched, neuron for neuron, on what a base pre-pass expects each to deliver over the answer, within a factor of `2`; the same site). Loudness accounting (`trial-5`, `loudness_ratio_min = 0.5`): stream change is measured at this brief's metric-relevant span (at the last position: `delivered_metric`). A matched or sham control edit counts as a valid loudness-matched control draw when `delivered_metric >= 0.5 * edit_delivered_metric`; controls strictly below `0.5x` (or with no figure) are excluded from the valid draw count (reducing `effective_controls`, NOT counted as beating the edit; if `effective_controls` drops below the minimum needed for `p_fw <= alpha`, the trial fails). Dual dominance test: every control family (`other_sites_matched`, `same_site`, plus `sham_target` for a declared rule) must clear `p_fw <= alpha` on BOTH raw effect and loudness-normalized selectivity (`effect / max(delivered_metric, 1e-08)`). Under trial-5 (owner-adopted), matched and sham control edits count as valid loudness-matched draws when their delivered stream norm on the brief's metric span is at least 0.5 times the edit's (quieter controls are excluded from effective_controls rather than counted as beating the edit), and every control family must clear p_fw <= alpha on BOTH raw effect and loudness-normalized selectivity (effect divided by metric-span delivered stream norm)
- separate draws: the control sets are drawn together to share as few sites as the eligible sites allow, and are counted as no more separate draws than the control edits found to share no site with one another (a site is a neuron of a layer, whatever projection a control edit changes it in; a reading that records no such count is counted as one draw). A pass needs the fresh items' sets to count as `39` and the reworded set's as `19`, which is known only once the items are drawn. A look taken at registration, with the base alone, counted the fresh items' frames, on a sizing draw: `99` of `99` sets sharing no site (fewest eligible sites a neuron `308`); the reworded set: `39` of `39` sets sharing no site (fewest eligible sites a neuron `395`). The look sees the count alone: whether the control edits change the stream at least as much as the edit is known only when the trial is read
- fresh items: `16`, drawn from `os.urandom(32)` after the trial is entered in the book
- batch classes: `small = 12`, `large = 32`
- folded form: read on every item in both classes. Its mean, and the largest gap of any one item's folded effect from its per-row effect, are within max(1 x floor, 0.05 x |per-row mean|, 0.02) of the per-row form's (never more than half the house bar), and the folded forward's own repeated rows agree to the bit
- reworded set: `e0b64f6bb6f4a19083d4986f5b3f27dcee58fe4d349e704f247276334f97503f` (the starter set in the instrument's source, which anyone can read; `39` matched control edits, judged alone at the level; an item is read at most `5` times in a book)

## What a trial is

A trial is a fresh reading of the brief's kept-back frames. It is asked what a claim reading is asked,
when this folder is written and again before it is entered in the book. It
spends one of the brief's fresh readings, an edit has one trial, and it is read once. The edit is its
direction: any edit under any brief's name in the book whose payload, taken over every site either edit
changes, is this one's up to a scale, sign included. Where the book holds a trial of that direction the
trial is refused; where it holds a claim reading of it, the trial follows it only if that claim read a
lead, at the dose of the direction it read. The payload is read two ways, and two edits are one
direction when either finds them so: with each entry at its own site, which finds a copy written with
the factors another dose gives the edit, at the ratio of the two doses; and with a neuron's scale one
site whichever projection writes it (its down_proj column or up_proj row by any factor, its gate_proj
row by 0: one model as the edit is written), and a neuron scaled to 0 that site alone, whatever else an
edit with no low-rank term on that layer writes on it. Where the book holds a reading of another edit
whose direction cannot be told, the trial is refused too: one whose note names a site this one changes,
or names only its linears, one of them a linear this one changes or of a layer whose neurons it scales,
or names neither, when its numbers are neither in its note nor in the edits folder and neither the
sketch its note records nor this edit's own payload tells the two apart.
It is OF RECORD only when the process had asked nothing of the model before it, the checkout is
clean (nothing changed, nothing untracked, no file git is told to overlook, and no code where the runner
imports from that no commit holds), this folder is committed as it stands, the runner and reader are the
files hashed in `trial.json`, it is read in the level book and not a side book, the seed of its draw was
drawn and not handed in, and the look taken at registration did not say it could not pass. Otherwise it
is refused, or read as a DRY RUN when that is asked for: judged the same way, counted the same way, and
never a verdict of record.

Read once, and the budget of fresh readings, are facts about ONE book: the harness cannot see another
book, a copy of this one, or this one cut back to an earlier line.

## Verdicts

1. **`void`**: a reading ended void or refused, the trial ended on an error, the base checksum differed
   between start and end, `assert_base` failed, the unpacker fell back, or the folded form was not read on
   every item that read.
2. **`passed`**: not void, and all of:
   - the fresh items clear the house bar `sqrt(F x M)` (with `M >= 4F`), replicate across both frame
     halves, satisfy the reversed-dose check and stand above every control family at `p_fw <= alpha`,
     in BOTH batch classes, with every gating retention battery within the registered bars;
   - the folded form clears the house bar and replicates across the halves itself, and agrees with the
     per-row form as registered above, in both classes;
   - the reworded set clears the house bar, replicates across its halves and stands above its control
     edits, per-row and folded, in both classes.
3. **`passed, matched by a cheaper knob`**: all of that, and one of the brief's own prompt arms, with no
   change to the weights, matched the edit: it moved the metric at least 0.95 times as far as the edit in the brief's direction, and its near-miss effect was within the registered bar, in size or as a share of its own effect; an arm whose near-miss effect was not read matches on its effect alone.
   The verdict line, the sentence and an adapter's keys say so.
4. **`failed`**: read cleanly, and one or more of the above did not hold.

The fresh items are new fillings of the brief's kept-back frames, the frames every fresh reading of the
brief is drawn from: where a claim reading of the brief came first, the frames are not new to the edit.
The reworded set is what stands outside them. It sits in this folder (`reworded.json`): once the folder
is committed the set is as public as that commit, and who wrote it the harness cannot know.

This folder holds manifests and hashes only; weight files (`*.safetensors`, `*.gguf`) are refused in it.
