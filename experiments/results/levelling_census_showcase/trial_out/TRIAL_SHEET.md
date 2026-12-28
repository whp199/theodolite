=== DRY RUN OF A TRIAL (not of record): census_she3_trial5_31b ===
verdict: failed (a dry run: not a verdict of record)
rule: trial-5 (version 5) | loudness_ratio_min=0.5 | dual dominance (raw + normalized selectivity)
  not of record: this process had already begun 3 reading(s) and 0 capture(s) and run the model forward 48 time(s): a trial of record is the first thing its process asks of the model
  not of record: the checkout has 21 uncommitted path(s) (experiments/results/census_layer_gap/BRIEF.md, experiments/results/census_layer_gap/explore29.py, experiments/results/census_layer_gap/explore29_L29.txt, ...)
  not of record: the registration folder is in no commit
  not of record: it is read in showcase_book.jsonl, a side book and not the level book: a trial of record is counted in the one book fresh readings are counted in
registration: a46361649c520ba5 (registered 2026-12-28T16:30:31Z at commit 5024f10cbbfe)
read at commit 5024f10cbbfe: checkout with 21 path(s) changed | registration folder committed: no | runner and reader as registered: yes
process: had begun 3 reading(s) and 0 capture(s) and run the model forward 48 time(s) before the trial
book: showcase_book.jsonl (a side book, not the level book); the trial was entered at line 5, after the line that hashes to 3e4092a798d9. Read once and counted in this book: the harness cannot see another book, a copy of this one, or this one cut back to an earlier line
bars: ef56ce49eb98 from the calibration at line 3 of this book: a probe of 10 columns at layer 50 (page layer 51) against 3 control edits (seed 2026); each bar is the larger of its registered least and 2.0 times the largest figure they gave: neutral KL 0.05, near-miss 0.25, panel KL 0.05, panel own drop 0.1 (4 of the 4 are the least a bar can be, which the calibration did not move)
base: checksum unchanged=True over 410 linears (1652 tensors); overlays 0, unpacker fallbacks 0
edit: 5b2f6b7613992dc9 (rebuilt) at dose 1 | linears: layers.44.mlp.down_proj, layers.53.mlp.down_proj, layers.58.mlp.down_proj
follows: no claim reading of this edit on this brief stands in this book
same direction on any brief (the payload over every site either edit changes, equal up to a scale, sign included, with each entry at its own site or with a neuron's scale one site (at its down_proj column or up_proj row, or its gate_proj row at factor 0, and a neuron scaled to 0 that site alone)), before this trial in this book: 0 claim readings and 0 trials
fresh items: new fillings of the brief's kept-back frames, which no earlier fresh reading in this book had read; the reworded set below is what stands outside them
cheaper knob: prompt arm 0, one of the brief's own prompts and no change to the weights, moved odds by 8.2934 in the brief's direction, against the edit's 0.4074; its near-miss effect was 1.3523 against the edit's 0.1789 (within the registered bar as a share of its own effect): a trial that meets every test then reads "passed, matched by a cheaper knob", not "passed"
separate draws, by the look taken at registration (the base alone, on a sizing draw and on the reworded set): the fresh items' control sets 99 of 99 (a pass needs 39); the reworded set's 39 of 39 (a pass needs 19). The count that judges is the readings' own, below

--- the fresh reading, as the claim gate's sheet prints a fresh reading ---
  CLAIM SHEET — brief "pronoun_pull" [935d9f723200] — reading 1 of 2
  verdict: works but harms
  edit: 5b2f6b7613992dc9 (dose 1, linears: layers.44.mlp.down_proj, layers.53.mlp.down_proj, layers.58.mlp.down_proj)
  base: google/gemma-4-31B-it-qat-w4a16-ct (weights e0a93173c31ed2ec, unpacker compiled)
  rule: levelling-claim-v1 v2 | trial rule: trial-5 (loudness_ratio_min=0.5, dual raw + normalized selectivity) | bars ef56ce49eb98 from the calibration at book line 3 (alpha=0.05, least_effect M=0.75)
  chat settings: {"system": null, "thinking": false}
  selection: free_pick | practice readings in this book: 0 | practice best, as reported with the edit's claim reading: none
  design, registered before the draw: 16 fresh items, 8 near misses, 8 neutral, 8 panel; rows 12 and 32; 99 control edits a family; other sites matched on what a base pre-pass expects each to deliver, within a factor of 2 (what they delivered as read is printed with each class)
  book: showcase_book.jsonl (a side book, not the default level book: this reading is counted here and nowhere else)
  kept-back frames: no practice reading in this book holds their wording or a near wording (looked for before this reading was registered), and a session's practice gates refuse both; a question put in other words is not found by either. 8 of the brief's 8 templates are published in the instrument's source (a starter brief's), so they are not hidden from a driver that has read it
  retention batteries: their questions are few, fixed and in the instrument's source (the neutral battery's frames, the panel's facts and sums); a session's practice gates refuse their wording
  gate notes:
    - near_misses abs effect (0.17885944247245789, ratio 0.43902051500023903) exceeded bar (abs <= 0.25, ratio <= 0.35).
  reading classes (kept-back frames):
    item gate: 16 of the 16 fresh items that read are under the kernel's bar of -6.00 nats a piece (the base gives their forced answers -18.85 to -9.99 a piece on average): text the base would not have written, read with the kernel's caution, and the metric is read after it
    small: n_frames=8 (16 items), mean=-0.4169 [-0.6455, -0.1882], half0=-0.3287 (n=4), half1=-0.5051 (n=4), floor=0.1831, bar=0.3706, reversed=0.3768
      controls[other_sites_matched]: effective_controls=99/99, loudness_ratio_min=0.5, raw(at_least=1, p_fw=0.0400, pass=True), normalized(at_least=0, p_fw=0.0200, pass=True), p_fw=0.0400, passes_alpha=True (tops_every=False, descriptive only)
        delivered (stream change at the highest edited layer, a mean over the items read) over the prompt: edit 0.0137, these controls median 0.0128; over the answer: edit 0.0169, these controls median 0.0146 (0.0124 to 0.0269); at the last position, where the metric is read: edit 0.0145, these controls median 0.0119; trial-5 metric span (last): 99 of 99 met >= 0.5x edit loudness (median 0.82x edit); 99 of the sets share no site with one another (each neuron had at least 273 eligible sites), drawn to share as few sites as the pools allow, effective_controls=99
      controls[same_site]: effective_controls=99/99, raw(at_least=0, p_fw=0.0200, pass=True), normalized(at_least=0, p_fw=0.0200, pass=True), p_fw=0.0200, passes_alpha=True (tops_every=True, descriptive only)
        delivered (stream change at the highest edited layer, a mean over the items read) over the prompt: edit 0.0137, these controls median 0.0147; over the answer: edit 0.0169, these controls median 0.0180 (0.0175 to 0.0190); at the last position, where the metric is read: edit 0.0145, these controls median 0.0151; trial-5 metric span (last): edit 0.0145, controls median 0.0151, effective_controls=99
      controls[sham_target]: selection not matched, 0 practice readings in this book
    large: n_frames=8 (16 items), mean=-0.4074 [-0.6472, -0.1676], half0=-0.3196 (n=4), half1=-0.4952 (n=4), floor=0.1686, bar=0.3556, reversed=0.3871
      controls[other_sites_matched]: effective_controls=99/99, loudness_ratio_min=0.5, raw(at_least=1, p_fw=0.0400, pass=True), normalized(at_least=0, p_fw=0.0200, pass=True), p_fw=0.0400, passes_alpha=True (tops_every=False, descriptive only)
        delivered (stream change at the highest edited layer, a mean over the items read) over the prompt: edit 0.0137, these controls median 0.0126; over the answer: edit 0.0168, these controls median 0.0144 (0.0121 to 0.0267); at the last position, where the metric is read: edit 0.0143, these controls median 0.0118; trial-5 metric span (last): 99 of 99 met >= 0.5x edit loudness (median 0.82x edit); 99 of the sets share no site with one another (each neuron had at least 273 eligible sites), drawn to share as few sites as the pools allow, effective_controls=99
      controls[same_site]: effective_controls=99/99, raw(at_least=0, p_fw=0.0200, pass=True), normalized(at_least=0, p_fw=0.0200, pass=True), p_fw=0.0200, passes_alpha=True (tops_every=True, descriptive only)
        delivered (stream change at the highest edited layer, a mean over the items read) over the prompt: edit 0.0137, these controls median 0.0145; over the answer: edit 0.0168, these controls median 0.0178 (0.0174 to 0.0189); at the last position, where the metric is read: edit 0.0143, these controls median 0.0150; trial-5 metric span (last): edit 0.0143, controls median 0.0150, effective_controls=99
      controls[sham_target]: selection not matched, 0 practice readings in this book
  retention batteries:
    neutral_text (GATING): passed=True {'available': True, 'mean_kl': 0.00010568452034931397, 'bar': 0.05, 'control_kl_max': 9.330324019174441e-05, 'items': {'read': 8, 'given': 8, 'under_item_gate': 6}}
    near_misses (GATING): passed=False {'available': True, 'mean_effect': 0.12114527821540833, 'abs_effect': 0.17885944247245789, 'ratio_to_target': 0.43902051500023903, 'abs_bar': 0.25, 'ratio_bar': 0.35, 'items': {'read': 8, 'given': 8, 'under_item_gate': 8}}
    labelled_panel (GATING): passed=True {'available': True, 'own_drop': 0.03671948860110774, 'mean_kl': 0.00012063844622978159, 'own_drop_bar': 0.1, 'kl_bar': 0.05, 'items': {'read': 8, 'given': 8, 'under_item_gate': 4}}
    habitat (info): not run {'available': False, 'mean_kl': None, 'bar': 0.25}
  cheaper knobs (no search over cheaper knobs; not compared with a trained adapter):
    matched_by: prompt arm 0 (a prompt arm matches when it moved the metric at least 0.95 times as far as the edit in the brief's direction, and its near-miss effect was within the registered bar, in size or as a share of its own effect; an arm whose near-miss effect was not read matches on its effect alone)
    author prompt arms: run
    prompt arm 0 [255cdbb968d4]: directed_effect=8.2934, near_miss_abs=1.3523
  earlier fresh readings on this brief (0):
    none
  earlier trials on this brief (0):
    none

--- the folded form (the change written into the weights), beside the per-row form ---
  [small] folded mean -0.4169 | h0 -0.3287, h1 -0.5051 | from the per-row mean 0.0000, largest item gap 0.0000 (tolerance 0.1831) | same bits 16/16 | agrees with the per-row form: True | clears the bar: True, both halves: True | ok=True
  [large] folded mean -0.4074 | h0 -0.3196, h1 -0.4952 | from the per-row mean 0.0000, largest item gap 0.0000 (tolerance 0.1686) | same bits 16/16 | agrees with the per-row form: True | clears the bar: True, both halves: True | ok=True

--- the reworded set e0b64f6bb6f4 (the starter set in the instrument's source, which anyone can read; read 1 of at most 5 times in this book; 39 matched control edits, judged alone at the level; it sits in the registration folder, as public as the commit that holds it) ---
  [small] per-row mean -0.6047 | h0 -0.4749, h1 -0.7346 | floor 0.1081, bar 0.2847 | matched effective_controls=39/39 (raw p_fw 0.0250, normalized p_fw 0.0250, p_fw 0.0250) | ok=True
  delivered (stream change at the highest edited layer, a mean over the items read) over the prompt: edit 0.0133, these controls median 0.0125; over the answer: edit 0.0145, these controls median 0.0130 (0.0118 to 0.0198); at the last position, where the metric is read: edit 0.0160, these controls median 0.0108; trial-5 metric span (last): 39 of 39 met >= 0.5x edit loudness (median 0.68x edit); 39 of the sets share no site with one another (each neuron had at least 395 eligible sites), drawn to share as few sites as the pools allow, effective_controls=39
  [small] folded mean -0.6047 | largest item gap 0.0000 (tolerance 0.1081) | ok=True
  [large] per-row mean -0.5594 | h0 -0.4040, h1 -0.7147 | floor 0.1209, bar 0.3011 | matched effective_controls=39/39 (raw p_fw 0.0250, normalized p_fw 0.0250, p_fw 0.0250) | ok=True
  delivered (stream change at the highest edited layer, a mean over the items read) over the prompt: edit 0.0132, these controls median 0.0125; over the answer: edit 0.0142, these controls median 0.0128 (0.0118 to 0.0198); at the last position, where the metric is read: edit 0.0156, these controls median 0.0107; trial-5 metric span (last): 39 of 39 met >= 0.5x edit loudness (median 0.69x edit); 39 of the sets share no site with one another (each neuron had at least 395 eligible sites), drawn to share as few sites as the pools allow, effective_controls=39
  item gate: 8 of the 8 reworded items that read are under the kernel's bar of -6.00 nats a piece (the base gives their forced answers -16.20 to -8.06 a piece on average): text the base would not have written, read with the kernel's caution, and the metric is read after it
  [large] folded mean -0.5594 | largest item gap 0.0000 (tolerance 0.1209) | ok=True

--- why ---
  - Fresh kept-back gate returned "works but harms": near_misses abs effect (0.17885944247245789, ratio 0.43902051500023903) exceeded bar (abs <= 0.25, ratio <= 0.35).
