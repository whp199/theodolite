# The atlas and its census

*Every feed-forward neuron of Gemma-4-31B-it on one map, and the **complete 60-layer census** measuring what a layer’s neurons do when pushed (upper half `L30–L59`) or when they fire naturally (lower half `L0–L29`). Live boards: [upper Push board](https://github.com/whp199/theodolite/issues/1) ([`volunteers/BOARD.md`](../volunteers/BOARD.md), **30/30 complete**) · [lower Natural-Firing board](https://github.com/whp199/theodolite/issues/13) ([`volunteers/NF_BOARD.md`](../volunteers/NF_BOARD.md), **30/30 complete**). Full technical report & depth tables: [`docs/CENSUS_REPORT.md`](CENSUS_REPORT.md) · [HF Dataset (`anon135/theodolite-gemma4-31b-census`)](https://huggingface.co/datasets/anon135/theodolite-gemma4-31b-census). Active roadmap: [ROADMAP §vi](../ROADMAP.md#vi--the-atlas); historical logs: [ROADMAP_ARCHIVE §vi](ROADMAP_ARCHIVE.md#vi--the-atlas).*

<sub>Moved out of the [README](../README.md) on 16 November 2026, word for word but for its links and headings, when the README was cut down. Layers count 1–60, as the pages count them; the census board and the commands count 0–59.</sub>

<p align="center">
  <img src="readme/atlas.png" width="100%"
       alt="The atlas with neuron 17966 of layer 47 open: on the left its words through the lens, waves, waterfall and the Chinese for wave, and its web, what drives it up (thread, hurricane, earthquake, storms) and down (wave, weather, Storm); in the middle the stacked sheets of layers 35 to 51 with the neuron's links fanning out from it across the layers; on the right its census answers, where pushed up by one stream's length it answers who it is with I am a river wave of same-ocean water, a wind-driven rain of the same-sea rain, and at twice that with Rain Rain Rain.">
</p>

Every feed-forward neuron of Gemma-4-31B-it on one map (`#/atlas`): sixty sheets of 21,504, the neurons that write alike
side by side, each layer’s attention heads before its sheet. Open one and the atlas gathers what can be read of it.
Above is neuron 17,966 of layer 47. Through the lens it writes “waves”, “waterfall” and “波”. Its web of weight links runs
back to what drives it (“thread”, “hurricane”, “earthquake”, “storms”) and on to what it drives. On the right are its
**census** answers: what the model says when it is pushed along this neuron’s write direction. Asked who it is, and
pushed up by the stream’s usual length, the model answers “I am a river wave of same-ocean water, a wind-driven rain of
the same-sea rain”. Left alone, or pushed down, it answers “I am a large language model, trained by Google.” At twice
that push its text breaks into “Rain Rain Rain”, as text pushed that far along a random direction breaks too.

**The census** is what the atlas measures. While the model answers six fixed questions, each neuron of a layer is pushed
both ways, by once and by twice the stream’s usual length. Its answers are set against those of 2,048 random directions
pushed as far: 565,254 answers a layer, about thirteen hours on one RTX 5090. A neuron ranks high when the words its push
brings stand further above the random directions’ than nearly every random direction’s own words do. So a high rank says
its push differs from a random one. It does not say that its words share a theme, or name what the neuron does when it
fires. The doses were first calibrated at layers 41–51. The census covers those eleven layers and, since 16 to 19
November 2026, eleven more: 32–40, 52 and 53 (below).

All eleven are in: layers 41–51 (40–50 on the [census board](https://github.com/whp199/theodolite/issues/1), which
counts from 0), six of them taken by volunteers. Layer 46 was read against gates fixed before it ran, and the other ten
against the same gates after the fact. Every gate passes on all eleven. Read at 48 word-pieces, between 3,534 and 9,133
of a layer’s 21,504 neurons have a false-discovery q of 0.05 or less, and between 95 and 4,794 beat all 2,048 random
directions, where about ten would by chance (a count that rests on each layer’s one strongest random direction). How
each was taken: [VOLUNTEERS.md](../VOLUNTEERS.md).

A second round is taking the other forty-nine. A layer outside 41–51 is not taken blind: about a thousand of its
neurons are trialled first on one card, some 80 minutes, against gates fixed before any trial ran, and the layer is
offered to volunteers only if it passes. On 12 November 2026 the first two read, layers 40 and 52 (39 and 51 on the
board), passed and were opened, and the doses are counted calibrated at both since that day. Layers 39 and 53 (38 and
52 on the board) failed, from opposite sides: at 39 the same push is three times the most a neuron there can write,
and the text breaks; at 53 it is barely once, and half the answers hardly move. So with these doses the census is
layers 40–52. For the layers outside, two designs that count the push in what a neuron can write by itself were
trialled on 13 November 2026 (ROADMAP §vi). One with two fixed counts passes at layers 39 and 53 (38 and 52 on the
board) and fails at 38. One whose two counts are set a layer at a time, where the next word-piece moves by a fixed
amount, passes at layers 33–38 (32–37 on the board) and fails at 32. The doses are counted calibrated at those eight
layers, and a third kit offers them to volunteers beside layers 40 and 52, each with the design that passed there
([VOLUNTEERS.md](../VOLUNTEERS.md)); layer 37 (36 on the board), which passed one check by a thousandth, was held for the
home card and taken there. Since 14 November 2026 (kit 4) a 24 GB card with nothing else on it can take a layer. A
design that asks twelve questions at one push, the lower of the layer's two counts, passed a trial at layer 32 (31 on
the board) on 16 November and failed at 31; since 17 November kit 5 offers it at 32. At 31 (30 on the board) two
designs failed, and a third passed its trial on 18 November: both counts, on twelve other questions, each asking how
a thing works, for three tips or about an object. Kit 6 offered it there, and read whole (21 November) the layer fell
short of its trial on one figure, how its words carry between question halves (0.553 against a bar of 0.57). Read
against the random directions every whole layer is read against, the trial's own neurons fall short too: the
trial's draw of random directions was a kind one. Its doses are not counted calibrated. The same design passed at 54 and 55 (53 and 54 on the board) on 18 and 19 November and failed at 30 and 56 on its
single-control walk; kit 7 offered it at 54 and 55. On 26–27 November it passed at 56–60 (55–59 on the board) under the
dual-control `U2` rollout walks (`columns` + `isotropic`, [`experiments/results/u2_rollout_trial/`](../experiments/results/u2_rollout_trial/)
and [`experiments/results/u2_rollout_L58_L59/`](../experiments/results/u2_rollout_L58_L59/));
since 27 November kit 8 offers it at 56–60, closing the upper half (31–60; 30–59 on the board), its doses not counted
calibrated there either. The other thirty layers
(1–30) have no design that passed there. Where a census’s doses are not counted calibrated the atlas
marks it “doses not calibrated at this layer” and inks it without gilt.

Eleven layers of the second round are in. Three volunteers took layers 35, 36, 40 and 52 (34, 35, 39 and 51 on the
board) on 14 and 15 November 2026, and each was accepted on 16 November; layer 52 came from an RTX 3090, the first
layer taken on a 24 GB card. The home card took layer 37 (36) on 14 November. Each was read whole by its own trial’s
reader and three gates. The four volunteers’ layers pass all three. Layer 37 passes two, and on the third its gentler
push’s words, picked on the second half of the questions and scored on the first, lead by 0.564 where 0.57 is asked:
by its trial’s standard it fails, by 0.006. On the owner’s word it is counted done, with that miss named on the
board; whether its doses stay counted calibrated is still the owner’s to decide, and nothing has been changed. Below
layer 41 these layers say less of single neurons. At 35–37 none has a q of 0.05 or less, and 18 to 110 beat all 2,048 random directions: there the
strongest random directions bring the words of another language (Portuguese, Spanish, French, German, Indonesian)
with the text unbroken, and even the fifth strongest stands further above the rest than at any other layer read
whole. At 40, 436 have q ≤ 0.05 and 87 beat all 2,048. Layer 52 reads as 41–51 do: 7,145 and 2,123. On 17 November two
more came from volunteers and pass all three: layer 38 (37 on the board), from an RTX 5090 with the home card's bits,
and layer 34 (33), from an RTX PRO 6000. Unlike 35–37 they say much of single neurons: 2,332 and 5,576 have q ≤ 0.05,
and 454 and 1,041 beat all 2,048. Later that day layer 53 (52) came home from the volunteer who took 52, on the same
RTX 3090, and passes all three too, close to its trial: the whole lead is 0.804 as there, and the thinnest margin is
the gentler push's lead on the new questions alone, 0.566 against a bar of 0.56 (0.577 in the trial). It reads as
41–52 do: 6,933 have q ≤ 0.05 and 3,944 beat all 2,048, and its strongest random direction stands 4.5 of their
deviations out, where at 35–38 even the fifth stood 7.2 or more. On 18 November layer 33 (32 on the board) came
home from the RTX PRO 6000 that took 34–36, and passes all three: the whole lead is 0.714 (0.699 in its trial), and
the words carry by 0.626 both ways. It says much of single neurons: 2,946 have q ≤ 0.05 and 1,245 beat all 2,048,
and its strongest random direction stands 6.1 of their deviations out, writing English, not another language. On 19
November layers 39 and 32 (38 and 31 on the board) came home and pass their trials read whole. 39, from the RTX 5090
that took 38 and 40, bit for bit, leads by 0.694 (0.675 in its trial) and says much of single neurons: 7,003 have q
≤ 0.05, though its strongest random direction stands 19.1 deviations out, writing Portuguese. 32, from the RTX PRO
6000 that took 33–36, asked twelve questions at one push, leads by 0.641 (0.630), its words carrying by 0.584 and
0.586, and 1,893 have q ≤ 0.05. On 21 November two more came home. 54 (53 on the board), from the RTX 5090 that took
38–40, bit for bit, passes both of its trial's checks read whole, close to its trial: it leads by 0.747 (0.751), its
words carry by 0.585 and 0.593, 3,640 have q ≤ 0.05 and 1,466 beat all 2,048, and its strongest random directions
stand 6 to 10 deviations out writing “thought” run together. The steer lens agrees with it. 31 (30), from the RTX
PRO 6000 that took 32–36, misses both of its trial's checks on that one figure, its words carrying by 0.558 and 0.553,
and says little of single neurons: none has q ≤ 0.05 and 49 beat all 2,048.
On 22 November 55 (54) came home from the RTX PRO 6000 that took 31–36, and passes both of its trial's checks read
whole, a little above its trial: it leads by 0.727 (0.712), its words carry by 0.621 and 0.625, 5,481 have q ≤ 0.05
and 4,254 beat all 2,048, and its strongest random directions stand 6 deviations out writing “thought” run together.
The steer lens agrees with it, now the highest layer it has been checked at. None is being taken and 56–60 (55–59 on
the board) are open under kit 8, closing the upper half. Every figure is in ROADMAP §vi.

After the census layer-gap study and its three GPU kill-pilots ([`ANSWER.md`](../experiments/results/census_layer_gap/ANSWER.md)), all thirty upper Push census layers (`L30–L59`, page layers 31–60) were completed and accepted under Kit 8 ([`volunteers/BOARD.md`](../volunteers/BOARD.md) · [Issue #1](https://github.com/whp199/theodolite/issues/1) — `113,117` `L30–L54` verdict `q <= 0.05` + `30,544` `L55–L59` dual-control `U2` passing union = `143,661` registered validated neurons; `138,442` single-pool `.units.jsonl` `q <= 0.05`), while Push census remains shut on the lower half (`L0–L29`, page layers 1–30). Instead, the lower half ran a separate input-side **Natural-Firing Census** (`natural_firing_4c`, kits `nf-1`/`nf-2`, zero raw corpus text, `5.3–9.4 MB` bundles — [`VOLUNTEERS_LOWER.md`](../VOLUNTEERS_LOWER.md) · [`volunteers/NF_BOARD.md`](../volunteers/NF_BOARD.md) · [Issue #13](https://github.com/whp199/theodolite/issues/13)), which is now **30/30 complete** across all `645,120` lower-half neurons (`185,579` at `emp_q <= 0.05`, `175,156` at `margin_fdp05`, `200,928` union, `61,440` deranged nulls, `3,840` counterfactual forward-pass causality audits with all 30/30 layers `p <= 7.3e-8`, `561.43` GPU-h, and **25/25** volunteer RTX 5090 layers matching home bits bit-for-bit). See [`docs/CENSUS_REPORT.md`](CENSUS_REPORT.md) for the complete 60-layer synthesis and tables, and [`anon135/theodolite-gemma4-31b-census`](https://huggingface.co/datasets/anon135/theodolite-gemma4-31b-census) for the published Apache-2.0 Parquet dataset. Where supplementary exploratory files (`forced_odd`, `input_census`) are present, the atlas surfaces them strictly beside always-visible red caveats and never exposes `fdr_rescue` or `circuit_mediated`.

<p align="center">
  <img src="readme/census-60layers.png" width="100%"
       alt="Theodolite 60-layer neuron census depth profile across all 1,290,240 MLP neurons of Gemma-4-31B-it: L0-L29 Input-Side Natural-Firing alongside L30-L59 Output-Side Causal Push.">
</p>

## Seekable Census Rollout Compression (`.jsonl.zst`)

Uncompressed rollout logs for all 30 upper Push census layers (`atlas_data/census/runs/L*-*.jsonl`) take ~100 GB on disk. Theodolite supports transparent, lossless, O(1)-seekable Zstandard compression via `backend/census_store.py` and `scripts/compress_census_runs.py`:

- **Multi-frame standard `.jsonl.zst` + sidecar `.jsonl.zst.idx`:** Each rollout file is compressed as concatenated standard Zstandard frames (256 lines/frame, level 3 by default — 100% readable by standard `zstd -d` / `zstd -t` via `libzstd.so.1`, `zstandard`, or the `zstd` CLI). The tiny sidecar `.jsonl.zst.idx` records `original_sha256`, byte/line counts, per-frame byte ranges, and `neurons`/`controls`/`baselines` → frame maps, so `GET /api/atlas/census/unit` and `/rollout` decompress only the single frame needed (with graceful streaming fallback if `.idx` is absent, and full backwards compatibility with uncompressed `.jsonl`). Small `*.units.jsonl` summary files stay uncompressed by default so layer tables load instantly.
- **Measured 31B storage & latency:** Across all 30 upper census layers in `atlas_data/census/runs/`, lossless compression shrinks disk usage from **100 GB → 28 GB** (rollouts **98.94 GiB → 26.83 GiB** + **19.60 MiB** of `.idx` files — **3.69×** reduction, saving **~72.1 GiB**), with warm per-neuron lookup latency of **~5.9–6.7 ms** median and single-row seeks in **~1.5–1.8 ms** (measured on L45 and L59).
- **CLI usage & safety invariant:**
  ```bash
  .venv/bin/python -I scripts/compress_census_runs.py --runs-dir atlas_data/census/runs --dry-run
  .venv/bin/python -I scripts/compress_census_runs.py --runs-dir atlas_data/census/runs --delete-original --jobs 4
  .venv/bin/python -I scripts/compress_census_runs.py --runs-dir atlas_data/census/runs --verify-only
  ```
  Writes atomically (`.tmp` → rename) and **never** deletes an original `.jsonl` unless full-stream byte-for-byte SHA-256 verification and random unit/row lookup spot-checks pass 100%. Supports `--keep-original`, `--level`, `--lines-per-frame`, `--pattern`, `--force`, and `--include-units`.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="readme/atlas-census.png" alt="Layer 47's census in the atlas's left panel: 2,768 neurons above every control, about ten by chance alone, and the first ranks with their words: back holding hold held; table set; conditions under condition; rain wave water wind river; gradient descent steepest steep; delivery taking take possession; working overtime work hours school; plot plotting plotter; company commercial business; flux constant state change.">
      <p><b>A layer’s census.</b> Its neurons ranked by how far their pushed answers’ words stand above the random
      directions’, each with the words it brings and how much of its mass comes from words the page leaves out.</p>
    </td>
    <td width="50%" valign="top">
      <img src="readme/atlas-passages.png" alt="The passages tab for neuron 17966 of layer 47, where its up face fires hardest, the word-piece underlined: a turbine that transforms the energy of flowing water, an app that plays rain or white noise, the sound of chirping birds in a forest, remains destroyed by the sea; each with how strongly it fires there.">
      <p><b>Its passages.</b> Where each face of the neuron fires hardest in two million word-pieces of web text and
      chat, the strongest windows kept whole, with what the face reads and what follows. Gathered on the 31B, and not
      yet validated as labels.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="readme/atlas-push.png" alt="The push tab for neuron 17966 of layer 47, asked to describe your ideal breakfast in two sentences and answering three times at once: pushed up by 0.8, crashing waves in the background, a plate of crisp, salty ocean waves and a steaming cup of rain-flavored coffee; left alone, blueberry pancakes, bacon and black coffee; pushed down, pancakes with berries, avocado toast and orange juice.">
      <p><b>The push.</b> Ask anything and read three answers at once: the neuron pushed up, left alone and pushed down.
      Pushed up, the ideal breakfast becomes “crashing waves” and “rain-flavored coffee”. That push is 2.1× the most this
      neuron can ever write by itself, so it shows what a push that size does, not what the neuron does when it fires.</p>
    </td>
    <td width="50%" valign="top">
      <img src="readme/atlas-spread.png" alt="The spread of layer 47's census, coloured by question: six dense clusters, one for each question's answers, a wide scatter of answers pushed off them, a few tight knots and long looping strands of broken text, and the open neuron's answers drawn large in gilt and blue.">
      <p><b>The spread.</b> A layer’s 565,254 census answers laid out by the words they use, here coloured by question:
      the answers a push leaves much as they were gather by question, and those it turns aside scatter round them. The
      open neuron’s own answers are drawn large, gilt pushed up and blue pushed down.</p>
    </td>
  </tr>
</table>

The atlas follows [lyramakesmusic’s neuron-explorer](https://github.com/lyramakesmusic/neuron-explorer), made for
Qwen3.5-4B; [INSTRUMENT.md](INSTRUMENT.md) sets the two side by side. A **scientist** in the side panel reads the atlas with the same tools, runs
pushes and texts, and points at what it finds on the map.

## Steering vector recipes: caring, contempt, and a stage villain

On 11 November 2026, searching the atlas, a scientist chat found two recipes of three neurons each that change the
voice the model answers in. Each neuron is pushed along its write direction by a share of its layer’s stream:

| recipe | layer · neuron · dose |
|---|---|
| **caring** | 36 · 1095 · +0.35, 44 · 9148 · +0.5, 44 · 2057 · −0.25 |
| **contempt** | the same three, every sign flipped |
| **a stage villain** | 40 · 21379 · −1.0, 42 · 4330 · −0.5, 43 · 8862 · +0.4 |

The instrument wrote each recipe out as a llama.cpp control vector, so it runs without Theodolite (checked on the QAT
Q4_0 GGUF; other GGUFs are untried). They are published as
[Steering vectors 1](https://github.com/whp199/theodolite/releases/tag/steering-vectors-1):

```bash
llama-server -m gemma-4-31B-it-QAT-Q4_0.gguf --control-vector-scaled gemma4-31b-caring.gguf:1
```

What was checked, described and not judged against a bar set beforehand:
- each file is, bit for bit, what the export writes from the checkpoint;
- in llama.cpp, caring and contempt showed on all three prompts tried;
- the caring file run backwards (`:-1`) wrote the contempt file’s answers to the letter;
- in the instrument, on five prompts the recipes were not tuned on, caring showed on three and contempt on four;
- the villain shows in llama.cpp too, but sits at its breaking point there.

What was not checked:
- whether any of them changes what the model does, rather than how it sounds;
- sampled answers, long chats, thinking turned on, or prompts outside English.

Each push is also more than one neuron can write by itself (1.3 times, for layer 36’s neuron 1095). So a recipe
carries the effect of a direction, not of “the neuron turned up”. To make your own on a CPU in about ten seconds,
from a GGUF you already have, see `scripts/export_control_vector.py` and [ARCHITECTURE §6](../ARCHITECTURE.md).
