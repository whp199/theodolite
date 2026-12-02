# Natural-Firing Census (L0–L29): Which Layer Is Whose

Kit `nf-2` (`natural_firing_4c`, **Input-Side Natural-Firing: "when a neuron fires"** — separate from `L30–L59`'s Output-Side Push census in [BOARD.md](https://github.com/whp199/theodolite/blob/main/volunteers/BOARD.md)). Guide: [VOLUNTEERS_LOWER.md](https://github.com/whp199/theodolite/blob/main/VOLUNTEERS_LOWER.md). Post `CENSUS-NF ...` lines; bundles are `< 5 MB` compressed and contain **zero raw corpus text**. Layers count from 0 (page = layer + 1). Progress: **2/30 done**, **5 open**.

| Layer | Page | Regime | State | Who | Card | When | Note |
|---:|---:|---|---|---|---|---|---|
| 0–1 | 1–2 | early_mid (c60/r0.5) | pilot next |  |  |  | opens as pilot regimes verify; early_mid (ctx=60, r=0.5, behind_3ctx) |
| 2 | 3 | early_mid (c60/r0.5) | closed | owner (RunPod) | NVIDIA RTX PRO 6000 96 GB |  | whole-layer pilot (nf-2) running on RunPod; early_mid (ctx=60, r=0.5, behind_3ctx) |
| 3–5 | 4–6 | early_mid (c60/r0.5) | pilot next |  |  |  | opens as pilot regimes verify; early_mid (ctx=60, r=0.5, behind_3ctx) |
| 6 | 7 | early_mid (c60/r0.3) | pilot next |  |  |  | opens as pilot regimes verify; early_mid (ctx=60, r=0.3, behind_3ctx) |
| 7–9 | 8–10 | early_mid (c60/r0.5) | pilot next |  |  |  | opens as pilot regimes verify; early_mid (ctx=60, r=0.5, behind_3ctx) |
| 10 | 11 | early_mid (c60/r0.3) | closed | owner (RunPod) | NVIDIA RTX PRO 6000 96 GB |  | whole-layer pilot (nf-2) running on RunPod; early_mid (ctx=60, r=0.3, behind_3ctx) |
| 11 | 12 | early_mid (c60/r0.3) | pilot next |  |  |  | opens as pilot regimes verify; early_mid (ctx=60, r=0.3, behind_3ctx) |
| 12 | 13 | early_mid (c60/r0.5) | OPEN |  |  |  | regime verified by whole L14 pilot; early_mid (ctx=60, r=0.5, behind_3ctx) |
| 13 | 14 | early_mid (c60/r0.5) | OPEN |  |  |  | regime verified by whole L14 pilot; early_mid (ctx=60, r=0.5, behind_3ctx) |
| 14 | 15 | early_mid (c60/r0.5) | done | home card | NVIDIA GeForce RTX 5090 32 GB |  | 1 Dec 2026, whole pilot (nf-1, 14.7 h); 6,397 (29.8%) emp_q<=0.05, 7,149 (33.2%) margin_fdp05, audit wilP=8.2e-17 |
| 15 | 16 | early_mid (c60/r0.5) | OPEN |  |  |  | regime verified by whole L14 pilot; early_mid (ctx=60, r=0.5, behind_3ctx) |
| 16–17 | 17–18 | early_mid (c112/r0.5) | pilot next |  |  |  | opens as pilot regimes verify; early_mid (ctx=112, r=0.5, behind_3ctx) |
| 18 | 19 | early_mid (c112/r0.3) | pilot next |  |  |  | opens as pilot regimes verify; early_mid (ctx=112, r=0.3, behind_3ctx) |
| 19 | 20 | early_mid (c112/r0.5) | pilot next |  |  |  | opens as pilot regimes verify; early_mid (ctx=112, r=0.5, behind_3ctx) |
| 20 | 21 | early_mid (c112/r0.5) | closed | owner (RunPod) | NVIDIA RTX PRO 6000 96 GB |  | whole-layer pilot (nf-2) running on RunPod; early_mid (ctx=112, r=0.5, behind_3ctx) |
| 21–22 | 22–23 | early_mid (c112/r0.5) | pilot next |  |  |  | opens as pilot regimes verify; early_mid (ctx=112, r=0.5, behind_3ctx) |
| 23–26 | 24–27 | long_ctx (c160/r0.5) | pilot next |  |  |  | opens as pilot regimes verify; long_ctx (ctx=160, r=0.5, written_long) |
| 27 | 28 | long_ctx (c160/r0.5) | OPEN |  |  |  | regime verified by whole L29 pilot (nf-2); long_ctx (ctx=160, r=0.5, written_long) |
| 28 | 29 | long_ctx (c160/r0.5) | OPEN |  |  |  | regime verified by whole L29 pilot (nf-2); long_ctx (ctx=160, r=0.5, written_long) |
| 29 | 30 | long_ctx (c160/r0.5) | done | owner (RunPod) | NVIDIA RTX PRO 6000 96 GB |  | 2 Dec 2026, whole pilot (nf-2, 3.15h wall/16.3 GPU-h); 2,221 (10.3%) emp_q<=0.05, 2,134 (9.9%) mFDP05, nullQ05=0.05%, audit wilP=5.4e-10 |

Holds: 36 h after RESERVE to START; then ETA + 24 h; max 10 days. Updated 2026-12-02T01:54Z.
