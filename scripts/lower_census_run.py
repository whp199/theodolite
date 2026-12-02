#!/usr/bin/env python3
"""CLI runner for the Lower-Layer Input-Side Natural-Firing Census (`natural_firing_4c`, L0–L29).

Supports single-phase execution or full resumable whole-layer execution:
  .venv/bin/python -I scripts/lower_census_run.py --layer 14 --phase all
  .venv/bin/python -I scripts/lower_census_run.py --layer 14 --phase shards --shard-start 0 --shard-end 1
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

_ALLOC_CONF_NAMES = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF")
if not any(os.environ.get(k) for k in _ALLOC_CONF_NAMES):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend import atlas_index as ai  # noqa: E402
from backend import lower_census as lc  # noqa: E402
from backend import w4a16_fast  # noqa: E402
from backend.causal_check import language_model  # noqa: E402
from backend.runtime_factory import make_runtime  # noqa: E402
from scripts.in_use_common import load_passages_and_doc_halves  # noqa: E402


def main() -> None:
    torch.set_grad_enabled(False)
    ap = argparse.ArgumentParser(description="Lower-layer natural-firing census runner (natural_firing_4c)")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--phase", choices=("all", "plan", "scan", "shards", "nulls", "audit", "read"), default="all")
    ap.add_argument("--shard-size", type=int, default=512)
    ap.add_argument("--shard-start", type=int, default=0)
    ap.add_argument("--shard-end", type=int, default=-1, help="Exclusive shard end (-1 = all shards)")
    ap.add_argument("--null-start", type=int, default=0, help="Optional slice start inside plan.null_indices")
    ap.add_argument("--null-end", type=int, default=-1, help="Optional slice end inside plan.null_indices (-1 = all)")
    ap.add_argument("--audit-gen-start", type=int, default=0, help="Optional written_long generation slice start")
    ap.add_argument("--audit-gen-end", type=int, default=-1, help="Optional written_long generation slice end (-1 = full audit)")
    ap.add_argument("--n-nulls", type=int, default=2048)
    ap.add_argument("--n-audit", type=int, default=128)
    ap.add_argument("--max-faces", type=int, default=None, help="Optional cap for tiny dry runs")
    ap.add_argument("--gen-batch", type=int, default=16)
    ap.add_argument("--prefill-batch", type=int, default=16)
    ap.add_argument("--max-gen-tokens", type=int, default=5120)
    ap.add_argument("--max-prefill-tokens", type=int, default=6144)
    ap.add_argument("--out-dir", default=None, help="Default: atlas_data/census/natural_firing/L<layer>")
    ap.add_argument("--results-dir", default="experiments/results/lower_whole_pilot")
    args = ap.parse_args()

    t0 = time.time()
    layer = int(args.layer)
    assert 0 <= layer <= 29, f"lower_census_run is for L0-L29, got L{layer}"
    out_dir = Path(args.out_dir) if args.out_dir else (ai.atlas_dir() / "census" / "natural_firing" / f"L{layer}")
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    results_dir = Path(args.results_dir) if Path(args.results_dir).is_absolute() else REPO_ROOT / args.results_dir

    need_full_passages = args.phase in ("all", "plan")
    need_lite_passages = args.phase in ("scan", "shards", "nulls", "audit")
    if need_full_passages:
        loaded = load_passages_and_doc_halves(ai.atlas_dir())
    elif need_lite_passages:
        idx_dir = ai.atlas_dir() / "index"
        if (idx_dir / "passages.d" / "pos_win.npy").is_file():
            loaded = load_passages_and_doc_halves(ai.atlas_dir())
        else:
            import numpy as np
            from scripts import in_use_common as ic_mod
            win_arr = np.load(idx_dir / "passages.d" / "windows.npy", mmap_mode="r")
            vocab_list = json.loads((idx_dir / "vocab.json").read_text(encoding="utf-8"))["vocab"]
            bos_id = int(win_arr[0, 0]) if win_arr.shape[0] > 0 and win_arr[0, 0] >= 0 else 2
            loaded = {"windows": win_arr, "vocab": vocab_list, "bos_id": bos_id, "eos_id": 1}
            if args.phase == "scan":
                doc_id, half_id, n_docs = ic_mod.ic.build_doc_halves(np.asarray(win_arr), eos_id=1, seed=20261124)
                loaded["doc_id"] = doc_id
                loaded["half_id"] = half_id
                loaded["n_docs"] = int(n_docs)
    else:
        loaded = None

    if args.phase in ("all", "plan"):
        plan = lc.build_layer_plan(
            layer, out_dir, shard_size=int(args.shard_size),
            n_null_faces=int(args.n_nulls), n_audit_faces=int(args.n_audit),
            max_faces=args.max_faces, loaded=loaded,
        )
    else:
        plan = json.loads((out_dir / "plan.json").read_text(encoding="utf-8"))

    if args.phase == "plan":
        return

    need_gpu = args.phase in ("all", "scan", "shards", "nulls", "audit")
    rt = lm = None
    if need_gpu:
        rt = make_runtime(load_jlens=False).load()
        if getattr(rt, "jpp_lenses", None):
            rt.jpp_lenses.clear()
        if getattr(rt, "eager_model", None) is not None and hasattr(rt.eager_model, "_lens_jacobians"):
            rt.eager_model._lens_jacobians.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        w4a16_fast.install(rt, "compiled", log=print)
        lm = language_model(rt.hf_model)

    quiets_obj = None
    if args.phase in ("all", "scan"):
        quiets_obj = lc.scan_layer_quiets_gpu(rt, lm, plan, loaded, out_dir, batch_size=8)
    elif args.phase in ("shards", "nulls"):
        quiets_obj = json.loads((out_dir / "quiets.json").read_text(encoding="utf-8"))

    if args.phase in ("all", "shards"):
        s_end = int(plan["n_shards"]) if int(args.shard_end) < 0 else min(int(args.shard_end), int(plan["n_shards"]))
        for s_id in range(int(args.shard_start), s_end):
            lc.run_shard_gpu(
                rt, lm, plan, quiets_obj, loaded, out_dir, s_id,
                gen_batch=int(args.gen_batch), prefill_batch=int(args.prefill_batch),
                max_gen_tokens=int(args.max_gen_tokens), max_prefill_tokens=int(args.max_prefill_tokens),
            )

    if args.phase in ("all", "nulls"):
        lc.run_nulls_gpu(
            rt, lm, plan, quiets_obj, loaded, out_dir,
            prefill_batch=int(args.prefill_batch), max_prefill_tokens=int(args.max_prefill_tokens),
            null_start=int(args.null_start), null_end=int(args.null_end),
        )

    if args.phase in ("all", "audit"):
        lc.run_causality_audit_gpu(
            rt, lm, plan, loaded, out_dir,
            gen_batch=max(8, int(args.gen_batch) - 4), max_gen_tokens=int(args.max_gen_tokens),
            audit_gen_start=int(args.audit_gen_start), audit_gen_end=int(args.audit_gen_end),
        )

    if args.phase in ("all", "read"):
        lc.read_whole_layer(plan, out_dir, results_dir)

    peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if (need_gpu and torch.cuda.is_available()) else 0.0
    print(f"DONE phase={args.phase} L{layer} in {round(time.time() - t0, 1)}s | peak VRAM {peak_gib} GiB", flush=True)


if __name__ == "__main__":
    main()
