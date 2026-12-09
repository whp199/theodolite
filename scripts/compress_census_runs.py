#!/usr/bin/env python3
"""Losslessly compress census rollout `*.jsonl` files into seekable `.jsonl.zst` + `.jsonl.zst.idx`.

Targets big rollout files (e.g. `L30-match_things.jsonl` .. `L59-match_things.jsonl`), leaving small summary files
(`*.units.jsonl`) and canary files (`*.canary.jsonl`) uncompressed by default so layer lists and searches stay instant.

Safety invariant: an original `.jsonl` file is NEVER deleted unless BOTH `.jsonl.zst` and `.jsonl.zst.idx` have been
written atomically (`.tmp` -> `os.replace`) AND independent full byte-for-byte SHA-256 verification plus O(1) unit/row
spot-checks against the original `.jsonl` pass 100%.

Examples:
    python -I scripts/compress_census_runs.py --dry-run
    python -I scripts/compress_census_runs.py --runs-dir atlas_data/census/runs --keep-original --jobs 4
    python -I scripts/compress_census_runs.py --runs-dir /home/eric/bin/ai/theodolite2/atlas_data/census/runs --delete-original --jobs 4
    python -I scripts/compress_census_runs.py --runs-dir /home/eric/bin/ai/theodolite2/atlas_data/census/runs --verify-only --jobs 4
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import census_store as cs  # noqa: E402


def _default_runs_dir() -> Path:
    repo_runs = ROOT / "atlas_data" / "census" / "runs"
    if repo_runs.is_dir():
        return repo_runs
    canonical = Path("/home/eric/bin/ai/theodolite2/atlas_data/census/runs")
    if canonical.is_dir():
        return canonical
    try:
        from backend import census as cz

        return cz.census_dir()
    except Exception:  # noqa: BLE001
        return repo_runs


def _fmt_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(val) < 1024.0 or unit == "TiB":
            return f"{val:.2f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{n} B"


def discover_rollout_targets(
    runs_dir: Path,
    *,
    pattern: str = "*.jsonl",
    include_units: bool = False,
) -> List[Path]:
    """Find uncompressed rollout `.jsonl` files in `runs_dir`, excluding `*.units.jsonl` and `*.canary.jsonl`."""
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"Runs directory does not exist: {runs_dir}")
    out: List[Path] = []
    for p in sorted(runs_dir.iterdir()):
        if not p.is_file():
            continue
        name = p.name
        if not name.endswith(".jsonl"):
            continue
        if not include_units and name.endswith(".units.jsonl"):
            continue
        if name.endswith(".canary.jsonl"):
            continue
        if not fnmatch.fnmatch(name, pattern):
            continue
        out.append(p)
    return out


def discover_zst_targets(
    runs_dir: Path,
    *,
    pattern: str = "*.jsonl.zst",
    include_units: bool = False,
) -> List[Path]:
    """Find compressed rollout `.jsonl.zst` files in `runs_dir`."""
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"Runs directory does not exist: {runs_dir}")
    out: List[Path] = []
    for p in sorted(runs_dir.iterdir()):
        if not p.is_file():
            continue
        name = p.name
        if not name.endswith(".jsonl.zst"):
            continue
        if not include_units and name.endswith(".units.jsonl.zst"):
            continue
        if name.endswith(".canary.jsonl.zst"):
            continue
        if not fnmatch.fnmatch(name, pattern):
            continue
        out.append(p)
    return out


def _process_one_compress(task: Tuple[str, int, int, bool, bool, int]) -> Dict[str, Any]:
    src_str, level, lines_per_frame, delete_original, force, sample_neurons = task
    src = Path(src_str)
    dst = Path(str(src) + ".zst")
    idx = cs.idx_path_of(dst)
    t0 = time.perf_counter()
    try:
        reused = False
        if not force and dst.is_file() and idx.is_file():
            # Existing compressed output: never trust blindly — verify round-trip against src before any deletion
            try:
                v = cs.verify_zst_roundtrip(src, dst, idx, sample_neurons=sample_neurons)
                reused = True
            except Exception:  # noqa: BLE001
                reused = False
                cs.compress_jsonl_seekable(src, dst, idx, lines_per_frame=lines_per_frame, level=level)
                v = cs.verify_zst_roundtrip(src, dst, idx, sample_neurons=sample_neurons)
        else:
            cs.compress_jsonl_seekable(src, dst, idx, lines_per_frame=lines_per_frame, level=level)
            v = cs.verify_zst_roundtrip(src, dst, idx, sample_neurons=sample_neurons)

        # Safety invariant: delete original ONLY after atomic write + full byte-for-byte SHA-256 verification passed
        deleted = False
        if delete_original:
            if not (v.get("ok") is True and dst.is_file() and idx.is_file() and dst.stat().st_size > 0):
                raise RuntimeError(f"Safety check refused to delete {src.name}: verification incomplete")
            src.unlink()
            deleted = True

        return {
            "ok": True,
            "name": src.name,
            "original_bytes": int(v["original_bytes"]),
            "compressed_bytes": int(v["compressed_bytes"]),
            "idx_bytes": int(idx.stat().st_size),
            "ratio": float(v["ratio"]),
            "sha256": str(v["sha256"]),
            "line_count": int(v["line_count"]),
            "frame_count": int(v["frame_count"]),
            "spot_checked_units": int(v["spot_checked_units"]),
            "reused": reused,
            "deleted_original": deleted,
            "seconds": round(time.perf_counter() - t0, 3),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "name": src.name,
            "error": f"{type(exc).__name__}: {exc}",
            "seconds": round(time.perf_counter() - t0, 3),
        }


def _process_one_verify(task: Tuple[str, int]) -> Dict[str, Any]:
    zst_str, sample_neurons = task
    zst = Path(zst_str)
    idx = cs.idx_path_of(zst)
    raw = Path(str(zst)[: -len(".zst")])
    t0 = time.perf_counter()
    try:
        if raw.is_file():
            v = cs.verify_zst_roundtrip(raw, zst, idx, sample_neurons=sample_neurons)
            mode = "roundtrip-vs-jsonl"
        else:
            v = cs.verify_zst_standalone(zst, idx, sample_neurons=sample_neurons)
            mode = "standalone-vs-idx"
        return {
            "ok": True,
            "name": zst.name,
            "mode": mode,
            "original_bytes": int(v["original_bytes"]),
            "compressed_bytes": int(v["compressed_bytes"]),
            "idx_bytes": int(idx.stat().st_size) if idx.is_file() else 0,
            "ratio": float(v["ratio"]),
            "sha256": str(v["sha256"]),
            "line_count": int(v["line_count"]),
            "frame_count": int(v["frame_count"]),
            "spot_checked_units": int(v["spot_checked_units"]),
            "seconds": round(time.perf_counter() - t0, 3),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "name": zst.name,
            "error": f"{type(exc).__name__}: {exc}",
            "seconds": round(time.perf_counter() - t0, 3),
        }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Compress census rollout *.jsonl files to seekable .jsonl.zst + .jsonl.zst.idx with SHA-256 verification.",
    )
    ap.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Directory holding census run files (default: atlas_data/census/runs).",
    )
    ap.add_argument("--dry-run", action="store_true", help="List candidate files and sizes without writing or deleting anything.")
    ap.add_argument("--verify-only", action="store_true", help="Verify existing .jsonl.zst + .jsonl.zst.idx files without compressing.")
    orig = ap.add_mutually_exclusive_group()
    orig.add_argument(
        "--keep-original",
        action="store_true",
        help="Keep original .jsonl files after verified compression (default).",
    )
    orig.add_argument(
        "--delete-original",
        action="store_true",
        help="Delete each original .jsonl ONLY after atomic write and full byte-for-byte SHA-256 verification pass.",
    )
    ap.add_argument("--level", type=int, default=cs.DEFAULT_LEVEL, help=f"Zstandard compression level (default: {cs.DEFAULT_LEVEL}).")
    ap.add_argument(
        "--lines-per-frame",
        type=int,
        default=cs.DEFAULT_LINES_PER_FRAME,
        help=f"Lines per independent seekable Zstandard frame (default: {cs.DEFAULT_LINES_PER_FRAME}).",
    )
    ap.add_argument("--jobs", type=int, default=1, help="Number of parallel worker processes across files (default: 1).")
    ap.add_argument("--force", action="store_true", help="Re-compress even if .jsonl.zst + .jsonl.zst.idx already exist.")
    ap.add_argument("--pattern", default=None, help="Optional filename glob filter (e.g. 'L45-*.jsonl' or 'L45-*.jsonl.zst').")
    ap.add_argument("--include-units", action="store_true", help="Also include *.units.jsonl files (excluded by default).")
    ap.add_argument("--sample-neurons", type=int, default=16, help="Random neurons to spot-check per file (default: 16).")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    runs_dir = (args.runs_dir if args.runs_dir is not None else _default_runs_dir()).expanduser().resolve()
    jobs = max(1, int(args.jobs))
    if not (1 <= int(args.level) <= 22):
        print(f"error: --level must be between 1 and 22, got {args.level}", file=sys.stderr)
        return 2
    if int(args.lines_per_frame) < 1:
        print(f"error: --lines-per-frame must be >= 1, got {args.lines_per_frame}", file=sys.stderr)
        return 2

    t_all = time.perf_counter()

    if args.verify_only:
        pat = args.pattern or "*.jsonl.zst"
        targets = discover_zst_targets(runs_dir, pattern=pat, include_units=args.include_units)
        if not targets:
            print(f"No matching .jsonl.zst files in {runs_dir} (pattern={pat!r}).")
            return 0
        # Largest first for parallel load balancing
        targets.sort(key=lambda p: p.stat().st_size, reverse=True)
        print(f"Verifying {len(targets)} compressed rollout file(s) in {runs_dir} (backend={cs.zstd_backend_name()}, jobs={jobs})...")
        tasks = [(str(p), int(args.sample_neurons)) for p in targets]
        results: List[Dict[str, Any]] = []
        if jobs == 1 or len(tasks) == 1:
            for i, t in enumerate(tasks, 1):
                res = _process_one_verify(t)
                results.append(res)
                _print_verify_result(i, len(tasks), res)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as ex:
                futs = [ex.submit(_process_one_verify, t) for t in tasks]
                for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    res = fut.result()
                    results.append(res)
                    _print_verify_result(i, len(tasks), res)
        failed = [r for r in results if not r["ok"]]
        tot_orig = sum(r.get("original_bytes", 0) for r in results if r["ok"])
        tot_comp = sum(r.get("compressed_bytes", 0) for r in results if r["ok"])
        tot_idx = sum(r.get("idx_bytes", 0) for r in results if r["ok"])
        dt = time.perf_counter() - t_all
        print(
            f"Summary: {len(results) - len(failed)}/{len(results)} verified OK, {len(failed)} failed "
            f"| {_fmt_bytes(tot_orig)} -> {_fmt_bytes(tot_comp)} (+ {_fmt_bytes(tot_idx)} idx) in {dt:.1f}s"
        )
        return 0 if not failed else 1

    pat = args.pattern or "*.jsonl"
    targets = discover_rollout_targets(runs_dir, pattern=pat, include_units=args.include_units)
    if args.dry_run:
        tot = sum(p.stat().st_size for p in targets)
        existing_zst = discover_zst_targets(runs_dir, include_units=args.include_units)
        print(f"Dry run on {runs_dir} (backend={cs.zstd_backend_name()}, level={args.level}, lines_per_frame={args.lines_per_frame}, jobs={jobs}):")
        print(f"  Uncompressed rollout targets: {len(targets)} file(s), {_fmt_bytes(tot)} total")
        print(f"  Already compressed .jsonl.zst: {len(existing_zst)} file(s)")
        print(f"  Delete originals after SHA-256 verify: {'YES' if args.delete_original else 'NO (keep)'}")
        for p in targets:
            dst = Path(str(p) + ".zst")
            status = "exists (would verify)" if dst.is_file() and not args.force else "compress"
            print(f"    - {p.name:36s} {_fmt_bytes(p.stat().st_size):>12s}  [{status}]")
        return 0

    if not targets:
        print(f"No uncompressed rollout .jsonl targets in {runs_dir} (pattern={pat!r}).")
        return 0

    # Schedule largest files first so parallel workers finish together without a single large tail straggler
    targets.sort(key=lambda p: p.stat().st_size, reverse=True)
    tot_in = sum(p.stat().st_size for p in targets)
    mode_str = "delete-original" if args.delete_original else "keep-original"
    print(
        f"Compressing {len(targets)} rollout file(s) ({_fmt_bytes(tot_in)}) in {runs_dir} "
        f"[backend={cs.zstd_backend_name()}, level={args.level}, lines_per_frame={args.lines_per_frame}, jobs={jobs}, {mode_str}]"
    )
    tasks = [
        (str(p), int(args.level), int(args.lines_per_frame), bool(args.delete_original), bool(args.force), int(args.sample_neurons))
        for p in targets
    ]
    results = []
    if jobs == 1 or len(tasks) == 1:
        for i, t in enumerate(tasks, 1):
            res = _process_one_compress(t)
            results.append(res)
            _print_compress_result(i, len(tasks), res)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = [ex.submit(_process_one_compress, t) for t in tasks]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                res = fut.result()
                results.append(res)
                _print_compress_result(i, len(tasks), res)

    failed = [r for r in results if not r["ok"]]
    ok_res = [r for r in results if r["ok"]]
    tot_orig = sum(r["original_bytes"] for r in ok_res)
    tot_comp = sum(r["compressed_bytes"] for r in ok_res)
    tot_idx = sum(r["idx_bytes"] for r in ok_res)
    saved_pct = (100.0 * (1.0 - (tot_comp + tot_idx) / tot_orig)) if tot_orig else 0.0
    ratio = (tot_orig / (tot_comp + tot_idx)) if (tot_comp + tot_idx) else 0.0
    dt = time.perf_counter() - t_all
    print(
        f"Summary: {len(ok_res)}/{len(results)} succeeded, {len(failed)} failed | "
        f"{_fmt_bytes(tot_orig)} -> {_fmt_bytes(tot_comp)} + {_fmt_bytes(tot_idx)} idx "
        f"({ratio:.2f}x, {saved_pct:.1f}% saved) in {dt:.1f}s"
    )
    return 0 if not failed else 1


def _print_compress_result(idx: int, total: int, r: Dict[str, Any]) -> None:
    if not r["ok"]:
        print(f"[{idx}/{total}] FAIL {r['name']}: {r['error']} ({r['seconds']:.1f}s)", file=sys.stderr, flush=True)
        return
    saved = 100.0 * (1.0 - r["compressed_bytes"] / r["original_bytes"]) if r["original_bytes"] else 0.0
    tags = []
    if r["reused"]:
        tags.append("reused-verified")
    if r["deleted_original"]:
        tags.append("deleted-original")
    else:
        tags.append("kept-original")
    print(
        f"[{idx}/{total}] OK {r['name']}: {_fmt_bytes(r['original_bytes'])} -> {_fmt_bytes(r['compressed_bytes'])} "
        f"(+{_fmt_bytes(r['idx_bytes'])} idx, {r['ratio']:.2f}x, {saved:.1f}% saved) "
        f"sha256={r['sha256'][:12]} frames={r['frame_count']} units_checked={r['spot_checked_units']} "
        f"({r['seconds']:.1f}s) [{', '.join(tags)}]",
        flush=True,
    )


def _print_verify_result(idx: int, total: int, r: Dict[str, Any]) -> None:
    if not r["ok"]:
        print(f"[{idx}/{total}] FAIL {r['name']}: {r['error']} ({r['seconds']:.1f}s)", file=sys.stderr, flush=True)
        return
    print(
        f"[{idx}/{total}] OK {r['name']} ({r['mode']}): {_fmt_bytes(r['original_bytes'])} -> {_fmt_bytes(r['compressed_bytes'])} "
        f"sha256={r['sha256'][:12]} frames={r['frame_count']} units_checked={r['spot_checked_units']} ({r['seconds']:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
