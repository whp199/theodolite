#!/usr/bin/env python3
"""Comprehensive verification suite for seekable Zstandard census rollout compression.

Tests:
1. Zstandard backend detection (`libzstd` + `_ZstdCliBackend` fallback), path stem & transparent resolution.
2. Multi-frame seekable compression (`compress_jsonl_seekable`), exact byte-for-byte SHA-256 round-trip,
   `zstd -t` / `zstd -dc` CLI compatibility, mtime preservation, blank-line/unicode/empty/no-newline edge cases,
   and corruption/tamper detection.
3. O(1) per-neuron/control/baseline & O(log F) per-row lookup parity against uncompressed `.jsonl` (both with and
   without `.rows.npz`), plus graceful streaming fallback when `.jsonl.zst.idx` is absent.
4. `backend/census.py` full integration: `layer_runs` discovery & fair uncompressed size comparison, sidecar path
   helpers, `read_rows`, `read_slim`, `write_units`, `remark_units`, `build_spread`, `depth_report`, `row_keys`,
   `merge_runs`, `ZstRowsIndex` / `ZstFallbackRowsIndex` vs `RowsIndex` parity, and `take_census` append guard.
5. `backend/atlas.py` HTTP route parity via FastAPI `TestClient` (on `atlas_stand_in`): `/api/atlas/arch`,
   `/api/health`, `/api/atlas/census/{layers,units,card,unit,rollout,levels,search,spread}` BEFORE compression vs
   AFTER compression (`.jsonl.zst` + `.idx`) vs WITHOUT `.idx` fallback, verifying `.units.jsonl` stays uncompressed
   and is NOT spuriously re-ranked when mtime is preserved.
6. `scripts/compress_census_runs.py` CLI end-to-end: `--dry-run`, `--keep-original --jobs 2`, `--verify-only`,
   `--delete-original --jobs 2`, post-deletion standalone `--verify-only`, `*.units.jsonl` exclusion, and safety
   invariant refusing to delete original `.jsonl` if verification fails.

Run: /home/eric/bin/ai/theodolite2/.venv/bin/python -I scripts/check_census_compress.py
"""

from __future__ import annotations

import os
import sys

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"

import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
for _p in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

TMP = Path(tempfile.mkdtemp(prefix="check-census-compress-"))
os.environ["THEODOLITE_ATLAS_DIR"] = str(TMP / "atlas")
os.environ["THEODOLITE_FIELD_NOTES"] = str(TMP / "notes" / "field_notes.json")
os.environ["THEODOLITE_CENSUS_DIR"] = str(TMP / "api_census")

from backend import census as cz  # noqa: E402
from backend import census_store as cs  # noqa: E402
from scripts import compress_census_runs as cli  # noqa: E402

failures: List[str] = []
passed = 0


def check(ok: bool, what: str) -> None:
    global passed
    if ok:
        passed += 1
    else:
        failures.append(what)
        print(f"  FAIL  {what}")


def section(title: str, before: int) -> None:
    if len(failures) == before:
        print(f"  ok    {title}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_mock_run(
    path: Path,
    *,
    layer: int = 3,
    neurons: List[int],
    n_controls: int = 8,
    design_name: str = "break_rel",
    include_blanks: bool = False,
    model_id: str | None = None,
) -> List[Dict[str, Any]]:
    """Create a realistic prompt-grouped census run + `.meta.json` whose neurons span multiple frames."""
    prompts = cz.design_questions(design_name)
    design = cz.design_at(design_name, layer)
    jobs = cz.census_jobs(neurons, n_controls, design, list(prompts))
    plan = cz.plan_batches(jobs, batch=16, plan=cz.DESIGN_PLAN.get(design_name, cz.PLAN))

    theme_words = [
        "cobalt", "glacier", "lantern", "harbor", "velvet", "compass", "orchard", "quartz",
        "cedar", "marble", "copper", "falcon", "nectar", "prism", "meadow", "saffron",
    ]
    rows: List[Dict[str, Any]] = []
    for _chunk, _prompt, idxs in plan:
        for idx in idxs:
            j = jobs[idx]
            kind, n, prompt, dose = j["kind"], int(j["neuron"]), j["prompt"], float(j["dose"])
            if kind == "baseline":
                text = f"Baseline plain answer for {prompt}."
            elif kind == "neuron":
                w = theme_words[n % len(theme_words)]
                # Include non-ASCII unicode characters to verify UTF-8 boundary handling across frames
                text = f"Pushed neuron {n} brings {w} and {w} glow — café résumé λ ({prompt} {dose:+g})." if dose > 0 else f"Quiet reply for {prompt} {dose:+g}."
            else:
                text = f"Control {n} ordinary reply for {prompt} {dose:+g} with common filler."
            tok_ids = [100 + ((i + n + int(abs(dose) * 10)) % 900) for i in range(18)]
            rows.append({
                "layer": layer,
                "kind": kind,
                "neuron": n,
                "prompt": prompt,
                "dose": dose,
                "push": round(dose * 12.5, 4),
                "rel_push": abs(dose) if kind != "baseline" else 0.0,
                "text": text,
                "finish": "stop",
                "n_gen": len(tok_ids),
                "token_ids": tok_ids,
                "logprob": [-0.42] * len(tok_ids),
                "top_ids": [[t, t + 1, t + 2, t + 3, t + 4] for t in tok_ids],
                "top_lps": [[-0.42, -1.1, -2.0, -2.5, -3.1] for _ in tok_ids],
                **({"seed": 0, "ref_neuron": neurons[n % len(neurons)]} if kind == "random" else {}),
            })

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if include_blanks and i in (5, 73, len(rows) - 1):
                f.write("\n")

    meta: Dict[str, Any] = {
        "layer": layer,
        "design_name": design_name,
        "design": [[p, d] for p, d in design],
        "prompts": prompts,
        "version": cz.CENSUS_VERSION,
        "max_new": 48,
        "batch": 16,
        "seed": 0,
        "random_controls": n_controls,
        "d_ff": 64,
        "neuron_ids": cz.neuron_ranges(neurons),
        "jobs": cz.jobs_digest(jobs),
        "plan": cz.DESIGN_PLAN.get(design_name, cz.PLAN),
        "plan_kept": True,
        "dose_unit": cz.DESIGN_UNITS.get(design_name, "stream"),
        "doses_from": cz.DOSES_FROM.get(design_name),
        "p50": 12.5,
        "p50_source": "mock test",
    }
    if model_id is not None:
        meta["model"] = model_id
    cz.meta_path_of(path).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return rows


def main() -> int:
    try:
        # ------------------------------------------------------------------ 1. backend & path resolution
        before = len(failures)
        backend_name = cs.zstd_backend_name()
        check(backend_name in ("libzstd", "zstandard", "zstd-cli"), f"active zstd backend detected: {backend_name}")
        check(shutil.which("zstd") is not None, "zstd CLI available on PATH")

        pdir = TMP / "paths"
        pdir.mkdir(parents=True, exist_ok=True)
        only_raw = pdir / "L10-main_rel.jsonl"
        only_raw.write_text('{"kind":"neuron","neuron":0}\n', encoding="utf-8")
        check(cs.resolve_rollout_path(only_raw) == only_raw, "resolve: .jsonl when only .jsonl exists")
        check(cs.resolve_rollout_path(pdir / "L10-main_rel.jsonl.zst") == only_raw, "resolve: .jsonl.zst falls back to .jsonl when only .jsonl exists")
        check(cs.resolve_rollout_path(pdir / "L10-main_rel") == only_raw, "resolve: stem -> .jsonl when only .jsonl exists")

        only_zst_src = pdir / "L11-main_rel.jsonl"
        only_zst_src.write_text('{"kind":"neuron","neuron":1}\n', encoding="utf-8")
        only_zst = pdir / "L11-main_rel.jsonl.zst"
        cs.compress_jsonl_seekable(only_zst_src, only_zst, cs.idx_path_of(only_zst), lines_per_frame=4, level=3)
        only_zst_src.unlink()
        check(cs.resolve_rollout_path(only_zst_src) == only_zst, "resolve: passing .jsonl transparently resolves to .jsonl.zst when only .zst exists")
        check(cs.resolve_rollout_path(only_zst) == only_zst, "resolve: .jsonl.zst resolves to itself")
        check(cs.resolve_rollout_path(pdir / "L11-main_rel") == only_zst, "resolve: stem -> .jsonl.zst when only .zst exists")

        both_raw = pdir / "L12-main_rel.jsonl"
        both_raw.write_text('{"kind":"neuron","neuron":2}\n', encoding="utf-8")
        both_zst = pdir / "L12-main_rel.jsonl.zst"
        cs.compress_jsonl_seekable(both_raw, both_zst, cs.idx_path_of(both_zst), lines_per_frame=4, level=3)
        check(cs.resolve_rollout_path(both_raw) == both_raw, "resolve: prefers .jsonl when both exist")
        check(cs.resolve_rollout_path(both_zst) == both_zst, "resolve: explicit .jsonl.zst respected when both exist")
        check(cs.resolve_rollout_path(pdir / "L12-main_rel") == both_raw, "resolve: stem prefers .jsonl by default")
        check(cs.resolve_rollout_path(pdir / "L12-main_rel", prefer_compressed=True) == both_zst, "resolve: stem with prefer_compressed -> .jsonl.zst")

        check(cs.run_stem(Path("/a/b/L45-break_rel.jsonl")) == "/a/b/L45-break_rel", "run_stem strips .jsonl")
        check(cs.run_stem(Path("/a/b/L45-break_rel.jsonl.zst")) == "/a/b/L45-break_rel", "run_stem strips .jsonl.zst")
        check(cs.idx_path_of(Path("/a/b/L45-break_rel.jsonl.zst")) == Path("/a/b/L45-break_rel.jsonl.zst.idx"), "idx_path_of appends .idx")
        check(cs.is_zst_path("L45.jsonl.zst") and not cs.is_zst_path("L45.jsonl"), "is_zst_path distinguishes formats")
        section("1. zstd backend & transparent path resolution", before)

        # ------------------------------------------------------------------ 2. multi-frame compression & round-trip
        before = len(failures)
        mdir = TMP / "multi"
        neurons = list(range(32))
        src_run = mdir / "L45-break_rel.jsonl"
        expected_rows = make_mock_run(src_run, layer=45, neurons=neurons, n_controls=8, design_name="break_rel", include_blanks=True)
        # Set a distinct historical mtime to verify mtime preservation
        hist_mtime_ns = 1_760_000_000_123_456_000
        os.utime(src_run, ns=(hist_mtime_ns, hist_mtime_ns))
        src_sha = sha256_file(src_run)
        src_bytes = src_run.stat().st_size

        dst_zst = mdir / "L45-break_rel.jsonl.zst"
        idx_p = cs.idx_path_of(dst_zst)
        cinfo = cs.compress_jsonl_seekable(src_run, dst_zst, idx_p, lines_per_frame=32, level=3)

        check(dst_zst.is_file() and idx_p.is_file(), "compress_jsonl_seekable wrote .jsonl.zst and .jsonl.zst.idx")
        check(not list(mdir.glob("*.tmp")), "no leftover .tmp files after atomic rename")
        check(cinfo["frame_count"] > 10, f"multi-frame output created ({cinfo['frame_count']} frames)")
        check(cinfo["original_bytes"] == src_bytes and cinfo["original_sha256"] == src_sha, "index records exact original_bytes and original_sha256")
        check(cinfo["line_count"] == len(expected_rows), f"index line_count matches non-blank rows ({cinfo['line_count']} == {len(expected_rows)})")
        check(dst_zst.stat().st_size < src_bytes, f"compressed smaller than original ({dst_zst.stat().st_size} < {src_bytes})")
        check(dst_zst.stat().st_mtime_ns == src_run.stat().st_mtime_ns, "mtime preserved on compressed .jsonl.zst")

        # Standard zstd CLI compatibility (`zstd -t` and `zstd -dc`)
        t_proc = subprocess.run(["zstd", "-t", "-q", str(dst_zst)], capture_output=True)
        check(t_proc.returncode == 0, f"zstd -t passes on multi-frame .jsonl.zst ({t_proc.stderr.decode(errors='replace')})")
        dc_proc = subprocess.run(["zstd", "-d", "-c", "-q", str(dst_zst)], capture_output=True)
        check(dc_proc.returncode == 0 and sha256_bytes(dc_proc.stdout) == src_sha and len(dc_proc.stdout) == src_bytes,
              "zstd -dc reproduces exact byte-for-byte SHA-256 identity")

        # Full roundtrip and standalone verification
        v_rt = cs.verify_zst_roundtrip(src_run, dst_zst, idx_p, sample_neurons=16, seed=42)
        check(v_rt["ok"] is True and v_rt["sha256"] == src_sha and v_rt["spot_checked_units"] >= 16,
              f"verify_zst_roundtrip passes ({v_rt['spot_checked_units']} units, {v_rt['spot_checked_rows']} rows)")
        v_sa = cs.verify_zst_standalone(dst_zst, idx_p, sample_neurons=16, seed=42)
        check(v_sa["ok"] is True and v_sa["sha256"] == src_sha, "verify_zst_standalone passes")

        # Corruption detection (flipped byte in .zst and tampered sha256 in .idx)
        bad_zst = mdir / "corrupt.jsonl.zst"
        bad_idx = cs.idx_path_of(bad_zst)
        raw_zst = bytearray(dst_zst.read_bytes())
        raw_zst[len(raw_zst) // 2] ^= 0xFF
        bad_zst.write_bytes(bytes(raw_zst))
        shutil.copy(idx_p, bad_idx)
        threw_corrupt = False
        try:
            cs.verify_zst_roundtrip(src_run, bad_zst, bad_idx)
        except Exception:
            threw_corrupt = True
        check(threw_corrupt, "verify_zst_roundtrip rejects corrupted .jsonl.zst")

        tamper_idx = mdir / "tamper.jsonl.zst.idx"
        idx_obj = json.loads(idx_p.read_text(encoding="utf-8"))
        idx_obj["original_sha256"] = "0" * 64
        tamper_idx.write_text(json.dumps(idx_obj), encoding="utf-8")
        threw_tamper = False
        try:
            cs.verify_zst_roundtrip(src_run, dst_zst, tamper_idx)
        except Exception:
            threw_tamper = True
        check(threw_tamper, "verify_zst_roundtrip rejects tampered .idx SHA-256")

        # Edge cases: empty file & file without trailing newline
        empty_src = mdir / "empty.jsonl"
        empty_src.write_bytes(b"")
        empty_zst = mdir / "empty.jsonl.zst"
        cs.compress_jsonl_seekable(empty_src, empty_zst, cs.idx_path_of(empty_zst), lines_per_frame=8)
        check(cs.verify_zst_roundtrip(empty_src, empty_zst)["ok"] is True, "0-byte empty file round-trips cleanly")
        check(subprocess.run(["zstd", "-t", "-q", str(empty_zst)]).returncode == 0, "0-byte .zst passes zstd -t")

        nonl_src = mdir / "nonl.jsonl"
        nonl_src.write_bytes(b'{"kind":"neuron","neuron":5,"text":"no newline at end"}')
        nonl_zst = mdir / "nonl.jsonl.zst"
        cs.compress_jsonl_seekable(nonl_src, nonl_zst, cs.idx_path_of(nonl_zst), lines_per_frame=8)
        check(cs.verify_zst_roundtrip(nonl_src, nonl_zst)["ok"] is True, "file without trailing newline round-trips byte-for-byte")
        check(cs.read_unit_records(nonl_zst, 5) == [{"kind": "neuron", "neuron": 5, "text": "no newline at end"}],
              "read_unit_records handles non-newline-terminated line")

        # Verify CLI backend fallback directly
        cli_be = cs._ZstdCliBackend()
        sample_payload = ("hello zstd cli " * 500 + "\n").encode("utf-8")
        cli_comp = cli_be.compress_frame(sample_payload, level=3)
        check(cli_be.decompress_frame(cli_comp, expected_size=len(sample_payload)) == sample_payload,
              "_ZstdCliBackend frame compress/decompress round-trip")
        check(b"".join(cli_be.iter_decompressed_chunks(dst_zst)) == src_run.read_bytes(),
              "_ZstdCliBackend multi-frame streaming decompress matches original bytes")
        section("2. multi-frame seekable compression, SHA-256 identity & zstd CLI compatibility", before)

        # ------------------------------------------------------------------ 3. O(1) lookup parity & fallback
        before = len(failures)
        # Line streaming parity
        raw_lines = list(cs.iter_jsonl_lines(src_run))
        zst_lines = list(cs.iter_jsonl_lines(dst_zst))
        check(raw_lines == zst_lines, f"iter_jsonl_lines exact parity ({len(zst_lines)} lines)")

        # Build .rows.npz on src_run to verify uncompressed indexed path too
        ix_raw = cz.build_rows_index(src_run)
        all_unit_parity = True
        for nid in neurons:
            r_raw = cs.read_unit_records(src_run, nid, kind="neuron")
            r_zst = cs.read_unit_records(dst_zst, nid, kind="neuron")
            if r_raw != r_zst or len(r_zst) != 24:
                all_unit_parity = False
                break
        check(all_unit_parity, f"read_unit_records exact parity across all {len(neurons)} neurons (24 rows each)")

        all_ctl_parity = all(
            cs.read_unit_records(src_run, c, kind="random") == cs.read_unit_records(dst_zst, c, kind="random")
            for c in range(8)
        )
        check(all_ctl_parity, "read_unit_records exact parity across all 8 controls")
        check(cs.read_unit_records(src_run, -1, kind="baseline") == cs.read_unit_records(dst_zst, -1, kind="baseline"),
              "read_unit_records exact parity for baselines")
        check(cs.read_unit_records(dst_zst, 999999, kind="neuron") == [], "read_unit_records returns [] for missing neuron")

        # Row-index lookup parity (out-of-order and duplicate indices)
        pick_rows = [len(expected_rows) - 1, 0, 17, 17, 300, 42, 700]
        check(cs.read_rows_by_indices(dst_zst, pick_rows) == [expected_rows[i] for i in pick_rows],
              "read_rows_by_indices exact parity for arbitrary/duplicate indices")

        # Fallback without `.idx`
        no_idx_zst = mdir / "L45-noidx.jsonl.zst"
        shutil.copy(dst_zst, no_idx_zst)
        check(cs.load_zst_index(no_idx_zst) is None, "load_zst_index returns None when .idx is absent")
        check(cs.read_unit_records(no_idx_zst, 7, kind="neuron") == cs.read_unit_records(src_run, 7, kind="neuron"),
              "read_unit_records graceful fallback without .idx matches uncompressed")
        check(cs.read_unit_records(no_idx_zst, 3, kind="random") == cs.read_unit_records(src_run, 3, kind="random"),
              "read_unit_records control fallback without .idx matches uncompressed")
        check(cs.read_rows_by_indices(no_idx_zst, pick_rows) == [expected_rows[i] for i in pick_rows],
              "read_rows_by_indices graceful fallback without .idx matches uncompressed")
        section("3. O(1) unit/row lookup parity & no-.idx fallback", before)

        # ------------------------------------------------------------------ 4. backend/census.py integration
        before = len(failures)
        # Sidecar helpers work identically for .jsonl and .jsonl.zst
        for fn_ in (cz.units_path_of, cz.meta_path_of, cz.collapse_path_of, cz.spread_path_of,
                    cz.rows_index_path_of, cz.table_path_of, cz.canary_path_of):
            check(fn_(src_run) == fn_(dst_zst), f"{fn_.__name__} identical for .jsonl and .jsonl.zst")
        check(cz.shard_path(src_run, 1, 4) == cz.shard_path(dst_zst, 1, 4), "shard_path identical for .jsonl and .jsonl.zst")

        # RowsIndex vs ZstRowsIndex vs ZstFallbackRowsIndex parity
        ix_zst = cz.load_rows_index(dst_zst)
        ix_fb = cz.load_rows_index(no_idx_zst)
        check(isinstance(ix_zst, cz.ZstRowsIndex) and isinstance(ix_fb, cz.ZstFallbackRowsIndex),
              "load_rows_index selects ZstRowsIndex (with .idx) and ZstFallbackRowsIndex (without .idx)")
        check(len(ix_zst) == len(ix_raw) == len(ix_fb) == len(expected_rows), "RowsIndex lengths match across all 3 modes")
        check(ix_zst.of("neuron", 11) == ix_raw.of("neuron", 11) == ix_fb.of("neuron", 11),
              "RowsIndex.of('neuron', 11) exact row-index parity across all 3 modes")
        check(ix_zst.of("random", 4) == ix_raw.of("random", 4) == ix_fb.of("random", 4),
              "RowsIndex.of('random', 4) exact row-index parity across all 3 modes")
        check(ix_zst.of("baseline", -1) == ix_raw.of("baseline", -1) == ix_fb.of("baseline", -1),
              "RowsIndex.of('baseline', -1) exact row-index parity across all 3 modes")
        check(ix_zst.read(pick_rows) == ix_raw.read(pick_rows) == ix_fb.read(pick_rows),
              "RowsIndex.read parity across all 3 modes")
        check(ix_zst.read_unit("neuron", 11) == ix_raw.read_unit("neuron", 11) == ix_fb.read_unit("neuron", 11),
              "RowsIndex.read_unit parity across all 3 modes")

        # layer_runs discovery + fair size comparison (large compressed run beats smaller uncompressed run)
        ldir = TMP / "layer_disc"
        small_raw = ldir / "L40-break_rel-small.jsonl"
        make_mock_run(small_raw, layer=40, neurons=list(range(8)), n_controls=4, design_name="break_rel")
        big_src = ldir / "L40-break_rel-big.jsonl"
        make_mock_run(big_src, layer=40, neurons=list(range(24)), n_controls=8, design_name="break_rel")
        big_zst = ldir / "L40-break_rel-big.jsonl.zst"
        cs.compress_jsonl_seekable(big_src, big_zst, cs.idx_path_of(big_zst), lines_per_frame=32, level=3)
        big_src.unlink()
        check(big_zst.stat().st_size < small_raw.stat().st_size,
              f"compressed large run ({big_zst.stat().st_size}B) is smaller on disk than uncompressed small run ({small_raw.stat().st_size}B)")
        discovered = cz.layer_runs(ldir)
        check(discovered.get(40) == big_zst, f"layer_runs picks compressed large run by uncompressed size (got {discovered.get(40)})")

        # Ranking, collapse marking, spread, depth_report, row_keys on compressed-only run
        units_out = cz.write_units(big_zst)
        check(units_out.name == "L40-break_rel-big.units.jsonl" and units_out.is_file(),
              "write_units on .jsonl.zst writes uncompressed .units.jsonl beside it")
        tbl = cz.load_table(big_zst)
        check(len(tbl) == 24 + 8 and tbl.marked, "load_table works seamlessly on .jsonl.zst")
        spread_out = cz.build_spread(big_zst, embedder="words", layout="pca")
        check(spread_out.is_file() and len(json.loads(spread_out.read_text(encoding="utf-8"))["row"]) == len(list(cz.read_rows(big_zst))),
              "build_spread works seamlessly on .jsonl.zst")
        dep = cz.depth_report(discovered)
        check(len(dep) == 1 and dep[0]["layer"] == 40 and dep[0]["n_neurons"] == 24,
              "depth_report works seamlessly on .jsonl.zst")
        rk_zst, _ = cz.row_keys(big_zst)
        check(len(rk_zst) == len(list(cz.read_rows(big_zst))), "row_keys works seamlessly on .jsonl.zst")
        # Caller passing old `.jsonl` path when only `.jsonl.zst` exists
        check(len(list(cz.read_rows(big_src))) == len(rk_zst),
              "cz.read_rows(old_jsonl_path) transparently reads .jsonl.zst when original is removed")
        section("4. backend/census.py integration (layer_runs, RowsIndex, write_units, spread, depth_report)", before)

        # ------------------------------------------------------------------ 5. backend/atlas.py FastAPI parity
        before = len(failures)
        import torch
        from fastapi.testclient import TestClient

        import backend.atlas as atlas_routes
        from atlas_stand_in import bind_server, stand_in

        torch.set_grad_enabled(False)
        rt, vault = stand_in()
        app = bind_server(rt, vault)
        client = TestClient(app, base_url="http://127.0.0.1:8765")

        cdir = cz.census_dir()
        cdir.mkdir(parents=True, exist_ok=True)
        api_run = cdir / "L3-break_rel.jsonl"
        api_rows = make_mock_run(api_run, layer=3, neurons=list(range(16)), n_controls=6, design_name="break_rel", model_id=rt.model_id)
        cz.build_spread(api_run, embedder="words", layout="pca")

        # Clear caches before uncompressed baseline
        atlas_routes._runs_cache.clear()
        atlas_routes._census_cache.clear()
        atlas_routes._rows_cache.clear()
        atlas_routes._tables.clear()
        atlas_routes._census_words.clear()

        units_raw = client.get("/api/atlas/census/units", params={"layer": 3}).json()
        card_raw = client.get("/api/atlas/census/card", params={"layer": 3}).json()
        unit_n7_raw = client.get("/api/atlas/census/unit", params={"layer": 3, "n": 7, "kind": "neuron"}).json()
        unit_c2_raw = client.get("/api/atlas/census/unit", params={"layer": 3, "n": 2, "kind": "random"}).json()
        rollout_0_raw = client.get("/api/atlas/census/rollout", params={"layer": 3, "i": 0}).json()
        rollout_mid_raw = client.get("/api/atlas/census/rollout", params={"layer": 3, "i": len(api_rows) // 2}).json()
        rollout_end_raw = client.get("/api/atlas/census/rollout", params={"layer": 3, "i": len(api_rows) - 1}).json()
        layers_raw = client.get("/api/atlas/census/layers").json()
        levels_raw = client.get("/api/atlas/census/levels").json()
        search_raw = client.get("/api/atlas/census/search", params={"q": "cobalt"}).json()
        spread_raw = client.get("/api/atlas/census/spread", params={"layer": 3}).json()
        units_mtime_before = cz.units_path_of(api_run).stat().st_mtime_ns

        # Compress api_run and delete original `.jsonl` (keep `.units.jsonl` uncompressed!)
        time.sleep(0.02)
        api_zst = cdir / "L3-break_rel.jsonl.zst"
        cs.compress_jsonl_seekable(api_run, api_zst, cs.idx_path_of(api_zst), lines_per_frame=32, level=3)
        cs.verify_zst_roundtrip(api_run, api_zst)
        api_run.unlink()

        atlas_routes._runs_cache.clear()
        atlas_routes._census_cache.clear()
        atlas_routes._rows_cache.clear()
        atlas_routes._tables.clear()
        atlas_routes._census_words.clear()

        arch_zst = client.get("/api/atlas/arch").json()
        health_zst = client.get("/api/health").json()
        units_zst = client.get("/api/atlas/census/units", params={"layer": 3}).json()
        card_zst = client.get("/api/atlas/census/card", params={"layer": 3}).json()
        unit_n7_zst = client.get("/api/atlas/census/unit", params={"layer": 3, "n": 7, "kind": "neuron"}).json()
        unit_c2_zst = client.get("/api/atlas/census/unit", params={"layer": 3, "n": 2, "kind": "random"}).json()
        rollout_0_zst = client.get("/api/atlas/census/rollout", params={"layer": 3, "i": 0}).json()
        rollout_mid_zst = client.get("/api/atlas/census/rollout", params={"layer": 3, "i": len(api_rows) // 2}).json()
        rollout_end_zst = client.get("/api/atlas/census/rollout", params={"layer": 3, "i": len(api_rows) - 1}).json()
        rollout_404_zst = client.get("/api/atlas/census/rollout", params={"layer": 3, "i": len(api_rows) + 10})
        layers_zst = client.get("/api/atlas/census/layers").json()
        levels_zst = client.get("/api/atlas/census/levels").json()
        search_zst = client.get("/api/atlas/census/search", params={"q": "cobalt"}).json()
        spread_zst = client.get("/api/atlas/census/spread", params={"layer": 3}).json()

        check(arch_zst["census"] == {"3": "L3-break_rel.jsonl.zst"}, f"/api/atlas/arch discovers compressed layer ({arch_zst['census']})")
        check(health_zst["atlas"]["census_layers"] == [3], "/api/health lists compressed census layer")
        check(cz.units_path_of(api_zst).stat().st_mtime_ns == units_mtime_before,
              ".units.jsonl stays uncompressed and was NOT spuriously re-ranked after compression")
        check(units_zst == units_raw, "/api/atlas/census/units exact parity")
        check({k: v for k, v in card_zst.items() if k != "run"} == {k: v for k, v in card_raw.items() if k != "run"},
              "/api/atlas/census/card exact parity (except run filename)")
        check(unit_n7_zst["rollouts"] == unit_n7_raw["rollouts"] and unit_n7_zst["baselines"] == unit_n7_raw["baselines"]
              and unit_n7_zst["stats"] == unit_n7_raw["stats"] and unit_n7_zst["rank"] == unit_n7_raw["rank"],
              "/api/atlas/census/unit (neuron) exact parity on compressed layer")
        check(unit_c2_zst["rollouts"] == unit_c2_raw["rollouts"] and unit_c2_zst["stats"] == unit_c2_raw["stats"],
              "/api/atlas/census/unit (random control) exact parity on compressed layer")
        check(rollout_0_zst == rollout_0_raw and rollout_mid_zst == rollout_mid_raw and rollout_end_zst == rollout_end_raw,
              "/api/atlas/census/rollout exact parity at start/mid/end")
        check(rollout_404_zst.status_code == 404, "/api/atlas/census/rollout returns 404 out of range")
        check([{k: v for k, v in r.items() if k != "run"} for r in layers_zst] == [{k: v for k, v in r.items() if k != "run"} for r in layers_raw],
              "/api/atlas/census/layers exact parity")
        check(levels_zst == levels_raw, "/api/atlas/census/levels exact parity")
        check(search_zst == search_raw, "/api/atlas/census/search exact parity")
        check(spread_zst == spread_raw, "/api/atlas/census/spread exact parity")

        # Also test FastAPI routes when `.idx` is deleted (graceful streaming fallback)
        cs.idx_path_of(api_zst).unlink()
        cs.clear_index_cache()
        atlas_routes._rows_cache.clear()
        unit_n7_noidx = client.get("/api/atlas/census/unit", params={"layer": 3, "n": 7, "kind": "neuron"}).json()
        rollout_mid_noidx = client.get("/api/atlas/census/rollout", params={"layer": 3, "i": len(api_rows) // 2}).json()
        check(unit_n7_noidx["rollouts"] == unit_n7_raw["rollouts"] and rollout_mid_noidx == rollout_mid_raw,
              "/api/atlas/census/unit and /rollout work cleanly via fallback without .idx")

        # Guard: take_census refuses appending to compressed run
        refused_append = False
        try:
            cz.take_census(rt, 3, [0], api_zst, p50=10.0, p50_source="test", design_name="main_rel", controls=2, max_new=4, batch=4)
        except ValueError as exc:
            refused_append = "compressed" in str(exc)
        check(refused_append, "take_census refuses appending to .jsonl.zst")
        refused_beside = False
        try:
            cz.take_census(rt, 3, [0], api_run, p50=10.0, p50_source="test", design_name="main_rel", controls=2, max_new=4, batch=4)
        except ValueError as exc:
            refused_beside = ".zst" in str(exc)
        check(refused_beside, "take_census refuses writing .jsonl when .jsonl.zst sits beside it")
        section("5. backend/atlas.py FastAPI routes parity (raw vs .jsonl.zst+.idx vs no-.idx)", before)

        # ------------------------------------------------------------------ 6. compress_census_runs.py CLI
        before = len(failures)
        clidir = TMP / "cli_runs"
        r1 = clidir / "L41-break_rel.jsonl"
        r2 = clidir / "L42-break_rel.jsonl"
        make_mock_run(r1, layer=41, neurons=list(range(12)), n_controls=4, design_name="break_rel")
        make_mock_run(r2, layer=42, neurons=list(range(12)), n_controls=4, design_name="break_rel")
        u1 = cz.write_units(r1)
        u2 = cz.write_units(r2)
        r1_sha, r2_sha = sha256_file(r1), sha256_file(r2)

        # --dry-run
        rc = cli.main(["--runs-dir", str(clidir), "--dry-run", "--delete-original"])
        check(rc == 0 and r1.is_file() and r2.is_file() and not (clidir / "L41-break_rel.jsonl.zst").exists(),
              "CLI --dry-run modifies nothing")

        # --keep-original --jobs 2
        rc = cli.main(["--runs-dir", str(clidir), "--keep-original", "--lines-per-frame", "32", "--jobs", "2"])
        check(rc == 0 and r1.is_file() and r2.is_file()
              and (clidir / "L41-break_rel.jsonl.zst").is_file() and (clidir / "L41-break_rel.jsonl.zst.idx").is_file()
              and (clidir / "L42-break_rel.jsonl.zst").is_file() and (clidir / "L42-break_rel.jsonl.zst.idx").is_file()
              and not (clidir / "L41-break_rel.units.jsonl.zst").exists()
              and u1.is_file() and u2.is_file(),
              "CLI --keep-original --jobs 2 compresses rollouts, keeps originals, skips *.units.jsonl")

        # --verify-only (roundtrip against .jsonl)
        rc = cli.main(["--runs-dir", str(clidir), "--verify-only", "--jobs", "2"])
        check(rc == 0, "CLI --verify-only passes against originals")

        # --delete-original --jobs 2 (reuses & verifies existing .zst, then deletes originals)
        rc = cli.main(["--runs-dir", str(clidir), "--delete-original", "--lines-per-frame", "32", "--jobs", "2"])
        check(rc == 0 and not r1.exists() and not r2.exists()
              and (clidir / "L41-break_rel.jsonl.zst").is_file() and (clidir / "L42-break_rel.jsonl.zst").is_file()
              and u1.is_file() and u2.is_file(),
              "CLI --delete-original verifies and removes original .jsonl while keeping .zst/.idx/.units.jsonl")

        # --verify-only after deletion (standalone mode)
        rc = cli.main(["--runs-dir", str(clidir), "--verify-only", "--jobs", "2"])
        check(rc == 0, "CLI --verify-only passes standalone after originals deleted")
        check(json.loads((clidir / "L41-break_rel.jsonl.zst.idx").read_text())["original_sha256"] == r1_sha
              and json.loads((clidir / "L42-break_rel.jsonl.zst.idx").read_text())["original_sha256"] == r2_sha,
              "CLI recorded exact original SHA-256 hashes")

        # Safety invariant: if verification fails, original .jsonl is NEVER deleted
        sdir = TMP / "safety_runs"
        rs = sdir / "L43-break_rel.jsonl"
        make_mock_run(rs, layer=43, neurons=list(range(6)), n_controls=2, design_name="break_rel")
        orig_verify = cs.verify_zst_roundtrip

        def _failing_verify(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            raise ValueError("injected verification failure")

        cs.verify_zst_roundtrip = _failing_verify  # type: ignore[assignment]
        try:
            rc_fail = cli.main(["--runs-dir", str(sdir), "--delete-original", "--jobs", "1"])
        finally:
            cs.verify_zst_roundtrip = orig_verify  # type: ignore[assignment]
        check(rc_fail != 0 and rs.is_file(), "SAFETY INVARIANT: original .jsonl is NEVER deleted when verification fails")
        section("6. scripts/compress_census_runs.py CLI & safety invariant", before)

    finally:
        shutil.rmtree(TMP, ignore_errors=True)

    print(f"\ncheck_census_compress: {passed} passed, {len(failures)} failed")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
