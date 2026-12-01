#!/usr/bin/env python3
"""Pack, verify, spot-check, judge, and accept Lower-Layer Natural-Firing volunteer bundles (`natural_firing_4c`).

Cleanly separated from `scripts/census_intake.py` (which owns `L30–L59` Push bundles).
Every packed and unpacked JSON/JSONL record is checked with `assert_no_forbidden_keys`
so zero raw corpus text can ever enter a volunteer bundle or accepted census directory.

    nf_intake.py pack --layer 14 --run-dir atlas_data/census/natural_firing/L14 --claim ~/nf/claims/L14.claim --out ~/nf/outbox
    nf_intake.py check ~/Downloads/L14-natural_firing_4c-3f9a1c2e.tar
    nf_intake.py spot atlas_data/census/natural_firing/volunteer/L14-3f9a1c2e --run
    nf_intake.py judge atlas_data/census/natural_firing/volunteer/L14-3f9a1c2e
    nf_intake.py accept atlas_data/census/natural_firing/volunteer/L14-3f9a1c2e
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend import atlas_index as ai  # noqa: E402
from backend import census as cz  # noqa: E402
from backend import lower_census as lc  # noqa: E402
from scripts import nf_board as nfb  # noqa: E402
from scripts.in_use_4c_trial import assert_no_forbidden_keys, sha256_file  # noqa: E402

MAX_BUNDLE_FILE_BYTES = 128_000_000  # NF bundles are typically 2-8 MB compressed
ALLOWED_FILES = {
    "manifest.json",
    "plan.json.zst",
    "plan.sha256",
    "quiets.json.zst",
    "shards.tar.zst",
    "nulls.jsonl.zst",
    "nulls.meta.json",
    "audit.json.zst",
}
OTHER_CLASS_RULES = {
    "max_share_diff": 0.04,
    "max_margin_median_diff": 0.75,
    "min_own_median_mass": 0.90,
}


def work_root() -> Path:
    return ai.atlas_dir() / "census" / "natural_firing" / "volunteer"


def read_claim(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            k, eq, v = line.partition("=")
            if eq:
                out.setdefault(k.strip(), v.strip())
    return out


def _zstd_compress(src: Path, dst: Path) -> None:
    subprocess.run(["zstd", "-q", "-19", "-T0", "-f", "-o", str(dst), str(src)], check=True)
    subprocess.run(["zstd", "-q", "-t", str(dst)], check=True)


def _zstd_decompress(src: Path, dst: Path) -> None:
    subprocess.run(["zstd", "-q", "-d", "-f", "-o", str(dst), str(src)], check=True)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _validate_dir_privacy_and_completeness(run_dir: Path) -> Dict[str, Any]:
    """Verify all phases exist, match plan counts, and contain zero forbidden corpus-text keys."""
    plan_p = run_dir / "plan.json"
    plan_sha_p = run_dir / "plan.sha256"
    quiets_p = run_dir / "quiets.json"
    nulls_p = run_dir / "nulls.jsonl"
    nulls_meta_p = run_dir / "nulls.meta.json"
    audit_p = run_dir / "audit.json"
    for p in (plan_p, plan_sha_p, quiets_p, nulls_p, nulls_meta_p, audit_p):
        if not p.is_file():
            raise SystemExit(f"Missing required artifact: {p}")

    plan = json.loads(plan_p.read_text(encoding="utf-8"))
    assert_no_forbidden_keys(plan)
    plan_sha = sha256_file(plan_p)
    recorded_sha = plan_sha_p.read_text(encoding="utf-8").strip().split()[0]
    if plan_sha != recorded_sha:
        raise SystemExit(f"plan.sha256 mismatch: file={plan_sha} vs recorded={recorded_sha}")

    quiets = json.loads(quiets_p.read_text(encoding="utf-8"))
    assert_no_forbidden_keys(quiets)

    n_shards = int(plan["n_shards"])
    shards_dir = run_dir / "shards"
    seen_idx = set()
    canary_sha = None
    for s in range(n_shards):
        sp = shards_dir / f"shard_{s:03d}.jsonl"
        mp = shards_dir / f"shard_{s:03d}.meta.json"
        if not sp.is_file() or not mp.is_file():
            raise SystemExit(f"Missing shard {s:03d} ({sp} or {mp})")
        meta = json.loads(mp.read_text(encoding="utf-8"))
        assert_no_forbidden_keys(meta)
        if meta.get("shard_sha256") and meta["shard_sha256"] != sha256_file(sp):
            raise SystemExit(f"Shard {s:03d} sha256 mismatch")
        rows = _load_jsonl(sp)
        for r in rows:
            assert_no_forbidden_keys(r)
            seen_idx.add(int(r["idx"]))
        if s == 0:
            can_bytes = "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows[:64]).encode("utf-8")
            canary_sha = hashlib.sha256(can_bytes).hexdigest()
            if meta.get("canary_sha256") and meta["canary_sha256"] != canary_sha:
                raise SystemExit("Shard 0 canary_sha256 mismatch")

    if len(seen_idx) != int(plan["eligible_faces"]):
        raise SystemExit(f"Incomplete shards: {len(seen_idx)} unique faces vs {plan['eligible_faces']} planned")

    null_rows = _load_jsonl(nulls_p)
    for r in null_rows:
        assert_no_forbidden_keys(r)
    if len(null_rows) != len(plan["null_indices"]):
        raise SystemExit(f"Incomplete nulls: {len(null_rows)} vs {len(plan['null_indices'])}")

    audit = json.loads(audit_p.read_text(encoding="utf-8"))
    assert_no_forbidden_keys(audit)
    if len(audit.get("per_face") or []) != len(plan["audit_indices"]):
        raise SystemExit(f"Incomplete audit: {len(audit.get('per_face') or [])} vs {len(plan['audit_indices'])}")

    return {
        "layer": int(plan["layer"]),
        "kit_version": str(plan.get("kit_version", lc.KIT_VERSION)),
        "plan_sha256": plan_sha,
        "canary_sha256": canary_sha,
        "n_shards": n_shards,
        "eligible_faces": int(plan["eligible_faces"]),
    }


def cmd_pack(a: argparse.Namespace) -> int:
    run_dir = Path(a.run_dir).expanduser().resolve()
    claim = read_claim(Path(a.claim).expanduser().resolve())
    if not claim.get("secret") or nfb.claim_code(claim["secret"]) != claim.get("code"):
        raise SystemExit(f"{a.claim} does not hold a valid claim secret/code pair")
    if claim.get("released"):
        raise SystemExit(f"Claim {claim['code']} was released ({claim['released']})")

    info = _validate_dir_privacy_and_completeness(run_dir)
    if int(a.layer) != info["layer"]:
        raise SystemExit(f"--layer {a.layer} does not match plan layer {info['layer']}")

    out_dir = Path(a.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    code = claim["code"]
    kit = nfb.read_nf_kit()

    with tempfile.TemporaryDirectory(prefix=f"nf-pack-L{info['layer']}-") as td:
        stage = Path(td)
        _zstd_compress(run_dir / "plan.json", stage / "plan.json.zst")
        shutil.copy2(run_dir / "plan.sha256", stage / "plan.sha256")
        _zstd_compress(run_dir / "quiets.json", stage / "quiets.json.zst")
        _zstd_compress(run_dir / "nulls.jsonl", stage / "nulls.jsonl.zst")
        shutil.copy2(run_dir / "nulls.meta.json", stage / "nulls.meta.json")
        _zstd_compress(run_dir / "audit.json", stage / "audit.json.zst")

        # Pack shards/ deterministically into shards.tar then zstd
        shards_tar = stage / "shards.tar"
        with tarfile.open(shards_tar, "w", format=tarfile.PAX_FORMAT) as tf:
            for p in sorted((run_dir / "shards").iterdir()):
                if not p.is_file() or p.name.startswith("."):
                    continue
                ti = tf.gettarinfo(str(p), arcname=p.name)
                ti.uid = ti.gid = 0
                ti.uname = ti.gname = ""
                with p.open("rb") as fh:
                    tf.addfile(ti, fh)
        _zstd_compress(shards_tar, stage / "shards.tar.zst")
        shards_tar.unlink()

        payload_files = sorted(p for p in stage.iterdir() if p.is_file())
        manifest = {
            "what": f"layer {info['layer']} natural-firing census ({lc.TRACK_NAME}), zero raw corpus text",
            "track": lc.TRACK_NAME,
            "kit": str(kit.get("NF_KIT", info["kit_version"])),
            "layer": info["layer"],
            "claim": code,
            "secret": claim["secret"],
            "name": claim.get("name") or "anon",
            "card": claim.get("card") or "",
            "plan_sha256": info["plan_sha256"],
            "canary_sha256": info["canary_sha256"],
            "eligible_faces": info["eligible_faces"],
            "n_shards": info["n_shards"],
            "packed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in payload_files},
        }
        assert_no_forbidden_keys(manifest)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        tar_p = out_dir / f"L{info['layer']}-{lc.TRACK_NAME}-{code}.tar"
        with tarfile.open(tar_p, "w", format=tarfile.PAX_FORMAT) as tf:
            for p in [stage / "manifest.json"] + payload_files:
                ti = tf.gettarinfo(str(p), arcname=p.name)
                ti.uid = ti.gid = 0
                ti.uname = ti.gname = ""
                with p.open("rb") as fh:
                    tf.addfile(ti, fh)

    sha = sha256_file(tar_p)
    mb = tar_p.stat().st_size / 1e6
    print(f"-> {tar_p} ({mb:.2f} MB, sha256 {sha})")
    print("\n" + nfb.format_nf_line("DONE", info["layer"], claim=code, sha256=sha[:16], size=f"{mb:.1f}MB", link="PASTE_LINK_HERE") + "\n")
    return 0


def _safe_unpack(tar_path: Path, dest: Path) -> Dict[str, Path]:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with tarfile.open(tar_path, "r:") as tf:
        members = tf.getmembers()
        names = [m.name for m in members]
        if len(names) != len(set(names)):
            raise SystemExit("Bundle contains duplicate filenames")
        for m in members:
            if not m.isreg() or "/" in m.name or m.name not in ALLOWED_FILES:
                raise SystemExit(f"Disallowed file in bundle: {m.name!r}")
            if m.size > MAX_BUNDLE_FILE_BYTES:
                raise SystemExit(f"{m.name} exceeds max allowed size ({m.size:,} > {MAX_BUNDLE_FILE_BYTES:,})")
        tf.extractall(dest, members=members, filter="data")
    return {n: dest / n for n in names}


def _set_board(board_path: str, code: str, state: str, note: str) -> None:
    if not board_path or not Path(board_path).exists():
        return
    subprocess.run(
        [sys.executable, "-I", str(ROOT_DIR / "scripts" / "nf_board.py"), "--board", board_path, "set", code, state, "--note", note],
        check=False,
    )


def cmd_check(a: argparse.Namespace) -> int:
    tar_path = Path(a.bundle).expanduser().resolve()
    m = re.fullmatch(r"L(\d{1,2})-natural_firing_4c-([0-9a-f]{8})\.tar", tar_path.name)
    if not m:
        raise SystemExit(f"Unexpected bundle filename: {tar_path.name}")
    layer_f, code_f = int(m.group(1)), m.group(2)
    work = Path(a.work) if a.work else (work_root() / f"L{layer_f}-{code_f}")
    files = _safe_unpack(tar_path, work / "bundle")
    man = json.loads(files["manifest.json"].read_text(encoding="utf-8"))
    assert_no_forbidden_keys(man)

    fails: List[str] = []
    layer, code = int(man.get("layer", -1)), str(man.get("claim", ""))
    if (layer, code) != (layer_f, code_f):
        fails.append("manifest layer/claim does not match bundle filename")
    secret_ok = nfb.claim_code(str(man.get("secret", ""))) == code
    if not secret_ok:
        fails.append("manifest secret does not match claim code")
    for fname, want in (man.get("files") or {}).items():
        p = files.get(fname)
        if p is None:
            fails.append(f"missing manifest file {fname}")
        elif p.stat().st_size != want.get("bytes") or sha256_file(p) != want.get("sha256"):
            fails.append(f"size/sha256 mismatch on {fname}")

    run_dir = work / "unpacked"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    if not fails:
        _zstd_decompress(files["plan.json.zst"], run_dir / "plan.json")
        shutil.copy2(files["plan.sha256"], run_dir / "plan.sha256")
        _zstd_decompress(files["quiets.json.zst"], run_dir / "quiets.json")
        _zstd_decompress(files["nulls.jsonl.zst"], run_dir / "nulls.jsonl")
        shutil.copy2(files["nulls.meta.json"], run_dir / "nulls.meta.json")
        _zstd_decompress(files["audit.json.zst"], run_dir / "audit.json")
        shards_tar = run_dir / "shards.tar"
        _zstd_decompress(files["shards.tar.zst"], shards_tar)
        (run_dir / "shards").mkdir(parents=True)
        with tarfile.open(shards_tar, "r:") as tf:
            for mem in tf.getmembers():
                if not mem.isreg() or "/" in mem.name or not re.fullmatch(r"shard_\d{3}\.(jsonl|meta\.json)", mem.name):
                    raise SystemExit(f"Disallowed shard member: {mem.name!r}")
            tf.extractall(run_dir / "shards", filter="data")
        shards_tar.unlink()
        try:
            info = _validate_dir_privacy_and_completeness(run_dir)
        except SystemExit as exc:
            fails.append(str(exc))
            info = {}
    else:
        info = {}

    seed = int.from_bytes(os.urandom(8), "big")
    n_shards = int(info.get("n_shards", 0))
    spot_shards = [0]
    if n_shards > 1:
        extra = random.Random(seed).sample(range(1, n_shards), min(1, n_shards - 1))
        spot_shards.extend(extra)

    out = {
        "bundle": tar_path.name,
        "bundle_sha256": sha256_file(tar_path),
        "layer": layer,
        "claim": code,
        "name": str(man.get("name", "anon"))[:24],
        "card": str(man.get("card", ""))[:64],
        "kit": str(man.get("kit", "")),
        "secret_ok": secret_ok,
        "plan_sha256": info.get("plan_sha256"),
        "canary_sha256": info.get("canary_sha256"),
        "spot": {"shards": sorted(spot_shards), "seed": seed},
        "fails": fails,
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    cz.write_json_atomic(work / "check.json", out)
    if fails:
        for f in fails:
            print(f"FAIL: {f}")
        if secret_ok:
            _set_board(a.board, code, "rejected", "; ".join(fails)[:140])
        return 1
    print(f"OK L{layer} ({code}, {out['name']}): privacy & completeness verified; spot shards {out['spot']['shards']}")
    _set_board(a.board, code, "checking", f"check passed; spot shards {out['spot']['shards']} next")
    return 0


def cmd_spot(a: argparse.Namespace) -> int:
    work = Path(a.work).expanduser().resolve()
    chk = json.loads((work / "check.json").read_text(encoding="utf-8"))
    if chk["fails"]:
        raise SystemExit("Bundle failed check; refusing spot-check")
    spot_dir = work / "spot"
    spot_dir.mkdir(parents=True, exist_ok=True)
    # Copy plan + quiets into spot_dir so lower_census_run re-executes selected shards cleanly on home GPU
    shutil.copy2(work / "unpacked" / "plan.json", spot_dir / "plan.json")
    shutil.copy2(work / "unpacked" / "plan.sha256", spot_dir / "plan.sha256")
    shutil.copy2(work / "unpacked" / "quiets.json", spot_dir / "quiets.json")
    cmds = [
        [sys.executable, "-I", str(ROOT_DIR / "scripts" / "lower_census_run.py"),
         "--layer", str(chk["layer"]), "--phase", "shards",
         "--shard-start", str(s), "--shard-end", str(s + 1),
         "--out-dir", str(spot_dir)]
        for s in chk["spot"]["shards"]
    ]
    if not a.run:
        for c in cmds:
            print("  " + " ".join(c))
        return 0
    for c in cmds:
        print("$ " + " ".join(c), flush=True)
        if subprocess.run(c, cwd=ROOT_DIR).returncode != 0:
            return 1
    print(f"-> {spot_dir}: next nf_intake.py judge {work}")
    return 0


def cmd_judge(a: argparse.Namespace) -> int:
    work = Path(a.work).expanduser().resolve()
    chk = json.loads((work / "check.json").read_text(encoding="utf-8"))
    spot_shards = chk["spot"]["shards"]
    theirs_rows: List[Dict[str, Any]] = []
    ours_rows: List[Dict[str, Any]] = []
    for s in spot_shards:
        tp = work / "unpacked" / "shards" / f"shard_{s:03d}.jsonl"
        op = work / "spot" / "shards" / f"shard_{s:03d}.jsonl"
        if not op.is_file():
            raise SystemExit(f"Missing home spot shard {op}: run nf_intake.py spot {work} --run")
        theirs_rows.extend(_load_jsonl(tp))
        ours_rows.extend(_load_jsonl(op))

    t_by = {int(r["idx"]): r for r in theirs_rows}
    o_by = {int(r["idx"]): r for r in ours_rows}
    if set(t_by) != set(o_by):
        raise SystemExit("Spot shard face index sets differ")

    exact_match = all(t_by[i] == o_by[i] for i in o_by)
    home_can_meta = json.loads((work / "spot" / "shards" / "shard_000.meta.json").read_text(encoding="utf-8"))
    same_canary = home_can_meta.get("canary_sha256") == chk.get("canary_sha256")
    bits = "home" if same_canary else "own"

    t_share = sum(r["own_right"] for r in theirs_rows) / max(sum(r["n_items"] for r in theirs_rows), 1)
    o_share = sum(r["own_right"] for r in ours_rows) / max(sum(r["n_items"] for r in ours_rows), 1)
    share_diff = abs(t_share - o_share)
    m_diffs = sorted(abs(float(t_by[i]["own_margin"]) - float(o_by[i]["own_margin"])) for i in o_by)
    med_m_diff = m_diffs[len(m_diffs) // 2] if m_diffs else 0.0
    t_masses = sorted(float(r["own_median_mass"]) for r in theirs_rows)
    t_med_mass = t_masses[len(t_masses) // 2] if t_masses else 0.0

    why: List[str] = []
    if bits == "home":
        if not exact_match:
            why.append("home-bit canary matched, but spot shard rows are not bit-for-bit identical")
    else:
        if share_diff > OTHER_CLASS_RULES["max_share_diff"]:
            why.append(f"|own_share diff| {share_diff:.4f} > {OTHER_CLASS_RULES['max_share_diff']}")
        if med_m_diff > OTHER_CLASS_RULES["max_margin_median_diff"]:
            why.append(f"median |margin diff| {med_m_diff:.3f} > {OTHER_CLASS_RULES['max_margin_median_diff']}")
        if t_med_mass < OTHER_CLASS_RULES["min_own_median_mass"]:
            why.append(f"own_median_mass {t_med_mass:.4f} < {OTHER_CLASS_RULES['min_own_median_mass']}")

    ok = not why
    verdict = {
        "layer": chk["layer"],
        "claim": chk["claim"],
        "bits": bits,
        "card": chk.get("card"),
        "spot_faces": len(ours_rows),
        "exact_match": exact_match,
        "theirs_share": round(t_share, 4),
        "ours_share": round(o_share, 4),
        "share_diff": round(share_diff, 4),
        "median_margin_diff": round(med_m_diff, 4),
        "theirs_median_mass": round(t_med_mass, 4),
        "accepted": ok,
        "why_not": why,
        "judged_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    cz.write_json_atomic(work / "verdict.json", verdict)
    if ok:
        print(f"ACCEPTED L{chk['layer']} ({bits} bits, exact={exact_match}, share_diff={share_diff:.4f}, med_m_diff={med_m_diff:.3f})")
        _set_board(a.board, chk["claim"], "checking", f"spot-checked ({bits} bits); accept next")
    else:
        for w in why:
            print(f"REJECTED: {w}")
        _set_board(a.board, chk["claim"], "rejected", "; ".join(why)[:140])
    return 0 if ok else 1


def cmd_accept(a: argparse.Namespace) -> int:
    work = Path(a.work).expanduser().resolve()
    chk = json.loads((work / "check.json").read_text(encoding="utf-8"))
    ver = json.loads((work / "verdict.json").read_text(encoding="utf-8"))
    if chk["fails"] or not ver.get("accepted"):
        raise SystemExit("Only a bundle that passed check and judge can be accepted")

    dest = Path(a.into).expanduser().resolve() if a.into else (ai.atlas_dir() / "census" / "natural_firing" / f"L{chk['layer']}")
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"Destination {dest} is non-empty; refusing overwrite")
    shutil.copytree(work / "unpacked", dest, dirs_exist_ok=True)
    prov = {
        "track": lc.TRACK_NAME,
        "kit": chk.get("kit"),
        "layer": chk["layer"],
        "name": chk["name"],
        "claim": chk["claim"],
        "card": chk.get("card"),
        "bits": ver["bits"],
        "bundle": chk["bundle"],
        "bundle_sha256": chk["bundle_sha256"],
        "check": chk,
        "verdict": ver,
        "accepted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    cz.write_json_atomic(dest / "provenance.json", prov)

    results_dir = Path(a.results_dir).expanduser().resolve() if a.results_dir else (ROOT_DIR / "experiments" / "results" / "lower_whole_pilot")
    plan = json.loads((dest / "plan.json").read_text(encoding="utf-8"))
    summary = lc.read_whole_layer(plan, dest, results_dir)
    y = summary["yield_whole"]
    note = (
        f"{ver['bits']} bits ({chk.get('card')}), spot-checked; "
        f"{y['emp_q05_count']:,} ({100*y['emp_q05_of_layer']:.1f}%) emp_q<=0.05, "
        f"{y['margin_fdp05_count']:,} ({100*y['margin_fdp05_of_layer']:.1f}%) margin_fdp05"
    )
    _set_board(a.board, chk["claim"], "accepted", note)
    print(f"-> Accepted L{chk['layer']} into {dest}; summary in {results_dir}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Natural-Firing volunteer bundle pack/check/spot/judge/accept")
    ap.add_argument("--board", default=str(nfb.NF_BOARD))
    sub = ap.add_subparsers(dest="cmd", required=True)
    pk = sub.add_parser("pack")
    pk.add_argument("--layer", type=int, required=True)
    pk.add_argument("--run-dir", required=True)
    pk.add_argument("--claim", required=True)
    pk.add_argument("--out", required=True)
    ck = sub.add_parser("check")
    ck.add_argument("bundle")
    ck.add_argument("--work", default="")
    sp = sub.add_parser("spot")
    sp.add_argument("work")
    sp.add_argument("--run", action="store_true")
    jg = sub.add_parser("judge")
    jg.add_argument("work")
    ac = sub.add_parser("accept")
    ac.add_argument("work")
    ac.add_argument("--into", default="")
    ac.add_argument("--results-dir", default="")
    a = ap.parse_args(argv)
    return {"pack": cmd_pack, "check": cmd_check, "spot": cmd_spot, "judge": cmd_judge, "accept": cmd_accept}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
