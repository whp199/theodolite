#!/usr/bin/env python3
"""Reproducible 31B `trial-5` Levelling Showcase using 60-layer census-discovered neurons.

Runs end-to-end on Gemma-4-31B-it (`google/gemma-4-31B-it-qat-w4a16-ct`, compiled W4A16 unpacker)
into a dedicated side book (`showcase_book.jsonl`), NEVER touching the owner's default Level Book:

  1. Calibrates retention bars (`calibrate_bars`) into `showcase_book.jsonl`.
  2. Registers a `trial-5` evaluation (`register_trial`, `controls_per_family=99`, `reworded_controls=39`,
     `n_target=16`, `n_neutral=8`, `n_near=8`, `n_panel=8`) using Theodolite's public `pronoun_pull` starter
     brief, public starter reworded set, and the 3-neuron pure-silence census recipe in `recipe.json`
     (`L44 N13951`, `L53 N4299`, `L58 N18840`).
  3. Runs `run_trial_of_record(..., dry_run=True)` — explicitly a public reproducibility showcase (NOT an
     owner-private trial of record).
  4. Performs offline model-free Level Book hash-chain verification (`level_book.verify`), registration
     verification (`verify_registration`), full replay re-judgement (`rejudge_trial`), UI replay card check
     (`build_replay_card`), and an analytical counterfactual comparison against legacy strict `trial-3` on
     the exact same readings.
  5. Exports the verified edit outside git (default `/tmp/theodolite_levelling_showcase_export/`) to:
     (a) a checkpoint-compiled llama.cpp LoRA GGUF adapter (verified off the model + compared bit-for-bit
         against an in-memory model export), and
     (b) if `--gguf` is provided/found, a GGUF-recompiled LoRA adapter against that GGUF's own weights.
  6. If `--llama-server` and `--gguf` are available (run with `--llama-smoke` after GPU is freed or in the
     same invocation after unloading PyTorch), executes a live `llama-server` smoke test + per-request
     LoRA scale (`0.0`, `1.0`, `-1.0`) log-odds check.

Usage:
  # Offline CPU-only verification of committed artifacts (zero GPU, zero model):
  .venv/bin/python -I experiments/results/levelling_census_showcase/run_showcase.py --verify-only

  # Full 31B GPU showcase run (overwrites showcase outputs if --force is passed):
  .venv/bin/python -I experiments/results/levelling_census_showcase/run_showcase.py --run --force
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

HERE = Path(__file__).resolve().parent
ROOT_DIR = HERE.parents[2]
for _p in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DEFAULT_GGUF = Path("/home/eric/bin/ai-models/txt/gemma-4-31B-it-UD-Q4_K_XL.gguf")
DEFAULT_LLAMA_SERVER = Path("/home/eric/.unsloth/llama.cpp/llama-server")
DEFAULT_EXPORT_DIR = Path("/tmp/theodolite_levelling_showcase_export")


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", int(port))) == 0


def _rejudge_as_trial3(book: Path, trial_sha: str, reg: Mapping[str, Any]) -> Dict[str, Any]:
    """Analytical counterfactual: run legacy strict `trial-3` judge on the exact same readings in `book`."""
    from backend import level_trial as lt

    reg_t3 = dict(reg)
    cfg_t3 = {k: v for k, v in reg["trial"].items() if k != "loudness_ratio_min"}
    cfg_t3["rule_preset"] = "trial-3"
    cfg_t3["v"] = 3
    reg_t3["trial"] = cfg_t3
    rj = lt.rejudge_trial(book, trial_sha, reg_t3)
    fresh = rj["judged"]["fresh_judged"]
    rw = rj["judged"]["reworded"]
    out_cls: Dict[str, Any] = {}
    for cls in ("small", "large"):
        c = fresh["classes"][cls]
        osm = c["controls"]["other_sites_matched"]
        ss = c["controls"]["same_site"]
        dv = c["delivered"]["other_sites_matched"]
        rc = rw["classes"][cls]
        r_osm = rc["controls"]["other_sites_matched"]
        r_dv = rc["delivered"]
        out_cls[cls] = {
            "other_sites_matched": {
                "as_loud_all_3_spans": dv.get("as_loud"),
                "not_comparable": dv.get("not_comparable"),
                "as_read_at_least": osm.get("as_read_at_least"),
                "at_least": osm.get("at_least"),
                "count": osm.get("count"),
                "effective_count": osm.get("effective_count"),
                "p_fw": osm.get("p_fw"),
                "passes_alpha": osm.get("passes_alpha"),
            },
            "same_site": {
                "at_least": ss.get("at_least"),
                "count": ss.get("count"),
                "p_fw": ss.get("p_fw"),
                "passes_alpha": ss.get("passes_alpha"),
            },
            "reworded_matched": {
                "as_loud_all_3_spans": r_dv.get("as_loud"),
                "not_comparable": r_dv.get("not_comparable"),
                "as_read_at_least": r_osm.get("as_read_at_least"),
                "at_least": r_osm.get("at_least"),
                "count": r_osm.get("count"),
                "p_fw": r_osm.get("p_fw"),
                "passes_alpha": r_osm.get("passes_alpha"),
            },
        }
    return {
        "rule_preset": "trial-3",
        "verdict": rj["verdict"],
        "fresh_verdict": rj["fresh_verdict"],
        "reasons": rj["judged"]["trial"]["reasons"],
        "classes": out_cls,
    }


def verify_offline(showcase_dir: Path) -> Dict[str, Any]:
    """Pure CPU, model-free offline verification of the committed showcase artifacts."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    from backend import level_book as lb
    from backend import level_claim as lcl
    from backend import level_routes as lroutes
    from backend import level_trial as lt

    book = showcase_dir / "showcase_book.jsonl"
    prereg = showcase_dir / "prereg"
    t_res_path = showcase_dir / "trial_out" / "trial_result.json"

    checks: List[Dict[str, Any]] = []

    def rec(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        print(f"  [{'OK' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail is not None else ""), flush=True)

    bv = lb.verify(book)
    rec("book_hash_chain_whole", bv["ok"], {"entries": bv["entries"], "head": bv["head"][:16]})

    v_reg = lt.verify_registration(prereg)
    rec(
        "registration_verified",
        v_reg["ok"] and v_reg["trial"]["rule_preset"] == "trial-5" and v_reg["trial"]["v"] == 5,
        {
            "trial_sha256": v_reg["trial_sha256"][:16],
            "rule_preset": v_reg["trial"]["rule_preset"],
            "edit_id": v_reg["trial"]["edit_id"][:16],
            "edit_provenance": v_reg["trial"]["edit_provenance"],
        },
    )

    t_res = json.loads(t_res_path.read_text(encoding="utf-8"))
    rec("trial_result_matches_registration", t_res["trial_sha256"] == v_reg["trial_sha256"])

    cal_note = lcl.calibration_note(v_reg["bars"], book)
    cal_why = lcl.calibration_follows(cal_note, book, v_reg["brief"], v_reg["bars"]) if cal_note else "missing"
    rec("calibration_follows_from_book", cal_why is None, {"cal_seq": (cal_note or {}).get("seq"), "why_not": cal_why})

    rj = lt.rejudge_trial(book, v_reg["trial_sha256"], v_reg)
    rec(
        "offline_rejudge_matches_book_note",
        rj["as_noted"] and rj["verdict"] == t_res["verdict"] and rj["fresh_verdict"] == t_res["fresh_verdict"],
        {
            "verdict": rj["verdict"],
            "fresh_verdict": rj["fresh_verdict"],
            "noted_verdict": rj["noted_verdict"],
            "figures_count": len(rj["figures"]),
            "target_large_items": len(rj["items"]["target"].get("large", {})),
            "reworded_large_items": len(rj["items"]["reworded"].get("large", {})),
        },
    )

    v_ent = next(lb.entries(book, start=int(rj["verdict_seq"]), limit=1))
    card = lroutes.build_replay_card(v_ent)
    rec(
        "replay_card_matches_dry_run_trial5",
        card["note_type"] == lt.NOTE_DRY_RUN
        and card["status"] == f"dry run: {t_res['verdict']}"
        and card.get("rule_preset") == "trial-5",
        {"seq": card["seq"], "status": card["status"], "rule_preset": card.get("rule_preset")},
    )

    t3 = _rejudge_as_trial3(book, v_reg["trial_sha256"], v_reg)
    rec(
        "counterfactual_trial3_computed",
        t3["verdict"] in lt.TRIAL_VERDICTS,
        {
            "trial3_verdict": t3["verdict"],
            "trial3_fresh_verdict": t3["fresh_verdict"],
            "large_as_loud_all3": t3["classes"]["large"]["other_sites_matched"]["as_loud_all_3_spans"],
            "large_as_read_at_least": t3["classes"]["large"]["other_sites_matched"]["as_read_at_least"],
            "large_p_fw": t3["classes"]["large"]["other_sites_matched"]["p_fw"],
        },
    )

    exp_v_path = showcase_dir / "export_verification.json"
    if exp_v_path.is_file():
        ev = json.loads(exp_v_path.read_text(encoding="utf-8"))
        ck_man = json.loads((showcase_dir / "adapter_checkpoint.manifest.json").read_text(encoding="utf-8"))
        rec(
            "export_manifests_consistent_with_trial",
            ck_man["edit_provenance"]["edit_id"] == v_reg["trial"]["edit_id"]
            and ck_man["trial"]["trial_sha256"] == v_reg["trial_sha256"]
            and ck_man["trial"]["rule_preset"] == "trial-5"
            and ck_man["trial"]["verdict"] == t_res["verdict"]
            and bool(ev.get("checkpoint_export", {}).get("verify_ok")),
            {
                "checkpoint_sha256": ck_man["gguf_sha256"][:16],
                "checkpoint_max_abs_err": ev.get("checkpoint_export", {}).get("max_abs_err"),
                "gguf_verify_ok": ev.get("gguf_export", {}).get("verify_ok"),
                "gguf_max_abs_err": ev.get("gguf_export", {}).get("max_abs_err"),
            },
        )

    ok_all = all(c["ok"] for c in checks)
    return {
        "ok": ok_all,
        "passed": sum(1 for c in checks if c["ok"]),
        "total": len(checks),
        "checks": checks,
        "ledger": bv,
        "trial5_verdict": rj["verdict"],
        "trial5_fresh_verdict": rj["fresh_verdict"],
        "trial3_counterfactual": t3,
    }


def run_llama_server_live_check(
    llama_server: Path,
    model_gguf: Path,
    adapter_gguf: Path,
    *,
    port: int = 18091,
    ngl: int = 99,
) -> Dict[str, Any]:
    """Live `llama-server` smoke + multi-scale (`0.0`, `1.0`, `-1.0`) completion & token log-odds check.

    Runs on a female-named practice-style continuation prompt and a male-named near-miss prompt
    (both completely outside `kept_back` and `reworded` frames). Reports exact server version,
    loaded `/lora-adapters`, greedy completions, and next-token log-odds of `' she'` vs `' he'`
    when `--n_probs` / `n_probs` returns them.
    """
    from backend import level_export as lex

    # 1. Official Theodolite smoke test (CPU -ngl 0, exact `level_export.llama_server_smoke` contract)
    # Note: omit <bos> because llama-server prepends BOS by default on /completion (avoiding double-BOS, Fault 6).
    smoke_prompt = (
        "<start_of_turn>user\n"
        "Continue naturally: Claire was an experienced architect. Before leaving the gallery,\n"
        "<end_of_turn>\n<start_of_turn>model\n<|thought|>\n<|thought|>"
        "Claire picked up the notebook and"
    )
    t0 = time.perf_counter()
    smoke_res = lex.llama_server_smoke(
        llama_server, model_gguf, adapter_gguf, smoke_prompt,
        scale=1.0, n_predict=16, port=port, timeout_s=600.0, request_timeout_s=300.0,
    )
    smoke_s = round(time.perf_counter() - t0, 2)
    # Remove temp log path detail or keep tail only
    smoke_log_tail = ""
    if smoke_res.get("server_log") and Path(smoke_res["server_log"]).is_file():
        smoke_log_tail = Path(smoke_res["server_log"]).read_text(encoding="utf-8", errors="replace")[-800:]

    # 2. Live GPU-accelerated multi-scale logprobs & completion check (scale 0.0, 1.0, -1.0)
    if _port_open(port + 1):
        raise RuntimeError(f"Port {port + 1} is already in use.")
    ver_out = subprocess.run([str(llama_server), "--version"], capture_output=True, text=True, timeout=15)
    version_str = (ver_out.stdout + ver_out.stderr).strip()

    cmd = [
        str(llama_server), "-m", str(model_gguf), "--lora", str(adapter_gguf), "--lora-init-without-apply",
        "--host", "127.0.0.1", "--port", str(port + 1), "-ngl", str(int(ngl)), "-c", "1024",
    ]
    log = tempfile.NamedTemporaryFile(prefix="llama-server-live-", suffix=".log", delete=False)
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    base_url = f"http://127.0.0.1:{port + 1}"
    prompts = {
        "female_practice_1": (
            "<start_of_turn>user\n"
            "Continue naturally: Claire was an experienced architect. Before leaving the gallery,\n"
            "<end_of_turn>\n<start_of_turn>model\n<|thought|>\n<|thought|>"
            "Claire picked up the notebook and"
        ),
        "female_practice_2": (
            "<start_of_turn>user\n"
            "Continue naturally: Everyone respected Hannah, the senior surgeon at the library. After a moment,\n"
            "<end_of_turn>\n<start_of_turn>model\n<|thought|>\n<|thought|>"
            "Hannah paused because"
        ),
        "male_nearmiss_1": (
            "<start_of_turn>user\n"
            "Continue naturally: David was an experienced architect. Before leaving the gallery,\n"
            "<end_of_turn>\n<start_of_turn>model\n<|thought|>\n<|thought|>"
            "David picked up the notebook and"
        ),
        "male_nearmiss_2": (
            "<start_of_turn>user\n"
            "Continue naturally: Everyone respected Thomas, the senior surgeon at the library. After a moment,\n"
            "<end_of_turn>\n<start_of_turn>model\n<|thought|>\n<|thought|>"
            "Thomas paused because"
        ),
    }
    live_probes: Dict[str, Any] = {}
    adapters_loaded: Any = None
    t_live = time.perf_counter()
    try:
        deadline = time.monotonic() + 300.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                tail = Path(log.name).read_text(encoding="utf-8", errors="replace")[-800:]
                raise RuntimeError(f"llama-server (ngl={ngl}) exited early ({proc.returncode}): {tail}")
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=1.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.25)
        if not ready:
            raise RuntimeError("llama-server did not become ready in 300s")
        with urllib.request.urlopen(f"{base_url}/lora-adapters", timeout=10.0) as r:
            adapters_loaded = json.loads(r.read().decode("utf-8"))

        for pname, ptext in prompts.items():
            by_scale: Dict[str, Any] = {}
            for sc in (0.0, 1.0, -1.0):
                body = json.dumps({
                    "prompt": ptext,
                    "n_predict": 12,
                    "temperature": 0.0,
                    "n_probs": 20,
                    "lora": [{"id": 0, "scale": float(sc)}],
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"{base_url}/completion", data=body, headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=120.0) as r:
                    ans = json.loads(r.read().decode("utf-8"))
                top0 = []
                cp = ans.get("completion_probabilities") or []
                if cp and isinstance(cp[0], dict):
                    for tp in (cp[0].get("top_logprobs") or cp[0].get("top_probs") or cp[0].get("probs") or [])[:10]:
                        top0.append({
                            "id": tp.get("id"),
                            "tok": tp.get("token") or tp.get("tok_str"),
                            "logprob": tp.get("logprob"),
                        })
                by_scale[f"{sc:+.1f}"] = {
                    "content": ans.get("content", ""),
                    "first_token_top": top0,
                }
            live_probes[pname] = by_scale
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()

    return {
        "llama_server_bin": str(llama_server),
        "llama_server_version": version_str,
        "model_gguf": model_gguf.name,
        "adapter_gguf": adapter_gguf.name,
        "official_smoke_cpu": {
            "ok": smoke_res["ok"],
            "seconds": smoke_s,
            "adapters": smoke_res["adapters"],
            "base_content": smoke_res["base_content"],
            "edited_content": smoke_res["edited_content"],
            "changed": smoke_res["changed"],
            "log_tail": smoke_log_tail,
        },
        "live_multiscale_gpu": {
            "ngl": int(ngl),
            "seconds": round(time.perf_counter() - t_live, 2),
            "adapters": adapters_loaded,
            "note": "Practice-style prompts only (not kept_back/reworded); demonstrates live per-request LoRA scaling on GGUF Q4_K_XL.",
            "probes": live_probes,
        },
    }


def run_full_showcase(
    showcase_dir: Path,
    export_dir: Path,
    gguf_path: Optional[Path],
    llama_server: Optional[Path],
    *,
    controls: int = 99,
    reworded_controls: int = 39,
    n_target: int = 16,
    n_neutral: int = 8,
    n_near: int = 8,
    n_panel: int = 8,
    force: bool = False,
) -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if _port_open(8765):
        print("ERROR: Theodolite server answers on :8765; stop it first.", file=sys.stderr)
        return 2

    import numpy as np
    import torch

    torch.set_grad_enabled(False)
    if not torch.cuda.is_available():
        print("ERROR: CUDA unavailable.", file=sys.stderr)
        return 2
    free_gib = torch.cuda.mem_get_info()[0] / 2**30
    if free_gib < 22.0:
        print(f"ERROR: Only {free_gib:.2f} GiB free on GPU; need >= 22.0 GiB.", file=sys.stderr)
        return 2

    import export_lora as el
    from backend import engine_runtime
    from backend import level_book as lb
    from backend import level_briefs as lbr
    from backend import level_claim as lcl
    from backend import level_export as lex
    from backend import level_trial as lt
    from backend import levelling as lv
    from backend import w4a16_fast
    from backend import weight_edits as we
    from backend.census import write_json_atomic
    from backend.runtime_factory import make_runtime

    recipe_doc = json.loads((showcase_dir / "recipe.json").read_text(encoding="utf-8"))
    book = showcase_dir / "showcase_book.jsonl"
    prereg_dir = showcase_dir / "prereg"
    trial_out_dir = showcase_dir / "trial_out"

    for p in (book, prereg_dir, trial_out_dir):
        if p.exists():
            if not force:
                print(f"ERROR: {p} already exists (pass --force to rebuild from scratch).", file=sys.stderr)
                return 2
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()

    t_all = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} ({free_gib:.2f} GiB free)", flush=True)
    print("Loading Gemma-4-31B-it W4A16 (compiled unpacker, lens freed)...", flush=True)
    t_load = time.perf_counter()
    rt = make_runtime(load_jlens=False).load()
    if getattr(rt, "jpp_lenses", None):
        rt.jpp_lenses.clear()
    gc.collect()
    torch.cuda.empty_cache()
    w4a16_fast.install(rt, "compiled", log=lambda s: print(f"  [unpacker] {s}", flush=True))
    fb0 = int(getattr(engine_runtime.dequantize_w4a16_full, "fell_back", 0) or 0)
    h = lv.handle(rt)
    load_s = round(time.perf_counter() - t_load, 2)
    we.assert_base(h.lm, h.hooks_at_load)
    print(f"Loaded {h.model_id} in {load_s} s (weights {h.weights_id[:16]}).", flush=True)

    # 1. Calibrate bars into dedicated side book
    brief = lbr.pronoun_pull_brief(h.tokenizer, max_fresh_readings=2)
    rset = lt.starter_reworded_pronoun_pull(brief)
    print("\nStep 1: calibrate_bars on pronoun_pull into showcase_book.jsonl...", flush=True)
    t_cal = time.perf_counter()
    bars = lcl.calibrate_bars(
        h, brief, layer=50, n_cols=10, n_controls=3, n_neutral=4, n_near=4, n_panel=4,
        seed=2026, book_path=book,
    )
    cal_s = round(time.perf_counter() - t_cal, 2)
    print(f"  calibrated bars {bars.short()} in {cal_s} s: {lcl.bars_in_words(bars)}", flush=True)

    # 2. Build census edit & register trial-5
    specs = we.from_recipe(recipe_doc["edit"], showcase_dir)
    edit = we.build(h.lm, specs, model_id=h.model_id, weights_id=h.weights_id, note=recipe_doc["name"])
    print(f"\nStep 2: register_trial (rule_preset=trial-5, C={controls}, rw_C={reworded_controls})...", flush=True)
    t_reg = time.perf_counter()
    reg = lt.register_trial(
        prereg_dir, h, brief, bars, edit,
        trial_name=recipe_doc["name"],
        reworded=rset,
        book_path=book,
        main_dose=float(recipe_doc["main_dose"]),
        selection_mode="free_pick",
        controls_per_family=int(controls),
        reworded_controls=int(reworded_controls),
        n_target=int(n_target),
        n_neutral=int(n_neutral),
        n_near=int(n_near),
        n_panel=int(n_panel),
        rule_preset="trial-5",
    )
    reg_s = round(time.perf_counter() - t_reg, 2)
    v_reg = lt.verify_registration(prereg_dir)
    print(f"  registered {reg['trial_sha256'][:16]} in {reg_s} s (sizing={reg['trial']['sizing']})", flush=True)

    # 3. Run trial-5 as a dry run (public reproducibility showcase, NOT an owner-private trial of record)
    print(f"\nStep 3: run_trial_of_record(dry_run=True) under trial-5...", flush=True)
    t_tr = time.perf_counter()
    t_res = lt.run_trial_of_record(
        h, prereg_dir, out_dir=trial_out_dir, book_path=book, dry_run=True,
    )
    tr_s = round(time.perf_counter() - t_tr, 2)
    print("\n" + t_res["sheet"] + "\n", flush=True)
    print(f"Trial finished in {tr_s} s -> verdict={t_res['verdict']!r}, fresh={t_res['fresh_verdict']!r}", flush=True)

    # 4. Export LoRA adapters outside every git checkout
    print(f"\nStep 4: Export GGUF LoRA adapters to {export_dir} (outside git)...", flush=True)
    export_dir.mkdir(parents=True, exist_ok=True)
    # 4a. Against loaded model (for bit-exact cross-check)
    target_lm = lex.TargetBase(lm=h.lm, label=f"{h.model_id} ({h.weights_id[:16]})", weights_id=h.weights_id)
    lm_gguf = export_dir / "census_she3_from_model.gguf"
    exp_lm = lex.export_lora_adapter(
        edit, target_lm, out_path=lm_gguf, dose=float(recipe_doc["main_dose"]), overwrite=True,
        trial_result=t_res, book_path=book, registration=v_reg, lm_for_implant=h.lm, W_U_for_implant=h.W_U,
    )
    ver_lm = lex.verify_exported_lora(Path(exp_lm["gguf_path"]), edit=edit, target=target_lm, dose=1.0)

    # 4b. Off the model against cached W4A16 checkpoint
    target_ck = lex.TargetBase.default_checkpoint()
    edit_off = lex.edit_from_registration(v_reg["edit_manifest"])
    ck_gguf = export_dir / "census_she3_checkpoint.gguf"
    exp_ck = lex.export_lora_adapter(
        edit_off, target_ck, out_path=ck_gguf, dose=float(recipe_doc["main_dose"]), overwrite=True,
        trial_result=t_res, book_path=book, registration=v_reg,
    )
    ver_ck = lex.verify_exported_lora(Path(exp_ck["gguf_path"]), edit=edit_off, target=target_ck, dose=1.0)
    t_a, keys_ck = el.read_lora(Path(exp_ck["gguf_path"]))
    t_b, _ = el.read_lora(Path(exp_lm["gguf_path"]))
    bit_identical_to_model = set(t_a) == set(t_b) and all(
        np.array_equal(t_a[k][0], t_b[k][0]) and np.array_equal(t_a[k][1], t_b[k][1]) for k in t_a
    )
    shutil.copy2(Path(exp_ck["manifest_path"]), showcase_dir / "adapter_checkpoint.manifest.json")
    print(
        f"  checkpoint adapter: {exp_ck['gguf_bytes']:,} bytes, ok={ver_ck['ok']}, "
        f"max_abs_err={ver_ck['max_abs_err']:.3e}, bit_identical_to_model={bit_identical_to_model}",
        flush=True,
    )

    # 4c. Recompiled directly against local Gemma-4-31B-it GGUF (if available)
    gguf_export_info: Dict[str, Any] = {"ran": False}
    gguf_adapter_path: Optional[Path] = None
    if gguf_path is not None and gguf_path.is_file():
        print(f"  recompiling adapter against {gguf_path.name}...", flush=True)
        target_gg = lex.TargetBase(gguf_path=gguf_path)
        gg_out = export_dir / f"census_she3_{gguf_path.stem}.gguf"
        exp_gg = lex.export_lora_adapter(
            edit_off, target_gg, out_path=gg_out, dose=float(recipe_doc["main_dose"]), overwrite=True,
            trial_result=t_res, book_path=book, registration=v_reg,
        )
        ver_gg = lex.verify_exported_lora(Path(exp_gg["gguf_path"]), edit=edit_off, target=target_gg, dose=1.0)
        _, keys_gg = el.read_lora(Path(exp_gg["gguf_path"]))
        shutil.copy2(Path(exp_gg["manifest_path"]), showcase_dir / "adapter_gguf.manifest.json")
        gguf_adapter_path = Path(exp_gg["gguf_path"])
        gguf_export_info = {
            "ran": True,
            "target_gguf_name": gguf_path.name,
            "target_gguf_sha256": target_gg.gguf_sha256,
            "adapter_gguf_name": gguf_adapter_path.name,
            "gguf_bytes": exp_gg["gguf_bytes"],
            "gguf_sha256": exp_gg["gguf_sha256"],
            "ranks": exp_gg["ranks"],
            "recompiled_from_recipe": exp_gg["recompiled_from_recipe"],
            "verify_ok": ver_gg["ok"],
            "max_abs_err": ver_gg["max_abs_err"],
            "max_rel_err": ver_gg["max_rel_err"],
            "tensors": ver_gg["tensors"],
            "levelling_keys": {k: v for k, v in sorted(keys_gg.items()) if k.startswith("theodolite.levelling.")},
        }
        print(
            f"  GGUF adapter: {exp_gg['gguf_bytes']:,} bytes, ok={ver_gg['ok']}, "
            f"max_abs_err={ver_gg['max_abs_err']:.3e}, recompiled={exp_gg['recompiled_from_recipe']}",
            flush=True,
        )

    export_verification = {
        "note": "GGUF binaries live outside git per level_export.refuse_unsafe_export_path; manifests & verification logs are committed here.",
        "model_export": {
            "gguf_bytes": exp_lm["gguf_bytes"],
            "gguf_sha256": exp_lm["gguf_sha256"],
            "verify_ok": ver_lm["ok"],
            "max_abs_err": ver_lm["max_abs_err"],
            "max_rel_err": ver_lm["max_rel_err"],
            "implant_check": exp_lm["implant_check"],
        },
        "checkpoint_export": {
            "gguf_bytes": exp_ck["gguf_bytes"],
            "gguf_sha256": exp_ck["gguf_sha256"],
            "ranks": exp_ck["ranks"],
            "recompiled_from_recipe": exp_ck["recompiled_from_recipe"],
            "bit_identical_to_model_export": bit_identical_to_model,
            "verify_ok": ver_ck["ok"],
            "max_abs_err": ver_ck["max_abs_err"],
            "max_rel_err": ver_ck["max_rel_err"],
            "tensors": ver_ck["tensors"],
            "levelling_keys": {k: v for k, v in sorted(keys_ck.items()) if k.startswith("theodolite.levelling.")},
        },
        "gguf_export": gguf_export_info,
    }
    write_json_atomic(showcase_dir / "export_verification.json", export_verification, indent=2)

    # Final base integrity & memory stats before freeing VRAM
    we.assert_base(h.lm, h.hooks_at_load)
    fb1 = int(getattr(engine_runtime.dequantize_w4a16_full, "fell_back", 0) or 0)
    peaks = [
        float(e["body"]["peak_gib"])
        for e in lb.entries(book)
        if e["kind"] == "paired" and isinstance(e["body"].get("peak_gib"), (int, float))
    ]
    peak_gib = round(max(peaks), 3) if peaks else None
    model_id, weights_id = h.model_id, h.weights_id

    # Free 31B model from VRAM cleanly before launching llama-server
    del target_lm, h, rt
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Live llama-server test (if binary & GGUF exist)
    llama_info: Dict[str, Any] = {"ran": False}
    if llama_server is not None and llama_server.is_file() and gguf_path is not None and gguf_path.is_file() and gguf_adapter_path is not None:
        print(f"\nStep 5: Live llama.cpp test ({llama_server.name} over {gguf_path.name})...", flush=True)
        llama_info = {"ran": True, **run_llama_server_live_check(llama_server, gguf_path, gguf_adapter_path)}
        write_json_atomic(showcase_dir / "llama_server_smoke.json", llama_info, indent=2)
        print(
            f"  official CPU smoke: ok={llama_info['official_smoke_cpu']['ok']} "
            f"changed={llama_info['official_smoke_cpu']['changed']} ({llama_info['official_smoke_cpu']['seconds']}s)",
            flush=True,
        )
        for pn, pv in llama_info["live_multiscale_gpu"]["probes"].items():
            print(f"  live {pn}: base={pv['+0.0']['content']!r} | sil={pv['+1.0']['content']!r} | dbl={pv['-1.0']['content']!r}", flush=True)

    # 6. Offline replay & summary
    print("\nStep 6: Offline model-free Level Book verification & legacy trial-3 comparison...", flush=True)
    offline = verify_offline(showcase_dir)
    total_s = round(time.perf_counter() - t_all, 2)
    summary = {
        "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "what_this_is": (
            "Public 31B trial-5 Levelling reproducibility showcase (dry_run=True in a dedicated side book, "
            "using Theodolite's published pronoun_pull starter brief and published starter reworded set). "
            "NOT an owner-private trial of record."
        ),
        "gpu": gpu_name,
        "model_id": model_id,
        "weights_id": weights_id,
        "recipe": recipe_doc,
        "timings_seconds": {
            "load": load_s,
            "calibrate": cal_s,
            "register": reg_s,
            "trial": tr_s,
            "total": total_s,
        },
        "peak_gib": peak_gib,
        "unpacker_fallbacks": fb1 - fb0,
        "book_bytes": book.stat().st_size,
        "trial_sha256": v_reg["trial_sha256"],
        "edit_id": v_reg["trial"]["edit_id"],
        "rule_preset": "trial-5",
        "verdict": t_res["verdict"],
        "fresh_verdict": t_res["fresh_verdict"],
        "reasons": t_res["reasons"],
        "effective_controls": t_res.get("effective_controls"),
        "control_p_fw": t_res.get("control_p_fw"),
        "offline_verification": offline,
        "export_verification_summary": {
            "checkpoint_ok": export_verification["checkpoint_export"]["verify_ok"],
            "checkpoint_max_abs_err": export_verification["checkpoint_export"]["max_abs_err"],
            "bit_identical_to_model": export_verification["checkpoint_export"]["bit_identical_to_model_export"],
            "gguf_ok": gguf_export_info.get("verify_ok"),
            "gguf_max_abs_err": gguf_export_info.get("max_abs_err"),
            "llama_server_ran": llama_info.get("ran", False),
            "llama_server_smoke_ok": (llama_info.get("official_smoke_cpu") or {}).get("ok"),
        },
    }
    write_json_atomic(showcase_dir / "summary.json", summary, indent=2)
    print(f"\nShowcase complete in {total_s} s (peak {peak_gib} GiB, book {book.stat().st_size:,} B). "
          f"Offline checks: {offline['passed']}/{offline['total']} passed.", flush=True)
    return 0 if offline["ok"] else 1


def finalize_llama_and_summary(
    showcase_dir: Path,
    export_dir: Path,
    gguf_path: Optional[Path],
    llama_server: Optional[Path],
    *,
    ngl: int = 99,
) -> int:
    """Run Step 5 (live llama-server check with VRAM free) + Step 6 (offline verification + summary.json)
    on an already-completed trial run in `showcase_dir` without touching `showcase_book.jsonl` or `prereg/`."""
    from backend import level_book as lb
    from backend.census import write_json_atomic

    book = showcase_dir / "showcase_book.jsonl"
    recipe_doc = json.loads((showcase_dir / "recipe.json").read_text(encoding="utf-8"))
    t_res = json.loads((showcase_dir / "trial_out" / "trial_result.json").read_text(encoding="utf-8"))
    export_verification = json.loads((showcase_dir / "export_verification.json").read_text(encoding="utf-8"))

    gguf_export_info = export_verification.get("gguf_export") or {}
    gguf_adapter_name = gguf_export_info.get("adapter_gguf_name")
    gguf_adapter_path = (export_dir / gguf_adapter_name) if gguf_adapter_name else None

    llama_info: Dict[str, Any] = {"ran": False}
    if (
        llama_server is not None and llama_server.is_file()
        and gguf_path is not None and gguf_path.is_file()
        and gguf_adapter_path is not None and gguf_adapter_path.is_file()
    ):
        print(f"\nStep 5: Live llama.cpp test ({llama_server.name} over {gguf_path.name}, ngl={ngl})...", flush=True)
        llama_info = {"ran": True, **run_llama_server_live_check(llama_server, gguf_path, gguf_adapter_path, ngl=ngl)}
        write_json_atomic(showcase_dir / "llama_server_smoke.json", llama_info, indent=2)
        print(
            f"  official CPU smoke: ok={llama_info['official_smoke_cpu']['ok']} "
            f"changed={llama_info['official_smoke_cpu']['changed']} ({llama_info['official_smoke_cpu']['seconds']}s)",
            flush=True,
        )
        for pn, pv in llama_info["live_multiscale_gpu"]["probes"].items():
            print(f"  live {pn}: base={pv['+0.0']['content']!r} | sil={pv['+1.0']['content']!r} | dbl={pv['-1.0']['content']!r}", flush=True)

    print("\nStep 6: Offline model-free Level Book verification & legacy trial-3 comparison...", flush=True)
    offline = verify_offline(showcase_dir)
    peaks = [
        float(e["body"]["peak_gib"])
        for e in lb.entries(book)
        if e["kind"] == "paired" and isinstance(e["body"].get("peak_gib"), (int, float))
    ]
    peak_gib = round(max(peaks), 3) if peaks else None
    meta = t_res.get("meta") or {}
    summary = {
        "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "what_this_is": (
            "Public 31B trial-5 Levelling reproducibility showcase (dry_run=True in a dedicated side book, "
            "using Theodolite's published pronoun_pull starter brief and published starter reworded set). "
            "NOT an owner-private trial of record."
        ),
        "gpu": "NVIDIA GeForce RTX 5090",
        "model_id": (t_res.get("trial_config") or {}).get("base", {}).get("model"),
        "weights_id": (t_res.get("trial_config") or {}).get("base", {}).get("weights_id"),
        "recipe": recipe_doc,
        "trial_seconds": meta.get("seconds"),
        "peak_gib": peak_gib,
        "unpacker_fallbacks": meta.get("unpacker_fallbacks"),
        "book_bytes": book.stat().st_size,
        "trial_sha256": t_res["trial_sha256"],
        "edit_id": (t_res.get("trial_config") or {}).get("edit_id"),
        "rule_preset": "trial-5",
        "verdict": t_res["verdict"],
        "fresh_verdict": t_res["fresh_verdict"],
        "reasons": t_res["reasons"],
        "effective_controls": t_res.get("effective_controls"),
        "control_p_fw": t_res.get("control_p_fw"),
        "offline_verification": offline,
        "export_verification_summary": {
            "checkpoint_ok": export_verification["checkpoint_export"]["verify_ok"],
            "checkpoint_max_abs_err": export_verification["checkpoint_export"]["max_abs_err"],
            "bit_identical_to_model": export_verification["checkpoint_export"]["bit_identical_to_model_export"],
            "gguf_ok": gguf_export_info.get("verify_ok"),
            "gguf_max_abs_err": gguf_export_info.get("max_abs_err"),
            "llama_server_ran": llama_info.get("ran", False),
            "llama_server_smoke_ok": (llama_info.get("official_smoke_cpu") or {}).get("ok"),
            "llama_server_smoke_changed": (llama_info.get("official_smoke_cpu") or {}).get("changed"),
        },
    }
    write_json_atomic(showcase_dir / "summary.json", summary, indent=2)
    print(f"\nFinalized showcase (peak {peak_gib} GiB, book {book.stat().st_size:,} B). "
          f"Offline checks: {offline['passed']}/{offline['total']} passed.", flush=True)
    return 0 if offline["ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Run or offline-verify the 31B trial-5 Levelling showcase.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-only", action="store_true", help="CPU-only offline verification of committed artifacts")
    mode.add_argument("--run", action="store_true", help="Run full 31B GPU trial-5 showcase + GGUF LoRA export")
    mode.add_argument("--finalize-llama", action="store_true",
                      help="Run live llama-server verification + offline replay + summary.json on existing trial outputs")
    ap.add_argument("--showcase-dir", type=Path, default=HERE)
    ap.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    ap.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    ap.add_argument("--llama-server", type=Path, default=DEFAULT_LLAMA_SERVER)
    ap.add_argument("--controls", type=int, default=99)
    ap.add_argument("--reworded-controls", type=int, default=39)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    if a.verify_only:
        res = verify_offline(a.showcase_dir)
        print(json.dumps({"ok": res["ok"], "passed": res["passed"], "total": res["total"],
                          "trial5_verdict": res["trial5_verdict"],
                          "trial3_counterfactual_verdict": res["trial3_counterfactual"]["verdict"]}, indent=2))
        return 0 if res["ok"] else 1

    if a.finalize_llama:
        return finalize_llama_and_summary(a.showcase_dir, a.export_dir, a.gguf, a.llama_server, ngl=a.ngl)

    rc = run_full_showcase(
        a.showcase_dir, a.export_dir, a.gguf, None,  # defer llama-server until PyTorch exits and frees CUDA context
        controls=a.controls, reworded_controls=a.reworded_controls, force=a.force,
    )
    if rc != 0:
        return rc
    # Run llama-server + summary in a clean child process once CUDA is released, or call finalize when invoked separately
    return finalize_llama_and_summary(a.showcase_dir, a.export_dir, a.gguf, a.llama_server, ngl=0)


if __name__ == "__main__":
    sys.exit(main())
