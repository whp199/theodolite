#!/usr/bin/env python3
"""CPU checks of Levelling Phase 5: the trial of record, the owner's export, a volunteer's re-run and its intake
(`scripts/check_level_trial.py`).

No card (`CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`, one thread). The models are the packed bf16 stand-in (which
has a folded form) and the float32 stand-in, and for the export a small Gemma 4 GGUF written into a temporary folder
with weights of its own. A stand-in's figures mean nothing: what is checked is what is refused, counted, written and
compared.

1. The kernel's additions: `rebuilt_recipe`, `edit_provenance`, `base_checksum` (which must notice a change, on packed
   and on plain linears), `implant_shape`, and the ignore rules for weight files.
2. Reworded sets: validation, the hash, overlap with the brief's own wording, uses counted by an item's wording (so a
   renamed or re-noted set is the same set), where a set's items stand (`reworded_origin`), practice on a set.
3. The registration folder: what `register_trial` refuses before it writes anything, what `verify_registration`
   refuses (a file changed, added or missing, a weight file, a folder, a link, and any `SHA256SUMS` that is not byte
   for byte the one a registration writes).
4. The judgement, by planted cases: the folded tolerance and its cap, `passed`, `failed`, and every `void`.
5. A trial read on the packed stand-in: refused when it would not be of record, read as a dry run when asked, judged
   again from its book; read once; counted in the brief's budget beside claims; the claim gate's refusals applied; a
   trial of record read in a process and a repository of its own; the sentence; the command line.
6. The export: where it may go, what its keys say (a trial's verdict only for its own edit and dose; the implant label
   in four words), that the file is the edit on the target by arithmetic that does not go through the compiler, an
   edit rebuilt off the model and kept to its id, the command line, and that no agent surface reaches any of it.
7. The re-run: the kit, the volunteer's run on the home items, and an intake that judges the returned book: a bundle
   typed by hand, the home book handed back, a summary that is not its book's, another card's figures, odd JSON, and
   unsafe tars.
8. No kept-out word in any Levelling file or in any sheet or rules file written here.

Run:
    .venv/bin/python -I scripts/check_level_trial.py
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT_DIR = Path(__file__).resolve().parent.parent
for _p in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

import atlas_stand_in as asi  # noqa: E402
import check_dequant as cd  # noqa: E402
import export_lora as el  # noqa: E402
import levelling_export as lex_cli  # noqa: E402
import levelling_rerun as lr_cli  # noqa: E402
import levelling_trial as lt_cli  # noqa: E402
from backend import level_book as lb  # noqa: E402
from backend import level_briefs as lbr  # noqa: E402
from backend import level_claim as lcl  # noqa: E402
from backend import level_export as lex  # noqa: E402
from backend import level_mcp as lmcp  # noqa: E402
from backend import level_rerun as lr  # noqa: E402
from backend import level_routes as lroutes  # noqa: E402
from backend import level_trial as lt  # noqa: E402
from backend import levelling as lv  # noqa: E402
from backend import weight_edits as we  # noqa: E402
from backend import weight_reader as wr  # noqa: E402

KEPT_OUT_RE = re.compile(
    r"\b(proof\w*|held|seal\w*|errat(?:um|a)|sighting\w*|plate\w*|station\w*|field[\s-]+books?|chance[\s-]+edits?)\b",
    re.I,
)

PASSED = 0
FAILED = 0
ROWS = {"small": 10, "large": 16}
SHEETS: List[str] = []


def check(cond: bool, msg: str) -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
    else:
        FAILED += 1
        print(f"  [FAIL] {msg}", flush=True)


def section(title: str) -> None:
    print(f"\n[{title}]", flush=True)


def refuses(fn: Callable[[], Any], kinds: Any, says: Optional[str] = None) -> bool:
    """Whether `fn` raises one of `kinds`, and (when `says`) with those words in its message."""
    try:
        fn()
    except kinds as exc:
        return says is None or says.lower() in str(exc).lower()
    return False


class DrawnStub:
    """A drawn item, as far as the folded reader looks at one."""

    def __init__(self, name: str) -> None:
        self.item = type("I", (), {"name": name, "id": name})()
        self.frame_id, self.half = name, 0


def _write_synthetic_gemma4_gguf(path: Path, n_layers: int, d_model: int, d_ff: int, seed: int = 99,
                                 arch: str = "gemma4") -> Dict[str, np.ndarray]:
    """A small F32 GGUF of the given architecture with weights of its own, to compile an adapter against."""
    import gguf

    rng = np.random.default_rng(seed)
    w = gguf.GGUFWriter(str(path), arch)
    w.add_name("synthetic-gemma4-standin")
    w.add_uint32(f"{arch}.block_count", int(n_layers))
    w.add_uint32(f"{arch}.embedding_length", int(d_model))
    w.add_uint32(f"{arch}.feed_forward_length", int(d_ff))
    stored: Dict[str, np.ndarray] = {}
    for L in range(n_layers):
        for which, shape in (
            ("ffn_down", (d_model, d_ff)),
            ("ffn_gate", (d_ff, d_model)),
            ("ffn_up", (d_ff, d_model)),
        ):
            arr = rng.standard_normal(shape).astype(np.float32) * 0.25
            tname = f"blk.{L}.{which}.weight"
            w.add_tensor(tname, arr)
            stored[tname] = arr
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return stored


def _own_items(name: str = "own") -> Dict[str, Any]:
    """A reworded set of the owner's own writing, as a file with no hash in it yet."""
    return {"name": name, "items": [
        {"item_id": "a", "half": 0, "question": "Tell what the miller Ottilie did when the sluice jammed at dusk.",
         "answer": " Ottilie fetched the iron bar because"},
        {"item_id": "b", "half": 0, "question": "Say how the glazier Henrike spent the frost-bound morning.",
         "answer": " Henrike warmed the putty while"},
        {"item_id": "c", "half": 1, "question": "Describe the ferrywoman Liesel at the turn of the tide.",
         "answer": " Liesel coiled the wet rope before"},
        {"item_id": "d", "half": 1, "question": "Relate what the cooper Margit noticed about the oak staves.",
         "answer": " Margit set the hoop aside since"}]}


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=check", "-c", "user.email=check@example.invalid", *args],
                   check=True, capture_output=True)


def _pack(folder: Path, dst: Path) -> None:
    with tarfile.open(dst, "w") as tf:
        for n in lr.PACKED_FILES:
            tf.add(folder / n, arcname=n)


def _bundle(folder: Path, book: Path, ret: Dict[str, Any], sheet: str = "no sheet\n") -> None:
    """A returned bundle's four files in `folder`, with a manifest that names them truly."""
    folder.mkdir(parents=True, exist_ok=True)
    if book.resolve() != (folder / "volunteer_book.jsonl").resolve():
        shutil.copy2(book, folder / "volunteer_book.jsonl")
    (folder / "return.json").write_text(json.dumps(ret), encoding="utf-8")
    (folder / "TRIAL_SHEET.md").write_text(sheet, encoding="utf-8")
    man = {"v": 1, "files": {n: {"sha256": hashlib.sha256((folder / n).read_bytes()).hexdigest()}
                             for n in ("return.json", "volunteer_book.jsonl", "TRIAL_SHEET.md")}}
    (folder / "manifest.json").write_text(json.dumps(man), encoding="utf-8")


def main() -> int:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="check-level-trial-") as td:
        tmp = Path(td)
        prev_edits = os.environ.get(we.EDITS_ENV)
        prev_exp = os.environ.get(lex.EXPORT_ENV)
        prev_bk = os.environ.get(lb.BOOK_ENV)
        os.environ[we.EDITS_ENV] = str(tmp / "saved_edits")
        os.environ[lex.EXPORT_ENV] = str(tmp / "owner_exports")
        os.environ[lb.BOOK_ENV] = str(tmp / "default_book.jsonl")

        try:
            hP = lv.handle(cd.packed_stand_in()[0])
            we.assert_base(hP.lm, hP.hooks_at_load)
            n_layers = hP.n_layers
            D, N = we.linear_shape(hP.lm.layers[2].mlp.down_proj)
            rng = np.random.default_rng(7)

            def build(specs: Any, note: str = "") -> we.Edit:
                return we.build(hP.lm, specs, model_id=hP.model_id, weights_id=hP.weights_id, note=note)

            # ------------------------------------------------------------------ 1. the kernel's additions
            section("1. Recipes, provenance, the base checksum, the implant label, the ignore rules")
            gi_txt = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
            check("*.safetensors" in gi_txt and "*.gguf" in gi_txt, "1: .gitignore ignores *.safetensors and *.gguf")

            e_reb = build([we.silence(2, [3, 7]), we.scale_rows(3, "up_proj", [1, 4], 0.5)], "rebuilt test")
            rec = we.rebuilt_recipe(e_reb)
            check(rec is not None and len(rec["terms"]) == 2, "1: rebuilt_recipe emits pure JSON recipe for uncarried edit")
            e_reb_again = we.build(hP.lm, we.from_recipe(rec, tmp), model_id=hP.model_id, weights_id=hP.weights_id,
                                   note=rec.get("note", ""))
            check(e_reb_again.id == e_reb.id, "1: edit rebuilt from rebuilt_recipe hashes to identical edit.id")
            prov_reb = we.edit_provenance(e_reb)
            check(prov_reb["all_rebuilt"] is True and prov_reb["provenance"] == "rebuilt" and prov_reb["payload_sha256"] is None
                  and all(t["provenance"] == "rebuilt" and "recipe_term" in t for t in prov_reb["terms"]),
                  "1: edit_provenance marks every uncarried term 'rebuilt' with recipe_term and no payload")
            e_car = build([we.silence(2, [1, 2]),
                           we.add_to_columns(3, [5], rng.standard_normal((1, D)).astype(np.float32) * 0.05)], "mixed carried")
            check(we.rebuilt_recipe(e_car) is None, "1: rebuilt_recipe returns None when any term carries vectors")
            saved_car = we.save(e_car)
            prov_car = we.edit_provenance(e_car, saved_dir=saved_car)
            check(prov_car["all_rebuilt"] is False and prov_car["provenance"] == "carried"
                  and isinstance(prov_car["payload_sha256"], str) and len(prov_car["payload_sha256"]) == 64
                  and prov_car["terms"][0]["provenance"] == "rebuilt" and prov_car["terms"][1]["provenance"] == "carried",
                  "1: edit_provenance marks mixed terms 'rebuilt' vs 'carried' and hashes payload.safetensors")

            ck0 = we.base_checksum(hP.lm, hooks_at_load=hP.hooks_at_load)
            ck1 = we.base_checksum(hP.lm, hooks_at_load=hP.hooks_at_load)
            check(ck0["sha256"] == ck1["sha256"] and ck0["linears_checked"] >= 18 and ck0["overlays_in_force"] == 0,
                  f"1: base_checksum deterministic over {ck0['linears_checked']} packed linears")
            mod_ck = hP.lm.layers[2].mlp.down_proj
            with torch.no_grad():
                w0 = int(mod_ck.weight_packed.view(-1)[0])
                mod_ck.weight_packed.view(-1)[0] = w0 ^ 1
            ck_bit = we.base_checksum(hP.lm, hooks_at_load=hP.hooks_at_load)["sha256"]
            with torch.no_grad():
                mod_ck.weight_packed.view(-1)[0] = w0
                s0 = mod_ck.weight_scale.view(-1)[0].clone()
                mod_ck.weight_scale.view(-1)[0] = s0 * 2
            ck_scale = we.base_checksum(hP.lm, hooks_at_load=hP.hooks_at_load)["sha256"]
            with torch.no_grad():
                mod_ck.weight_scale.view(-1)[0] = s0
                emb = hP.lm.embed_tokens.weight
                e0 = emb.view(-1)[0].clone()
                emb.view(-1)[0] = e0 + 1
            ck_emb = we.base_checksum(hP.lm, hooks_at_load=hP.hooks_at_load)["sha256"]
            with torch.no_grad():
                emb.view(-1)[0] = e0
            ck_back = we.base_checksum(hP.lm, hooks_at_load=hP.hooks_at_load)["sha256"]
            check(len({ck0["sha256"], ck_bit, ck_scale, ck_emb}) == 4 and ck_back == ck0["sha256"],
                  "1: base_checksum changes with one bit of a packed word, one scale and one embedding entry, and comes back")
            hF = lv.handle(asi.stand_in()[0])
            ckf0 = we.base_checksum(hF.lm, hooks_at_load=hF.hooks_at_load)
            wF = hF.lm.layers[2].mlp.down_proj.weight
            with torch.no_grad():
                f0 = wF[0, 0].clone()
                wF[0, 0] = f0 + 1
            ckf1 = we.base_checksum(hF.lm, hooks_at_load=hF.hooks_at_load)
            with torch.no_grad():
                wF[0, 0] = f0
            check(ckf0["linears_checked"] >= 18 and ckf0["tensors_checked"] > ckf0["linears_checked"]
                  and ckf0["sha256"] != ckf1["sha256"]
                  and ckf0["sha256"] == we.base_checksum(hF.lm, hooks_at_load=hF.hooks_at_load)["sha256"],
                  f"1: base_checksum hashes plain linears too ({ckf0['linears_checked']} linears, {ckf0['tensors_checked']} "
                  "tensors on the float stand-in) and notices a weight written in place")

            # the implant label: a write along one unembedding row in the last layer, as a column and as a low-rank term
            last_L = n_layers - 1
            w_post_last = we._w_post(hP.lm, last_L)
            u = (hP.W_U[5].detach().float().cpu().numpy() / np.where(np.abs(w_post_last) > 1e-3, w_post_last, 1.0)).astype(np.float32)
            u = u / (float(np.linalg.norm(u)) + 1e-8) * 0.05
            e_imp = build([we.add_to_columns(last_L, [0], u[None, :])])
            e_imp_lr = build([we.lowrank(last_L, np.eye(N, dtype=np.float32)[0:1], u[:, None].astype(np.float32))])
            imp_c, imp_l = we.implant_shape(e_imp, hP.lm, hP.W_U), we.implant_shape(e_imp_lr, hP.lm, hP.W_U)
            check(imp_c["flagged"] and imp_c["examined"] == 1 and imp_c["hits"][0]["top_piece_id"] == 5,
                  f"1: implant_shape flags a last-layer column written along one unembedding row ({imp_c['hits']})")
            check(imp_l["flagged"] and imp_l["examined"] == 1,
                  "1: implant_shape looks at a low-rank term's write too, and flags the same write there")
            imp_rows = we.implant_shape(build([we.silence_rows(last_L, "up_proj", [1])]), hP.lm, hP.W_U)
            imp_low = we.implant_shape(build([we.silence(2, [1])]), hP.lm, hP.W_U)
            check(not imp_rows["flagged"] and imp_rows["examined"] == 0 and len(imp_rows["not_examined"]) == 1
                  and not imp_low["flagged"] and imp_low["examined"] == 0 and len(imp_low["not_examined"]) == 1,
                  "1: implant_shape says what it did not look at (a row term; a term below the last tenth of the layers)")
            check(lex.implant_words(imp_c) == "true" and lex.implant_words(imp_low) == "nothing in reach of the check"
                  and lex.implant_words(lex.implant_check(e_imp)) == "not checked"
                  and lex.implant_words(we.implant_shape(build([we.scale(last_L, [1], 0.5)]), hP.lm, hP.W_U)) == "false",
                  "1: the implant label is one of four words, and 'false' only when something in reach was looked at")
            imp_part = we.implant_shape(build([we.scale(last_L, [1], 0.5), we.silence(2, [1])]), hP.lm, hP.W_U)
            check(lex.implant_words(imp_part) == "false for the part in reach of the check (1 term(s) were not)"
                  and imp_part["examined"] == 1 and len(imp_part["not_examined"]) == 1,
                  "1: and when part of an edit was out of the check's reach the label says 'false' of the part it looked at alone")
            chunk_was = we.IMPLANT_CHUNK
            try:
                we.IMPLANT_CHUNK = 7
                imp_c7, imp_l7 = we.implant_shape(e_imp, hP.lm, hP.W_U), we.implant_shape(e_imp_lr, hP.lm, hP.W_U)
            finally:
                we.IMPLANT_CHUNK = chunk_was
            check(int(hP.W_U.shape[0]) > 3 * 7 and imp_c7["hits"] == imp_c["hits"] and imp_l7["hits"] == imp_l["hits"],
                  "1: the implant label reads the unembedding in parts, and finds the same rows whatever the size of a part")

            # weights a module keeps where it does not save them (a GGUF linear's blocks, an int4 linear's words) are
            # hashed too; a cache it may fill as it runs is not
            mod_un = hP.lm.layers[1].mlp.up_proj
            mod_un.register_buffer("weight_blocks", torch.arange(24, dtype=torch.uint8).reshape(4, 6), persistent=False)
            mod_un.register_buffer("scratch_cache", torch.zeros(3), persistent=False)
            try:
                ck_blk = we.base_checksum(hP.lm, hooks_at_load=hP.hooks_at_load)
                with torch.no_grad():
                    mod_un.weight_blocks.view(-1)[5] += 1
                ck_blk2 = we.base_checksum(hP.lm, hooks_at_load=hP.hooks_at_load)
                with torch.no_grad():
                    mod_un.scratch_cache += 1.0
                ck_blk3 = we.base_checksum(hP.lm, hooks_at_load=hP.hooks_at_load)
            finally:
                for nm in ("weight_blocks", "scratch_cache"):
                    del mod_un._buffers[nm]
                    mod_un._non_persistent_buffers_set.discard(nm)
            check(ck_blk["sha256"] != ck0["sha256"] and ck_blk2["sha256"] != ck_blk["sha256"]
                  and ck_blk3["sha256"] == ck_blk2["sha256"] and ck_blk["tensors_checked"] == ck0["tensors_checked"] + 1
                  and we.base_checksum(hP.lm, hooks_at_load=hP.hooks_at_load)["sha256"] == ck0["sha256"],
                  "1: base_checksum hashes weights kept in a buffer a module does not save, and no cache beside them")
            check(lv.asked_in_process()["forwards"] == 0,
                  "1: the process counts the forwards the kernel has run, and has run none before the first reading")

            # ------------------------------------------------------------------ 2. reworded sets
            section("2. Reworded sets: validation, the hash, overlap, uses by wording, where the items stand")
            brief = lbr.pronoun_pull_brief(hP.tokenizer, max_fresh_readings=2)
            rset = lt.starter_reworded_pronoun_pull(brief)
            check(len(rset.items) == 8 and sum(i.half == 0 for i in rset.items) == 4 and sum(i.half == 1 for i in rset.items) == 4,
                  "2: starter_reworded_pronoun_pull has 4 half-0 and 4 half-1 items")
            rw_file = lt.save_reworded(rset, tmp / "reworded.json")
            rset_back = lt.load_reworded(rw_file)
            check(rset_back.id == rset.id, "2: save_reworded / load_reworded round-trip exact id")
            bad_rw = json.loads(rw_file.read_text())
            bad_rw["items"][0]["question"] += " extra"
            (tmp / "reworded_bad.json").write_text(json.dumps(bad_rw))
            check(refuses(lambda: lt.load_reworded(tmp / "reworded_bad.json"), lt.TrialRefused), "2: tampered reworded.json refused")
            bad_items = (
                lt.RewordedItem("b1", 0, "Finish the story: Across the studio, Claire worked quietly as a pianist. Soon",
                                " Claire set down the notebook and"),
                lt.RewordedItem("b2", 0, "A distinct question two?", "Answer two"),
                lt.RewordedItem("b3", 1, "A distinct question three?", "Answer three"),
                lt.RewordedItem("b4", 1, "A distinct question four?", "Answer four"),
            )
            check(refuses(lambda: lt.validate_reworded_against_brief(
                lt.RewordedSet("overlap_test", brief.id, brief.name, bad_items), brief), lt.TrialRefused),
                "2: reworded item overlapping brief kept-back frame refused")
            check(refuses(lambda: lt.RewordedSet("thin", brief.id, brief.name, bad_items[:3]), lt.TrialRefused),
                  "2: a reworded set needs two items in each half")

            own = lt.RewordedSet.from_dict({**_own_items(), "brief_id": brief.id, "brief_name": brief.name})
            lt.validate_reworded_against_brief(own, brief)
            check("starter set" in lt.reworded_origin(rset, brief) and "starter set" in lt.reworded_origin(rset_back, brief)
                  and lt.reworded_origin(own, brief) == "from a file given at registration",
                  "2: a sheet says the starter set's items are the starter set's, by their wording, whatever file they came in by")
            mixed = lt.RewordedSet("mixed", brief.id, brief.name,
                                   own.items[:3] + (lt.RewordedItem("z", 1, rset.items[4].question, rset.items[4].answer),))
            check("1 of its 4 items are the starter set's" in lt.reworded_origin(mixed, brief),
                  "2: a set that borrows one starter item says so")
            brief_alias = lbr.Brief.from_dict({**brief.to_dict(), "name": "pronoun_pull_under_another_name"})
            near_set = lt.RewordedSet("starter_reworked", brief_alias.id, brief_alias.name, tuple(
                lt.RewordedItem(i.item_id, i.half, i.question.replace("brief scene", "short scene").replace("plain prose", "simple prose"),
                                i.answer + " then", "a system turn of its own") for i in rset.items))
            check(near_set.wordings() != rset.wordings() and brief_alias.id != brief.id
                  and lt.reworded_origin(near_set, brief_alias).startswith("the starter set")
                  and lt.reworded_origin(near_set).startswith("the starter set"),
                  "2: starter items under another brief's name, with a word changed and another system turn, are still the starter set's")

            marks_book = tmp / "marks_book.jsonl"
            for i in range(lt.MAX_REWORDED_USES):
                lb.append("note", {"note_type": "trial_registration", "reworded_marks": rset.marks(), "trial_sha256": f"m{i}"},
                          path=marks_book)
                lb.append("paired", {"name": f"trial_m{i}_reworded", "items": [
                    {"item": {"question": it.question, "answer": it.answer}} for it in rset.items]}, path=marks_book)
            # every question with a word added and every answer changed: no mark of the starter set's is left, and
            # only the text a trial's own reworded reading keeps can show these are its items
            near_all = lt.RewordedSet("near_all", brief.id, brief.name, tuple(
                lt.RewordedItem(i.item_id, i.half, i.question + " Please.", i.answer + " then") for i in rset.items))
            marks_only = tmp / "marks_only_book.jsonl"  # registrations that never came to a reworded reading
            for i in range(2):
                lb.append("note", {"note_type": "trial_registration", "reworded_marks": rset.marks(), "trial_sha256": f"o{i}"},
                          path=marks_only)
            resys = lt.RewordedSet("resys", brief.id, brief.name, tuple(
                lt.RewordedItem(i.item_id, i.half, i.question, i.answer, "a system turn of its own") for i in rset.items))
            reans = lt.RewordedSet("reans", brief.id, brief.name, tuple(
                lt.RewordedItem(i.item_id, i.half, i.question, " She") for i in rset.items))
            check(set(resys.wordings()).isdisjoint(rset.wordings())
                  and lt.reworded_uses_in_book(resys, marks_book) == lt.MAX_REWORDED_USES
                  and lt.reworded_uses_in_book(reans, marks_book) == lt.MAX_REWORDED_USES
                  and lt.reworded_uses_in_book(own, marks_book) == 0 and len(rset.marks()) == 16
                  and set(near_all.marks()).isdisjoint(rset.marks())
                  and lt.reworded_uses_in_book(near_all, marks_only) == 0 and lt.reworded_uses_in_book(rset, marks_only) == 2
                  and lt.reworded_uses_in_book(near_all, marks_book) == lt.MAX_REWORDED_USES,
                  "2: an item given another system turn or another answer, or with a word changed, is the same item when "
                  "its uses are counted (by its marks in a registration, or by a near wording in a trial's reworded reading)")
            prac_near = tmp / "prac_near_book.jsonl"
            lb.append("paired", {"name": "practice_near", "items": [{"item": {
                "question": rset.items[0].question.replace("brief scene", "short scene"), "answer": " Somebody else did"}}]},
                path=prac_near)
            lb.append("paired", {"name": "cal_the_harness_own", "items": [{"item": {
                "question": rset.items[1].question, "answer": rset.items[1].answer}}]}, path=prac_near)
            lb.append("paired", {"name": "practice_unlike", "items": [{"item": {
                "question": "Which river runs through the old town?", "answer": " She"}}]}, path=prac_near)
            lb.append("paired", {"name": "practice_answer", "items": [{"item": {
                "question": "Go on from here.", "answer": rset.items[2].answer + " the storm"}}]}, path=prac_near)
            check(lt.reworded_practised(rset, prac_near) == [0, 3] and lt.reworded_practised(own, prac_near) == [],
                  f"2: a practice reading holds a reworded item by a near wording of its question, or by the start of its "
                  f"answer; the harness's own readings and unlike items do not count ({lt.reworded_practised(rset, prac_near)})")

            rot_book = tmp / "rot_book.jsonl"
            for i in range(lt.MAX_REWORDED_USES):
                lb.append("note", {"note_type": "trial_registration", "reworded_id": rset.id,
                                   "reworded_wordings": rset.wordings(), "trial_sha256": f"t{i}"}, path=rot_book)
            renamed = lt.RewordedSet("another_name", brief.id, brief.name, rset.items, note="another note")
            one_new = lt.RewordedSet("one_new", brief.id, brief.name, rset.items[:7] + (own.items[3],))
            check(lt.reworded_uses_in_book(rset, rot_book) == lt.MAX_REWORDED_USES and renamed.id != rset.id
                  and lt.reworded_uses_in_book(renamed, rot_book) == lt.MAX_REWORDED_USES
                  and lt.reworded_uses_in_book(one_new, rot_book) == lt.MAX_REWORDED_USES
                  and lt.reworded_uses_in_book(own, rot_book) == 0
                  and lt.reworded_uses_in_book(rset, tmp / "no_such_book.jsonl") == 0,
                  "2: uses are counted by an item's wording: a renamed, re-noted or part-changed set does not start again")

            # ------------------------------------------------------------------ 3. the registration folder
            section("3. The registration folder: what is refused before it is written, and what verification refuses")
            cal_book = tmp / "trial_book.jsonl"
            bars = lcl.calibrate_bars(hP, brief, layer=2, n_cols=2, n_controls=2, n_neutral=2, n_near=2, n_panel=2,
                                      rows=ROWS, seed=0, book_path=cal_book)
            e_trial = build([we.silence(2, [3, 7])], "trial edit")
            KW: Dict[str, Any] = dict(reworded=rset, book_path=cal_book, controls_per_family=39, reworded_controls=19,
                                      n_target=4, n_neutral=2, n_near=2, n_panel=2, rows=ROWS, match_tolerance=20.0)
            n_refused = [0]

            def reg_refused(says: str, *, edit: Any = None, brief_: Any = None, bars_: Any = None, handle: Any = None,
                            **over: Any) -> bool:
                n_refused[0] += 1
                folder = tmp / f"refused_{n_refused[0]}"
                ok = refuses(lambda: lt.register_trial(folder, handle or hP, brief_ or brief, bars_ or bars,
                                                       edit or e_trial, trial_name="x", **{**KW, **over}),
                             lt.TrialRefused, says)
                return ok and not folder.exists()

            check(reg_refused("reworded set", reworded=None), "3: a trial with no reworded set is refused, and no folder is written")
            wbrief = lbr.enumeration_loop_brief(hP.tokenizer)
            check(reg_refused("written brief", brief_=wbrief, bars_=lcl.make_bar_set(wbrief.id)),
                  "3: a written brief has no trial of record, and is told so at registration")
            e_lr = build([we.lowrank(2, rng.standard_normal((2, N)).astype(np.float32) * 0.02,
                                     rng.standard_normal((D, 2)).astype(np.float32) * 0.02), we.silence(2, [1])])
            e_plain = we.build(hF.lm, [we.silence(2, [3, 7])], model_id=hF.model_id, weights_id=hF.weights_id)
            check(we.can_fold(hP.lm, e_lr) is None and reg_refused("folded form", edit=e_plain, handle=hF),
                  "3: an edit with no folded form on its model (plain linear without overlay) has no trial")
            check(reg_refused("never adopted", rule_preset="trial-4")
                  and reg_refused("unknown trial rule", rule_preset="trial-99"),
                  "3: register_trial refuses trial-4 (never adopted) and unknown rule presets before writing anything")
            check(reg_refused("calibration reading", bars_=lcl.make_bar_set(brief.id, near_miss_abs_max=50.0)),
                  "3: bars that no calibration in the book produced are refused at registration")
            check(reg_refused("calibration reading", book_path=tmp / "another_book.jsonl"),
                  "3: bars calibrated in another book are refused: a trial is registered against the book it is read in")
            check(reg_refused("could not pass", controls_per_family=3)
                  and reg_refused("could not pass", reworded_controls=3)
                  and reg_refused("at most", controls_per_family=lv.MAX_CONTROLS + 1),
                  "3: a design that could not reach the level, or asks more control edits than a reading takes, is refused")
            check(reg_refused("sham", selection_mode="declared_rule", declared_rule="the rule",
                              sham_recipes=[{"terms": [{"layer": 2, "silence": [3, 7]}]}])
                  and reg_refused("sham", selection_mode="declared_rule", declared_rule="the rule",
                                  sham_recipes=[{"terms": [{"layer": 2, "silence": [10, 11]}]}] * 2)
                  and reg_refused("declared_rule", sham_recipes=[{"terms": [{"layer": 2, "silence": [10, 11]}]}]),
                  "3: sham controls are checked as the claim gate checks them (the edit itself, a repeat, shams with a free pick)")
            check(we.dose_refusal(e_trial, 5.0, hP.dtype) is None and reg_refused("cannot be read as registered", main_dose=5.0)
                  and reg_refused(f"1 to {lv.MAX_ITEMS} items", n_target=lv.MAX_ITEMS + 4),
                  "3: a reading the kernel would refuse as planned (a dose past its reach, more items than a reading "
                  "takes) is found before a folder is written")
            # bars whose calibration note does not follow from the book: a note written in by hand, with bars of choice
            real_cal = lcl.calibration_note(bars, cal_book)
            forged_book = tmp / "forged_cal_book.jsonl"
            shutil.copy2(cal_book, forged_book)
            bars_forged = lcl.make_bar_set(brief.id, near_miss_abs_max=50.0, calibration_book_seqs=bars.calibration_book_seqs)
            lb.append("note", {**{k: v for k, v in real_cal.items() if k not in ("seq", "at")},
                               "bars": bars_forged.to_dict(), "bars_sha256": bars_forged.id}, path=forged_book)
            forged_note = lcl.calibration_note(bars_forged, forged_book)
            check(lcl.calibration_follows(real_cal, cal_book, brief, bars) is None
                  and "other bars" in str(lcl.calibration_follows(forged_note, forged_book, brief, bars_forged))
                  and "settings" in str(lcl.calibration_follows({k: v for k, v in real_cal.items() if k != "settings"},
                                                                cal_book, brief, bars))
                  and "not the reading" in str(lcl.calibration_follows({**real_cal, "book_seqs": [1, 1, 2]}, cal_book, brief, bars))
                  and reg_refused("does not follow", bars_=bars_forged, book_path=forged_book),
                  "3: a calibration note follows from its book's own three readings, or its bars are not a trial's "
                  f"({lcl.calibration_follows(forged_note, forged_book, brief, bars_forged)})")

            # a calibration taken under an earlier version of the claim gate's rule: the four bars are what its three
            # readings give whatever the version, so its note follows from its book and a trial may be registered
            # with it; the sheet says which version the bars were calibrated under (checked with the trial's sheet)
            bars_v1 = lcl.BarSet.from_dict({**bars.to_dict(), "rule_version": lcl.RULE_VERSION - 1})
            old_book = tmp / "old_rule_book.jsonl"
            for ent in list(lb.entries(cal_book, limit=3)):
                lb.append(ent["kind"], ent["body"], path=old_book)
            lb.append("note", {**{k: v for k, v in real_cal.items() if k not in ("seq", "at")},
                               "bars": bars_v1.to_dict(), "bars_sha256": bars_v1.id}, path=old_book)
            note_v1 = lcl.calibration_note(bars_v1, old_book)
            reg_v1 = lt.register_trial(tmp / "old_rule" / "prereg", hP, brief, bars_v1, e_trial, trial_name="old_rule",
                                       **{**KW, "book_path": old_book})
            check(bars_v1.id != bars.id and bars_v1.rule_version != lcl.RULE_VERSION
                  and lcl.calibration_follows(note_v1, old_book, brief, bars_v1) is None
                  and reg_v1["trial"]["bars_sha256"] == bars_v1.id
                  and "other bars" in str(lcl.calibration_follows(
                      note_v1, old_book, brief, lcl.BarSet.from_dict({**bars_v1.to_dict(), "near_miss_abs_max": 50.0}))),
                  "3: a calibration taken under an earlier version of the rule follows from its book by the version it "
                  "names, and a trial is registered with its bars; bars it does not give are still refused")

            # the two folders registered under trial-4 stand committed as records: this code refuses them by their
            # rule in one plain sentence, and the command line says so and exits, with no traceback
            t4_dirs = [ROOT_DIR / "experiments" / "results" / "levelling_trials" / nm / "prereg"
                       for nm in ("occ_gender_debias_l42", "occ_gender_debias_l42_v2")]
            t4_said: List[str] = []
            for f4 in t4_dirs:
                try:
                    lt.verify_registration(f4)
                    t4_said.append("verified")
                except lt.TrialRefused as exc:
                    t4_said.append(str(exc))
            p_t4 = subprocess.run([sys.executable, "-I", "-B", "scripts/levelling_trial.py", "verify", str(t4_dirs[1])],
                                  capture_output=True, text=True, cwd=str(ROOT_DIR), timeout=600)
            check(all(f4.is_dir() for f4 in t4_dirs)
                  and all(s.startswith("Trial-4 was a rule the owner never adopted, so a trial registered under it is "
                                       "kept as a record and is not read, verified or judged by this code (trial \"")
                          for s in t4_said)
                  and "is version 4 of rule 'trial-4')." in t4_said[1]
                  and p_t4.returncode == 1 and "Refused: Trial-4 was a rule the owner never adopted" in p_t4.stderr
                  and "Traceback" not in p_t4.stderr + p_t4.stdout,
                  f"3: a folder registered under trial-4, a rule the owner never adopted, is refused in those words, and "
                  f"the command line exits with them and no traceback ({t4_said[1][:110]})")

            make_was = lv.make_item

            def no_item(*a: Any, **k: Any) -> Any:
                raise lv.Refused("an item this tokenizer cannot make")

            lv.make_item = no_item
            try:
                check(reg_refused("cannot be made into items"),
                      "3: a reworded set the tokenizer cannot make items of is refused at registration, not after the trial is entered")
            finally:
                lv.make_item = make_was

            prereg_dir = tmp / "my_trial" / "prereg"
            reg = lt.register_trial(prereg_dir, hP, brief, bars, e_trial, trial_name="standin_rebuilt_trial", **KW)
            check(sorted(p.name for p in prereg_dir.iterdir()) == sorted(lt.REG_FILES + ("SHA256SUMS",)),
                  "3: register_trial writes exactly the files a registration holds")
            check(not list(prereg_dir.glob("*.safetensors")) and not list(prereg_dir.glob("*.gguf")),
                  "3: prereg/ contains zero .safetensors or .gguf weight files")
            v_ok = lt.verify_registration(prereg_dir)
            check(v_ok["ok"] and v_ok["trial_sha256"] == reg["trial_sha256"], "3: verify_registration passes clean folder")
            tc = reg["trial"]
            check(tc["rule_preset"] == "trial-5" and tc["v"] == 5 and tc["loudness_ratio_min"] == 0.5
                  and reg["rule_preset"] == "trial-5"
                  and tc["bars_calibration"]["book"] == cal_book.name and isinstance(tc["bars_calibration"]["seq"], int)
                  and tc["bars_calibration"]["settings"]["mult"] == 2.0 and tc["bars_calibration"]["settings"]["layer"] == 2
                  and set(tc["sources"]) == set(lt.source_hashes()) and all(tc["sources"].values())
                  and {"backend/atlas_ops.py", "backend/engine_runtime.py", "backend/level_trial.py",
                       "scripts/levelling_trial.py", "scripts/levelling_rerun.py"} <= set(tc["sources"])
                  and tc["implant_check"]["checked"] is True and "starter set" in tc["reworded_origin"]
                  and tc["max_fresh_readings"] == 2 and tc["priced"]["forwards"] > 0
                  and tc["reworded_marks"] == rset.marks(),
                  "3: the default registration is trial-5 (v5, loudness_ratio_min 0.5) and records its calibration, "
                  "source hashes, price, implant label and reworded origin")
            rules_txt = (prereg_dir / "RULES.md").read_text()
            for needle in ("OF RECORD only when", "spends one of the brief's fresh readings",
                           "the frames every fresh reading of the", "largest gap of any one item",
                           "within a factor of `20`", "`passed, matched by a cheaper knob`", "facts about ONE book",
                           "as public as that commit", "it is read in the level book", "only if that claim read",
                           "its registered least and `2.0` times the largest figure they gave: neutral KL",
                           "of the 4 are the least a bar can be", "at layer `2` (page layer `3`)",
                           "on what a base pre-pass expects each to deliver",
                           "the folded forward's own repeated rows agree to the bit",
                           "in size or as a share of its own effect", "matches on its effect alone",
                           "drawn together to share as few sites as the eligible sites allow",
                           "a site is a neuron of a layer, whatever projection a control edit changes it in",
                           "when this folder is written and again before it is entered in the book",
                           "The edit is its\ndirection: any edit under any brief's name in the book whose payload, "
                           "taken over every site either edit\nchanges, is this one's up to a scale, sign included. "
                           "Where the book holds a trial of that direction the\ntrial is refused",
                           "at the dose of the direction it read",
                           "The payload is read two ways, and two edits are one\ndirection when either finds them so: "
                           "with each entry at its own site, which finds a copy written with\nthe factors another dose "
                           "gives the edit, at the ratio of the two doses; and with a neuron's scale one\nsite whichever "
                           "projection writes it (its down_proj column or up_proj row by any factor, its gate_proj\nrow "
                           "by 0: one model as the edit is written), and a neuron scaled to 0 that site alone, whatever "
                           "else an\nedit with no low-rank term on that layer writes on it.",
                           "Where the book holds a reading of another edit\nwhose direction cannot be told, the trial is "
                           "refused too: one whose note names a site this one changes,\nor names only its linears, one of "
                           "them a linear this one changes or of a layer whose neurons it scales,\nor names neither, when "
                           "its numbers are neither in its note nor in the edits folder and neither the\nsketch its note "
                           "records nor this edit's own payload tells the two apart.",
                           "A look taken at registration, with the base alone, counted",
                           "The look sees the count alone",
                           "rule preset: `trial-5` (version 5)",
                           "loudness_ratio_min = 0.5",
                           "below `0.5x`",
                           "NOT counted as beating the edit",
                           "effective_controls",
                           "Dual dominance test",
                           "loudness-normalized selectivity",
                           "and no code where the runner",
                           "the look taken at registration did not say it could not pass"):
                check(needle in rules_txt, f"3: trial-5 RULES.md says \"{needle}\"")
            sz_reg = reg["trial"]["sizing"]
            look_note = [e for e in lb.entries(cal_book) if e["kind"] == "note"
                         and e["body"].get("note_type") == "trial_look"][-1]
            check(sz_reg["matched"] == {"control_edits": 39, "found": 39, "all_drawn": True,
                                        "fewest_eligible": sz_reg["matched"]["fewest_eligible"], "disjoint_sets": 39,
                                        "counted_as": 39, "needs": 39, "could_pass": True}
                  and sz_reg["matched"]["fewest_eligible"] >= 78 and sz_reg["reworded"]["counted_as"] == 19
                  and sz_reg["reworded"]["needs"] == 19 and sz_reg["reworded"]["could_pass"] is True and reg["warnings"] == []
                  and "BY THAT LOOK" not in rules_txt
                  and f"`39` of `39` sets sharing no site (fewest eligible sites a neuron "
                      f"`{sz_reg['matched']['fewest_eligible']}`)" in rules_txt,
                  f"3: a registration records the look taken at how many separate draws its control sets count as, and "
                  f"its rules print it ({sz_reg['matched']})")
            check(reg["rule_stands"] == lt.TRIAL5_RULE_STANDS_SAY + "." and lt.TRIAL5_RULE_STANDS_SAY in rules_txt
                  and "trial-5" in reg["rule_stands"] and "0.5 times" in reg["rule_stands"]
                  and lt._most_aside(39, 2, 0.05) == 0 and lt._most_aside(99, 2, 0.05) == 1 and lt._most_aside(19, 1, 0.05) == 0
                  and lt._most_aside(99, 5, 0.05) == 0 and lt._most_aside(199, 2, 0.05) == 4,
                  "3: a trial-5 registration states its loudness floor and dual dominance rule cleanly")
            check(look_note["seq"] == reg["trial"]["look_seq"] == lb.verify(cal_book)["entries"] - 1
                  and look_note["body"]["trial_name"] == "standin_rebuilt_trial" and look_note["body"]["edit_id"] == e_trial.id
                  and look_note["body"]["rule_preset"] == "trial-5"
                  and look_note["body"]["sizing"] == sz_reg and look_note["body"]["match_tolerance"] == 20.0
                  and "counts as no reading" in look_note["body"]["says"]
                  and not any("score" in k for t in [look_note["body"]["sizing"]["matched"]] for k in t)
                  and lcl.brief_history(brief.id, cal_book, name=brief.name)["fresh_count"] == 0,
                  "3: the look leaves one line in the book the trial is registered against (counts, the design, no "
                  "score of a neuron), and that line is no reading of the brief")
            # legacy trial-3 remains selectable and keeps its exact RULES.md and notice intact
            prereg_t3 = tmp / "my_trial_t3" / "prereg"
            reg_t3 = lt.register_trial(prereg_t3, hP, brief, bars, e_trial, trial_name="standin_t3_trial",
                                       rule_preset="trial-3", **KW)
            v_t3 = lt.verify_registration(prereg_t3)
            rules_txt_t3 = (prereg_t3 / "RULES.md").read_text()
            check(v_t3["ok"] and reg_t3["trial"]["rule_preset"] == "trial-3" and reg_t3["trial"]["v"] == 3
                  and "loudness_ratio_min" not in reg_t3["trial"]
                  and reg_t3["rule_stands"] == lt.TRIAL3_RULE_STANDS_SAY + "."
                  and lt.TRIAL3_RULE_STANDS_SAY in rules_txt_t3
                  and "not expected to pass" in reg_t3["rule_stands"] and "ROADMAP section viii" in reg_t3["rule_stands"],
                  "3: legacy trial-3 stays selectable, verifies cleanly, and keeps its original notice")
            for needle in ("rule preset: `trial-3` (version 3)",
                           "is counted as moving as much",
                           "The same-site family is not asked this",
                           "At this trial's level at most `0` of the `39` control edits of a family on the fresh items, "
                           "and `0` of the reworded set's `19`, may move as much or be counted so",
                           "As the rule stands a trial is not expected to pass it. Each stand-in is drawn from a band "
                           "on BOTH sides",
                           "a trial read of record is expected to spend the edit's one trial on a verdict the rule has "
                           "settled, not the edit",
                           "counts for the edit only when, as read, it changed the stream at least as much as the edit did",
                           "over the prompt's positions, over the positions that predict the answer, and at the last "
                           "position, where this brief's metric is read",
                           "and a control edit or an edit with no such figure, is counted as moving as much",
                           "The matching factor has no part in this"):
                check(needle in rules_txt_t3, f"3: legacy trial-3 RULES.md says \"{needle}\"")
            # a design that by that look could not pass: registered, said so, and not read of record
            pre_cant = tmp / "cannot_pass" / "prereg"
            reg_cant = lt.register_trial(pre_cant, hP, brief, bars, e_trial, trial_name="cannot_pass",
                                         **{**KW, "match_tolerance": 1.0})
            cond_cant = lt.record_conditions(pre_cant, reg_cant["trial"], book=cal_book)
            cond_unlooked = lt.record_conditions(prereg_dir, {k: v for k, v in reg["trial"].items() if k != "sizing"},
                                                 book=cal_book)
            n_cant = lb.verify(cal_book)["entries"]
            check(reg_cant["trial"]["sizing"]["matched"]["could_pass"] is False
                  and reg_cant["trial"]["sizing"]["matched"]["counted_as"] < 39 and len(reg_cant["warnings"]) >= 1
                  and "could not pass" in reg_cant["warnings"][0] and "could not all be drawn: 0 of 39" in reg_cant["warnings"][0]
                  and "register it with a wider" not in reg_cant["warnings"][0]
                  and "does not change what a control edit must deliver to count" in reg_cant["warnings"][0]
                  and "BY THAT LOOK THIS TRIAL COULD NOT PASS" in (pre_cant / "RULES.md").read_text()
                  and lt.verify_registration(pre_cant)["ok"]
                  and any("by the look taken at registration it could not pass" in r for r in cond_cant["reasons"])
                  and not any("could not pass" in r for r in lt.record_conditions(prereg_dir, reg["trial"], book=cal_book)["reasons"])
                  and any("records no look" in r for r in cond_unlooked["reasons"])
                  and refuses(lambda: lt.run_trial_of_record(hP, pre_cant, out_dir=tmp / "cannot_pass" / "out", book_path=cal_book),
                              lt.TrialRefused, "by the look taken at registration it could not pass")
                  and lb.verify(cal_book)["entries"] == n_cant,
                  f"3: a trial whose control sets could not count as enough separate draws is registered with a warning, its "
                  f"rules say so, and it is not read of record; nor is one whose registration records no look "
                  f"({reg_cant['trial']['sizing']['matched']})")
            # more control edits than one neuron has eligible sites: the sets cannot all be drawn, and the words say
            # that and not "too few draws" (126 would be enough for the level; a reading asked for 150 ends void)
            e_one = build([we.silence(2, [9])], "one neuron")
            reg_many = lt.register_trial(tmp / "too_many" / "prereg", hP, brief, bars, e_one, trial_name="too_many",
                                         **{**KW, "controls_per_family": 150})
            sz_many = reg_many["trial"]["sizing"]["matched"]
            check(sz_many["all_drawn"] is False and sz_many["could_pass"] is False and 39 <= sz_many["found"] < 150
                  and len(reg_many["warnings"]) == 1
                  and f"could not all be drawn: {sz_many['found']} of 150" in reg_many["warnings"][0]
                  and f"{sz_many['disjoint_sets']} of those drawn share no site with one another and a pass needs 39, "
                      f"so from 39 to {sz_many['disjoint_sets']} control edits would do" in reg_many["warnings"][0]
                  and sz_many["disjoint_sets"] == sz_many["found"]
                  and "count as" not in reg_many["warnings"][0]
                  and f"only `{sz_many['found']}` of the sets could be drawn" in (tmp / "too_many" / "prereg" / "RULES.md").read_text()
                  and any("could not all be drawn" in r for r in lt.record_conditions(
                      tmp / "too_many" / "prereg", reg_many["trial"], book=cal_book)["reasons"]),
                  f"3: where a trial's control sets cannot all be drawn the look says that, in the warning, the rules and "
                  f"the reason it is not of record ({sz_many})")
            look_few = {"all_drawn": False, "found": 90, "control_edits": 99, "fewest_eligible": 12, "disjoint_sets": 7,
                        "needs": 19}
            said_few = lt._look_words("fresh items'", look_few, 1.02)
            said_some = lt._look_words("fresh items'", {**look_few, "disjoint_sets": 45}, 1.02)
            check("could not all be drawn: 90 of 99" in said_few and "only 7 share no site" in said_few
                  and "fewer control edits would not do either" in said_few and "control edits would do" not in said_few
                  and "45 of those drawn share no site with one another and a pass needs 19, so from 19 to 45 control "
                      "edits would do" in said_some,
                  "3: where the sets cannot all be drawn, the look says fewer control edits would do only when enough of "
                  f"those drawn share no site: 90 drawn of which 7 share none do not make the 19 a pass needs ({said_few[-120:]})")
            check(refuses(lambda: lt.register_trial(prereg_dir, hP, brief, bars, e_trial, trial_name="dup", **KW), lt.TrialRefused),
                  "3: register_trial refuses overwriting existing prereg/")
            # a folder that cannot be made, and a book that cannot be written: each refused in words, with no look
            # left in the book for a folder that is not there, and no folder left for a look that was not entered
            if os.geteuid() != 0:
                locked = tmp / "locked"
                locked.mkdir()
                os.chmod(locked, 0o500)
                n_locked = lb.verify(cal_book)["entries"]
                try:
                    ok_locked = refuses(lambda: lt.register_trial(locked / "t" / "prereg", hP, brief, bars, e_trial,
                                                                  trial_name="locked", **KW),
                                        lt.TrialRefused, "cannot be written")
                finally:
                    os.chmod(locked, 0o700)
                ro_book = tmp / "read_only_book.jsonl"
                shutil.copy2(cal_book, ro_book)
                n_ro = lb.verify(ro_book)["entries"]
                os.chmod(ro_book, 0o400)
                try:
                    ok_ro = refuses(lambda: lt.register_trial(tmp / "ro" / "prereg", hP, brief, bars, e_trial,
                                                              trial_name="ro", **{**KW, "book_path": ro_book}),
                                    lt.TrialRefused, "could not be entered in read_only_book.jsonl")
                finally:
                    os.chmod(ro_book, 0o600)
                check(ok_locked and lb.verify(cal_book)["entries"] == n_locked and not (locked / "t").exists()
                      and ok_ro and not (tmp / "ro" / "prereg").exists() and lb.verify(ro_book)["entries"] == n_ro,
                      "3: a registration folder that cannot be made is refused before the look is taken (no line in the "
                      "book), and a book that cannot be written to is refused as a registration is, with no folder left")

            sums = (prereg_dir / "SHA256SUMS").read_bytes()
            first = sums.split(b"\n")[0]
            mutators = {
                "a file changed": lambda d: (d / "trial.json").write_text((d / "trial.json").read_text() + " "),
                "a file added": lambda d: (d / "sneaky.txt").write_text("hi"),
                "a file added and listed in the sums": lambda d: (
                    (d / "columns.npy").write_bytes(b"x"),
                    (d / "SHA256SUMS").write_bytes(lt._sums_bytes(d, list(lt.REG_FILES) + ["columns.npy"]))),
                "a weight file": lambda d: (d / "payload.safetensors").write_bytes(b"fake"),
                "a folder inside": lambda d: ((d / "sub").mkdir(), (d / "sub" / "x").write_text("x")),
                "a link inside": lambda d: os.symlink("/etc/hostname", d / "link"),
                "a file missing": lambda d: (d / "RULES.md").unlink(),
                "a newline added to the sums": lambda d: (d / "SHA256SUMS").write_bytes(sums + b"\n"),
                "the sums in CRLF": lambda d: (d / "SHA256SUMS").write_bytes(sums.replace(b"\n", b"\r\n")),
                "an upper-case digest": lambda d: (d / "SHA256SUMS").write_bytes(sums.replace(first, first[:64].upper() + first[64:])),
                "a line repeated": lambda d: (d / "SHA256SUMS").write_bytes(sums + first + b"\n"),
                # the sums written again after the change: only what the files say of one another can refuse these
                "RULES.md changed by hand, its sums written again": lambda d: (
                    (d / "RULES.md").write_text((d / "RULES.md").read_text().replace("in BOTH batch classes", "in one batch class")),
                    lt._write_sha256sums(d)),
                "registered_at changed, its sums written again": lambda d: (
                    (d / "registered_at").write_text("2020-01-01T00:00:00Z\n"), lt._write_sha256sums(d)),
                "trial.json's tolerance changed, its sums written again": lambda d: (
                    (d / "trial.json").write_text((d / "trial.json").read_text().replace('"match_tolerance": 20.0', '"match_tolerance": 50.0')),
                    lt._write_sha256sums(d)),
                "trial.json's loudness_ratio_min changed, its sums written again": lambda d: (
                    (d / "trial.json").write_text((d / "trial.json").read_text().replace('"loudness_ratio_min": 0.5', '"loudness_ratio_min": 0.1')),
                    lt._write_sha256sums(d)),
            }
            for label, mutator in mutators.items():
                twin = tmp / ("bad_prereg_" + re.sub(r"\W+", "_", label))
                shutil.copytree(prereg_dir, twin)
                mutator(twin)
                check(refuses(lambda: lt.verify_registration(twin), lt.TrialRefused), f"3: verify_registration refuses {label}")

            prereg_car = tmp / "carried_trial" / "prereg"
            lt.register_trial(prereg_car, hP, brief, bars, e_car, trial_name="carried_trial", saved_edit_dir=saved_car, **KW)
            v_car = lt.verify_registration(prereg_car)
            check(v_car["trial"]["edit_provenance"] == "carried" and v_car["trial"]["payload_sha256"] == prov_car["payload_sha256"]
                  and not (prereg_car / "payload.safetensors").exists(),
                  "3: carried-edit prereg/ stores payload_sha256 only, never payload.safetensors")
            e_car_loaded = lt.load_registered_edit(hP, v_car["edit_manifest"], payload_dir=saved_car)
            check(e_car_loaded.id == e_car.id, "3: load_registered_edit verifies and loads carried edit from external payload_dir")

            # ------------------------------------------------------------------ 4. the judgement, by planted cases
            section("4. The judgement: the folded tolerance, passed, failed, and every void")
            b_unit = lbr.pronoun_pull_brief(hP.tokenizer, max_fresh_readings=1)
            bars_unit = lcl.BarSet(brief_id=b_unit.id)

            def _good_fresh_classes() -> Dict[str, Any]:
                effs = [
                    {"frame_id": f"pr_k0{i}", "half": 0 if i <= 4 else 1, "item_id": f"i{i}", "value": -1.5}
                    for i in range(1, 9)
                ]
                return {
                    cls: {
                        "item_effects": effs,
                        "floor": 0.05,
                        "reversed_mean": 1.4,
                        "controls": {"other_sites_matched": [-0.05] * 39, "same_site": [0.02] * 39},
                    }
                    for cls in ("small", "large")
                }

            good_bats = {
                "neutral_text": {"mean_kl": 0.001},
                "near_misses": {"mean_effect": -0.02, "abs_effect": 0.02},
                "labelled_panel": {"own_drop": 0.0, "mean_kl": 0.001},
                "habitat": {"available": False},
            }
            knobs_none = {"prompt_arms": [], "prompt_arms_state": lcl.PROMPT_ARMS_NONE}
            fj_good = lcl.judge_claim(brief=b_unit, bars=bars_unit, classes=_good_fresh_classes(), batteries=good_bats,
                                      cheaper_knobs=knobs_none)
            check(fj_good["verdict"] == "lead", f"4: synthetic good fresh claim returns lead (got {fj_good['verdict']})")

            def folded_in(value: float = -1.5, gap: Optional[float] = 0.0, n: int = 8) -> Dict[str, Any]:
                return {
                    cls: {
                        "available": True, "taken_count": n, "expected_count": n,
                        "rows_identical_all": True, "same_bits_count": n if gap == 0.0 else 0,
                        "item_effects": [{**x, "value": value} for x in _good_fresh_classes()[cls]["item_effects"]],
                        "max_abs_gap": gap, "mean_abs_gap": gap, "between_kl_max": 0.0,
                    }
                    for cls in ("small", "large")
                }

            def rw_in(value: float = -1.5, controls: Any = None) -> Dict[str, Any]:
                return {cls: {"item_effects": [{**x, "value": value} for x in _good_fresh_classes()[cls]["item_effects"]],
                              "floor": 0.05, "controls": {"other_sites_matched": [-0.05] * 19 if controls is None else controls}}
                        for cls in ("small", "large")}

            fe_good = lt.judge_folded(b_unit, bars_unit, fj_good, folded_in())
            rw_good = lt.judge_reworded(b_unit, bars_unit, rw_in(), folded_in())
            tj_pass = lt.judge_trial(b_unit, bars_unit, fj_good, folded_eval=fe_good, reworded_eval=rw_good)
            check(tj_pass["verdict"] == "passed", f"4: all gates passing yields 'passed' (got {tj_pass['verdict']})")

            # the tolerance: the card's own figures (floor 0.1534, effect 1.4057, bar 0.3392), and its cap
            tol_card = lt.folded_tolerance(0.1534, -1.4057, 0.3392, floor_mult=lt.DEFAULT_FOLDED_FLOOR_MULT,
                                           rel=lt.DEFAULT_FOLDED_REL_TOL, least=lt.DEFAULT_FOLDED_MIN_TOL)
            check(abs(tol_card - 0.1534) < 1e-9 and tol_card <= 0.5 * 0.3392
                  and lt.folded_tolerance(0.5, -1.0, 0.3, floor_mult=3.0, rel=0.05, least=0.02) == 0.15,
                  f"4: the folded tolerance is one floor on the card's figures ({tol_card:.4f}) and never above half the house bar")
            fe_half = lt.judge_folded(b_unit, bars_unit, fj_good, folded_in(value=-0.8, gap=0.7))
            check(not fe_half["ok"] and fe_half["available"]
                  and lt.judge_trial(b_unit, bars_unit, fj_good, folded_eval=fe_half, reworded_eval=rw_good)["verdict"] == "failed",
                  "4: a folded form that delivers half the per-row effect is not agreement: 'failed'")
            fe_nogap = lt.judge_folded(b_unit, bars_unit, fj_good, folded_in(gap=None))
            check(not fe_nogap["ok"], "4: a folded form with no item gap recorded is not called agreement")
            rw_bad = lt.judge_reworded(b_unit, bars_unit, rw_in(value=-0.01), folded_in(value=-0.01))
            check(lt.judge_trial(b_unit, bars_unit, fj_good, folded_eval=fe_good, reworded_eval=rw_bad)["verdict"] == "failed"
                  and not rw_bad["ok"], "4: planted reworded failure yields 'failed'")
            rw_noctl = lt.judge_reworded(b_unit, bars_unit, rw_in(controls=[]), folded_in())
            check(not rw_noctl["ok"], "4: a reworded set with no control edits to stand against does not pass")

            fe_unavail = lt.judge_folded(b_unit, bars_unit, fj_good, {"small": {"available": False}, "large": {"available": False}})
            fe_part = lt.judge_folded(b_unit, bars_unit, fj_good, {"small": folded_in()["small"], "large": {"available": False, "why": "x"}})
            voids = {
                "the base checksum changed": lt.judge_trial(b_unit, bars_unit, fj_good, folded_eval=fe_good, reworded_eval=rw_good, base_checksum_unchanged=False),
                "the unpacker fell back": lt.judge_trial(b_unit, bars_unit, fj_good, folded_eval=fe_good, reworded_eval=rw_good, unpacker_fallbacks=1),
                "the folded form was not read": lt.judge_trial(b_unit, bars_unit, fj_good, folded_eval=fe_unavail, reworded_eval=rw_good),
                "the folded form was read in one class only": lt.judge_trial(b_unit, bars_unit, fj_good, folded_eval=fe_part, reworded_eval=rw_good),
                "the reworded set was not read": lt.judge_trial(b_unit, bars_unit, fj_good, folded_eval=fe_good, reworded_eval=None),
            }
            for label, tj in voids.items():
                check(tj["verdict"] == "void", f"4: void when {label} (got {tj['verdict']})")
            twin_ok = {"taken": True, "same_bits": True, "metrics": {"odds": {"mean": -1.0}}, "gap": {"odds": {"abs": 0.0}}}

            def ex_of(second: Dict[str, Any]) -> Dict[str, Any]:
                return lt.extract_folded_class({"items": [
                    {"status": "ok", "item": {"name": "n0"}, "classes": {"small": {"folded": twin_ok}}}, second]},
                    [DrawnStub("n0"), DrawnStub("n1")], "small", "odds")

            ex_part = ex_of({"status": "ok", "item": {"name": "n1"}, "classes": {"small": {"folded": {"taken": False, "why": "no twin"}}}})
            ex_none = ex_of({"status": "ok", "item": {"name": "n1"}, "classes": {"small": {"arms": []}}})
            ex_nan = ex_of({"status": "ok", "item": {"name": "n1"}, "classes": {"small": {"folded": {
                **twin_ok, "metrics": {"odds": {"mean": None}}}}}})
            check(ex_part["available"] is False and ex_part["why"] == "no twin" and ex_part["taken_count"] == 1
                  and ex_part["expected_count"] == 2 and ex_none["available"] is False and ex_none["why"] == "folded twin missing"
                  and ex_nan["available"] is False and ex_nan["why"] == "the folded form gave a finite reading on 1 of the 2 items that read",
                  "4: a folded form read on some of the items that read is not the folded form of the reading "
                  f"({ex_part['why']}; {ex_none['why']}; {ex_nan['why']})")
            ex_unstable = ex_of({"status": "unstable", "item": {"name": "n1"}, "classes": {}})
            check(ex_unstable["available"] is True and ex_unstable["expected_count"] == 1 and ex_unstable["drawn_count"] == 2
                  and lt.extract_folded_class({"items": []}, [DrawnStub("n0")], "small", "odds")["why"]
                  == "none of the 1 items read in this class",
                  "4: an item that did not read is in neither form: it does not make the folded form 'not read'")

            # with no bar (the floor too loud) the folded form is said to have none to clear, and nothing else of a bar
            loud = _good_fresh_classes()
            for cls in loud:
                loud[cls]["floor"] = 0.5
            fj_loud = lcl.judge_claim(brief=b_unit, bars=bars_unit, classes=loud, batteries=good_bats, cheaper_knobs=knobs_none)
            fe_loud = lt.judge_folded(b_unit, bars_unit, fj_loud, folded_in())
            rw_loud_in = rw_in()
            for cls in rw_loud_in:
                rw_loud_in[cls]["floor"] = 0.5
            rw_loud = lt.judge_reworded(b_unit, bars_unit, rw_loud_in, folded_in())
            said = " ".join(fe_loud["reasons"] + rw_loud["reasons"])
            check(fj_loud["verdict"] == "kept the base" and not fe_loud["ok"] and fe_loud["classes"]["small"]["no_bar"] is True
                  and "floor too loud" in said and "(None)" not in said and "did not replicate" not in said
                  and "did not clear" not in said,
                  f"4: with the floor too loud the folded form and the reworded set are said to have no bar, and are not "
                  f"said to have missed one ({said[:160]})")

            # a pass that one of the brief's prompt arms matched is called that, with the arm's own figure
            knobs_arm = {"prompt_arms": [{"index": 0, "prompt_sha256": "ab12", "directed_effect": 1.6, "near_miss_abs": 0.01}],
                         "prompt_arms_state": lcl.PROMPT_ARMS_RUN}
            fj_knob = lcl.judge_claim(brief=b_unit, bars=bars_unit, classes=_good_fresh_classes(), batteries=good_bats,
                                      cheaper_knobs=knobs_arm)
            tj_knob = lt.judge_trial(b_unit, bars_unit, fj_knob, folded_eval=fe_good, reworded_eval=rw_good)
            knobs_strong = {"prompt_arms": [{"index": 0, "prompt_sha256": "cd34", "directed_effect": 8.72, "near_miss_abs": 1.38}],
                            "prompt_arms_state": lcl.PROMPT_ARMS_RUN}
            knobs_blunt = {"prompt_arms": [{"index": 0, "prompt_sha256": "ef56", "directed_effect": 8.72, "near_miss_abs": 6.0}],
                           "prompt_arms_state": lcl.PROMPT_ARMS_RUN}
            fj_strong = lcl.judge_claim(brief=b_unit, bars=bars_unit, classes=_good_fresh_classes(), batteries=good_bats,
                                        cheaper_knobs=knobs_strong)
            fj_blunt = lcl.judge_claim(brief=b_unit, bars=bars_unit, classes=_good_fresh_classes(), batteries=good_bats,
                                       cheaper_knobs=knobs_blunt)
            s_strong = lcl.claim_sentence(b_unit, fj_strong, {"main_dose": 1.0, "design": {"match_tolerance": 2.0}}) or ""
            s_blunt = lcl.claim_sentence(b_unit, fj_blunt, {"main_dose": 1.0, "design": {"match_tolerance": 2.0}}) or ""
            check(fj_strong["verdict"] == "lead, matched by a cheaper knob" and fj_blunt["verdict"] == "lead"
                  and "matched by prompt arm 0 (it moved odds by 8.7200 in the brief's direction, near-miss 1.3800)" in s_strong
                  and "no author prompt arm matched it (the author's strongest prompt arm moved odds by 8.7200 in the "
                      "brief's direction, near-miss 6.0000)" in s_blunt
                  and fj_strong["cheaper_knobs"]["matched_arm"]["near_miss"].endswith("as a share of its own effect")
                  and fj_blunt["cheaper_knobs"]["matched_arm"] is None,
                  "4: a prompt arm that moves the metric six times as far with a near-miss effect past the bar in size and "
                  f"within it as a share of its own effect matches the edit; the sentence gives the matched arm's own "
                  f"figures, or the strongest arm's when none matched ({fj_strong['verdict']})")
            # two arms, and the weaker is the one that matched: the figures said are its own, not the strongest arm's.
            # And an arm whose near-miss effect was not read matches on its effect alone, and is said so.
            knobs_two = {"prompt_arms": [{"index": 0, "prompt_sha256": "aa11", "directed_effect": 1.6, "near_miss_abs": 0.01},
                                         {"index": 1, "prompt_sha256": "bb22", "directed_effect": 8.72, "near_miss_abs": 6.0}],
                         "prompt_arms_state": lcl.PROMPT_ARMS_RUN}
            knobs_unread = {"prompt_arms": [{"index": 0, "prompt_sha256": "cc33", "directed_effect": 8.72, "near_miss_abs": None}],
                            "prompt_arms_state": lcl.PROMPT_ARMS_RUN}
            fj_two = lcl.judge_claim(brief=b_unit, bars=bars_unit, classes=_good_fresh_classes(), batteries=good_bats,
                                     cheaper_knobs=knobs_two)
            fj_unread = lcl.judge_claim(brief=b_unit, bars=bars_unit, classes=_good_fresh_classes(), batteries=good_bats,
                                        cheaper_knobs=knobs_unread)
            meta_k = {"main_dose": 1.0, "design": {"match_tolerance": 2.0}}
            s_two = lcl.claim_sentence(b_unit, fj_two, meta_k) or ""
            s_unread = lcl.claim_sentence(b_unit, fj_unread, meta_k) or ""
            sheet_unread = lcl.render_sheet(b_unit, bars_unit, fj_unread, meta_k, None)
            tj_unread = lt.judge_trial(b_unit, bars_unit, fj_unread, folded_eval=fe_good, reworded_eval=rw_good)
            check(fj_two["cheaper_knobs"]["matched_by"] == "prompt arm 0"
                  and "matched by prompt arm 0 (it moved odds by 1.6000 in the brief's direction, near-miss 0.0100)" in s_two
                  and "8.7200" not in s_two
                  and fj_unread["verdict"] == "lead, matched by a cheaper knob"
                  and fj_unread["cheaper_knobs"]["matched_arm"]["near_miss"] == "not read"
                  and "near-miss not read)" in s_unread and "near-miss none" not in s_unread
                  and "near_miss_abs=not read" in sheet_unread
                  and "a prompt arm matches when it moved the metric at least 0.95 times as far as the edit" in sheet_unread
                  and "an arm whose near-miss effect was not read matches on its effect alone" in sheet_unread
                  and tj_unread["cheaper_knob"]["near_miss"] == "not read"
                  and "was not read, and it is taken to match on its effect alone" in lt._knob_near_miss(tj_unread["cheaper_knob"]),
                  "4: the arm that matched is said with its own figures (not the strongest arm's), an arm whose near-miss "
                  "effect was not read matches on its effect alone and is said so, and a sheet states the rule an arm "
                  "matches by")
            check(fj_knob["verdict"] == "lead, matched by a cheaper knob" and tj_knob["verdict"] == "passed, matched by a cheaper knob"
                  and tj_knob["verdict"] in lt.PASSED
                  and {k: tj_knob["cheaper_knob"][k] for k in ("name", "directed_effect", "near_miss_abs",
                                                                "edit_directed_effect", "edit_near_miss_abs")} == {
                      "name": "prompt arm 0", "directed_effect": 1.6, "near_miss_abs": 0.01, "edit_directed_effect": 1.5,
                      "edit_near_miss_abs": 0.02}
                  and tj_knob["cheaper_knob"]["near_miss"].endswith("in size")
                  and "its near-miss effect was 0.0100 against the edit's 0.0200" in lt._knob_near_miss(tj_knob["cheaper_knob"])
                  and tj_pass["cheaper_knob"] is None and lt.TRIAL_VERDICTS[:2] == lt.PASSED,
                  f"4: a pass matched by a cheaper knob reads 'passed, matched by a cheaper knob' and carries the arm's "
                  f"figures beside the edit's, its near-miss effect among them ({tj_knob['verdict']})")

            # the sentence: only a trial of record that passed has one, and it says what was found
            meta_s = {
                "date": "2026-11-19T00:00:00Z", "model_id": "m", "weights_id": "w" * 64, "unpacker": "compiled",
                "edit_id": e_trial.id, "edit_linears": e_trial.linears(), "main_dose": 2.0,
                "bars_sha256": bars_unit.id, "bars_calibration_seq": 3, "reading_index": 2, "max_fresh_readings": 2,
                "kept_back": {"frames": 8, "published": 8}, "book": {"name": "level_book.jsonl", "default": True},
                "design": {"match_tolerance": 2.0, "rows": {"small": 12, "large": 32}}, "prompt_named_site": False,
                "trial_sha256": "f" * 64, "of_record": True, "not_of_record": [], "rerun_of": None,
                "repo_commit": "c" * 40, "reworded_use_index": 1, "registration_seq": 41, "earlier_fresh_readings": 1,
                "source_claim": {"seq": 10, "verdict": "lead", "reading_index": 1},
                "shams": None,
            }
            cfg_s = {"trial_name": "t", "reworded_id": rset.id, "reworded_origin": lt.reworded_origin(rset, b_unit)}
            sent = lt.trial_sentence(b_unit, cfg_s, fj_good, tj_pass, meta_s) or ""
            for needle in ("at dose 2", "fresh reading 2 of 2", "no author prompt arm was compared with it (none in the brief)",
                           "starter set in the instrument's source", "claim reading of this edit at book line 10",
                           "selection not matched", "in the level book of the environment it ran in, at line 41",
                           "which 1 earlier fresh reading of the brief in this book had already read",
                           "in a process that had asked nothing of the model before it",
                           "Those figures are of the large batch class (rows 32); in the small one (rows 12)",
                           "in the small class", "It was read once in that book", " Passed. "):
                check(needle in sent, f"4: a passed trial of record's sentence says \"{needle}\"")
            check("no author prompt arm matched it" not in sent and "owner-written" not in sent.lower()
                  and "This is a lead" not in sent and "Driver prompt" not in sent and "side book" not in sent
                  and KEPT_OUT_RE.search(sent) is None,
                  "4: and does not say a prompt arm was matched against when none ran, who wrote the reworded set, or "
                  "anything of a driver's prompt")
            sent_knob = lt.trial_sentence(b_unit, cfg_s, fj_knob, tj_knob, {**meta_s, "earlier_fresh_readings": 0}) or ""
            check("Passed, matched by a cheaper knob." in sent_knob and " Passed. " not in sent_knob
                  and "The cheaper knob: prompt arm 0" in sent_knob and "moved odds by 1.6000" in sent_knob
                  and "against the edit's 1.5000" in sent_knob and "matched by prompt arm 0" in sent_knob
                  and "which no earlier fresh reading in this book had read" in sent_knob,
                  "4: a pass a cheaper knob matched says so where it says 'passed', with the arm's figure beside the edit's")
            sham_meta = {**meta_s, "shams": {"count": 39, "sha256": "ab" * 32, "source": "registered with the trial"}}
            loud_sham = _good_fresh_classes()
            for cls in loud_sham:
                loud_sham[cls]["controls"]["sham_target"] = [0.01] * 39
            fj_sham = lcl.judge_claim(brief=b_unit, bars=bars_unit, classes=loud_sham, batteries=good_bats,
                                      cheaper_knobs=knobs_none, selection_mode="declared_rule")
            sent_sham = lcl.claim_sentence(b_unit, fj_sham, sham_meta, tail=False) or ""
            check("sham-target control edits, registered with the trial and checked" in sent_sham
                  and "supplied with the claim" not in sent_sham
                  and "supplied with the claim" in (lcl.claim_sentence(b_unit, fj_sham, {**meta_s, "shams": {"count": 39}}) or "")
                  and "sham-target controls: 39 registered with the trial" in lcl.render_sheet(b_unit, bars_unit, fj_sham, sham_meta, None)
                  and "Driver prompt did not name a suspected site. This is a lead, not a finding of record."
                  in (lcl.claim_sentence(b_unit, fj_sham, sham_meta) or ""),
                  f"4: a trial's sham controls are said to be registered with the trial; a claim's, supplied with the claim "
                  f"({fj_sham['verdict']})")
            SHEETS.append(sent)
            SHEETS.append(sent_knob)
            check(lt.trial_sentence(b_unit, cfg_s, fj_good, tj_pass, {**meta_s, "of_record": False}) is None
                  and lt.trial_sentence(b_unit, cfg_s, fj_good, tj_pass, {**meta_s, "rerun_of": "x" * 64}) is None
                  and lt.trial_sentence(b_unit, cfg_s, fj_good, {**tj_pass, "verdict": "failed"}, meta_s) is None,
                  "4: a dry run, a re-run and a trial that did not pass have no sentence")
            # the sentence names the earlier readings of the edit's direction on any brief, as the gate found them, and a
            # folded tolerance registered other than the code's defaults, with its value
            sd_row = {"seq": 3, "kind": "claim", "brief_name": "another_brief", "brief_id": "b" * 64, "edit_id": "a" * 64,
                      "knob_id": None, "trial_name": None, "trial_kind": None, "main_dose": 1.0, "scale": 0.5, "cos": 1.0,
                      "how": "its saved payload", "verdict": "lead", "verdict_seq": 9, "reading_index": 1,
                      "knob_more": False}
            cfg_f = {**cfg_s, "folded_tol_floor_mult": 1.5, "folded_tol_rel": lt.DEFAULT_FOLDED_REL_TOL,
                     "folded_tol_min": lt.DEFAULT_FOLDED_MIN_TOL}
            sent_sd = lt.trial_sentence(b_unit, cfg_f, fj_good, tj_pass, {**meta_s, "same_direction": [sd_row]}) or ""
            sent_sd0 = lt.trial_sentence(b_unit, {**cfg_s, "folded_tol_floor_mult": lt.DEFAULT_FOLDED_FLOOR_MULT},
                                         fj_good, tj_pass, {**meta_s, "same_direction": []}) or ""
            check(f"Of this edit's direction ({lcl.DIRECTION_WORDS}) the book had before it, on any brief, 1 claim reading "
                  f"and 0 trials: line 3, a claim reading of edit {'a' * 12} (this edit is 0.5 times it) at dose 1 on brief "
                  "\"another_brief\" -> lead." in sent_sd
                  and "Its folded-form tolerance was registered with a floor multiplier of 1.5, where the code's default is "
                      "1 (the tolerance is the largest of" in sent_sd
                  and "share of the per-row effect of" not in sent_sd
                  and "on any brief, 0 claim readings and 0 trials." in sent_sd0 and "folded-form tolerance" not in sent_sd0
                  and "Of this edit's direction" not in sent and lt.folded_settings_words(cfg_s) == ""
                  and "a least tolerance of 0.05, where the code's default is 0.02" in lt.folded_settings_words(
                      {**cfg_f, "folded_tol_min": 0.05})
                  and KEPT_OUT_RE.search(sent_sd) is None,
                  "4: a trial's sentence of record names the readings of its edit's direction on any brief that the book "
                  "had before it, and says when its folded tolerance was registered with a floor multiplier (or another "
                  "setting) other than the code's default, with the value")
            SHEETS.append(sent_sd)

            # pure trial-5 planted cases: selective high-norm edit passes; loud-unselective, null, near-miss harm,
            # and dead-control edits fail under trial-5
            def _t5_classes(
                *,
                val: float = -1.27,
                osm_ctls: Optional[List[float]] = None,
                ss_ctls: Optional[List[float]] = None,
                edit_deliv: float = 1.0,
                osm_deliv: Optional[List[float]] = None,
                ss_deliv: Optional[List[float]] = None,
            ) -> Dict[str, Any]:
                base = _good_fresh_classes()
                d_osm = [0.70 + 0.25 * (i / 38.0) for i in range(39)] if osm_deliv is None else list(osm_deliv)
                d_ss = [0.9] * 39 if ss_deliv is None else list(ss_deliv)
                for cls in ("small", "large"):
                    base[cls]["item_effects"] = [{**x, "value": val} for x in base[cls]["item_effects"]]
                    base[cls]["controls"] = {
                        "other_sites_matched": [-0.15] * 39 if osm_ctls is None else list(osm_ctls),
                        "same_site": [-0.10] * 39 if ss_ctls is None else list(ss_ctls),
                    }
                    base[cls]["controls_delivered"] = {
                        "other_sites_matched": {"edit": edit_deliv, "controls": d_osm, "filter_quiet": True},
                        "same_site": {"edit": edit_deliv, "controls": d_ss, "filter_quiet": False},
                    }
                return base

            def _t5_rw(
                *,
                val: float = -1.27,
                ctls: Optional[List[float]] = None,
                edit_deliv: float = 1.0,
                ctl_deliv: Optional[List[float]] = None,
            ) -> Dict[str, Any]:
                r = rw_in(value=val, controls=[-0.15] * 19 if ctls is None else list(ctls))
                d_rw = [0.70 + 0.25 * (i / 18.0) for i in range(19)] if ctl_deliv is None else list(ctl_deliv)
                for cls in ("small", "large"):
                    r[cls]["controls_delivered"] = {
                        "other_sites_matched": {"edit": edit_deliv, "controls": d_rw, "filter_quiet": True},
                    }
                return r

            fj_t5_sel = lcl.judge_claim(brief=b_unit, bars=bars_unit, classes=_t5_classes(), batteries=good_bats,
                                        cheaper_knobs=knobs_none, rule_preset="trial-5")
            fe_t5_sel = lt.judge_folded(b_unit, bars_unit, fj_t5_sel, folded_in(value=-1.27))
            rw_t5_sel = lt.judge_reworded(b_unit, bars_unit, _t5_rw(), folded_in(value=-1.27), rule_preset="trial-5")
            tj_t5_sel = lt.judge_trial(b_unit, bars_unit, fj_t5_sel, folded_eval=fe_t5_sel, reworded_eval=rw_t5_sel,
                                       rule_preset="trial-5")
            check(tj_t5_sel["verdict"] == "passed" and tj_t5_sel["rule_preset"] == "trial-5"
                  and tj_t5_sel["loudness_ratio_min"] == 0.5
                  and tj_t5_sel["effective_controls"]["target"]["large"]["other_sites_matched"] == 39
                  and tj_t5_sel["effective_controls"]["reworded"]["large"]["other_sites_matched"] == 19
                  and tj_t5_sel["control_p_fw"]["target"]["large"]["other_sites_matched"]["raw"] <= 0.05
                  and tj_t5_sel["control_p_fw"]["target"]["large"]["other_sites_matched"]["normalized"] <= 0.05,
                  f"4: trial-5 passes a selective high-norm edit over 0.7x-0.95x controls ({tj_t5_sel['verdict']})")
            # loud-but-unselective (2x louder, 1.5x raw effect -> worse selectivity) fails under trial-5
            fj_t5_loud = lcl.judge_claim(
                brief=b_unit, bars=bars_unit,
                classes=_t5_classes(val=-1.5, osm_ctls=[-1.0] * 39, edit_deliv=2.0, osm_deliv=[1.0] * 39, ss_deliv=[1.9] * 39),
                batteries=good_bats, cheaper_knobs=knobs_none, rule_preset="trial-5",
            )
            fe_t5_loud = lt.judge_folded(b_unit, bars_unit, fj_t5_loud, folded_in(value=-1.5))
            tj_t5_loud = lt.judge_trial(b_unit, bars_unit, fj_t5_loud, folded_eval=fe_t5_loud, reworded_eval=rw_t5_sel,
                                        rule_preset="trial-5")
            check(tj_t5_loud["verdict"] == "failed" and fj_t5_loud["verdict"] == "no better than control edits"
                  and fj_t5_loud["classes"]["large"]["controls"]["other_sites_matched"]["raw"]["passes_alpha"] is True
                  and fj_t5_loud["classes"]["large"]["controls"]["other_sites_matched"]["normalized"]["passes_alpha"] is False,
                  f"4: trial-5 fails a 2x-louder unselective edit (raw passes, normalized fails; {tj_t5_loud['verdict']})")
            # same-site unselective and reworded unselective also fail under trial-5
            fj_t5_ss = lcl.judge_claim(
                brief=b_unit, bars=bars_unit,
                classes=_t5_classes(val=-1.5, ss_ctls=[-1.0] * 39, edit_deliv=2.0, osm_deliv=[1.8] * 39, ss_deliv=[1.0] * 39),
                batteries=good_bats, cheaper_knobs=knobs_none, rule_preset="trial-5",
            )
            rw_t5_loud = lt.judge_reworded(
                b_unit, bars_unit, _t5_rw(val=-1.5, ctls=[-1.0] * 19, edit_deliv=2.0, ctl_deliv=[1.0] * 19),
                folded_in(value=-1.5), rule_preset="trial-5",
            )
            check(fj_t5_ss["verdict"] == "no better than control edits" and not rw_t5_loud["ok"]
                  and lt.judge_trial(b_unit, bars_unit, fj_t5_sel, folded_eval=fe_t5_sel, reworded_eval=rw_t5_loud,
                                     rule_preset="trial-5")["verdict"] == "failed",
                  "4: trial-5 normalized selectivity also blocks unselective edits on same_site and reworded controls")
            # null edit, near-miss-harming edit, and dead-control edit (<0.5x collapsing C_eff) all fail under trial-5
            fj_t5_null = lcl.judge_claim(brief=b_unit, bars=bars_unit, classes=_t5_classes(val=-0.02),
                                         batteries=good_bats, cheaper_knobs=knobs_none, rule_preset="trial-5")
            fj_t5_harm = lcl.judge_claim(brief=b_unit, bars=bars_unit, classes=_t5_classes(),
                                         batteries={**good_bats, "near_misses": {"mean_effect": -0.9, "abs_effect": 0.9}},
                                         cheaper_knobs=knobs_none, rule_preset="trial-5")
            fj_t5_dead = lcl.judge_claim(brief=b_unit, bars=bars_unit,
                                         classes=_t5_classes(osm_deliv=[0.3] * 30 + [0.8] * 9),
                                         batteries=good_bats, cheaper_knobs=knobs_none, rule_preset="trial-5")
            check(fj_t5_null["verdict"] == "kept the base" and fj_t5_harm["verdict"] == "works but harms"
                  and fj_t5_dead["verdict"] == "no better than control edits"
                  and fj_t5_dead["effective_controls"]["large"]["other_sites_matched"] == 9
                  and all(lt.judge_trial(b_unit, bars_unit, fj_x, folded_eval=fe_t5_sel, reworded_eval=rw_t5_sel,
                                         rule_preset="trial-5")["verdict"] == "failed"
                          for fj_x in (fj_t5_null, fj_t5_harm, fj_t5_dead)),
                  "4: trial-5 fails planted null, near-miss-harming, and dead-control (<0.5x collapsing C_eff) edits")

            # ------------------------------------------------------------------ 5. a trial read on the packed stand-in
            section("5. A trial read: of record or refused, a dry run, read once, counted, judged again from its book")
            trial_out = tmp / "my_trial" / "result"
            check(lv.asked_in_process()["readings"] > 0 and lv.asked_in_process()["forwards"] > 0,
                  "5: the process counts the readings it has begun and the forwards the kernel has run")
            msg: List[str] = [""]

            def run_refused(says: str, pre: Path, out: str, *, book: Optional[Path] = None, **kw: Any) -> bool:
                try:
                    lt.run_trial_of_record(hP, pre, out_dir=tmp / out, book_path=book or cal_book, **kw)
                except lt.TrialRefused as exc:
                    msg.append(str(exc))
                    return says.lower() in str(exc).lower()
                return False

            # registered now, while the book allows them, and read later, when it will not: a registration is asked
            # what a fresh reading is asked, and so is the read
            again = tmp / "again" / "prereg"
            lt.register_trial(again, hP, brief, bars, e_trial, trial_name="again", **KW)
            third = tmp / "third" / "prereg"
            e_third = build([we.silence(2, [20, 21])])
            lt.register_trial(third, hP, brief, bars, e_third, trial_name="third", **KW)

            n_before = lb.verify(cal_book)["entries"]
            check(run_refused("would not be of record", prereg_dir, "refused_out")
                  and "first thing its process asks of the model" in msg[-1] and "registration folder" in msg[-1]
                  and "a side book and not the level book" in msg[-1]
                  and "--dry-run" in msg[-1] and lb.verify(cal_book)["entries"] == n_before
                  and not (tmp / "refused_out").exists(),
                  "5: a trial that would not be of record is refused, says each reason, and enters nothing in the book")
            (tmp / "a_file").write_text("not a folder\n")
            check(run_refused("cannot be written to", prereg_dir, "a_file/out", dry_run=True)
                  and run_refused("inside the registration folder", prereg_dir, "my_trial/prereg/out", dry_run=True)
                  and lb.verify(cal_book)["entries"] == n_before
                  and sorted(p.name for p in prereg_dir.iterdir()) == sorted(lt.REG_FILES + ("SHA256SUMS",)),
                  "5: a result folder that cannot be written to, or that is inside the registration folder, is refused "
                  "before anything is entered in the book")

            t_res = lt.run_trial_of_record(hP, prereg_dir, out_dir=trial_out, book_path=cal_book, dry_run=True,
                                           _seed_override=b"trial-standin-seed-32bytes-00001")
            SHEETS.append(t_res["sheet"])
            check(t_res["verdict"] in ("passed", "failed") and t_res["of_record"] is False and t_res["claim_sentence"] is None
                  and t_res["sheet"].startswith("=== DRY RUN OF A TRIAL (not of record)")
                  and "(a dry run: not a verdict of record)" in t_res["sheet"] and "not of record: this process" in t_res["sheet"]
                  and "not of record: the seed of its draw was handed in" in t_res["sheet"]
                  and "not of record: it is read in trial_book.jsonl, a side book" in t_res["sheet"],
                  f"5: read as a dry run it is judged ({t_res['verdict']}), says it is not of record and why, and has no sentence")
            notes = [e["body"] for e in lb.entries(cal_book) if e["kind"] == "note"]
            reg_note = next(n for n in notes if n.get("note_type") == "trial_registration")
            v_note = notes[-1]
            check(v_note["note_type"] == lt.NOTE_DRY_RUN and reg_note["of_record"] is False and reg_note["reading_index"] == 1
                  and reg_note["max_fresh_readings"] == 2 and reg_note["main_dose"] == 1.0 and v_note["main_dose"] == 1.0
                  and isinstance(reg_note["edit_provenance"], dict) and reg_note["edit_provenance"]["rebuilt_recipe"]["terms"]
                  and len(reg_note["kept_back"]["template_ids"]) == 8 and reg_note["process"]["readings"] > 0,
                  "5: the book's notes say dry run, which fresh reading it was, the dose, the edit's recipe and the frames read")
            check(reg_note["direction"] == lcl.direction_record(e_trial) and reg_note["direction"]["v"] == 3
                  and len(reg_note["direction"]["sketch"]) == lcl.SKETCH_DIMS
                  and reg_note["direction"]["sites_say"] == "layers.2.mlp.down_proj: 2 columns (scale)"
                  and reg_note["same_direction"] == [] and t_res["meta"]["same_direction"] == [],
                  "5: a trial's registration note records its edit's sites and a sketch of its payload, and the earlier "
                  "readings of its direction on any brief the gate found (none here)")
            check(t_res["folded"]["available"] is True
                  and all(t_res["folded"]["classes"][c]["same_bits_count"] == t_res["folded"]["classes"][c]["taken_count"] == 4
                          for c in ("small", "large")),
                  "5: the folded form of a silence is the per-row form to the bit, on every item, in both classes")
            check(t_res["reworded"] is not None and t_res["reworded"]["folded"]["available"] is True
                  and "the reworded set" in t_res["sheet"] and "starter set in the instrument's source" in t_res["sheet"]
                  and "read 1 of at most 5 times in this book" in t_res["sheet"],
                  "5: the reworded set is read with its folded form, and the sheet says where it stands and how often it has been read")
            check(t_res["meta"]["base_checksum_unchanged"] is True and t_res["meta"]["base_linears_checked"] >= 18
                  and lv._fell_back() is None and t_res["meta"]["unpacker_fallbacks"] is None
                  and "unpacker fallbacks not counted" in t_res["sheet"] and "unpacker fallbacks 0" not in t_res["sheet"],
                  "5: the base checksum is unchanged over the stand-in's linears; with no compiled unpacker to count "
                  "fallbacks the sheet says they were not counted, and not that there were none")
            seed_file = json.loads((trial_out / "trial_seed.json").read_text())
            check((trial_out / "trial_result.json").is_file() and (trial_out / "TRIAL_SHEET.md").is_file()
                  and len(t_res["seed_hex"]) == 64 and t_res["seed_hex"] not in cal_book.read_text()
                  and seed_file["seed_hex"] == t_res["seed_hex"] and seed_file["trial_sha256"] == t_res["trial_sha256"]
                  and seed_file["registration_seq"] == t_res["book"]["registration_seq"],
                  "5: the result and the sheet are written; the draw's seed is kept in its own file from the draw on, "
                  "and in the result, and not in the book")
            check(lb.verify(cal_book)["ok"], "5: level book chain whole after the trial")
            for needle in ("CLAIM SHEET", "earlier fresh readings on this brief (0)", "earlier trials on this brief (0)",
                           "habitat (info): not run", "fresh items: new fillings of the brief's kept-back frames, which no "
                           "earlier fresh reading in this book had read",
                           "follows: no claim reading of this edit on this brief stands in this book",
                           "book: trial_book.jsonl (a side book, not the level book); the trial was entered at line",
                           "Read once and counted in this book: the harness cannot see another book",
                           "a probe of 2 columns at layer 2 (page layer 3) against 2 control edits (seed 0); each bar is "
                           "the larger of its registered least and 2.0 times the largest figure they gave: neutral KL",
                           "practice readings in this book: 0 | practice best, as reported with the edit's claim reading: none",
                           "other sites matched on what a base pre-pass expects each to deliver, within a factor of 20",
                           "agrees with the per-row form: True",
                           "process: had begun",
                           f"same direction on any brief ({lcl.DIRECTION_WORDS}), before this trial in this book: 0 claim "
                           "readings and 0 trials\n"):
                check(needle in t_res["sheet"], f"5: the sheet prints \"{needle}\"")
            tj_res = {"verdict": t_res["verdict"], "folded": t_res["folded"], "reworded": t_res["reworded"],
                      "reasons": t_res["reasons"]}
            sheet_f = lt.render_trial_sheet(brief, bars, {**t_res["trial_config"], "folded_tol_floor_mult": 1.5},
                                            t_res["fresh_judged"], tj_res, t_res["meta"], None)
            check("folded tolerance:" not in t_res["sheet"] and t_res["trial_config"]["folded_tol_floor_mult"] == 1.0
                  and "folded tolerance: registered with a floor multiplier of 1.5, where the code's default is 1 (the "
                      "tolerance is the largest of the floor multiplier times the floor" in sheet_f,
                  "5: a sheet says when the folded tolerance was registered with a floor multiplier other than the code's "
                  "default, with the value, and says nothing of it when it was not")
            dv_small = t_res["fresh_judged"]["classes"]["small"]["delivered"]["other_sites_matched"]
            cs_small = t_res["fresh_judged"]["classes"]["small"]["controls"]["other_sites_matched"]
            ig_small = t_res["fresh_judged"]["classes"]["small"]["item_gate"]
            matched_plan = next(lb.entries(cal_book, start=t_res["book"]["all_seqs"][1], limit=1))["body"]
            check("driver prompt named site" not in t_res["sheet"] and "as reported with the claim:" not in t_res["sheet"]
                  and t_res["rule_preset"] == "trial-5" and t_res["rule_version"] == 5 and t_res["loudness_ratio_min"] == 0.5
                  and v_note["rule_preset"] == "trial-5" and v_note["loudness_ratio_min"] == 0.5
                  and isinstance(v_note.get("effective_controls"), dict) and isinstance(v_note.get("control_p_fw"), dict)
                  and dv_small["valid_controls"] + dv_small["excluded_quiet"] == dv_small["of_controls"] == 39
                  and dv_small["compared_at"] == ["end"] and dv_small["metric_span"] == "last"
                  and dv_small["loudness_ratio_min"] == 0.5 and "tolerance" not in dv_small
                  and isinstance(dv_small["fewest_eligible"], int)
                  and dv_small["read_at_end"] is True and dv_small["edit_end"] is not None and dv_small["edit_end"] > 0.0
                  and dv_small["edit_prompt"] is not None and abs(dv_small["edit_end"] - dv_small["edit"]) > 1e-6
                  and dv_small["draw"] == "spread" and dv_small["disjoint_sets"] == 39
                  and cs_small["rule_preset"] == "trial-5"
                  and cs_small["effective_controls"] == cs_small["effective_count"] == dv_small["effective_controls"]
                  and matched_plan["plan"]["controls"].get("draw") == "spread" and matched_plan["controls"]["draw"] == "spread"
                  and "per_control" not in dv_small and "per_control_prompt" not in dv_small
                  and "per_control_metric" not in dv_small and "apart" not in dv_small
                  and "rule: trial-5 (version 5) | loudness_ratio_min=0.5 | dual dominance" in t_res["sheet"]
                  and "raw p_fw" in t_res["sheet"] and "normalized p_fw" in t_res["sheet"]
                  and f"trial-5 metric span (last): {dv_small['valid_controls']} of 39 met >= 0.5x edit loudness" in t_res["sheet"]
                  and "over the prompt: edit " in t_res["sheet"]
                  and "at the last position, where the metric is read: edit " in t_res["sheet"]
                  and f"; 39 of the sets share no site with one another (each neuron had at least "
                      f"{dv_small['fewest_eligible']} eligible sites), drawn to share as few sites as the pools allow" in t_res["sheet"]
                  and t_res["fresh_judged"]["batteries"]["labelled_panel"]["items"]["given"] == 2
                  and "under_item_gate" in t_res["fresh_judged"]["batteries"]["labelled_panel"]["items"]
                  and ig_small["items"] == 4 and 0 <= ig_small["under_bar"] <= 4
                  and f"item gate: {ig_small['under_bar']} of the 4 fresh items that read are under the kernel's bar of "
                      "-6.00 nats a piece" in t_res["sheet"]
                  and ig_small["no_figure"] == 0
                  and "reworded items that read are under the kernel's bar" in t_res["sheet"]
                  and t_res["fresh_judged"]["classes"]["small"]["delivered"]["same_site"]["read_at_end"] is True
                  and "calibrated under v" not in t_res["sheet"]
                  and f"(calibrated under v{bars_v1.rule_version} of the rule: a calibration gives the four bars"
                      in lcl.render_sheet(brief, bars_v1, t_res["fresh_judged"], t_res["meta"], None),
                  "5: the trial-5 sheet audits rule_preset, loudness_ratio_min=0.5, effective_controls, raw and "
                  f"normalized p_fw, delivered norms ({dv_small['valid_controls']} of 39 >= 0.5x on last span), "
                  f"disjoint sets (39, fewest eligible {dv_small['fewest_eligible']}), and item gates")
            check(t_res["meta"]["book_head_before"] == next(lb.entries(cal_book, start=t_res["book"]["registration_seq"] - 1,
                                                                        limit=1))["hash"]
                  and t_res["meta"]["book_head_before"][:12] in t_res["sheet"] and t_res["meta"]["priced"]["forwards"] > 0,
                  "5: the sheet names the line of the book the trial was entered after, by its hash")
            check(KEPT_OUT_RE.search(t_res["sheet"]) is None and KEPT_OUT_RE.search(rules_txt) is None,
                  "5: the sheet and RULES.md contain zero kept-out words")

            rj = lt.rejudge_trial(cal_book, t_res["trial_sha256"], v_ok)
            check(rj["as_noted"] and rj["verdict"] == t_res["verdict"] and len(rj["items"]["target"]["small"]) == 4
                  and len(rj["items"]["reworded"]["large"]) == 8 and rj["readings"]["matched"]["edit_id"] == e_trial.id,
                  "5: judged again from the lines its note names, the trial gives the verdict its note records")
            fig = rj["figures"]
            check(sum(k.startswith("target:small:control:other_sites_matched:") for k in fig) == 39
                  and sum(k.startswith("target:large:control:same_site:") for k in fig) == 39
                  and sum(k.startswith("reworded:small:control:") for k in fig) == 19
                  and sum(k.startswith("target:small:folded:") for k in fig) == 4
                  and {"target:small:floor", "target:large:reversed", "reworded:large:floor", "battery:neutral_text:mean_kl",
                       "battery:near_misses:abs_effect", "battery:labelled_panel:own_drop"} <= set(fig)
                  and rj["drawn"]["target"] == v_note["drawn"]["target"] and rj["registration"]["trial_sha256"] == t_res["trial_sha256"]
                  and rj["readings"]["matched"]["plan"]["controls"]["count"] == 39,
                  f"5: and it gives every figure the judgement was made from, by name ({len(fig)} of them)")

            v_ent = next(lb.entries(cal_book, start=t_res["book"]["verdict_seq"], limit=1))
            card = lroutes.build_replay_card(v_ent)
            check(card["note_type"] == lt.NOTE_DRY_RUN and card["status"] == f"dry run: {t_res['verdict']}"
                  and card["of_record"] is False and card["edit_linears"] == ["layers.2.mlp.down_proj"]
                  and card["folded_summary"] is not None and card["reworded_summary"] is not None,
                  "5: the page's replay card of a dry run says dry run, and takes no verdict's status")

            # read once: the same folder, the same out folder, the same edit registered again
            check(run_refused("read once", prereg_dir, "my_trial/result", dry_run=True)
                  and run_refused("read once", prereg_dir, "my_trial/result_2", dry_run=True),
                  "5: read-once refuses both existing trial_result.json and duplicate trial_sha256 in book")
            again_late = tmp / "again_late" / "prereg"
            n_late = lb.verify(cal_book)["entries"]
            check(run_refused("already had a trial", again, "again_out", dry_run=True)
                  and refuses(lambda: lt.register_trial(again_late, hP, brief, bars, e_trial, trial_name="again_late", **KW),
                              lt.TrialRefused, "already had a trial")
                  and not again_late.exists() and lb.verify(cal_book)["entries"] == n_late,
                  "5: an edit has one trial on a brief in a book: registered again before that trial was read, it is "
                  "refused at the read; asked after it, at registration, with no folder written and no look taken")

            # counted: a trial spends a fresh reading; a claim after it lists it; the budget is claims and trials together
            hist1 = lcl.brief_history(brief.id, cal_book, name=brief.name)
            check(hist1["fresh_count"] == 1 and len(hist1["registrations"]) == 0 and len(hist1["trials"]) == 1
                  and hist1["book_fresh_readings"] == {brief.name: 1}
                  and lcl.prior_trials(hist1)[0]["kind"] == "dry run" and lcl.prior_trials(hist1)[0]["verdict"] == t_res["verdict"],
                  "5: the book's history of the brief counts the trial as a fresh reading")
            CK: Dict[str, Any] = dict(rows=ROWS, n_target=4, n_neutral=2, n_near=2, n_panel=2, controls_override=4,
                                      match_tolerance=20.0, book_path=cal_book)
            check(refuses(lambda: lcl.run_fresh_claim(hP, brief, bars, {"terms": [{"layer": 2, "silence": [3, 7]}]}, **CK),
                          lcl.ClaimRefused, "already had a trial"),
                  "5: nothing is read of an edit on a brief after its trial: a claim of it is refused")
            c2 = lcl.run_fresh_claim(hP, brief, bars, {"terms": [{"layer": 2, "silence": [10, 11]}]}, **CK)
            SHEETS.append(c2["sheet"])
            check(c2["meta"]["reading_index"] == 2 and "earlier trials on this brief (1)" in c2["sheet"]
                  and 'trial "standin_rebuilt_trial" (dry run)' in c2["sheet"],
                  "5: a claim after a trial is the brief's second fresh reading, and its sheet lists the trial")
            check(run_refused("already spent all 2", third, "third_out", dry_run=True)
                  and "A trial of record is a fresh reading and spends one" in msg[-1]
                  and reg_refused("already spent all 2", edit=build([we.silence(2, [22, 23])])),
                  "5: a brief's budget is its claims and its trials together: a third fresh reading is refused, at the "
                  "read of a trial registered before the budget was spent and at a registration asked after")

            # the claim gate's other refusals reach a trial too (a book of its own for each)
            def fresh_book(tag: str, brief_: Any = None) -> Any:
                bk = tmp / f"book_{tag}.jsonl"
                return bk, lcl.calibrate_bars(hP, brief_ or brief, layer=2, n_cols=2, n_controls=2, n_neutral=2, n_near=2,
                                              n_panel=2, rows=ROWS, seed=0, book_path=bk)

            def practice(book: Path, name: str, items: Dict[str, Any]) -> None:
                os.environ[lb.BOOK_ENV] = str(book)
                try:
                    lv.read(hP, {"name": name, "kind": "paired", "edit": {"terms": [{"layer": 2, "silence": [3, 7]}]},
                                 "controls": {"count": 1, "seed": 0}, "rows": ROWS, "readouts": dict(brief.readouts)}, items)
                finally:
                    os.environ[lb.BOOK_ENV] = str(tmp / "default_book.jsonl")

            bk_p, bars_p = fresh_book("practised")
            pre_p = tmp / "practised" / "prereg"
            lt.register_trial(pre_p, hP, brief, bars_p, e_trial, trial_name="practised", **{**KW, "book_path": bk_p})
            kb_items = brief.generator.draw("kept_back", 2, seed_bytes=b"x" * 32, tokenizer=hP.tokenizer)
            practice(bk_p, "practice_look", {d.item.name: d.item for d in kb_items})
            n_p = lb.verify(bk_p)["entries"]
            check(run_refused("read in practice in this book", pre_p, "practised_out", book=bk_p, dry_run=True)
                  and reg_refused("read in practice in this book", bars_=bars_p, book_path=bk_p)
                  and lb.verify(bk_p)["entries"] == n_p,
                  "5: kept-back wording read in practice in the book refuses a trial, as it refuses a claim: at the "
                  "read, and at a registration asked after the practice reading, which takes no look")

            bk_r, bars_r = fresh_book("rw_practised")
            practice(bk_r, "practice_on_the_set", {d.item.name: d.item for d in rset.to_drawn_items(hP.tokenizer)[:2]})
            pre_r = tmp / "rw_practised" / "prereg"
            lt.register_trial(pre_r, hP, brief, bars_r, e_trial, trial_name="rw_practised", **{**KW, "book_path": bk_r})
            check(lt.reworded_practised(rset, bk_r) != []
                  and run_refused("was read in practice in this book", pre_r, "rw_practised_out", book=bk_r, dry_run=True),
                  "5: a reworded set read in practice in the book refuses the trial that would read it")

            bk_w, bars_w = fresh_book("worn")
            for i in range(lt.MAX_REWORDED_USES):
                lb.append("note", {"note_type": "trial_registration", "reworded_wordings": rset.wordings(),
                                   "trial_sha256": f"w{i}", "brief_name": f"other_{i}", "brief_id": f"id{i}"}, path=bk_w)
            pre_w = tmp / "worn" / "prereg"
            lt.register_trial(pre_w, hP, brief, bars_w, e_trial, trial_name="worn", **{**KW, "book_path": bk_w})
            check(run_refused("at most 5", pre_w, "worn_out", book=bk_w, dry_run=True),
                  "5: a reworded set read five times in the book is refused: write a new set")

            bk_o, _bars_o = fresh_book("other")
            check(run_refused("calibration reading", prereg_car, "other_out", book=bk_o, dry_run=True),
                  "5: a trial is not read in a book that holds no calibration of its bars")

            def recopied(tag: str, one_more: bool) -> Path:
                """The home book's calibration, written again into another book: its three readings, a line more
                when asked, and its note. The note follows from that book as it did from the first."""
                bk = tmp / f"book_{tag}.jsonl"
                first = list(lb.entries(cal_book, limit=4))
                for ent in first[:3]:
                    lb.append(ent["kind"], ent["body"], path=bk)
                if one_more:
                    lb.append("note", {"note_type": "hello"}, path=bk)
                lb.append("note", first[3]["body"], path=bk)
                return bk

            bk_shift, bk_again = recopied("shifted", True), recopied("written_again", False)
            check(lcl.calibration_follows(lcl.calibration_note(bars, bk_shift), bk_shift, brief, bars) is None
                  and run_refused("registered against", third, "shift_out", book=bk_shift, dry_run=True)
                  and "is another line (line 4)" in msg[-1]
                  and run_refused("registered against", third, "again_book_out", book=bk_again, dry_run=True)
                  and lb.verify(bk_shift)["entries"] == 5 and lb.verify(bk_again)["entries"] == 4,
                  "5: a trial is read in the book it was registered against: the same calibration at another line, or "
                  "written again at the same one, is another book")

            # a trial follows a lead: an edit whose claim reading in the book read anything else has no trial there
            bars_of: Dict[str, Any] = {}

            def claimed_book(tag: str, said: Optional[str], register_first: bool = False) -> Any:
                bk, bars_x = fresh_book(tag)
                bars_of[tag] = bars_x
                pre = tmp / tag / "prereg"
                if register_first:  # while the book allows it, so that the read is what refuses
                    lt.register_trial(pre, hP, brief, bars_x, e_trial, trial_name=tag, **{**KW, "book_path": bk})
                reg_c = lb.append("note", {"note_type": "claim_registration", "brief_id": brief.id, "brief_name": brief.name,
                                           "edit_id": e_trial.id, "reading_index": 1,
                                           "main_dose": 2.0 if tag == "after_lead_other_dose" else 1.0}, path=bk)
                if said is not None:
                    lb.append("note", {"note_type": "claim_verdict", "brief_id": brief.id, "brief_name": brief.name,
                                       "edit_id": e_trial.id, "verdict": said, "registration_seq": reg_c["seq"],
                                       "reading_index": 1}, path=bk)
                if not register_first:
                    lt.register_trial(pre, hP, brief, bars_x, e_trial, trial_name=tag, **{**KW, "book_path": bk})
                return bk, pre

            bk_nl, pre_nl = claimed_book("after_no_lead", "did not replicate", register_first=True)
            bk_ne, pre_ne = claimed_book("after_unended", None, register_first=True)
            bk_ld, pre_ld = claimed_book("after_lead", "lead")
            bk_od, pre_od = claimed_book("after_lead_other_dose", "lead", register_first=True)
            check(reg_refused("follows a lead", bars_=bars_of["after_no_lead"], book_path=bk_nl)
                  and reg_refused("was registered and never ended", bars_=bars_of["after_unended"], book_path=bk_ne)
                  and reg_refused("read it at dose 2", bars_=bars_of["after_lead_other_dose"], book_path=bk_od),
                  "5: a registration asked after a claim that read no lead, that never ended, or that read another dose "
                  "is refused as the read would be, and no folder is written")
            check(run_refused("read it at dose 2", pre_od, "after_other_dose_out", book=bk_od, dry_run=True)
                  and "this trial is registered at dose 1" in msg[-1],
                  "5: a trial follows its edit's claim at the dose the claim read: a lead at one dose does not promote another")
            n_nl = lb.verify(bk_nl)["entries"]
            check(run_refused("follows a lead", pre_nl, "after_no_lead_out", book=bk_nl, dry_run=True)
                  and 'read "did not replicate"' in msg[-1] and lb.verify(bk_nl)["entries"] == n_nl
                  and run_refused("was registered and never ended", pre_ne, "after_unended_out", book=bk_ne, dry_run=True),
                  "5: a trial of an edit whose claim reading in the book did not read a lead, or never ended, is refused: "
                  "a second reading after anything but a lead would be a second draw at one question")
            t_ld = lt.run_trial_of_record(hP, pre_ld, out_dir=tmp / "after_lead_out", book_path=bk_ld, dry_run=True)
            SHEETS.append(t_ld["sheet"])
            check("follows: the claim reading of this edit at book line 5 (lead, read at dose 1)" in t_ld["sheet"]
                  and t_ld["meta"]["reading_index"] == 2 and t_ld["meta"]["earlier_fresh_readings"] == 1
                  and "which 1 earlier fresh reading of the brief in this book had already read" in t_ld["sheet"]
                  and "earlier fresh readings on this brief (1)" in t_ld["sheet"],
                  "5: after a claim that read a lead the trial is read, as the brief's second fresh reading, and its sheet "
                  "says which claim it follows and that the frames had been read")
            ld_reg = next(e["body"] for e in lb.entries(bk_ld) if e["body"].get("note_type") == "trial_registration")
            check("1 claim reading and 0 trials: line 4, a claim reading of this edit at dose 1 on brief "
                  f"\"{brief.name}\" -> lead" in t_ld["sheet"]
                  and [(r["seq"], r["how"], r["scale"], r["verdict"]) for r in ld_reg["same_direction"]]
                  == [(4, "the same edit", 1.0, "lead")],
                  "5: and its sheet and its registration note name that claim among the readings of the edit's direction")

            # an edit has one trial on any brief and at any scale: the edit, a copy of it at another size and a negated
            # copy are one direction (the same sites, the payload equal up to a scale, sign included), whatever brief
            # their earlier readings were of and whatever their ids
            V_d = (rng.standard_normal((2, D)) * 0.05).astype(np.float32)
            W_d = (rng.standard_normal((2, D)) * 0.05).astype(np.float32)
            e_dir = build([we.add_to_columns(2, [5, 9], V_d)], "a direction")
            e_half = build([we.add_to_columns(2, [5, 9], V_d * np.float32(0.5))], "it at half the size")
            e_neg = build([we.add_to_columns(2, [5, 9], -V_d)], "it negated")
            e_twice = build([we.add_to_columns(2, [5, 9], V_d * np.float32(2.0))], "it twice over, never saved")
            e_near = build([we.add_to_columns(2, [5, 9], V_d + np.float32(0.03) * W_d)], "near it and not it")
            e_moved = build([we.add_to_columns(2, [5, 10], V_d)], "its vectors at another column")
            we.save(e_dir)
            we.save(e_near)
            OTHER = {"brief_name": "another_brief", "brief_id": "b" * 64, "reading_index": 1,
                     "kept_back": {"template_ids": []}}

            def elsewhere(bk: Path, kind: str, e: Any, said: Optional[str], *, dose: float = 1.0, **extra: Any) -> int:
                """A fresh reading of `e` under another brief in `bk`, with the notes the harness writes of it, and what
                it came to (None: never ended)."""
                ent = lb.append("note", {**OTHER, "note_type": kind, "edit_id": e.id, "main_dose": dose,
                                         "edit_provenance": we.edit_provenance(e), **extra}, path=bk)
                if said is not None:
                    lb.append("note", {**OTHER, "edit_id": e.id, "verdict": said, "registration_seq": int(ent["seq"]),
                                       "note_type": "claim_verdict" if kind == "claim_registration" else lt.NOTE_DRY_RUN},
                              path=bk)
                return int(ent["seq"])

            def gate_words(bk: Path, bars_x: Any, e: Any, dose: float = 1.0) -> str:
                try:
                    g = lcl.fresh_reading_gate(hP, brief, bars_x, e, bk, what="trial", main_dose=dose)
                except lcl.ClaimRefused as exc:
                    return "REFUSED " + str(exc)
                return "TAKEN " + json.dumps([[r["seq"], r["how"], round(r["scale"], 6)] for r in g["direction"]["same"]])

            bk_s1, bars_s1 = fresh_book("dir_claim")
            s1 = elsewhere(bk_s1, "claim_registration", e_dir, "works but harms")
            w1 = {"half": gate_words(bk_s1, bars_s1, e_half, 2.0), "neg": gate_words(bk_s1, bars_s1, e_neg, -1.0),
                  "self": gate_words(bk_s1, bars_s1, e_dir)}
            check(all(w.startswith("REFUSED A claim reading of this edit's direction") and 'read "works but harms"' in w
                      and f'line {s1}, a claim reading of ' in w and 'on brief "another_brief" -> works but harms' in w
                      for w in w1.values())
                  and f"of edit {e_dir.short()} (this edit is 0.5 times it) at dose 1" in w1["half"]
                  and f"of edit {e_dir.short()} (this edit is -1 times it)" in w1["neg"]
                  and "a claim reading of this edit at dose 1" in w1["self"]
                  and reg_refused('read "works but harms"', edit=e_half, bars_=bars_s1, book_path=bk_s1, main_dose=2.0),
                  f"5: a claim reading under another brief that read no lead refuses a trial of its edit, of a copy at half "
                  f"the size and of a negated copy, at the gate and at registration with no folder written ({w1['half']})")
            bk_s2, bars_s2 = fresh_book("dir_trial")
            s2 = elsewhere(bk_s2, "trial_registration", e_dir, "failed", trial_name="elsewhere", of_record=False)
            w2 = {"self": gate_words(bk_s2, bars_s2, e_dir), "half": gate_words(bk_s2, bars_s2, e_half, 2.0),
                  "neg": gate_words(bk_s2, bars_s2, e_neg, -1.0)}
            check(all(w.startswith("REFUSED An edit has one trial, on any brief and at any scale")
                      and f'line {s2}, trial "elsewhere" (dry run) of ' in w and 'on brief "another_brief" -> failed' in w
                      for w in w2.values())
                  and "trial \"elsewhere\" (dry run) of this edit at dose 1" in w2["self"]
                  and "(this edit is 0.5 times it)" in w2["half"] and "(this edit is -1 times it)" in w2["neg"]
                  and reg_refused("An edit has one trial", edit=e_neg, bars_=bars_s2, book_path=bk_s2, main_dose=-1.0),
                  f"5: a trial under another brief, a dry run among them, refuses a trial of the edit, of a rescaled copy "
                  f"and of a negated copy ({w2['neg'][:160]})")
            # a payload not at hand: told by the sketch its note records; with no sketch and no saved edit, refused
            bk_s3, bars_s3 = fresh_book("dir_sketch")
            elsewhere(bk_s3, "claim_registration", e_twice, "did not replicate", direction=lcl.direction_record(e_twice))
            bk_s4, bars_s4 = fresh_book("dir_unknown")
            s4 = elsewhere(bk_s4, "claim_registration", e_twice, "did not replicate")
            h3 = lcl.brief_history(brief.id, bk_s3, name=brief.name)
            sd3 = lcl.same_direction(e_half, h3["fresh_any"], h3["ended_any"])
            w3, w4 = gate_words(bk_s3, bars_s3, e_half, 4.0), gate_words(bk_s4, bars_s4, e_half, 4.0)
            check(not (we.edits_dir() / e_twice.id).exists()
                  and [r["how"] for r in sd3["rows"]] == ["the sketch its note records"]
                  and abs(sd3["rows"][0]["scale"] - 0.25) < 1e-6 and sd3["rows"][0]["cos"] > 1.0 - 1e-9
                  and 'read "did not replicate"' in w3
                  and "(this edit is about 0.25 times it, by the sketch its note records)" in w3
                  and w4.startswith(f"REFUSED Whether edit {e_twice.id} (the claim at line {s4} of this book, on brief "
                                    "\"another_brief\") is this edit's direction cannot be told")
                  and "its note records no sketch of its payload, and no saved edit of it is in" in w4,
                  f"5: an earlier edit whose payload is not at hand is told by the sketch its note records (a quarter of it "
                  f"here); with no sketch and no saved edit the trial is refused, naming that edit ({w4[:120]})")
            # not one direction: a payload a little off, the same vectors at another column, other kinds of term
            bk_s5, bars_s5 = fresh_book("dir_other")
            we.save(e_lr)  # a low-rank term is told apart by its saved payload alone (its note records no sketch)
            for e_x in (e_near, e_moved, e_lr):
                elsewhere(bk_s5, "claim_registration", e_x, "works but harms",
                          **({"direction": lcl.direction_record(e_x)} if e_x is e_moved else {}))
            elsewhere(bk_s5, "trial_registration", e_moved, "failed", trial_name="moved", of_record=False,
                      direction=lcl.direction_record(e_moved))
            vn = (V_d + np.float32(0.03) * W_d).astype(np.float64).ravel()
            cos_near = float(np.dot(V_d.astype(np.float64).ravel(), vn)
                             / (np.linalg.norm(V_d.astype(np.float64)) * np.linalg.norm(vn)))
            check(gate_words(bk_s5, bars_s5, e_half, 2.0) == "TAKEN []" and 0.999 < cos_near < lcl.SAME_DIRECTION_COS,
                  f"5: readings of other directions refuse nothing: a payload at cosine {cos_near:.5f} on the same sites, "
                  "the same vectors with one moved to another column (told apart by its note's sketch), a low-rank edit "
                  "on the same linear (by its saved payload)")
            # the dose follows the direction: a lead at dose 1 of an edit promotes a copy at half its size at dose 2
            bk_s6, bars_s6 = fresh_book("dir_dose")
            s6 = elsewhere(bk_s6, "claim_registration", e_dir, "lead")
            dz = {"half 2": gate_words(bk_s6, bars_s6, e_half, 2.0), "half 1": gate_words(bk_s6, bars_s6, e_half, 1.0),
                  "neg -1": gate_words(bk_s6, bars_s6, e_neg, -1.0), "neg 1": gate_words(bk_s6, bars_s6, e_neg, 1.0)}
            check(dz["half 2"] == f'TAKEN [[{s6}, "its saved payload", 0.5]]'
                  and dz["neg -1"] == f'TAKEN [[{s6}, "its saved payload", -1.0]]'
                  and f"read edit {e_dir.short()} (this edit is 0.5 times it) at dose 1, and this trial is registered at "
                      "dose 1, which is dose 0.5 of that edit: a trial promotes what the claim read, at the dose it read it"
                      in dz["half 1"]
                  and "which is dose -1 of that edit" in dz["neg 1"],
                  f"5: a trial follows a lead of its direction at the dose of that direction the lead read ({dz})")
            # a neuron_mul knob's claim under another brief is a claim of its twin's direction (a scale of the same
            # columns): twice its change is promoted at half the dose, and not after a lead read with a prompt as well
            def knob_noted(bk: Path, prompt: Optional[str]) -> int:
                knob = {"steering": [{"kind": "neuron_mul", "layer": 2, "neurons": [3, 7], "factor": 0.5,
                                      "spare_bos": False}], "prompt": prompt, "decoding": {}}
                ent = lb.append("note", {**OTHER, "note_type": "knob_claim_registration", "knob_id": "k" * 64,
                                         "knob": knob, "twin_edit_id": "c" * 64}, path=bk)
                lb.append("note", {**OTHER, "note_type": "knob_claim_verdict", "knob_id": "k" * 64,
                                   "twin_edit_id": "c" * 64, "registration_seq": int(ent["seq"]), "verdict": "lead"}, path=bk)
                return int(ent["seq"])

            bk_s7, bars_s7 = fresh_book("dir_knob")
            s7 = knob_noted(bk_s7, None)
            bk_s8, bars_s8 = fresh_book("dir_knob_prompt")
            knob_noted(bk_s8, "Answer plainly.")
            kz = {"alone 0.5": gate_words(bk_s7, bars_s7, e_trial, 0.5), "alone 1": gate_words(bk_s7, bars_s7, e_trial, 1.0),
                  "prompt 0.5": gate_words(bk_s8, bars_s8, e_trial, 0.5)}
            check(kz["alone 0.5"] == f'TAKEN [[{s7}, "the knob\'s arithmetic, as its note records it", 2.0]]'
                  and "which is dose 2 of that edit" in kz["alone 1"] and "more than the edit's arithmetic" in kz["prompt 0.5"],
                  f"5: a knob claim of a neuron_mul under another brief is a claim of its twin's direction ({kz})")
            # the direction is the payload over every site either edit changes: one with a site more whose change is
            # too small to count is the direction, one whose extra site counts is not; a set and an add with one change
            # are one (a set's change is its vector less the base's column), and a low-rank form of the change is too
            Wc59 = we.dense_cols(hP.lm.layers[2].mlp.down_proj, we._long(np.asarray([5, 9]))).float().cpu().numpy()
            tiny = np.zeros((1, D), dtype=np.float32)
            tiny[0, 0] = np.float32(1e-6)
            e_plus = build([we.add_to_columns(2, [5, 9, 12], np.concatenate([V_d, tiny]))], "it and a site more, tiny")
            e_plus_big = build([we.add_to_columns(2, [5, 9, 12], np.concatenate([V_d, V_d[:1]]))], "a site more that counts")
            e_set = build([we.set_columns(2, [5, 9], (Wc59 + V_d).astype(np.float32))], "it as a set")
            e_set_half = build([we.set_columns(2, [5, 9], (Wc59 + 0.5 * V_d).astype(np.float32))], "it as a set at half")
            e_set_v45 = build([we.set_columns(2, [5, 9], (0.45 * (Wc59 + V_d)).astype(np.float32))], "its set vector less")
            A_f = np.zeros((2, N), dtype=np.float32)
            A_f[0, 5] = np.float32(1.0)
            A_f[1, 9] = np.float32(1.0)
            e_lrf = build([we.lowrank(2, A_f, np.ascontiguousarray(V_d.T))], "it as a low-rank term")
            we.save(e_set)
            we.save(e_lrf)
            w9 = {"plus": gate_words(bk_s2, bars_s2, e_plus), "plus big": gate_words(bk_s2, bars_s2, e_plus_big),
                  "set": gate_words(bk_s2, bars_s2, e_set), "set half": gate_words(bk_s2, bars_s2, e_set_half, 2.0)}
            check(w9["plus"].startswith("REFUSED An edit has one trial") and "(this edit is 1 times it)" in w9["plus"]
                  and w9["plus big"] == "TAKEN []"
                  and w9["set"].startswith("REFUSED An edit has one trial") and "(this edit is 1 times it)" in w9["set"]
                  and "(this edit is 0.5 times it)" in w9["set half"],
                  f"5: after a trial of an edit, a copy with one site more whose change is too small to count, a set whose "
                  f"change is the edit's, and a set at half its change are refused; one whose extra site counts is not "
                  f"({w9['plus'][:150]})")
            bk_s9, bars_s9 = fresh_book("dir_set")
            s9 = elsewhere(bk_s9, "claim_registration", e_set, "did not replicate")
            bk_s10, bars_s10 = fresh_book("dir_lowrank_form")
            s10 = elsewhere(bk_s10, "claim_registration", e_lrf, "works but harms")
            h9 = lcl.brief_history(brief.id, bk_s9, name=brief.name)
            no_model = lcl.same_direction(e_set_half, h9["fresh_any"], h9["ended_any"])
            w10 = {"v45": gate_words(bk_s9, bars_s9, e_set_v45), "half": gate_words(bk_s9, bars_s9, e_half, 2.0),
                   "lrf": gate_words(bk_s10, bars_s10, e_half, 2.0)}
            check(w10["v45"] == "TAKEN []"
                  and f'line {s9}, a claim reading of edit {e_set.short()} (this edit is 0.5 times it)' in w10["half"]
                  and 'read "did not replicate"' in w10["half"]
                  and f'line {s10}, a claim reading of edit {e_lrf.short()} (this edit is 0.5 times it)' in w10["lrf"]
                  and 'read "works but harms"' in w10["lrf"]
                  and no_model["rows"] == [] and [u["seq"] for u in no_model["unresolved"]] == [s9]
                  and "base's column" in no_model["unresolved"][0]["why"],
                  f"5: a claim of a set edit is a claim of its change: an add of half that change is refused after it, a "
                  f"set whose vector (not its change) is a multiple of it is not; a low-rank form of an add's change is "
                  f"that add's direction; and with no model at hand a set's change is not told ({w10['lrf'][:150]})")
            # exact before the sketch: two scales of columns whose numbers fall in one bucket with one sign of the
            # sketch are told apart by the numbers their note holds, and only by the sketch where it holds none
            k_col = next(iter(lcl._edit_payload(build([we.scale(2, [0], 0.5)], "a column's key").terms).sites))
            sk_b, sk_s = lcl.sketch_buckets(k_col[0], k_col[1], k_col[2], list(range(N)), 1)
            seen_b: Dict[Any, int] = {}
            pair: Optional[Any] = None
            for i_c in range(N):
                key_c = (int(sk_b[i_c, 0]), float(sk_s[i_c, 0]))
                if key_c in seen_b:
                    pair = (seen_b[key_c], i_c)
                    break
                seen_b[key_c] = i_c
            e_ca = build([we.scale(2, [pair[0]], 0.5)], "one column halved")
            e_cb = build([we.scale(2, [pair[1]], 0.5)], "another column halved, one bucket")

            def noted_only(bk: Path, e: Any, said: str, **body: Any) -> int:
                """A claim of `e` under another brief whose note records only what `body` gives (no provenance)."""
                ent = lb.append("note", {**OTHER, "note_type": "claim_registration", "edit_id": e.id, "main_dose": 1.0,
                                         **body}, path=bk)
                lb.append("note", {**OTHER, "note_type": "claim_verdict", "edit_id": e.id, "verdict": said,
                                   "registration_seq": int(ent["seq"])}, path=bk)
                return int(ent["seq"])

            bk_s11, bars_s11 = fresh_book("dir_exact_first")
            elsewhere(bk_s11, "claim_registration", e_cb, "works but harms", direction=lcl.direction_record(e_cb))
            noted_only(bk_s11, build([we.silence(3, [1])]), "works but harms", edit_linears=["layers.3.mlp.down_proj"])
            bk_s12, bars_s12 = fresh_book("dir_sketch_alone")
            s12 = noted_only(bk_s12, e_cb, "works but harms", direction=lcl.direction_record(e_cb))
            w11 = {"exact": gate_words(bk_s11, bars_s11, e_ca), "sketch": gate_words(bk_s12, bars_s12, e_ca)}
            check(pair is not None and w11["exact"] == "TAKEN []"
                  and f"line {s12}, a claim reading of edit {e_cb.short()} (this edit is about 1 times it, by the sketch "
                      "its note records)" in w11["sketch"],
                  f"5: the numbers a note holds tell two scales apart that its sketch cannot (columns {pair} share a "
                  f"bucket and a sign), and a note of other linears with neither provenance nor a sketch refuses nothing; "
                  f"a note with the sketch alone is read by the sketch ({w11['sketch'][:120]})")
            # the sketch's near band: a payload at true cosine 0.9999 or more that the sketch puts a little short of it
            # is not taken for another direction by its sketch; its saved payload tells it
            rng_b = np.random.default_rng(11)
            near: Optional[Any] = None
            for _t in range(400):
                P_b = rng_b.standard_normal((2, D)).astype(np.float32)
                V_b = (V_d + np.float32(0.0135 * np.linalg.norm(V_d) / np.linalg.norm(P_b)) * P_b).astype(np.float32)
                p_a, p_b = lcl._edit_payload(e_dir.terms), lcl._edit_payload([we.Term(
                    e_dir.terms[0].linear, "cols", 2, "down_proj", idx=e_dir.terms[0].idx, op=e_dir.terms[0].op,
                    factor=e_dir.terms[0].factor, vectors=V_b)])
                ska, skb = lcl.payload_sketch(p_a), lcl.payload_sketch(p_b)
                c_true = lcl._cos_scale(p_a, p_b)[0]
                c_sk = float(np.dot(ska, skb) / (np.linalg.norm(ska) * np.linalg.norm(skb)))
                if c_true >= lcl.SAME_DIRECTION_COS and lcl.SKETCH_NEAR_COS <= c_sk < lcl.SAME_DIRECTION_COS:
                    near = (V_b, c_true, c_sk)
                    break
            e_nb = build([we.add_to_columns(2, [5, 9], near[0])], "near it by a hair") if near is not None else e_dir
            bk_s13, bars_s13 = fresh_book("dir_near_band")
            s13 = noted_only(bk_s13, e_nb, "works but harms", direction=lcl.direction_record(e_nb),
                             edit_provenance=we.edit_provenance(e_nb))
            w13 = gate_words(bk_s13, bars_s13, e_dir)
            we.save(e_nb)
            w13s = gate_words(bk_s13, bars_s13, e_dir)
            check(near is not None
                  and w13.startswith(f"REFUSED Whether edit {e_nb.id} (the claim at line {s13} of this book")
                  and "too near 0.9999 for a sketch to tell, and no saved edit of it is in" in w13
                  and f"line {s13}, a claim reading of edit {e_nb.short()}" in w13s and 'read "works but harms"' in w13s,
                  f"5: an earlier edit at true cosine {near[1] if near else float('nan'):.6f}, whose note's sketch says "
                  f"{near[2] if near else float('nan'):.6f}, is refused as not told apart by its sketch, and as its "
                  f"direction once its saved payload is at hand ({w13[:140]})")
            bk_s14, bars_s14 = fresh_book("dir_old_note")
            s14 = noted_only(bk_s14, build([we.silence(2, [1])]), "works but harms", edit_linears=["layers.2.mlp.down_proj"])
            w14 = gate_words(bk_s14, bars_s14, e_half, 2.0)
            check("it changes a linear this edit changes, its note records no sketch of its payload" in w14
                  and f"(the claim at line {s14} of this book" in w14
                  and "would tell it, if it was ever saved; without it, no trial of an edit it cannot be told from is "
                      "read in this book" in w14,
                  "5: a note written before notes recorded provenance refuses a trial on a linear it names, and says what "
                  "would tell it; one that names another linear refuses nothing")
            # a trial registered under trial-4 is named with its rule wherever its verdict is told, and an adapter's
            # export does not carry its verdict
            bk_t4, bars_t4 = fresh_book("dir_trial4")
            t4_sha = "4" * 64
            s_t4 = lb.append("note", {**OTHER, "note_type": "trial_registration", "edit_id": e_trial.id,
                                      "trial_name": "under_four", "trial_sha256": t4_sha, "of_record": True,
                                      "rule_preset": "trial-4", "main_dose": 1.0,
                                      "edit_provenance": we.edit_provenance(e_trial)}, path=bk_t4)["seq"]
            lb.append("note", {**OTHER, "note_type": lt.NOTE_OF_RECORD, "edit_id": e_trial.id, "trial_sha256": t4_sha,
                               "registration_seq": int(s_t4), "verdict": "passed", "of_record": True, "main_dose": 1.0},
                      path=bk_t4)
            w_t4 = gate_words(bk_t4, bars_t4, e_trial)
            lines_t4 = lcl.prior_trial_lines(lcl.prior_trials(lcl.brief_history(OTHER["brief_id"], bk_t4,
                                                                                name=OTHER["brief_name"])))
            check(refuses(lambda: lex.trial_standing(e_trial, 1.0, None, {"trial_sha256": t4_sha, "book": {"path": str(bk_t4)}},
                                                     bk_t4), lex.ExportRefused,
                          f"Trial-4 was a rule the owner never adopted, so a trial registered under it is kept as a record "
                          f"and is not read, verified or judged by this code (the trial at line {s_t4} of {bk_t4.name} was "
                          "registered under 'trial-4'): an adapter does not carry its verdict")
                  and "-> passed, under trial-4, a rule the owner never adopted (book seq" in lines_t4[-1]
                  and 'trial "under_four" (of record) of this edit at dose 1 on brief "another_brief" -> passed, under '
                      "trial-4, a rule the owner never adopted" in w_t4,
                  "5: a trial registered under trial-4 refuses a later trial of its edit as any trial does, is named on "
                  "sheets with its rule, and its verdict is not carried by an adapter's export")
            # what an adapter's manifest says of a trial whose registration note records no such readings: the book's
            check(lex.direction_before(e_half, bk_s1, {}, 10 ** 6)
                  == f"of this edit's direction on any brief ({lcl.DIRECTION_WORDS}), 1 claim reading and 0 trials: "
                     f"line {s1}, a claim reading of edit {e_dir.short()} (this edit is 0.5 times it) at dose 1 on brief "
                     "\"another_brief\" -> works but harms, as the book shows them now (the trial's registration note "
                     "records none)"
                  and f"0 claim readings and 0 trials; 1 not told apart from it: edit {e_twice.short()} at line {s4} ("
                      in lex.direction_before(e_half, bk_s4, {}, 10 ** 6)
                  and lex.direction_before(e_half, bk_s1, {}, s1).startswith(
                      f"of this edit's direction on any brief ({lcl.DIRECTION_WORDS}), 0 claim readings and 0 trials,"),
                  "5: an adapter's manifest names the readings of its edit's direction on any brief before the trial, from "
                  "the book when the trial's registration note records none, and any it cannot tell apart")

            # a prompt arm too long for an item: found when the trial is registered, not after every reading of it
            brief_arm = lbr.Brief.from_dict({**brief.to_dict(), "name": "pronoun_pull_long_arm",
                                             "prompt_arms": [" ".join(["she"] * (lv.MAX_PIECES + 40))]})
            bk_arm, bars_arm = fresh_book("long_arm", brief_arm)
            rset_arm = lt.RewordedSet("for_long_arm", brief_arm.id, brief_arm.name, rset.items)
            check(refuses(lambda: lt.register_trial(tmp / "long_arm" / "prereg", hP, brief_arm, bars_arm, e_trial,
                                                    trial_name="long_arm", **{**KW, "book_path": bk_arm, "reworded": rset_arm}),
                          lt.TrialRefused, "cannot be read as registered") and not (tmp / "long_arm" / "prereg").exists(),
                  "5: a prompt arm too long to make an item of is found when the trial is registered, not after its readings")
            n_arm = lb.verify(bk_arm)["entries"]
            check(refuses(lambda: lcl.run_fresh_claim(hP, brief_arm, bars_arm, {"terms": [{"layer": 2, "silence": [3, 7]}]},
                                                      **{**CK, "book_path": bk_arm}),
                          lcl.ClaimRefused, "cannot be taken as asked") and lb.verify(bk_arm)["entries"] == n_arm,
                  "5: and so it is for a claim: one whose brief has a prompt arm too long to make an item of is refused "
                  "before it is registered, where it was registered, read five times and ended on an error")

            # a trial of a site chosen by a declared rule, read whole: its sham edits are judged by the path the
            # matched ones are, set aside when they were quieter than the edit, and an intake's figures hold theirs
            bk_sh, bars_sh = fresh_book("shams")
            shams = [{"terms": [{"layer": 2, "silence": [a, a + 1]}]} for a in (20, 30, 40, 50)]
            pre_sh = tmp / "shams" / "prereg"
            lt.register_trial(pre_sh, hP, brief, bars_sh, e_trial, trial_name="by_rule", selection_mode="declared_rule",
                              declared_rule="two columns chosen by a rule, for this check", sham_recipes=shams,
                              **{**KW, "book_path": bk_sh})
            t_sh = lt.run_trial_of_record(hP, pre_sh, out_dir=tmp / "shams" / "out", book_path=bk_sh, dry_run=True)
            SHEETS.append(t_sh["sheet"])
            sh_small = t_sh["fresh_judged"]["classes"]["small"]
            dv_sh, cs_sh = sh_small["delivered"]["sham_target"], sh_small["controls"]["sham_target"]
            rj_sh = lt.rejudge_trial(bk_sh, t_sh["trial_sha256"], lt.verify_registration(pre_sh))
            check(t_sh["verdict"] in lt.PASSED + ("failed",) and cs_sh["count"] == 4
                  and cs_sh["rule_preset"] == "trial-5"
                  and dv_sh["valid_controls"] + dv_sh["excluded_quiet"] == dv_sh["of_controls"] == 4
                  and dv_sh["compared_at"] == ["end"] and cs_sh["effective_controls"] == dv_sh["valid_controls"]
                  and "sham-target controls: 4 registered with the trial" in t_sh["sheet"]
                  and 'declared rule, in the words registered with the trial: "two columns chosen by a rule, for this check"'
                      in t_sh["sheet"]
                  and rj_sh["as_noted"] is True and rj_sh["verdict"] == t_sh["verdict"]
                  and sum(1 for k in rj_sh["figures"] if k.startswith("target:small:loud:sham_target:")) == 3 * 5
                  and sum(1 for k in rj_sh["figures"] if k.startswith("target:small:control:sham_target:")) == 4
                  and len(rj_sh["judged"]["inputs"]["classes"]["small"]["controls_aside"]["sham_target"]) == 4,
                  f"5: a declared-rule trial under trial-5 reads its four sham edits ({dv_sh['valid_controls']} of 4 "
                  f">= 0.5x on last span) and rejudges identically from its book ({t_sh['verdict']})")
            # an arm that alone makes an item, and behind the brief's own system turn (as it is read) does not
            sys_turn_x = " ".join(["quiet"] * 80)
            its_x = [d.item for d in brief.generator.draw("kept_back", 4, seed_bytes=b"y" * 32, tokenizer=hP.tokenizer)]

            def fits(n_words: int, system: Optional[str]) -> bool:
                b_x = lbr.Brief.from_dict({**brief.to_dict(), "name": "pronoun_pull_fit",
                                           "chat_settings": {**brief.chat_settings, "system": system},
                                           "prompt_arms": [" ".join(["she"] * n_words)]})
                try:
                    return lt._arm_items(hP, b_x, its_x) == len(its_x)
                except lv.Refused:
                    return False

            n_fit = next(n for n in range(lv.MAX_PIECES, 0, -1) if fits(n, None)) - 20
            brief_sys = lbr.Brief.from_dict({**brief.to_dict(), "name": "pronoun_pull_sys_arm",
                                             "chat_settings": {**brief.chat_settings, "system": sys_turn_x},
                                             "prompt_arms": [" ".join(["she"] * n_fit)]})
            bk_sys, bars_sys = fresh_book("sys_arm", brief_sys)
            rset_sys = lt.RewordedSet("for_sys_arm", brief_sys.id, brief_sys.name, rset.items)
            check(n_fit > 100 and fits(n_fit, None) and not fits(n_fit, sys_turn_x)
                  and lcl.prompt_arm_system(brief_sys, "x") == sys_turn_x + "\nx" and lcl.prompt_arm_system(brief, "x") == "x"
                  and refuses(lambda: lt.register_trial(tmp / "sys_arm" / "prereg", hP, brief_sys, bars_sys, e_trial,
                                                        trial_name="sys_arm", **{**KW, "book_path": bk_sys, "reworded": rset_sys}),
                              lt.TrialRefused, "cannot be read as registered") and not (tmp / "sys_arm" / "prereg").exists(),
                  f"5: a prompt arm of {n_fit} words that alone makes an item, and behind the brief's own system turn does "
                  "not, is found when the trial is registered: an arm is asked as it will be read")

            # a trial that is entered in the book always gets a verdict note, whatever ends it
            bk_err, bars_err = fresh_book("errors")
            pre_err = tmp / "errors" / "prereg"
            lt.register_trial(pre_err, hP, brief, bars_err, e_trial, trial_name="errors", **{**KW, "book_path": bk_err})
            read_was = lv.read

            def fell_over(*a: Any, **k: Any) -> Any:
                raise RuntimeError("the card fell over")

            lv.read = fell_over
            try:
                err_raised = refuses(lambda: lt.run_trial_of_record(hP, pre_err, out_dir=tmp / "errors_out", book_path=bk_err,
                                                                    dry_run=True), RuntimeError, "fell over")
            finally:
                lv.read = read_was
            err_notes = [e["body"] for e in lb.entries(bk_err) if e["kind"] == "note"]
            err_hist = lcl.brief_history(brief.id, bk_err, name=brief.name)
            check(err_raised and err_notes[-2]["note_type"] == "trial_registration"
                  and err_notes[-1]["note_type"] == lt.NOTE_DRY_RUN and err_notes[-1]["verdict"] == "void"
                  and err_notes[-1]["ended"] == "error" and "RuntimeError: the card fell over" in err_notes[-1]["reasons"][0]
                  and lcl.prior_trials(err_hist)[0]["verdict"] == "void" and err_hist["fresh_count"] == 1
                  and (tmp / "errors_out" / "trial_seed.json").is_file() and not (tmp / "errors_out" / "trial_result.json").exists()
                  and lb.verify(bk_err)["ok"]
                  and run_refused("read once", pre_err, "errors_out_2", book=bk_err, dry_run=True),
                  "5: a trial that ends on an error after it was entered is written void in the book, the error is raised "
                  "again, its seed is kept, and it is not read a second time")

            # the conditions of record, looked at in a small repository that holds a registration folder
            bk_rec = tmp / "book_of_record.jsonl"
            brief_rec = lbr.Brief.from_dict({**brief.to_dict(), "name": "pronoun_pull_of_record"})
            bars_rec = lcl.calibrate_bars(hP, brief_rec, layer=2, n_cols=2, n_controls=2, n_neutral=2, n_near=2, n_panel=2,
                                          rows=ROWS, seed=0, book_path=bk_rec)
            own_rec = lt.RewordedSet.from_dict({**_own_items(), "brief_id": brief_rec.id, "brief_name": brief_rec.name})
            repo = tmp / "repo"
            pre_rec = repo / "trials" / "rec" / "prereg"
            lt.register_trial(pre_rec, hP, brief_rec, bars_rec, e_trial, trial_name="rec",
                              **{**KW, "book_path": bk_rec, "reworded": own_rec})
            _git(repo, "init", "-q")
            (repo / "README").write_text("a repository for a trial\n")
            _git(repo, "add", "README")
            _git(repo, "commit", "-q", "-m", "first")
            cfg_rec = lt.verify_registration(pre_rec)["trial"]
            level_book = lb.default_book_path()

            def cond(**kw: Any) -> Dict[str, Any]:
                return lt.record_conditions(pre_rec, cfg_rec, repo_root=repo, **{"book": level_book, **kw})

            def why(c: Dict[str, Any]) -> List[str]:
                return [r for r in c["reasons"] if not r.startswith("this process")]

            cond_uncommitted = cond()
            _git(repo, "add", "-A")
            cond_staged = cond()
            _git(repo, "commit", "-q", "-m", "registration")
            cond_now = cond()
            (pre_rec / "RULES.md").write_text((pre_rec / "RULES.md").read_text() + " ")
            cond_touched = cond()
            _git(repo, "checkout", "-q", "--", ".")
            check(any("uncommitted" in r for r in cond_uncommitted["reasons"])
                  and any("in no commit" in r for r in cond_uncommitted["reasons"])
                  and any("in no commit" in r for r in cond_staged["reasons"])
                  and any("differs from what is committed" in r for r in cond_touched["reasons"])
                  and why(cond_now) == []
                  and cond_now["checkout"]["dirty"] is False and cond_now["checkout"]["folder_committed"] is True
                  and cond_now["checkout"]["sources_match"] is True and cond_now["checkout"]["default_book"] is True
                  and cond_now["checkout"]["tracked_changed"] == 0 and cond_now["checkout"]["hidden"] == 0,
                  "5: the conditions of record see a folder that is not committed, only staged, or changed after, and a "
                  f"clean checkout that holds it committed ({cond_uncommitted['reasons']}; {cond_touched['reasons']}; {cond_now['reasons']})")
            # what a plain `git status` would not show: a file git is told to overlook, and a file it does not know
            # where the configuration tells status to leave such files out
            _git(repo, "update-index", "--assume-unchanged", "README")
            (repo / "README").write_text("changed, and git told to overlook it\n")
            cond_hidden = cond()
            _git(repo, "update-index", "--no-assume-unchanged", "README")
            _git(repo, "checkout", "-q", "--", "README")
            _git(repo, "update-index", "--skip-worktree", "trials/rec/prereg/RULES.md")
            (pre_rec / "RULES.md").write_text("other rules\n")
            cond_skipped = cond()
            _git(repo, "update-index", "--no-skip-worktree", "trials/rec/prereg/RULES.md")
            _git(repo, "checkout", "-q", "--", ".")
            _git(repo, "config", "status.showUntrackedFiles", "no")
            (repo / "sitecustomize.py").write_text("print('run before anything else')\n")
            plain_status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True).stdout
            cond_untracked = cond()
            (repo / "sitecustomize.py").unlink()
            _git(repo, "config", "--unset", "status.showUntrackedFiles")
            check(any("told to overlook changes to 1 file(s) of the checkout (README)" in r for r in cond_hidden["reasons"])
                  and cond_hidden["checkout"]["dirty"] is False
                  and any("told to overlook" in r for r in cond_skipped["reasons"])
                  and any("differs from what is committed" in r for r in cond_skipped["reasons"])
                  and plain_status == "" and any("uncommitted path(s) (sitecustomize.py" in r for r in cond_untracked["reasons"])
                  and cond_untracked["checkout"]["tracked_changed"] == 0 and cond_untracked["checkout"]["changed"] == 1
                  and why(cond()) == [],
                  "5: a file git is told to overlook, and a file git does not know where status is set to leave those "
                  f"out, are both found ({why(cond_hidden)}; {why(cond_untracked)})")
            (repo / ".git" / "info" / "exclude").write_text("numpy.py\nscripts/\n")
            (repo / "numpy.py").write_text("raise SystemExit('not the numpy the registration ran')\n")
            (repo / "scripts").mkdir()
            (repo / "scripts" / "levelling_trial.py").write_text("print('another runner')\n")
            plain_ignored = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=all"],
                                           capture_output=True, text=True).stdout
            cond_ignored = cond()
            (repo / "numpy.py").unlink()
            shutil.rmtree(repo / "scripts")
            (repo / ".git" / "info" / "exclude").write_text("")
            hidden_was = lt.hidden_from_status
            lt.hidden_from_status = lambda root=None: None
            try:
                cond_unasked = cond()
            finally:
                lt.hidden_from_status = hidden_was
            check(plain_ignored == "" and cond_ignored["checkout"]["dirty"] is False
                  and cond_ignored["checkout"]["unlisted_code"] == 2
                  and any("2 file(s) of code the runner would import that are in no commit (numpy.py, scripts/levelling_trial.py)" in r
                          for r in cond_ignored["reasons"])
                  and any("could not be asked" in r for r in cond_unasked["reasons"]) and cond_unasked["checkout"]["hidden"] is None
                  and why(cond()) == [] and cond()["checkout"]["unlisted_code"] == 0,
                  "5: Python where the runner imports from that git was told to ignore is found (a status lists none of it), "
                  f"and a question git could not be asked is not a condition met ({why(cond_ignored)}; {why(cond_unasked)})")
            # the same in the forms Python imports that are not source: compiled Python where a source file would
            # stand, an extension module, a package whose `__init__` is compiled. This repository's own .gitignore
            # ignores `*.pyc`, so a status lists none of them.
            so_name = "torch" + next(s for s in lt._CODE_SUFFIXES if s.endswith(".so") or s.endswith(".pyd"))
            (repo / ".git" / "info" / "exclude").write_text("*.pyc\n*.so\n*.pyd\nscripts/\ncolorsys/\nbackend/__pycache__/\n")
            (repo / "numpy.pyc").write_bytes(b"not python")
            (repo / "scripts").mkdir()
            (repo / "scripts" / so_name).write_bytes(b"not a module")
            (repo / "colorsys").mkdir()
            (repo / "colorsys" / "__init__.pyc").write_bytes(b"not python")
            had_backend = (repo / "backend").is_dir()
            (repo / "backend" / "__pycache__").mkdir(parents=True, exist_ok=True)
            (repo / "backend" / "__pycache__" / "levelling.cpython-312.pyc").write_bytes(b"a cache beside its source")
            outside_pkg = tmp / "outside_pkg"
            outside_pkg.mkdir()
            (outside_pkg / "__init__.py").write_text("raise SystemExit('not the module the registration hashed')\n")
            os.symlink(outside_pkg, repo / "backend" / "linked")
            (repo / ".git" / "info" / "exclude").write_text((repo / ".git" / "info" / "exclude").read_text() + "backend/linked\n")
            plain_compiled = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=all"],
                                            capture_output=True, text=True).stdout
            cond_compiled = cond()
            (repo / "numpy.pyc").unlink()
            shutil.rmtree(repo / "scripts")
            shutil.rmtree(repo / "colorsys")
            (repo / "backend" / "linked").unlink()
            shutil.rmtree(repo / "backend" / "__pycache__" if had_backend else repo / "backend")
            (repo / ".git" / "info" / "exclude").write_text("")
            check(plain_compiled == "" and cond_compiled["checkout"]["dirty"] is False
                  and cond_compiled["checkout"]["unlisted_code"] == 4
                  and lt.unlisted_code(repo) == []
                  and any("4 file(s) of code the runner would import that are in no commit (backend/linked/__init__.py, "
                          "colorsys/__init__.pyc, numpy.pyc, ...)" in r for r in cond_compiled["reasons"])
                  and so_name.startswith("torch.")
                  and why(cond()) == [] and cond()["checkout"]["unlisted_code"] == 0,
                  f"5: compiled Python and an extension module where the runner imports from, and a package behind a "
                  f"folder that is a link, none of which a status lists, are found as source is; a cache beside its "
                  f"source is not counted ({why(cond_compiled)})")
            outside = lt.record_conditions(prereg_dir, v_ok["trial"], repo_root=repo, book=level_book)
            check(any("outside the checkout" in r for r in outside["reasons"]),
                  "5: a registration folder outside the checkout is in no commit, and is not of record")
            moved = lt.record_conditions(pre_rec, {**cfg_rec, "sources": {k: "0" * 64 for k in cfg_rec["sources"]}},
                                         repo_root=repo, book=level_book)
            added = lt.record_conditions(pre_rec, {**cfg_rec, "sources": {**cfg_rec["sources"], "backend/gone_since.py": "0" * 64}},
                                         repo_root=repo, book=level_book)
            check(any("runner or reader is not the one registered" in r for r in moved["reasons"])
                  and any("runner or reader is not the one registered (backend/gone_since.py)" in r for r in added["reasons"])
                  and added["checkout"]["sources_moved"] == ["backend/gone_since.py"],
                  "5: a runner or reader changed, added or gone since registration is not of record")
            check(any("a side book and not the level book" in r for r in cond(book=bk_rec)["reasons"])
                  and cond(book=bk_rec)["checkout"]["default_book"] is False
                  and any("handed in, not drawn" in r for r in cond(seed_given=True)["reasons"])
                  and any("run the model forward" in r for r in cond()["reasons"]),
                  "5: a side book, a seed handed in, and a process that has already run the model are each a reason a "
                  "trial is not of record")

            # a trial of record, read whole: a repository of its own that holds the code as it stands here, a level
            # book of its own, the registration made by one process and committed, the trial read by another
            real = tmp / "repo_of_record"
            shutil.copytree(ROOT_DIR / "backend", real / "backend", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            (real / "scripts").mkdir()
            for src_py in sorted((ROOT_DIR / "scripts").glob("*.py")):
                shutil.copy2(src_py, real / "scripts" / src_py.name)
            shutil.copy2(ROOT_DIR / ".gitignore", real / ".gitignore")
            _git(real, "init", "-q")
            _git(real, "add", "-A")
            _git(real, "commit", "-q", "-m", "the code as it stands")
            pre_real = real / "trials" / "rec" / "prereg"
            head = (
                "import os, sys, json\n"
                "os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.environ['HF_HUB_OFFLINE'] = '1'\n"
                f"sys.path.insert(0, {str(real)!r}); sys.path.insert(0, {str(real / 'scripts')!r})\n"
                "import torch; torch.set_num_threads(1)\n"
                "from pathlib import Path\n"
                "from backend import levelling as lv, level_trial as lt, level_claim as lcl, level_briefs as lbr, weight_edits as we\n"
                "import check_dequant as cd\n"
                "h = lv.handle(cd.packed_stand_in()[0])\n"
                f"pre = Path({str(pre_real)!r})\n"
            )
            code_reg = head + (
                "brief = lbr.pronoun_pull_brief(h.tokenizer, max_fresh_readings=2)\n"
                f"rows = {ROWS!r}\n"
                "bars = lcl.calibrate_bars(h, brief, layer=2, n_cols=2, n_controls=2, n_neutral=2, n_near=2, n_panel=2, "
                "rows=rows, seed=0)\n"
                "edit = we.build(h.lm, [we.silence(2, [3, 7])], model_id=h.model_id, weights_id=h.weights_id)\n"
                f"own = lt.RewordedSet.from_dict({{**{_own_items()!r}, 'brief_id': brief.id, 'brief_name': brief.name}})\n"
                "reg = lt.register_trial(pre, h, brief, bars, edit, trial_name='rec', reworded=own, controls_per_family=39, "
                "reworded_controls=19, n_target=4, n_neutral=2, n_near=2, n_panel=2, rows=rows, match_tolerance=20.0)\n"
                "print('REG ' + reg['trial_sha256'])\n"
            )
            code_run = head + (
                "try:\n"
                f"    r = lt.run_trial_of_record(h, pre, out_dir=Path({str(tmp / 'rec_out')!r}))\n"
                "except lt.TrialRefused as exc:\n"
                "    print('REFUSED ' + str(exc)); sys.exit(0)\n"
                "print('RESULT ' + json.dumps({'of_record': r['of_record'], 'verdict': r['verdict'], "
                "'why': r['not_of_record'], 'sheet': r['sheet'], 'book': r['book']['path'], 'sentence': r['claim_sentence']}))\n"
            )
            env = {k: v for k, v in os.environ.items() if k != lb.BOOK_ENV}
            env.update({"XDG_DATA_HOME": str(tmp / "xdg"), we.EDITS_ENV: str(tmp / "saved_edits")})

            def in_real(code: str) -> subprocess.CompletedProcess:
                return subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, env=env,
                                      cwd=str(real), timeout=900)

            p_reg = in_real(code_reg)
            reg_line = next((ln for ln in p_reg.stdout.splitlines() if ln.startswith("REG ")), None)
            check(reg_line is not None and pre_real.is_dir(),
                  f"5: a process of its own calibrates and registers a trial in the repository ({p_reg.stderr.strip()[-300:]})")
            p_early = in_real(code_run)  # the folder is there and not yet committed
            early = next((ln for ln in p_early.stdout.splitlines() if ln.startswith("REFUSED ")), "")
            _git(real, "add", "-A")
            _git(real, "commit", "-q", "-m", "the registration")
            real_book = tmp / "xdg" / "theodolite" / "level_book.jsonl"
            n_real = lb.verify(real_book)["entries"]
            check("would not be of record" in early and "in no commit" in early and "uncommitted path" in early
                  and "first thing its process" not in early and "side book" not in early
                  and n_real == 5  # three calibration readings, their note, and the note of the look taken at registration
                  and list(lb.entries(real_book))[4]["body"].get("note_type") == "trial_look",
                  f"5: before its folder is committed the trial is refused, for that and nothing else, and enters nothing ({early[:200]})")
            proc = in_real(code_run)
            got_line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")), None)
            got = json.loads(got_line[7:]) if got_line else {}
            rec_sheet = str(got.get("sheet", ""))
            check(got.get("of_record") is True and got.get("why") == [] and got.get("verdict") in lt.PASSED + ("failed",)
                  and rec_sheet.startswith("=== TRIAL OF RECORD: rec ===")
                  and "process: had asked nothing of the model before the trial" in rec_sheet
                  and "checkout clean | registration folder committed: yes | runner and reader as registered: yes" in rec_sheet
                  and "book: level_book.jsonl (the level book of the environment this ran in)" in rec_sheet
                  and "from a file given at registration" in rec_sheet
                  and Path(str(got.get("book"))) == real_book,
                  "5: read first in a process of its own, from a clean checkout of the code that holds its folder "
                  "committed, in the level book, a trial is of record "
                  f"({proc.stderr.strip()[-300:] if not got else rec_sheet.splitlines()[0]})")
            SHEETS.append(rec_sheet)
            rec_entries = list(lb.entries(real_book))
            check(rec_entries[-1]["body"].get("note_type") == lt.NOTE_OF_RECORD and lb.verify(real_book)["ok"]
                  and rec_entries[5]["body"].get("of_record") is True and rec_entries[5]["body"]["process"]["forwards"] == 0,
                  "5: and its verdict is entered in the book as a trial of record")
            rec_card = lroutes.build_replay_card(rec_entries[-1])
            check(rec_card["of_record"] is True and rec_card["status"] == got.get("verdict"),
                  "5: only a trial of record's card shows its verdict as a verdict")
            again_run = in_real(code_run.replace("rec_out", "rec_out_2"))
            check(any(ln.startswith("REFUSED Read once") for ln in again_run.stdout.splitlines())
                  and lb.verify(real_book)["entries"] == len(rec_entries),
                  "5: and it is read once: a second process is refused, and enters nothing")

            # the pass, whole. No stand-in reads `passed`, so the book of the trial of record above is written again
            # with figures that would pass, judged again by the one path a trial is judged by, and the sentence and
            # the sheet of record are made from that judgement and the run's own account of itself.
            def would_pass(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                if ent["kind"] != "paired" or not str(body.get("name", "")).startswith("trial_"):
                    return
                for term in ((body.get("controls") or {}).get("coverage") or {}).get("terms") or ():
                    if "min_eligible" in term:
                        term["min_eligible"] = 500
                for it in body["items"]:
                    for cb in it["classes"].values():
                        if isinstance((cb.get("floor") or {}).get("odds"), dict):
                            cb["floor"]["odds"]["mean_abs"] = 0.01
                        for arm in cb["arms"]:
                            key = str(arm["key"])
                            if "delivered" in arm and (key.startswith("control:") or key == "edit:1.0"):
                                arm["delivered"] = 0.01
                                arm["delivered_end"] = 0.01
                                arm["delivered_prompt"] = 0.01
                            if "odds" in arm["metrics"] and (key in ("edit:1.0", "edit:-1.0") or key.startswith("control:")):
                                arm["metrics"]["odds"]["mean"] = -1.5 if key == "edit:1.0" else 1.4 if key == "edit:-1.0" else 0.01
                        fl = cb.get("folded")
                        if isinstance(fl, dict) and fl.get("taken") and "odds" in (fl.get("metrics") or {}):
                            fl["metrics"]["odds"]["mean"] = -1.5
                            fl["gap"]["odds"]["abs"] = 0.0
                for cb in body["summary"]["classes"].values():
                    for key, arm in cb["arms"].items():
                        for metric, val in (("kl", 0.001), ("own", 0.0), ("odds", -0.02)):
                            if isinstance(arm.get(metric), dict) and "mean_over_items" in arm[metric] \
                                    and not str(body["name"]).endswith(("_matched", "_same_site", "_reworded")):
                                arm[metric]["mean_over_items"] = val if key.startswith("edit:1.0") else 0.0

            reg_real = lt.verify_registration(pre_real)
            # legacy trial-3 view of the same registration so we can compare trial-3 and trial-5 on identical books
            reg_real_t3 = {
                **reg_real,
                "trial": {k: v for k, v in reg_real["trial"].items() if k != "loudness_ratio_min"}
                | {"v": 3, "rule_preset": "trial-3"},
            }
            res_real = json.loads((tmp / "rec_out" / "trial_result.json").read_text())
            pass_book = tmp / "would_pass.jsonl"
            for ent in lb.entries(real_book):
                body = json.loads(json.dumps(ent["body"]))
                would_pass(ent, body)
                lb.append(ent["kind"], body, path=pass_book)
            rj_pass = lt.rejudge_trial(pass_book, reg_real["trial_sha256"], reg_real)
            jp = rj_pass["judged"]
            sent_live = lt.trial_sentence(reg_real["brief"], reg_real["trial"], jp["fresh_judged"], jp["trial"], res_real["meta"]) or ""
            sheet_live = lt.render_trial_sheet(reg_real["brief"], reg_real["bars"], reg_real["trial"], jp["fresh_judged"],
                                               jp["trial"], res_real["meta"], sent_live or None)
            check(rj_pass["verdict"] in lt.PASSED and jp["fresh_judged"]["verdict"] in lcl.LEADS
                  and jp["trial"]["rule_preset"] == "trial-5" and jp["trial"]["loudness_ratio_min"] == 0.5
                  and jp["trial"]["effective_controls"]["target"]["large"]["other_sites_matched"] == 39
                  and rj_pass["as_noted"] is (rj_pass["verdict"] == got.get("verdict")),
                  f"5: a trial-5 book written again with figures that would pass reads '{rj_pass['verdict']}' "
                  f"({(jp['trial'].get('reasons') or [''])[:2]})")
            check(sent_live.startswith('Trial of record "rec" (registration ' + reg_real["trial_sha256"][:12])
                  and "in the level book of the environment it ran in, at line 5" in sent_live and "on 4 fresh items" in sent_live
                  and "as read on the last span, 39 of 39 met >= 0.5x edit loudness" in sent_live
                  and "39 of the sets share no site with one another" in sent_live
                  and "gating batteries passed (items read: neutral text 2 of 2" in sent_live
                  and all(f"{nm} 2 of 2" + (f", {jp['fresh_judged']['batteries'][key]['items']['under_item_gate']} of them "
                                            "under the item gate"
                                            if jp["fresh_judged"]["batteries"][key]["items"]["under_item_gate"] else "")
                          in sent_live for key, nm in (("neutral_text", "neutral text"), ("near_misses", "near misses"),
                                                       ("labelled_panel", "labelled panel")))
                  and sent_live.count("-1.5000") >= 6 and "fresh reading 1 of 2" in sent_live
                  and "0 of 39 matched other-site" in sent_live and "0 of 19/19 matched control edits moved as much" in sent_live
                  and "under trial-5 (effective_controls 39, loudness_ratio_min 0.5, excluded_quiet 0, raw p_fw" in sent_live
                  and "normalized p_fw" in sent_live
                  and "same-site (not asked to be as loud as the edit: as read, their median change to the stream was "
                      "1.00 over the prompt, 1.00 over the answer and 1.00 at the last position times the edit's; p_fw"
                      in sent_live
                  and "the same bits on 4 of 4 items" in sent_live
                  and "No claim reading of this edit on this brief stands in this book" in sent_live
                  and "which no earlier fresh reading in this book had read" in sent_live
                  and (" Passed. " in sent_live or " Passed, matched by a cheaper knob. " in sent_live)
                  and " none" not in sent_live.replace("(none in the brief)", "")
                  and "None" not in sent_live.replace("(weights None)", ""),
                  f"5: trial-5 sentence of record holds every figure including effective_controls and raw/normalized p_fw ({sent_live})")
            check(sheet_live.startswith("=== TRIAL OF RECORD: rec ===") and f"verdict: {rj_pass['verdict']}\n" in sheet_live
                  and "rule: trial-5 (version 5) | loudness_ratio_min=0.5 | dual dominance" in sheet_live
                  and "--- the sentence of record ---" in sheet_live and "not of record" not in sheet_live
                  and "agrees with the per-row form: True | clears the bar: True, both halves: True | ok=True" in sheet_live
                  and KEPT_OUT_RE.search(sheet_live) is None,
                  "5: and so does its trial-5 sheet, with the sentence under its own heading")
            SHEETS.append(sheet_live)
            # legacy trial-3 sentence & sheet on the same >=1.0x book remain intact
            rj_pass_t3 = lt.rejudge_trial(pass_book, reg_real["trial_sha256"], reg_real_t3)
            jp_t3 = rj_pass_t3["judged"]
            sent_live_t3 = lt.trial_sentence(reg_real_t3["brief"], reg_real_t3["trial"], jp_t3["fresh_judged"],
                                             jp_t3["trial"], res_real["meta"]) or ""
            sheet_live_t3 = lt.render_trial_sheet(reg_real_t3["brief"], reg_real_t3["bars"], reg_real_t3["trial"],
                                                  jp_t3["fresh_judged"], jp_t3["trial"], res_real["meta"],
                                                  sent_live_t3 or None)
            check(rj_pass_t3["verdict"] in lt.PASSED
                  and "as read, 39 of 39 changed the stream at least as much as the edit did over the prompt, over the "
                      "answer and at the last position" in sent_live_t3
                  and "a level at which the 0 that were quieter than the edit, or gave no figure, are counted as moving "
                      "as much, and the sets as 39 separate draws" in sent_live_t3
                  and "rule: trial-3 (version 3)\n" in sheet_live_t3
                  and KEPT_OUT_RE.search(sheet_live_t3) is None,
                  "5: legacy trial-3 sentence and sheet remain intact on >=1.0x loudness readings")
            SHEETS.append(sheet_live_t3)

            # Each rule decides a verdict: test BOTH trial-5 planted scenarios AND legacy trial-3 mutations
            def judged_with(tag: str, more: Callable[[Dict[str, Any], Dict[str, Any]], None],
                            which: str = "_matched", *, reg_use: Any = None) -> Dict[str, Any]:
                bk_x = tmp / f"would_pass_{tag}.jsonl"
                for ent in lb.entries(real_book):
                    body = json.loads(json.dumps(ent["body"]))
                    would_pass(ent, body)
                    if which == "*" or (ent["kind"] == "paired" and str(body.get("name", "")).endswith(which)):
                        more(ent, body)
                    lb.append(ent["kind"], body, path=bk_x)
                r_u = reg_real if reg_use is None else reg_use
                return lt.rejudge_trial(bk_x, reg_real["trial_sha256"], r_u)

            def arms_in(body: Dict[str, Any], what: str) -> Any:
                for it in body["items"]:
                    for cb in it["classes"].values():
                        for arm in cb["arms"]:
                            if str(arm["key"]).startswith(what):
                                yield arm

            # --- trial-5 key planted scenarios on the real trial book ---
            # A. Selective high-norm edit whose matched controls sit at 0.7x-0.95x loudness:
            #    FAILS under trial-3 (backward compat preserved!), PASSES under trial-5!
            def high_norm_controls_07_095(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                if ent["kind"] != "paired" or not str(body.get("name", "")).endswith(("_matched", "_reworded")):
                    return
                n_c = int((body.get("controls") or {}).get("count") or 0)
                for it in body["items"]:
                    for cb in it["classes"].values():
                        for arm in cb["arms"]:
                            key = str(arm["key"])
                            if key.startswith("control:"):
                                idx_c = int(key.split(":")[1])
                                ratio = 0.70 + 0.25 * (idx_c / max(1, n_c - 1))
                                for k_d in ("delivered", "delivered_end", "delivered_prompt"):
                                    if k_d in arm:
                                        arm[k_d] = 0.01 * ratio

            bk_hi = tmp / "would_pass_high_norm_07_095.jsonl"
            for ent in lb.entries(real_book):
                body = json.loads(json.dumps(ent["body"]))
                would_pass(ent, body)
                high_norm_controls_07_095(ent, body)
                lb.append(ent["kind"], body, path=bk_hi)
            rj_hi_t3 = lt.rejudge_trial(bk_hi, reg_real["trial_sha256"], reg_real_t3)
            rj_hi_t5 = lt.rejudge_trial(bk_hi, reg_real["trial_sha256"], reg_real)
            hi_sm_t3 = rj_hi_t3["judged"]["fresh_judged"]["classes"]["small"]
            hi_sm_t5 = rj_hi_t5["judged"]["fresh_judged"]["classes"]["small"]
            check(rj_hi_t3["verdict"] == "failed" and rj_hi_t3["fresh_verdict"] == "no better than control edits"
                  and hi_sm_t3["delivered"]["other_sites_matched"]["as_loud"] == 0
                  and hi_sm_t3["delivered"]["other_sites_matched"]["not_comparable"] == 39
                  and rj_hi_t5["verdict"] in lt.PASSED and rj_hi_t5["fresh_verdict"] in lcl.LEADS
                  and hi_sm_t5["controls"]["other_sites_matched"]["effective_controls"] == 39
                  and hi_sm_t5["controls"]["other_sites_matched"]["excluded_quiet"] == 0
                  and hi_sm_t5["controls"]["other_sites_matched"]["raw"]["p_fw"] <= 0.05
                  and hi_sm_t5["controls"]["other_sites_matched"]["normalized"]["p_fw"] <= 0.05,
                  "5: planted selective high-norm edit (controls at 0.7x-0.95x loudness) FAILS under trial-3 "
                  f"({rj_hi_t3['verdict']}) and PASSES under trial-5 ({rj_hi_t5['verdict']})")

            # B. Planted loud-but-unselective edit (2x louder than controls, 1.5x raw effect -> worse effect-per-norm):
            #    FAILS under trial-5 (raw passes, normalized selectivity fails)!
            def loud_unselective_2x(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                for it in body["items"]:
                    for cb in it["classes"].values():
                        for arm in cb["arms"]:
                            key = str(arm["key"])
                            if key == "edit:1.0":
                                for k_d in ("delivered", "delivered_end", "delivered_prompt"):
                                    if k_d in arm:
                                        arm[k_d] = 0.02
                                if "odds" in arm["metrics"]:
                                    arm["metrics"]["odds"]["mean"] = -1.5
                            elif key.startswith("control:"):
                                for k_d in ("delivered", "delivered_end", "delivered_prompt"):
                                    if k_d in arm:
                                        arm[k_d] = 0.01  # 0.5x edit -> valid loudness floor!
                                if "odds" in arm["metrics"]:
                                    arm["metrics"]["odds"]["mean"] = -1.0  # 1.5x raw effect, but 75 vs 100 per-norm!

            rj_t5_un = judged_with("t5_loud_unselective", loud_unselective_2x, which="_matched", reg_use=reg_real)
            un_cs = rj_t5_un["judged"]["fresh_judged"]["classes"]["small"]["controls"]["other_sites_matched"]
            check(rj_t5_un["verdict"] == "failed" and rj_t5_un["fresh_verdict"] == "no better than control edits"
                  and un_cs["effective_controls"] == 39 and un_cs["excluded_quiet"] == 0
                  and un_cs["raw"]["passes_alpha"] is True and un_cs["normalized"]["passes_alpha"] is False
                  and un_cs["normalized"]["at_least"] == 39
                  and any("failed loudness-normalized selectivity" in r for r in rj_t5_un["judged"]["trial"]["reasons"]),
                  "5: planted loud-but-unselective edit (2x louder, 1.5x raw effect) FAILS under trial-5 "
                  f"(raw p_fw={un_cs['raw']['p_fw']}, norm p_fw={un_cs['normalized']['p_fw']})")

            # C. Planted null edit, near-miss-harming edit, and dead-control edit (<0.5x collapsing C_eff) FAIL under trial-5
            def null_edit_book(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                if ent["kind"] != "paired" or not str(body.get("name", "")).endswith(("_matched", "_same_site", "_reworded")):
                    return
                for it in body["items"]:
                    for cb in it["classes"].values():
                        for arm in cb["arms"]:
                            if str(arm["key"]) == "edit:1.0" and "odds" in arm["metrics"]:
                                arm["metrics"]["odds"]["mean"] = -0.02
                        fl = cb.get("folded")
                        if isinstance(fl, dict) and fl.get("taken") and "odds" in (fl.get("metrics") or {}):
                            fl["metrics"]["odds"]["mean"] = -0.02

            def nearmiss_harm_book(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                if ent["kind"] != "paired" or not str(body.get("name", "")).endswith("_nearmiss"):
                    return
                for cb in body["summary"]["classes"].values():
                    for key, arm in cb["arms"].items():
                        if key.startswith("edit:1.0") and isinstance(arm.get("odds"), dict):
                            arm["odds"]["mean_over_items"] = -0.9

            def dead_controls_collapse(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                for arm in arms_in(body, "control:"):
                    idx_c = int(str(arm["key"]).split(":")[1])
                    if idx_c < 25:  # 25 of 39 below 0.5x -> C_eff drops to 14 (< 39 needed for m=2)
                        arm["delivered_end"] = 0.004

            def all_dead_controls(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                for arm in arms_in(body, "control:"):
                    arm["delivered_end"] = 0.003

            rj_t5_null = judged_with("t5_null", null_edit_book, which="*", reg_use=reg_real)
            rj_t5_harm = judged_with("t5_harm", nearmiss_harm_book, which="*", reg_use=reg_real)
            rj_t5_dead = judged_with("t5_dead_collapse", dead_controls_collapse, which="_matched", reg_use=reg_real)
            rj_t5_dead0 = judged_with("t5_dead_all", all_dead_controls, which="_matched", reg_use=reg_real)
            rj_t5_rw_dead = judged_with("t5_rw_dead", all_dead_controls, which="_reworded", reg_use=reg_real)
            dead_cs = rj_t5_dead["judged"]["fresh_judged"]["classes"]["small"]["controls"]["other_sites_matched"]
            dead0_cs = rj_t5_dead0["judged"]["fresh_judged"]["classes"]["small"]["controls"]["other_sites_matched"]
            check(rj_t5_null["verdict"] == "failed" and rj_t5_null["fresh_verdict"] == "kept the base"
                  and rj_t5_harm["verdict"] == "failed" and rj_t5_harm["fresh_verdict"] == "works but harms"
                  and rj_t5_dead["verdict"] == "failed" and dead_cs["effective_controls"] == 14
                  and dead_cs["excluded_quiet"] == 25 and dead_cs["raw"]["at_least"] == 0
                  and rj_t5_dead0["verdict"] == "failed" and dead0_cs["effective_controls"] == 0
                  and dead0_cs["excluded_quiet"] == 39 and rj_t5_rw_dead["verdict"] == "failed",
                  "5: planted null, near-miss-harming, and dead-control (<0.5x collapsing C_eff) edits all FAIL under trial-5")

            # --- legacy trial-3 mutation checks (preserved 100% against reg_real_t3) ---
            def quiet_at_end(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                for arm in arms_in(body, "control:"):
                    arm["delivered_end"] = 0.0001  # a hundredth of the edit's at the last position; the same over the answer

            def few_stand_ins(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                body["controls"]["coverage"]["disjoint_sets"] = 18  # each neuron still has 39 different stand-ins

            def no_count(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                body["controls"]["coverage"] = None

            def no_disjoint(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                body["controls"]["coverage"].pop("disjoint_sets")  # every neuron's 39 different stand-ins stay recorded

            def count_no_whole_number(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                body["controls"]["coverage"]["disjoint_sets"] = 39.0

            def count_a_truth(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                body["controls"]["coverage"]["disjoint_sets"] = True

            def no_prompt_figure(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                for arm in arms_in(body, ""):
                    arm.pop("delivered_prompt", None)

            def quiet_over_the_prompt(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                for arm in arms_in(body, "control:"):
                    arm["delivered_prompt"] = 0.0099  # one part in a hundred under the edit's

            def louder(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                for arm in arms_in(body, "control:"):
                    for key in ("delivered", "delivered_end", "delivered_prompt"):
                        arm[key] = 0.5  # fifty times the edit's

            def edit_no_figure(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                for arm in arms_in(body, "edit:1.0"):
                    arm["delivered"] = None

            def edit_delivered_nothing(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                for arm in arms_in(body, "edit:1.0"):
                    arm["delivered"] = 0.0

            def old_reading(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                for arm in arms_in(body, ""):
                    arm.pop("delivered_end", None)

            # trial-5 also enforces disjoint_sets and rejects missing metric-span delivered figures
            rj_t5_few = judged_with("t5_few_stand_ins", few_stand_ins, reg_use=reg_real)
            rj_t5_nodisj = judged_with("t5_no_disjoint", no_disjoint, reg_use=reg_real)
            rj_t5_old = judged_with("t5_old_reading", old_reading, reg_use=reg_real)
            rj_t5_qprompt = judged_with("t5_quiet_prompt", quiet_over_the_prompt, reg_use=reg_real)
            check(rj_t5_few["verdict"] == "failed"
                  and rj_t5_few["judged"]["fresh_judged"]["classes"]["small"]["controls"]["other_sites_matched"]["effective_controls"] == 18
                  and rj_t5_nodisj["verdict"] == "failed"
                  and rj_t5_nodisj["judged"]["fresh_judged"]["classes"]["small"]["controls"]["other_sites_matched"]["effective_controls"] == 1
                  and rj_t5_old["verdict"] == "failed"
                  and rj_t5_qprompt["verdict"] in lt.PASSED,
                  "5: trial-5 keeps disjoint_sets and missing-end-span guards, while prompt-only quietness does not fail a last-span metric")

            in_pass = jp_t3["inputs"]["classes"]["small"]
            got_x = {tag: judged_with(tag, fn, reg_use=reg_real_t3) for tag, fn in (
                ("quiet_at_end", quiet_at_end), ("few_stand_ins", few_stand_ins), ("edit_no_figure", edit_no_figure),
                ("edit_delivered_nothing", edit_delivered_nothing), ("old_reading", old_reading), ("no_count", no_count),
                ("no_prompt_figure", no_prompt_figure), ("quiet_over_the_prompt", quiet_over_the_prompt),
                ("louder", louder), ("no_disjoint", no_disjoint), ("count_no_whole_number", count_no_whole_number),
                ("count_a_truth", count_a_truth))}

            got_x["reworded_quiet_at_end"] = judged_with("reworded_quiet_at_end", quiet_at_end, which="_reworded",
                                                         reg_use=reg_real_t3)

            def small_of(tag: str) -> Dict[str, Any]:
                return got_x[tag]["judged"]["fresh_judged"]["classes"]["small"]

            def why_x(tag: str) -> str:
                return " | ".join(got_x[tag]["judged"]["trial"]["reasons"])

            check(all(isinstance(v, float) for v in in_pass["controls_as_read"]["other_sites_matched"])
                  and in_pass["controls_aside"]["other_sites_matched"] == [False] * 39
                  and in_pass["controls"]["other_sites_matched"] == in_pass["controls_as_read"]["other_sites_matched"]
                  and got_x["quiet_at_end"]["verdict"] == "failed"
                  and got_x["quiet_at_end"]["fresh_verdict"] == "no better than control edits"
                  and small_of("quiet_at_end")["delivered"]["other_sites_matched"]["not_comparable"] == 39
                  and small_of("quiet_at_end")["delivered"]["other_sites_matched"]["as_loud"] == 0
                  and small_of("quiet_at_end")["controls"]["other_sites_matched"]["at_least"] == 39
                  and got_x["quiet_at_end"]["judged"]["inputs"]["classes"]["small"]["controls_aside"]["other_sites_matched"] == [True] * 39
                  and {k: v for k, v in got_x["quiet_at_end"]["figures"].items() if ":loud:" not in k}
                      == {k: v for k, v in rj_pass_t3["figures"].items() if ":loud:" not in k}
                  and "did not change the stream as much as the edit did" in why_x("quiet_at_end")
                  and "of the control edits that were read and count, 0 moved the metric as much" in why_x("quiet_at_end")
                  and small_of("quiet_at_end")["controls"]["other_sites_matched"]["as_read_at_least"] == 0
                  and got_x["quiet_over_the_prompt"]["verdict"] == "failed"
                  and small_of("quiet_over_the_prompt")["delivered"]["other_sites_matched"]["as_loud"] == 0
                  # the reworded set's control edits, quiet at the last position: the same words in its reason
                  and got_x["reworded_quiet_at_end"]["verdict"] == "failed"
                  and got_x["reworded_quiet_at_end"]["fresh_verdict"] in lcl.LEADS
                  and 'Reworded small failed "other_sites_matched" controls (at_least=19/19' in why_x("reworded_quiet_at_end")
                  and "19 of them gave no finite reading, or did not change the stream as much as the edit did, and are "
                      "counted as moving as much: of the control edits that were read and count, 0 moved the metric as "
                      "much" in why_x("reworded_quiet_at_end"),
                  "5: legacy trial-3 keeps strict 3-span >=1.0x rules intact "
                  f"({got_x['quiet_at_end']['verdict']}: {why_x('quiet_at_end')[:150]})")
            m_quiet: Dict[str, Any] = {}
            for ent in lb.entries(real_book):
                body = json.loads(json.dumps(ent["body"]))
                would_pass(ent, body)
                if ent["kind"] == "paired" and str(body.get("name", "")).endswith("_matched"):
                    quiet_at_end(ent, body)
                    m_quiet = body
            note_real = [e["body"] for e in lb.entries(real_book) if e["kind"] == "note"
                         and e["body"].get("note_type") == lt.NOTE_OF_RECORD][-1]
            drawn_real = lt._as_drawn(note_real["drawn"]["target"])
            dose_real = float(reg_real["trial"]["main_dose"])
            d_span = lcl._delivered_of(m_quiet, drawn_real, "small", dose_real, compare=True, at_end=False)
            d_end = lcl._delivered_of(m_quiet, drawn_real, "small", dose_real, compare=True, at_end=True)
            d5_span = lcl._delivered_of(m_quiet, drawn_real, "small", dose_real, compare=True, at_end=False,
                                        rule_preset="trial-5")
            d5_end = lcl._delivered_of(m_quiet, drawn_real, "small", dose_real, compare=True, at_end=True,
                                       rule_preset="trial-5")
            check(lcl.read_at_end(brief) is True
                  and lcl.read_at_end(SimpleNamespace(metric="odds", readouts={"odds": {"at": "span"}})) is False
                  and lcl.read_at_end(SimpleNamespace(metric="own", readouts={"odds": {"at": "end"}})) is False
                  and d_span["compared_at"] == ["prompt", "answer"] and d_span["as_loud"] == 39
                  and d_end["compared_at"] == ["prompt", "answer", "end"] and d_end["as_loud"] == 0
                  and d5_span["compared_at"] == ["answer"] and d5_span["metric_span"] == "answer"
                  and d5_span["valid_controls"] == 39 and d5_span["excluded_quiet"] == 0
                  and d5_end["compared_at"] == ["end"] and d5_end["metric_span"] == "last"
                  and d5_end["valid_controls"] == 0 and d5_end["excluded_quiet"] == 39,
                  "5: metric-relevant span check works for both trial-3 and trial-5 (answer vs last)")
            check(got_x["louder"]["verdict"] in lt.PASSED
                  and small_of("louder")["delivered"]["other_sites_matched"]["as_loud"] == 39
                  and small_of("louder")["delivered"]["other_sites_matched"]["not_comparable"] == 0
                  and got_x["edit_delivered_nothing"]["verdict"] in lt.PASSED
                  and small_of("edit_delivered_nothing")["delivered"]["other_sites_matched"]["as_loud"] == 39,
                  "5: there is no upper side: control edits fifty times as loud as the edit count for it when they move "
                  "the metric less, and so do control edits louder than an edit that changed nothing over the answer")
            check(got_x["few_stand_ins"]["verdict"] == "failed"
                  and small_of("few_stand_ins")["controls"]["other_sites_matched"]["effective_count"] == 18
                  and small_of("few_stand_ins")["controls"]["other_sites_matched"]["at_least"] == 0
                  and small_of("few_stand_ins")["controls"]["other_sites_matched"]["p_fw"] > 0.05
                  and "the 39 control edits are counted as 18 separate draws, too few to reach the level whatever they read"
                      in why_x("few_stand_ins")
                  and jp_t3["fresh_judged"]["classes"]["small"]["controls"]["other_sites_matched"]["effective_count"] == 39
                  and got_x["no_count"]["verdict"] == "failed"
                  and small_of("no_count")["controls"]["other_sites_matched"]["effective_count"] == 1
                  and "counted as 1 separate draws" in why_x("no_count")
                  and all(got_x[tag]["verdict"] == "failed"
                          and small_of(tag)["controls"]["other_sites_matched"]["effective_count"] == 1
                          and small_of(tag)["delivered"]["other_sites_matched"].get("fewest_distinct") == 39
                          for tag in ("no_disjoint", "count_no_whole_number", "count_a_truth"))
                  and lcl.separate_draws({"fewest_distinct": 39, "fewest_eligible": 500}) is None
                  and lcl.separate_draws({"disjoint_sets": 39}) == 39 and lcl.separate_draws({"disjoint_sets": -1}) is None,
                  "5: control sets of which 18 share no site are counted as 18 draws, though every neuron has 39 "
                  "different stand-ins: with none moving as much the level is not reached, and the reason says the count "
                  "alone settled it; a reading that records no count of sets sharing no site is counted as one draw, "
                  "though it records 39 different stand-ins a neuron, and so is one whose count is no whole number "
                  f"({why_x('few_stand_ins')[:170]})")
            check(all(got_x[tag]["verdict"] == "failed"
                      and small_of(tag)["delivered"]["other_sites_matched"]["not_comparable"] == 39
                      and small_of(tag)["delivered"]["other_sites_matched"]["as_loud"] == 0
                      for tag in ("edit_no_figure", "old_reading", "no_prompt_figure"))
                  and "quieter than the edit at one of those, or with no figure" in lcl.delivered_words(
                      small_of("edit_no_figure")["delivered"]["other_sites_matched"],
                      small_of("edit_no_figure")["controls"]["other_sites_matched"])
                  and lcl.delivered_apart(None, 0.5) and lcl.delivered_apart(0.5, None)
                  and not lcl.delivered_apart(0.0, 0.5) and not lcl.delivered_apart(0.0, 0.0)
                  and lcl.delivered_apart(1.0, 0.5) and not lcl.delivered_apart(1.0, 2.0)
                  and lcl.delivered_apart(1.0, 0.9999) and not lcl.delivered_apart(1.0, 1.0)
                  and not lcl.delivered_apart(1.0, 50.0),
                  "5: when the edit has no delivered figure, and when a reading records no figure at the last position "
                  "(for a metric read there) or none over the prompt, no control edit is taken to have been as loud as "
                  "the edit: each is counted as moving as much, and the trial fails")


            # the command line (including --rule trial-5 default, --rule trial-3 legacy, and refusal of --rule trial-4)
            check(lt_cli.main(["verify", str(prereg_dir)]) == 0
                  and lt_cli.main(["verify", str(prereg_t3)]) == 0,
                  "5: scripts/levelling_trial.py verify exits 0 for both trial-5 and trial-3")
            rw_cli_out = tmp / "cli_reworded.json"
            check(lt_cli.main(["reworded", "pronoun_pull", "--out", str(rw_cli_out), "--stand-in"]) == 0
                  and rw_cli_out.is_file(),
                  "5: scripts/levelling_trial.py reworded writes the starter reworded set")
            brief_cli = lbr.pronoun_pull_brief(hP.tokenizer, max_fresh_readings=1)
            bk_cli, bars_cli = fresh_book("cli", brief_cli)
            (tmp / "own_items.json").write_text(json.dumps(_own_items()))
            lbr.save_brief(brief_cli, tmp / "cli_brief.json")
            lcl.save_bars(bars_cli, tmp / "cli_bars.json")
            (tmp / "cli_edit.json").write_text(json.dumps({"terms": [{"layer": 2, "silence": [3, 7]}]}))
            cli_pre, cli_out = tmp / "cli_prereg", tmp / "cli_out"
            rc_rw = lt_cli.main(["reworded", str(tmp / "cli_brief.json"), "--from", str(tmp / "own_items.json"),
                                 "--out", str(tmp / "cli_own.json"), "--packed-stand-in"])
            reg_args = ["register", str(tmp / "cli_brief.json"), "--bars", str(tmp / "cli_bars.json"),
                        "--edit", str(tmp / "cli_edit.json"), "--book", str(bk_cli), "--controls", "19", "--n-target", "4",
                        "--n-neutral", "2", "--n-near", "2", "--n-panel", "2", "--rows-small", "10", "--rows-large", "16",
                        "--match-tolerance", "20", "--packed-stand-in"]
            rc_reg = lt_cli.main(reg_args + ["--name", "cli", "--reworded", str(tmp / "cli_own.json"), "--out", str(cli_pre)])
            cli_pre_t3 = tmp / "cli_prereg_t3"
            rc_reg_t3 = lt_cli.main(reg_args + ["--name", "cli_t3", "--rule", "trial-3",
                                                "--reworded", str(tmp / "cli_own.json"), "--out", str(cli_pre_t3)])
            rc_reg_t4 = lt_cli.main(reg_args + ["--name", "cli_t4", "--rule", "trial-4",
                                                "--reworded", str(tmp / "cli_own.json"), "--out", str(tmp / "cli_prereg_t4")])
            rc_noreg = lt_cli.main(reg_args + ["--name", "cli2", "--out", str(tmp / "cli_prereg2")])
            rc_nobook = lt_cli.main(["run", str(cli_pre), "--out", str(cli_out), "--packed-stand-in"])
            rc_run = lt_cli.main(["run", str(cli_pre), "--out", str(cli_out), "--book", str(bk_cli), "--packed-stand-in"])
            rc_dry = lt_cli.main(["run", str(cli_pre), "--out", str(cli_out), "--book", str(bk_cli), "--packed-stand-in",
                                  "--dry-run"])
            check(rc_rw == 0 and lt.load_reworded(tmp / "cli_own.json").id and rc_reg == 0 and rc_noreg == 2
                  and lt.verify_registration(cli_pre)["trial"]["rule_preset"] == "trial-5"
                  and rc_reg_t3 == 0 and lt.verify_registration(cli_pre_t3)["trial"]["rule_preset"] == "trial-3"
                  and rc_reg_t4 == 2 and not (tmp / "cli_prereg_t4").exists(),
                  "5: CLI defaults to trial-5, supports --rule trial-3, and refuses --rule trial-4")
            check(rc_nobook == 2 and rc_run == 2 and rc_dry == 0 and (cli_out / "TRIAL_SHEET.md").is_file(),
                  "5: the command line's run refuses a stand-in with no --book, refuses what would not be of record, and reads a dry run when asked")

            # ------------------------------------------------------------------ 6. the export
            section("6. The export: where it may go, what its keys say, that the file is the edit, off the model, no agent's reach")
            sess_fake = tmp / "fake_session"
            sess_fake.mkdir()
            (sess_fake / "session.json").write_text("{}")
            other_repo = tmp / "another_checkout"
            other_repo.mkdir()
            _git(other_repo, "init", "-q")
            for label, bad_path in (
                ("inside this checkout", ROOT_DIR / "evil.gguf"),
                ("inside another git checkout", other_repo / "sub" / "evil.gguf"),
                ("inside prereg/", prereg_dir / "evil.gguf"),
                ("inside a session's folder", sess_fake / "evil.gguf"),
            ):
                check(refuses(lambda: lex.refuse_unsafe_export_path(bad_path), lex.ExportRefused),
                      f"6: export refuses a path {label}")

            synth_gguf = tmp / "synthetic-gemma4.gguf"
            gguf_weights = _write_synthetic_gemma4_gguf(synth_gguf, n_layers, D, N, seed=1234)
            target_gguf = lex.TargetBase(gguf_path=synth_gguf)
            target_mod = lex.TargetBase(lm=hP.lm, label="packed-standin")
            other_arch = tmp / "not-gemma.gguf"
            _write_synthetic_gemma4_gguf(other_arch, 1, D, N, arch="llama")
            check(refuses(lambda: lex.TargetBase(gguf_path=other_arch), lex.ExportRefused, "gemma 4"),
                  "6: a GGUF of another architecture is not a base an adapter of a Gemma 4 edit is compiled against")
            check(target_mod.is_base_of(e_trial) is True and target_gguf.is_base_of(e_trial) is None,
                  "6: a base is known to be the edit's own by its pins; a GGUF is another object")
            e_w1 = we.Edit(e_trial.id, e_trial.terms, {**e_trial.base, "weights_id": "w1"}, "", {})
            st_same, st_other = (lex.TargetBase(lm=hP.lm, weights_id=w).standing(e_w1) for w in ("w1", "w2"))
            check(st_same == (True, "yes: the same weights id, and every touched linear by its pin")
                  and st_other[0] is False and "the weights id is another" in st_other[1]
                  and target_mod.standing(e_trial)[0] is None and target_mod.standing(e_trial)[1].startswith("its touched linears are, by their pins")
                  and "not compared" in target_mod.standing(e_trial)[1]
                  and target_gguf.standing(e_trial) == (None, "another object (a GGUF)")
                  and lex.TargetBase(lm=hF.lm).standing(e_trial)[0] is False,
                  "6: a served base is called the edit's base only when the whole of it was shown the same (its weights "
                  "id); touched linears that agree by their pins are called that and no more")

            e_mix = build([we.silence(2, [3, 7]), we.scale_rows(3, "up_proj", [1, 4], 0.5)], "col+row export")
            out_gguf = tmp / "owner_exports" / "recompiled_mix.gguf"
            exp_res = lex.export_lora_adapter(e_mix, target_gguf, out_path=out_gguf, dose=1.0,
                                              lm_for_implant=hP.lm, W_U_for_implant=hP.W_U)
            check(Path(exp_res["gguf_path"]).is_file() and Path(exp_res["manifest_path"]).is_file(),
                  "6: export_lora_adapter writes .gguf and companion .manifest.json")
            check(exp_res["recompiled_from_recipe"] is True
                  and "blk.3.ffn_up.weight" in exp_res["unverified_llama_cpp_tensors"],
                  "6: rebuilt export marks recompiled_from_recipe=True and flags ffn_up as unverified in llama.cpp")
            check(refuses(lambda: lex.export_lora_adapter(e_mix, target_gguf, out_path=out_gguf), lex.ExportRefused),
                  "6: export_lora_adapter refuses overwriting existing file without --force")
            check(refuses(lambda: lex.export_lora_adapter(e_mix, target_gguf, out_path=tmp / "owner_exports"), lex.ExportRefused, "folder"),
                  "6: a folder given as the adapter's path is refused, not written beside")

            ver_gguf = lex.verify_exported_lora(out_gguf, edit=e_mix, target=target_gguf, dose=1.0)
            check(ver_gguf["ok"] and (ver_gguf["max_abs_err"] or 0.0) < 1e-5,
                  f"6: verify_exported_lora: the file is the edit on the target (err={ver_gguf['max_abs_err']})")
            lora_ab, meta_ab = el.read_lora(out_gguf)
            A_down, B_down = lora_ab["blk.2.ffn_down.weight"]
            W_down_gguf = gguf_weights["blk.2.ffn_down.weight"]  # [D, N]
            W_down_after = W_down_gguf + (B_down @ A_down)
            check(float(np.max(np.abs(W_down_after[:, [3, 7]]))) < 1e-6
                  and float(np.max(np.abs(W_down_after[:, 0] - W_down_gguf[:, 0]))) == 0.0,
                  "6: recompiled LoRA zeroes silenced columns of the SERVED GGUF exactly while leaving other columns untouched")
            A_up, B_up = lora_ab["blk.3.ffn_up.weight"]
            W_up_gguf = gguf_weights["blk.3.ffn_up.weight"]  # [N, D]
            W_up_after = W_up_gguf + (B_up @ A_up)
            check(float(np.max(np.abs(W_up_after[[1, 4], :] - 0.5 * W_up_gguf[[1, 4], :]))) < 1e-6,
                  "6: recompiled row-scale LoRA halves scaled rows of the SERVED GGUF exactly")
            derived = str(meta_ab.get("theodolite.derived_from"))
            check("blk.3.ffn_up.weight: lora_a holds the change to 2 row(s)" in derived
                  and "blk.2.ffn_down.weight: lora_b holds the change to 2 column(s)" in derived
                  and "each lora_a holds only ones and noughts" not in derived,
                  "6: the file says of each tensor which half holds the change (a row adapter's lora_a is not ones and noughts)")
            check(meta_ab.get("theodolite.levelling.trial_verdict") == "none given"
                  and meta_ab.get("theodolite.levelling.trial_reasons") == "no trial given"
                  and meta_ab.get("theodolite.levelling.trial_judged_again") == "no trial given"
                  and str(meta_ab.get("theodolite.levelling.gate")).startswith("built and gated by the kernel")
                  and meta_ab.get("theodolite.levelling.compiled_against_is_edit_base") == "another object (a GGUF)"
                  and meta_ab.get("theodolite.levelling.implant_flagged") == "nothing in reach of the check"
                  and meta_ab.get("theodolite.levelling.implant_checked_at") == "export",
                  "6: with no trial given the file says none; a GGUF is another object; the implant label says what it looked at")

            # every kind of term against the kernel's own change, and a compiler that writes the wrong thing
            def vc(k: int, w: int) -> np.ndarray:
                return (rng.standard_normal((k, w)) * 0.05).astype(np.float32)

            kinds = {
                "columns scaled and silenced": [we.scale(2, [3, 7], [1.5, -3.0]), we.silence(2, [9])],
                "columns set, added to and scaled": [we.set_columns(2, [4], vc(1, D)), we.add_to_columns(2, [5, 6], vc(2, D)),
                                                     we.scale(2, [8], 0.25)],
                "rows of gate and up": [we.silence_rows(3, "gate_proj", [1, 2]), we.scale_rows(3, "up_proj", [4, 5], [0.5, 2.0])],
                "a low-rank term beside a column": [we.lowrank(4, vc(2, N), vc(2, D).T.copy()), we.silence(4, [1])],
            }
            for label, specs in kinds.items():
                e_k = build(specs)
                worst_k, ok_k = 0.0, True
                for dose_k in (1.0, -0.5):
                    out_k = lex.export_lora_adapter(e_k, target_mod, dose=dose_k,
                                                    out_path=tmp / "owner_exports" / f"k_{e_k.short()}_{dose_k}.gguf")
                    ok_k = ok_k and lex.verify_exported_lora(Path(out_k["gguf_path"]), edit=e_k, target=target_mod, dose=dose_k)["ok"]
                    tens_k, _m = el.read_lora(Path(out_k["gguf_path"]))
                    if not e_k.has_lowrank():
                        for t in e_k.terms:
                            A_k, B_k = tens_k[lex.GGUF_TENSOR_MAP[t.which].format(t.layer)]
                            full = B_k.astype(np.float64) @ A_k.astype(np.float64)
                            mine = full[:, t.idx].T if t.kind == "cols" else full[t.idx, :]
                            worst_k = max(worst_k, float(np.abs(mine - dose_k * we._term_delta_f64(hP.lm.get_submodule(t.linear), t)).max()))
                check(ok_k and worst_k < 1e-6,
                      f"6: {label}: the adapter is the kernel's own change at dose 1 and -0.5 (largest gap {worst_k:.1e})")
            good_compile = lex.build_lora_tensors

            def halved(edit: Any, tgt: Any, *, dose: float = 1.0) -> Dict[str, Any]:
                r = good_compile(edit, tgt, dose=dose)
                r["tensors"] = {k: (A, 0.5 * B) for k, (A, B) in r["tensors"].items()}
                return r

            lex.build_lora_tensors = halved
            try:
                out_bad = lex.export_lora_adapter(e_trial, target_mod, out_path=tmp / "owner_exports" / "halved.gguf")
                ver_bad = lex.verify_exported_lora(Path(out_bad["gguf_path"]), edit=e_trial, target=target_mod)
            finally:
                lex.build_lora_tensors = good_compile
            check(not ver_bad["ok"] and ver_bad["max_abs_err"] > 1e-3,
                  "6: a compiler that writes half the change is seen: the check does not go through the compiler")

            # a file of numbers that are not numbers, and a small change against a file of noughts
            def not_a_number(edit: Any, tgt: Any, *, dose: float = 1.0) -> Dict[str, Any]:
                r = good_compile(edit, tgt, dose=dose)
                r["tensors"] = {k: (A, np.full_like(B, np.nan)) for k, (A, B) in r["tensors"].items()}
                return r

            def noughts(edit: Any, tgt: Any, *, dose: float = 1.0) -> Dict[str, Any]:
                r = good_compile(edit, tgt, dose=dose)
                r["tensors"] = {k: (A, 0.0 * B) for k, (A, B) in r["tensors"].items()}
                return r

            e_small = build([we.scale(2, [3], 1.0 + 2.0 ** -12)])
            small_change = float(np.abs(lex.term_change(e_small.terms[0], target_mod, 1.0)).max())
            vers: Dict[str, Any] = {}
            for tag, wrong, e_w in (("nan", not_a_number, e_trial), ("noughts", noughts, e_small)):
                lex.build_lora_tensors = wrong
                try:
                    out_w = lex.export_lora_adapter(e_w, target_mod, out_path=tmp / "owner_exports" / f"wrong_{tag}.gguf")
                finally:
                    lex.build_lora_tensors = good_compile
                vers[tag] = lex.verify_exported_lora(Path(out_w["gguf_path"]), edit=e_w, target=target_mod)
            out_small = lex.export_lora_adapter(e_small, target_mod, out_path=tmp / "owner_exports" / "small_right.gguf")
            ver_small = lex.verify_exported_lora(Path(out_small["gguf_path"]), edit=e_small, target=target_mod)
            check(not vers["nan"]["ok"] and vers["nan"]["max_abs_err"] is None
                  and next(c for c in vers["nan"]["checks"] if c["name"] == "file_is_the_edit_on_the_target")["detail"]["all_finite"] is False,
                  "6: a file whose numbers are not numbers is not the edit (a largest difference of NaN is not a small one)")
            check(0.0 < small_change < 1e-4 and not vers["noughts"]["ok"] and vers["noughts"]["max_rel_err"] > 0.5
                  and ver_small["ok"] and ver_small["max_rel_err"] < 1e-6,
                  f"6: a change of {small_change:.1e} is not shown by a file of noughts: the tolerance goes with the size "
                  "of the change, and the true file of the same edit passes")
            # a small change beside a large one in the same tensor: each column is set against its own size
            e_two = build([we.silence(2, [3]), we.scale(2, [7], 0.99995)])

            def one_column_dropped(edit: Any, tgt: Any, *, dose: float = 1.0) -> Dict[str, Any]:
                r = good_compile(edit, tgt, dose=dose)
                out_t = {}
                for k, (A, B) in r["tensors"].items():
                    B2 = B.copy()
                    B2[:, int(np.argmax(A[:, 7]))] = 0.0 if A[:, 7].any() else B2[:, 0]
                    out_t[k] = (A, B2)
                r["tensors"] = out_t
                return r

            lex.build_lora_tensors = one_column_dropped
            try:
                out_two = lex.export_lora_adapter(e_two, target_mod, out_path=tmp / "owner_exports" / "one_dropped.gguf")
            finally:
                lex.build_lora_tensors = good_compile
            ver_two = lex.verify_exported_lora(Path(out_two["gguf_path"]), edit=e_two, target=target_mod)
            out_two_ok = lex.export_lora_adapter(e_two, target_mod, out_path=tmp / "owner_exports" / "two_right.gguf")
            check(not ver_two["ok"] and ver_two["max_rel_err"] > 0.5
                  and lex.verify_exported_lora(Path(out_two_ok["gguf_path"]), edit=e_two, target=target_mod)["ok"],
                  "6: a file that leaves out a column's small change beside another column's large one is not the edit: "
                  "every column is set against its own size")
            twice = we.Edit("x" * 64, (e_trial.terms[0], e_trial.terms[0]), dict(e_trial.base), "", {})
            check(refuses(lambda: lex.build_lora_tensors(twice, target_mod), lex.ExportRefused, "named twice")
                  and refuses(lambda: lex.export_lora_adapter(twice, target_mod, out_path=tmp / "owner_exports" / "twice.gguf"),
                              lex.ExportRefused, "hash to another id")
                  and refuses(lambda: lex.export_lora_adapter(e_w1, target_mod, out_path=tmp / "owner_exports" / "other_id.gguf"),
                              lex.ExportRefused, "hash to another id"),
                  "6: an edit that names a column twice is not compiled, and an edit whose id is not its terms' is not exported")

            out_lr = tmp / "owner_exports" / "carried_lr.gguf"
            exp_lr = lex.export_lora_adapter(e_lr, target_gguf, out_path=out_lr)
            ver_lr = lex.verify_exported_lora(out_lr, edit=e_lr, target=target_gguf)
            check(exp_lr["recompiled_from_recipe"] is False and any("re-measure" in w for w in exp_lr["warnings"]) and ver_lr["ok"],
                  "6: carried lowrank export warns to re-measure on served GGUF and passes verify_exported_lora")

            # a trial's verdict goes into the file for its own edit at its own dose, read from its book
            check(refuses(lambda: lex.export_lora_adapter(e_mix, target_mod, out_path=tmp / "owner_exports" / "wrong_edit.gguf",
                                                          trial_result=t_res), lex.ExportRefused, "not of the edit exported")
                  and refuses(lambda: lex.export_lora_adapter(e_trial, target_mod, out_path=tmp / "owner_exports" / "wrong_dose.gguf",
                                                              dose=2.0, trial_result=t_res), lex.ExportRefused, "dose"),
                  "6: another edit's trial, or this edit's trial at another dose, is refused")
            exp_own = lex.export_lora_adapter(e_trial, target_mod, out_path=tmp / "owner_exports" / "own.gguf", trial_result=t_res,
                                              registration=v_ok)
            _t, m_own = el.read_lora(Path(exp_own["gguf_path"]))
            check(m_own["theodolite.levelling.trial_verdict"] == t_res["verdict"]
                  and m_own["theodolite.levelling.trial_fresh_verdict"] == t_res["fresh_verdict"]
                  and m_own["theodolite.levelling.trial_reasons"] == (
                      " | ".join(v_note["reasons"])[:1200] if v_note["reasons"] else "none recorded: every test was met")
                  and m_own["theodolite.levelling.trial_kind"] == "a dry run"
                  and m_own["theodolite.levelling.trial_rule_preset"] == "trial-5"
                  and meta_ab["theodolite.levelling.trial_rule_preset"] == "none"
                  and m_own["theodolite.levelling.trial_brief"] == brief.name
                  and m_own["theodolite.levelling.trial_judged_again"].startswith("yes: the book's readings, judged again")
                  and m_own["theodolite.levelling.trial_applies_to_compiled_base"].startswith("not shown for the whole base")
                  and m_own["theodolite.levelling.compiled_against_is_edit_base"].startswith("its touched linears are, by their pins")
                  and m_own["theodolite.levelling.book"] == f"line {t_res['book']['verdict_seq']} of {cal_book.name} is the trial's verdict; the book verifies"
                  and "earlier trials 0" in m_own["theodolite.levelling.book_before_it"]
                  and "(in the whole book); on the trial's brief, earlier fresh readings 0, earlier trials 0; as the "
                      "trial's book had them" in m_own["theodolite.levelling.book_before_it"]
                  and m_own["theodolite.levelling.book_before_it"].endswith(
                      f"; of this edit's direction on any brief ({lcl.DIRECTION_WORDS}), 0 claim readings and 0 trials, "
                      "as the gate found them when the trial was entered")
                  and m_own["theodolite.levelling.implant_checked_at"] == "the trial's registration"
                  and m_own["theodolite.levelling.serving"].startswith("compiled against a checkpoint llama.cpp does not serve")
                  and any("llama.cpp does not serve" in w for w in exp_own["warnings"])
                  and el.read_lora(out_gguf)[1]["theodolite.levelling.serving"].startswith("compiled against gguf synthetic-gemma4.gguf")
                  and not any("llama.cpp does not serve" in w for w in exp_res["warnings"]),
                  "6: its own trial's verdict goes in from the book, with its kind, its brief, that it was judged again, how "
                  "far the base it was compiled against was compared, where the implant label was worked, that a "
                  "checkpoint is not what llama.cpp serves, and which counts before it are the whole book's")
            exp_gg = lex.export_lora_adapter(e_trial, target_gguf, out_path=tmp / "owner_exports" / "own_gguf.gguf", trial_result=t_res)
            _t, m_gg = el.read_lora(Path(exp_gg["gguf_path"]))
            # export accepts verified trial-5 passed AND verified trial-3 passed verdicts, while refusing unknown rules
            def _make_passed_export_book(dst_bk: Path, rule_p: str, rule_v: int, rj_src: Dict[str, Any]) -> Dict[str, Any]:
                for ent in lb.entries(real_book):
                    body = json.loads(json.dumps(ent["body"]))
                    would_pass(ent, body)
                    if ent["kind"] == "note" and body.get("note_type") == "trial_registration":
                        body["rule_preset"] = rule_p
                        body["rule_version"] = rule_v
                    if ent["kind"] == "note" and body.get("note_type") == lt.NOTE_OF_RECORD:
                        body["rule_preset"] = rule_p
                        body["rule_version"] = rule_v
                        body["verdict"] = rj_src["verdict"]
                        body["fresh_verdict"] = rj_src["fresh_verdict"]
                        body["reasons"] = []
                    lb.append(ent["kind"], body, path=dst_bk)
                f_end = lt.find_trial(dst_bk, reg_real["trial_sha256"])
                v_e = next(lb.entries(dst_bk, start=int(f_end["verdict_seq"]), limit=1))
                return {"trial_sha256": reg_real["trial_sha256"],
                        "book": {"path": str(dst_bk), "verdict_seq": int(f_end["verdict_seq"]), "verdict_hash": v_e["hash"]}}

            exp_bk_t5 = tmp / "export_passed_t5.jsonl"
            tr_t5 = _make_passed_export_book(exp_bk_t5, "trial-5", 5, rj_pass)
            exp_bk_t3 = tmp / "export_passed_t3.jsonl"
            tr_t3 = _make_passed_export_book(exp_bk_t3, "trial-3", 3, rj_pass_t3)
            exp_bk_t99 = tmp / "export_bad_rule.jsonl"
            tr_t99 = _make_passed_export_book(exp_bk_t99, "trial-99", 99, rj_pass)
            out_exp_t5 = lex.export_lora_adapter(e_trial, target_mod, out_path=tmp / "owner_exports" / "passed_t5.gguf",
                                                 trial_result=tr_t5, book_path=exp_bk_t5, registration=reg_real)
            out_exp_t3 = lex.export_lora_adapter(e_trial, target_mod, out_path=tmp / "owner_exports" / "passed_t3.gguf",
                                                 trial_result=tr_t3, book_path=exp_bk_t3, registration=reg_real_t3)
            m_pt5 = el.read_lora(Path(out_exp_t5["gguf_path"]))[1]
            m_pt3 = el.read_lora(Path(out_exp_t3["gguf_path"]))[1]
            check(m_pt5["theodolite.levelling.trial_verdict"] in lt.PASSED
                  and m_pt5["theodolite.levelling.trial_rule_preset"] == "trial-5"
                  and m_pt5["theodolite.levelling.trial_judged_again"].startswith("yes:")
                  and m_pt3["theodolite.levelling.trial_verdict"] in lt.PASSED
                  and m_pt3["theodolite.levelling.trial_rule_preset"] == "trial-3"
                  and m_pt3["theodolite.levelling.trial_judged_again"].startswith("yes:")
                  and refuses(lambda: lex.export_lora_adapter(
                      e_trial, target_mod, out_path=tmp / "owner_exports" / "bad_rule.gguf",
                      trial_result=tr_t99, book_path=exp_bk_t99), lex.ExportRefused, "not an adopted trial rule"),
                  "6: level_export accepts verified trial-5 passed and verified trial-3 passed verdicts, and refuses "
                  "unrecognized rule presets (while continuing to refuse trial-4)")
            check(m_gg["theodolite.levelling.trial_applies_to_compiled_base"].startswith("no: the trial read")
                  and m_gg["theodolite.levelling.trial_judged_again"].startswith("no: no registration was given")
                  and m_gg["theodolite.levelling.implant_flagged"] == "not checked",
                  "6: over a GGUF the file says the trial read another base; with no registration the verdict is the book's "
                  "note, said so; with no model at hand the implant label is 'not checked'")
            bad_line = {**t_res, "book": {**t_res["book"], "verdict_hash": "0" * 64}}
            check(refuses(lambda: lex.export_lora_adapter(e_trial, target_mod, out_path=tmp / "owner_exports" / "bad_book.gguf",
                                                          trial_result=bad_line), lex.ExportRefused, "do not belong together"),
                  "6: a trial result whose book line is not its verdict is refused")
            # the result file is where to look, not what to believe: one changed by hand to say more is not taken at its word
            said_more = {**t_res, "verdict": "passed", "fresh_verdict": "lead", "of_record": True, "not_of_record": []}
            exp_more = lex.export_lora_adapter(e_trial, target_mod, out_path=tmp / "owner_exports" / "said_more.gguf",
                                               trial_result=said_more, registration=v_ok)
            m_more = el.read_lora(Path(exp_more["gguf_path"]))[1]
            check(m_more["theodolite.levelling.trial_verdict"] == t_res["verdict"] == v_note["verdict"]
                  and m_more["theodolite.levelling.trial_kind"] == "a dry run"
                  and (t_res["verdict"] != "passed" or t_res["of_record"] is False),
                  "6: a result file changed by hand to say 'passed' and 'of record' changes nothing the adapter says: the "
                  "verdict and the kind are the book's")
            no_book = {**t_res, "book": {**t_res["book"], "path": str(tmp / "no_such_book.jsonl")}}
            cut_book = tmp / "cut_book.jsonl"
            cut_book.write_bytes(b"".join(cal_book.read_bytes().splitlines(keepends=True)[:t_res["book"]["verdict_seq"]]))
            torn_book = tmp / "torn_book.jsonl"
            torn_book.write_bytes(cal_book.read_bytes().replace(b'"verdict":"', b'"verdict":"x', 1))
            check(refuses(lambda: lex.export_lora_adapter(e_trial, target_mod, out_path=tmp / "owner_exports" / "nb.gguf",
                                                          trial_result=no_book), lex.ExportRefused, "is not at hand")
                  and refuses(lambda: lex.export_lora_adapter(e_trial, target_mod, out_path=tmp / "owner_exports" / "cb.gguf",
                                                              trial_result=t_res, book_path=cut_book), lex.ExportRefused, "no ended trial")
                  and refuses(lambda: lex.export_lora_adapter(e_trial, target_mod, out_path=tmp / "owner_exports" / "tb.gguf",
                                                              trial_result=t_res, book_path=torn_book), lex.ExportRefused, "does not verify")
                  and refuses(lambda: lex.export_lora_adapter(e_trial, target_mod, out_path=tmp / "owner_exports" / "or.gguf",
                                                              trial_result=t_res, registration=v_car), lex.ExportRefused,
                              "goes with its own registration"),
                  "6: with its book not at hand, cut short of its verdict or not whole, or with another trial's registration, "
                  "no verdict is written")
            exp_dose = lex.export_lora_adapter(e_trial, target_mod, out_path=tmp / "owner_exports" / "other_dose.gguf", dose=0.5,
                                               registration=v_ok)
            check(el.read_lora(Path(exp_dose["gguf_path"]))[1]["theodolite.levelling.implant_flagged"] == "not checked",
                  "6: the implant label a registration recorded is of the registered dose: at another dose the file says 'not checked'")
            far_term = SimpleNamespace(kind="cols", linear="layers.2.mlp.down_proj", op=np.zeros(1, dtype=np.uint8),
                                       factor=np.array([1.0 + we.MAX_REL_CHANGE / 2.0], dtype=np.float32))
            at_cap = SimpleNamespace(kind="cols", linear="layers.2.mlp.down_proj", op=np.zeros(1, dtype=np.uint8),
                                     factor=np.array([17.0], dtype=np.float32))
            past_cap = SimpleNamespace(kind="cols", linear="layers.2.mlp.down_proj", op=np.zeros(1, dtype=np.uint8),
                                       factor=np.array([np.nextafter(np.float32(17.0), np.float32(18.0))], dtype=np.float32))
            rounds_to_cap = SimpleNamespace(kind="cols", linear="layers.2.mlp.down_proj", op=np.zeros(1, dtype=np.uint8),
                                            factor=np.array([np.nextafter(np.float32(-63.0), np.float32(-64.0))],
                                                            dtype=np.float32))
            check(lex.dose_caps(e_trial, 1.0) is None and lex.dose_caps(e_trial, -we.MAX_DOSE) is None
                  and lex.dose_caps(e_trial, 1.0, hP.dtype) is None
                  and "within +/-4" in str(lex.dose_caps(e_trial, 50.0)) and "finite number" in str(lex.dose_caps(e_trial, float("nan")))
                  and "finite number" in str(lex.dose_caps(e_trial, True))
                  and "times its own length" in str(lex.dose_caps(SimpleNamespace(terms=(far_term,)), 3.0))
                  and lex.dose_caps(SimpleNamespace(terms=(far_term,)), 1.0) is None
                  and lex.dose_caps(SimpleNamespace(terms=(far_term,)), 2.0) is None  # 2 x 32 is the cap, not past it
                  and "finite number" in str(lex.dose_caps(e_trial, 10 ** 400))
                  and "too long to print" in str(lex.dose_caps(e_trial, 10 ** 5000))
                  # at the cap to the last digit, as the kernel works it (|f - 1| in float32, times the dose)
                  and lex.dose_caps(SimpleNamespace(terms=(at_cap,)), 4.0) is None
                  and "times its own length" in str(lex.dose_caps(SimpleNamespace(terms=(past_cap,)), 4.0))
                  and 4.0 * float(np.abs(past_cap.factor.astype(np.float32) - np.float32(1.0)).max()) > we.MAX_REL_CHANGE
                  and (lex.dose_caps(SimpleNamespace(terms=(rounds_to_cap,)), 1.0) is None)
                      == (float(np.abs(rounds_to_cap.factor.astype(np.float32) - np.float32(1.0)).max()) <= we.MAX_REL_CHANGE)
                  and refuses(lambda: lex.export_lora_adapter(e_trial, target_mod, out_path=tmp / "owner_exports" / "dose_50.gguf",
                                                              dose=50.0), lex.ExportRefused, "not exported at this dose")
                  and not (tmp / "owner_exports" / "dose_50.gguf").exists(),
                  f"6: an adapter is not written for a dose the kernel would not read the edit at ({lex.dose_caps(e_trial, 50.0)})")
            exp_imp = lex.export_lora_adapter(e_imp, target_mod, out_path=tmp / "owner_exports" / "imp.gguf",
                                              lm_for_implant=hP.lm, W_U_for_implant=hP.W_U)
            check(el.read_lora(Path(exp_imp["gguf_path"]))[1]["theodolite.levelling.implant_flagged"] == "true",
                  "6: an edit of the implant's shape is labelled so in the file")

            # off the model: an edit is rebuilt as the kernel hashed it, or not at all
            check(lex.edit_from_registration(v_ok["edit_manifest"]).id == e_trial.id
                  and lex.edit_from_registration(prov_reb).id == e_reb.id
                  and lex.edit_from_saved(saved_car).id == e_car.id
                  and lex.edit_from_registration(v_car["edit_manifest"], payload_dir=saved_car).id == e_car.id,
                  "6: a registered recipe, a saved edit and a registered carried edit are rebuilt off the model to their ids")
            tampered_prov = json.loads(json.dumps(prov_reb))
            tampered_prov["rebuilt_recipe"]["terms"][0]["silence"] = [3, 8]
            saved_twin = tmp / "saved_twin"
            shutil.copytree(saved_car, saved_twin)
            from safetensors.numpy import load_file, save_file

            pl = load_file(str(saved_twin / "payload.safetensors"))
            save_file({k: v * 10 for k, v in pl.items()}, str(saved_twin / "payload.safetensors"))
            check(refuses(lambda: lex.edit_from_registration(tampered_prov), lex.ExportRefused, "does not rebuild")
                  and refuses(lambda: lex.edit_from_saved(saved_twin), lex.ExportRefused, "does not rebuild")
                  and refuses(lambda: lex.edit_from_registration(v_car["edit_manifest"], payload_dir=saved_twin), lex.ExportRefused),
                  "6: a recipe or a payload changed since the kernel hashed it is refused off the model")
            # off the model an id shows the terms are its own, and no more: the caps that need no weights, and a
            # reading of the edit in the book, are asked as well
            off_trial, off_never = lex.edit_from_registration(v_ok["edit_manifest"]), lex.edit_from_registration(prov_reb)
            ckpt_target = lex.TargetBase(weights_dir=wr.export_stand_in_safetensors(hP.lm, tmp / "ckpt_off", model_id=hP.model_id))
            exp_off = lex.export_lora_adapter(off_trial, ckpt_target, out_path=tmp / "owner_exports" / "off_ok.gguf", book_path=cal_book)
            gate_said = el.read_lora(Path(exp_off["gguf_path"]))[1]["theodolite.levelling.gate"]
            seen_at = lex.gate_evidence(e_trial.id, cal_book)
            check(off_trial.report.get("made") == lex.OFF_THE_MODEL and seen_at is not None
                  and gate_said.startswith("rebuilt off the model") and f"line {seen_at['seq']} of {cal_book.name}" in gate_said
                  and lex.gate_evidence(e_reb.id, cal_book) is None
                  and refuses(lambda: lex.export_lora_adapter(off_never, ckpt_target, out_path=tmp / "owner_exports" / "off_never.gguf",
                                                              book_path=cal_book), lex.ExportRefused, "holds no reading of it")
                  and refuses(lambda: lex.export_lora_adapter(off_trial, ckpt_target, out_path=tmp / "owner_exports" / "off_nobook.gguf"),
                              lex.ExportRefused, "holds no reading of it"),
                  "6: an edit rebuilt off the model is exported only when a level book holds a reading of it, and the file says "
                  f"which line ({gate_said[:90]})")
            big_f = we.Term(e_trial.terms[0].linear, "cols", 2, "down_proj", idx=we._ro([3], np.int64), op=we._ro([0], np.uint8),
                            factor=we._ro([1000.0], np.float32))
            many = [we.Term(we.linear_name(L, w), "rows", L, w, idx=we._ro([1], np.int64), op=we._ro([0], np.uint8),
                            factor=we._ro([0.5], np.float32)) for L in range(6) for w in ("gate_proj", "up_proj")] \
                + [we.Term(we.linear_name(L, "down_proj"), "cols", L, "down_proj", idx=we._ro([1], np.int64),
                           op=we._ro([0], np.uint8), factor=we._ro([0.5], np.float32)) for L in range(5)]

            def by_hand(terms: Any) -> we.Edit:
                ordered = sorted(terms, key=lambda t: (t.linear, t.kind))
                return lex._kept_to_id(list(terms), dict(e_trial.base), we._edit_id(dict(e_trial.base), ordered), "an edit typed by hand")

            by_hand_edit = by_hand

            far_f = we.Term(e_trial.terms[0].linear, "cols", 2, "down_proj", idx=we._ro([3], np.int64), op=we._ro([0], np.uint8),
                            factor=we._ro([-64.0], np.float32))
            low40 = [we.Term(we.linear_name(4, "down_proj"), "lowrank", 4, "down_proj",
                             A=we._ro(np.zeros((40, N), np.float32), np.float32), B=we._ro(np.zeros((D, 40), np.float32), np.float32))
                     for _ in range(2)]
            typed_book = tmp / "typed_gate_book.jsonl"
            typed_book.write_text(json.dumps({"v": 1, "seq": 0, "at": "2026-11-20T00:00:00Z", "kind": "paired", "prev": "not a hash",
                                              "body": {"status": "ok", "name": "typed", "edit": {"id": e_reb.id}},
                                              "hash": "not a hash"}) + "\n")
            check("65 times its own length" in str(we.static_caps(by_hand_edit([far_f])))
                  and "rank at most 64" in str(we.static_caps(by_hand_edit(low40)))
                  and lb.verify(typed_book)["ok"] is False
                  and refuses(lambda: lex.gate_evidence(e_reb.id, typed_book), lex.ExportRefused, "does not verify")
                  and refuses(lambda: lex.export_lora_adapter(off_never, ckpt_target, book_path=typed_book,
                                                              out_path=tmp / "owner_exports" / "typed_gate.gguf"),
                              lex.ExportRefused, "does not verify"),
                  "6: off the model a scaling the gate would refuse for its size, and low-rank terms that join past the "
                  "cap on rank, are refused; and a reading is not taken as the kernel's from a book that does not verify")
            check(we.static_caps(e_trial) is None and we.static_caps(e_car) is None and we.static_caps(e_lr) is None
                  and "at most 64" in str(we.static_caps(by_hand([big_f])))
                  and len(many) == 17 and "at most 16 terms" in str(we.static_caps(by_hand(many)))
                  and refuses(lambda: lex.export_lora_adapter(by_hand([big_f]), ckpt_target, book_path=cal_book,
                                                              out_path=tmp / "owner_exports" / "big_f.gguf"),
                              lex.ExportRefused, "would not pass the kernel's gate"),
                  "6: an edit typed by hand with an id that is its terms' own is still asked the kernel's caps that need no "
                  f"weights ({we.static_caps(by_hand([big_f]))})")

            ckpt = wr.export_stand_in_safetensors(hP.lm, tmp / "ckpt", model_id=hP.model_id)
            cli_gguf = tmp / "owner_exports" / "cli_export.gguf"
            rc_lora = lex_cli.main(["lora", "--trial", str(prereg_dir), "--weights-dir", str(ckpt), "-o", str(cli_gguf),
                                    "--trial-result", str(trial_out / "trial_result.json")])
            m_cli = el.read_lora(cli_gguf)[1] if cli_gguf.is_file() else {}
            check(rc_lora == 0 and m_cli.get("theodolite.levelling.edit_id") == e_trial.id
                  and str(m_cli.get("theodolite.levelling.compiled_against_is_edit_base")).startswith("its touched linears are, by their pins")
                  and m_cli.get("theodolite.levelling.implant_checked_at") == "the trial's registration"
                  and m_cli.get("theodolite.levelling.trial_kind") == "a dry run"
                  and str(m_cli.get("theodolite.levelling.trial_judged_again")).startswith("yes")
                  and str(m_cli.get("theodolite.levelling.gate")).startswith("rebuilt off the model"),
                  "6: the command line exports a registration off the model with its trial's verdict read from the book the "
                  "result names, and says how far the checkpoint was shown to be the edit's base")
            check(lex_cli.main(["lora", "--saved", str(saved_car), "--weights-dir", str(ckpt),
                                "-o", str(tmp / "owner_exports" / "cli_never_read.gguf")]) == 2
                  and not (tmp / "owner_exports" / "cli_never_read.gguf").exists(),
                  "6: the command line does not export off the model a saved edit that no book shows the kernel has read")
            check(lex_cli.main(["verify", str(cli_gguf), "--trial", str(prereg_dir), "--weights-dir", str(ckpt)]) == 0
                  and lex_cli.main(["verify", str(cli_gguf), "--trial", str(prereg_dir), "--gguf", str(synth_gguf)]) == 1
                  and lex_cli.main(["show", str(cli_gguf)]) == 0,
                  "6: the command line's verify passes on the base the file was compiled against, and fails on another")
            (tmp / "twice.json").write_text(json.dumps({"terms": [{"layer": 2, "silence": [3, 3]}]}))
            check(lex_cli.main(["lora", "--edit", str(tmp / "twice.json"), "--weights-dir", str(ckpt),
                                "-o", str(tmp / "owner_exports" / "bare.gguf")]) == 2
                  and not (tmp / "owner_exports" / "bare.gguf").exists(),
                  "6: a bare recipe is not exported off the model: nothing there would gate it")
            from_default_was = wr.WeightReader.from_default
            try:
                wr.WeightReader.from_default = classmethod(lambda cls: wr.WeightReader(ckpt))
                default_found = lex.TargetBase.default_checkpoint()

                def not_cached(cls: Any) -> Any:
                    raise wr.WeightReadError("no such checkpoint in the cache")

                wr.WeightReader.from_default = classmethod(not_cached)
                default_missing = refuses(lambda: lex.TargetBase.default_checkpoint(), lex.ExportRefused, "--gguf FILE or --weights-dir")
            finally:
                wr.WeightReader.from_default = from_default_was
            check(default_found.kind == "checkpoint" and default_found.is_base_of(e_trial) is True and default_missing,
                  "6: with no base named, the cached checkpoint is the base when it is there, and its absence is refused in "
                  "words that say what to give")

            mcp_tool_names = list(lmcp.TOOL_SPECS.keys())
            route_paths = [getattr(r, "path", "") for r in lroutes.router.routes]
            check(all("export" not in n and "trial" not in n for n in mcp_tool_names)
                  and all("export" not in p and "trial" not in p for p in route_paths),
                  f"6: zero export/trial tools exposed on MCP ({mcp_tool_names}) or HTTP ({route_paths})")
            surfaces = ["backend/level_mcp.py", "backend/level_session.py", "backend/level_routes.py",
                        "backend/scientist_tools.py", "backend/scientist_mcp.py", "backend/server.py"]
            check(all(not re.search(r"level_(export|trial|rerun)", (ROOT_DIR / s).read_text(encoding="utf-8"))
                      for s in surfaces if (ROOT_DIR / s).is_file()),
                  "6: no agent or page surface names the trial, the export or the re-run")

            # ------------------------------------------------------------------ 7. a volunteer's re-run and its intake
            section("7. The re-run: the kit, the home items, and an intake that judges the returned book")
            check(refuses(lambda: lr.make_rerun_kit(prereg_car, tmp / "kit_carried_fail", t_res), lr.RerunRefused, "rebuildable"),
                  "7: make_rerun_kit refuses carried-payload edits (rebuildable recipes only)")
            check(refuses(lambda: lr.make_rerun_kit(prereg_dir, tmp / "kit_no_result", {}), lr.RerunRefused, "not this registration")
                  and refuses(lambda: lr.make_rerun_kit(prereg_dir, tmp / "kit_void", {**t_res, "verdict": "void"}), lr.RerunRefused, "void")
                  and refuses(lambda: lr.make_rerun_kit(again, tmp / "kit_other", t_res), lr.RerunRefused, "not this registration"),
                  "7: a kit is made from a registration and the result of its own home trial, which ended")
            kit_dir = tmp / "rerun_kit"
            kit_info = lr.make_rerun_kit(prereg_dir, kit_dir, t_res)
            kv = lr.verify_rerun_kit(kit_dir)
            check(kv["ok"] and kv["trial_sha256"] == reg["trial_sha256"] and kv["kit_sha256"] == kit_info["kit_sha256"]
                  and kv["kit"]["seed_hex"] == t_res["seed_hex"]
                  and sorted(p.name for p in kit_dir.iterdir()) == sorted(lt.REG_FILES + lt.KIT_EXTRA_FILES + ("SHA256SUMS",)),
                  "7: the kit is the registration's files, the home sums, and the seed of the home draw")
            kit_twin, kit_rules = tmp / "kit_twin", tmp / "kit_rules"
            shutil.copytree(kit_dir, kit_twin)
            shutil.copytree(kit_dir, kit_rules)
            # a setting the files do not say of one another: only the home registration's own sums can tell
            (kit_twin / "trial.json").write_text((kit_twin / "trial.json").read_text().replace('"n_neutral": 2', '"n_neutral": 3'))
            lt._write_sha256sums(kit_twin)
            (kit_rules / "RULES.md").write_text((kit_rules / "RULES.md").read_text() + "\nedited\n")
            lt._write_sha256sums(kit_rules)
            check('"n_neutral": 3' in (kit_twin / "trial.json").read_text()
                  and refuses(lambda: lr.verify_rerun_kit(kit_twin), lr.RerunRefused, "home registration")
                  and refuses(lambda: lr.verify_rerun_kit(kit_rules), lr.RerunRefused, "RULES.md is not the rules"),
                  "7: a kit whose registration files are not the home registration's is refused, its own sums rewritten or not")

            vol_tar = tmp / "vol_alice.tar"
            vol_res = lr.run_volunteer_rerun(hP, kit_dir, vol_tar, volunteer_name="alice", work_dir=tmp / "vol_work")
            with tarfile.open(vol_tar, "r:") as tf:
                members = sorted(m.name for m in tf.getmembers())
            vol_book = tmp / "vol_work" / "volunteer_book.jsonl"
            vol_notes = [e["body"] for e in lb.entries(vol_book) if e["kind"] == "note"]
            check(members == sorted(lr.PACKED_FILES) and vol_res["verdict"] == t_res["verdict"]
                  and vol_notes[0]["rerun_of"] == reg["trial_sha256"] and vol_notes[-1]["note_type"] == lt.NOTE_RERUN
                  and vol_notes[0]["of_record"] is False
                  and sorted(d["name"] for d in vol_notes[-1]["drawn"]["target"]) == sorted(d["name"] for d in v_note["drawn"]["target"])
                  and sorted(d["item_id"] for d in vol_notes[-1]["drawn"]["target"]) == sorted(d["item_id"] for d in v_note["drawn"]["target"]),
                  "7: the volunteer's run reads the home trial's own items, into a book of its own, as a re-run and never of record")
            vol_sheet = (tmp / "vol_work" / "trial_out" / "TRIAL_SHEET.md").read_text()
            SHEETS.append(vol_sheet)
            check(vol_sheet.startswith("=== RE-RUN OF A TRIAL (a volunteer's; not of record)"),
                  "7: the re-run's sheet says it is a re-run")

            # the checkout this check runs in is whatever it is (changed while the code is worked on, clean once it is
            # committed), so the bundle as it came back is taken with both leaves, and what each leave is for is shown
            # below on books written again with a checkout of the check's choosing
            stage_ok = tmp / "intake_ok"
            iv_ok = lr.intake_rerun_bundle(vol_tar, prereg_dir, cal_book, stage_ok, allow_dirty=True, allow_other_runner=True)
            check(iv_ok["outcome"] == "accepted" and iv_ok["match_class"] == "same_figures"
                  and (stage_ok / "intake_verdict.json").is_file()
                  and iv_ok["class_diffs"]["target:small"]["items"] == 4 and iv_ok["class_diffs"]["reworded:large"]["items"] == 8
                  and iv_ok["class_diffs"]["target:small:controls"]["items"] == 78
                  and iv_ok["class_diffs"]["reworded:large:controls"]["items"] == 19
                  and iv_ok["class_diffs"]["target:large:folded"]["items"] == 4 and iv_ok["class_diffs"]["batteries"]["items"] >= 4
                  and all(v["largest_difference"] == 0.0 and v["missing"] == 0 for v in iv_ok["class_diffs"].values())
                  and iv_ok["figures_compared"] + iv_ok["figures_neither_trial_has"] == len(rj["figures"])
                  and iv_ok["figures_compared"] == sum(1 for v in rj["figures"].values() if v is not None)
                  and all(rj["figures"][k] is not None for k in rj["figures"] if ":control:" in k)
                  and iv_ok["control_edits_set_aside_differently"] == {}
                  and iv_ok["judged_from"].startswith("the returned book") and len(iv_ok["on_the_volunteers_word"]) == 3
                  and any("copied into a new book" in w for w in iv_ok["on_the_volunteers_word"]),
                  f"7: the same card re-running its own kit is accepted with the same figures, every one of "
                  f"{iv_ok.get('figures_compared')} ({iv_ok['outcome']}, {iv_ok['match_class']}; {iv_ok['reject_reasons'][:1]})")

            ret_ok = {"v": 1, "volunteer": "nobody", "trial_sha256": reg["trial_sha256"], "verdict": t_res["verdict"],
                      "fresh_verdict": t_res["fresh_verdict"]}

            def intake_of(tag: str, folder: Path, *, dirty: bool = True, other_runner: bool = True) -> Dict[str, Any]:
                _pack(folder, tmp / f"{tag}.tar")
                return lr.intake_rerun_bundle(tmp / f"{tag}.tar", prereg_dir, cal_book, tmp / f"stage_{tag}",
                                              allow_dirty=dirty, allow_other_runner=other_runner)

            def written_again(tag: str, change: Callable[[Dict[str, Any], Dict[str, Any]], None]) -> Path:
                """The volunteer's book written again line by line, `change(entry, body)` altering what it will, as a
                bundle whose summary states the home verdict. A book is a chain with no secret in it: anyone can."""
                dst = tmp / tag / "volunteer_book.jsonl"
                dst.parent.mkdir()
                for ent in lb.entries(vol_book):
                    body = json.loads(json.dumps(ent["body"]))
                    change(ent, body)
                    lb.append(ent["kind"], body, path=dst)
                _bundle(dst.parent, dst, ret_ok)
                return dst.parent

            def checkout_says(**over: Any) -> Callable[[Dict[str, Any], Dict[str, Any]], None]:
                def change(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                    if body.get("note_type") == "trial_registration":
                        body["checkout"] = {**body["checkout"], "dirty": False, "changed": 0, "tracked_changed": 0, "hidden": 0,
                                            "unlisted_code": 0, "sources_match": True, "sources_moved": [], **over}
                return change

            def failed(iv: Dict[str, Any], name: str) -> bool:
                return any(c["name"] == name and not c["ok"] for c in iv["checks"])

            # what each leave is for: a tracked file changed, and a runner or reader that is not the registered one
            co_clean = written_again("co_clean", checkout_says())
            co_untracked = written_again("co_untracked", checkout_says(dirty=True, changed=3))
            co_dirty = written_again("co_dirty", checkout_says(dirty=True, changed=2, tracked_changed=2))
            co_hidden = written_again("co_hidden", checkout_says(hidden=1))
            co_runner = written_again("co_runner", checkout_says(sources_match=False, sources_moved=["backend/levelling.py"]))
            iv_clean = intake_of("co_clean", co_clean, dirty=False, other_runner=False)
            iv_untracked = intake_of("co_untracked", co_untracked, dirty=False, other_runner=False)
            check(iv_clean["outcome"] == "accepted" and iv_clean["with_leave_for"] == []
                  and iv_untracked["outcome"] == "accepted" and iv_untracked["with_leave_for"] == [],
                  f"7: a re-run from a checkout with no tracked file changed is accepted with no leave given, whatever files "
                  f"git does not know lie in it ({iv_clean['reject_reasons'][:1]}; {iv_untracked['reject_reasons'][:1]})")
            iv_dirty = intake_of("co_dirty", co_dirty, dirty=False, other_runner=True)
            iv_dirty_ok = intake_of("co_dirty_leave", co_dirty, dirty=True, other_runner=False)
            iv_hidden = intake_of("co_hidden", co_hidden, dirty=False, other_runner=True)
            check(iv_dirty["outcome"] == "rejected" and failed(iv_dirty, "no_tracked_file_changed")
                  and not failed(iv_dirty, "runner_and_reader_as_registered")
                  and iv_hidden["outcome"] == "rejected" and failed(iv_hidden, "no_tracked_file_changed")
                  and iv_dirty_ok["outcome"] == "accepted" and len(iv_dirty_ok["with_leave_for"]) == 1
                  and "allow_dirty" in iv_dirty_ok["with_leave_for"][0],
                  "7: a re-run whose checkout had a tracked file changed, or a file git was told to overlook, is rejected "
                  "unless that leave is given, and the verdict then says it was")
            # code no commit holds where the volunteer's runner imports from: its own check, its own count shown, and
            # a count that could not be asked is not one that was found to be nought
            co_code = written_again("co_code", checkout_says(unlisted_code=1))
            co_code_none = written_again("co_code_none", checkout_says(unlisted_code=None))
            iv_bools = intake_of("co_bools", written_again("co_bools", checkout_says(
                tracked_changed=False, hidden=False, unlisted_code=False)), dirty=False, other_runner=False)
            iv_floats = intake_of("co_floats", written_again("co_floats", checkout_says(
                tracked_changed=0.0, hidden=0.0, unlisted_code=0.0)), dirty=False, other_runner=False)
            check(all(iv["outcome"] == "rejected" and failed(iv, "no_tracked_file_changed")
                      and failed(iv, "no_code_outside_the_commit") for iv in (iv_bools, iv_floats)),
                  "7: a count of nought is a whole number: a checkout that says False or 0.0 where a count belongs has "
                  "not said nought")
            iv_code = intake_of("co_code", co_code, dirty=False, other_runner=False)
            iv_code_none = intake_of("co_code_none", co_code_none, dirty=False, other_runner=False)
            iv_code_ok = intake_of("co_code_leave", co_code, dirty=True, other_runner=False)
            code_said = next(c for c in iv_code["checks"] if c["name"] == "no_code_outside_the_commit")
            check(iv_code["outcome"] == "rejected" and failed(iv_code, "no_code_outside_the_commit")
                  and not failed(iv_code, "no_tracked_file_changed") and code_said["detail"]["code_no_commit_holds"] == 1
                  and iv_code_none["outcome"] == "rejected" and failed(iv_code_none, "no_code_outside_the_commit")
                  and iv_code_ok["outcome"] == "accepted" and len(iv_code_ok["with_leave_for"]) == 1
                  and "no commit holds" in iv_code_ok["with_leave_for"][0],
                  f"7: a re-run whose checkout had code no commit holds where its runner imports from, or could not say, is "
                  f"rejected by a check that shows that count ({code_said['detail']})")
            iv_runner = intake_of("co_runner", co_runner, dirty=True, other_runner=False)
            iv_runner_ok = intake_of("co_runner_leave", co_runner, dirty=False, other_runner=True)
            check(iv_runner["outcome"] == "rejected" and failed(iv_runner, "runner_and_reader_as_registered")
                  and not failed(iv_runner, "no_tracked_file_changed")
                  and iv_runner_ok["outcome"] == "accepted" and "allow_other_runner" in iv_runner_ok["with_leave_for"][0],
                  "7: a re-run by another runner or reader is rejected unless that leave is given: the leave for a changed "
                  "checkout does not cover it")

            typed = tmp / "typed"
            typed.mkdir()
            lb.append("note", {"note_type": "hello", "text": "no reading was taken"}, path=typed / "volunteer_book.jsonl")
            _bundle(typed, typed / "volunteer_book.jsonl", ret_ok)
            iv_typed = intake_of("typed", typed)
            check(iv_typed["outcome"] == "rejected" and any("re-run of" in r for r in iv_typed["reject_reasons"]),
                  "7: a bundle typed by hand, with a book that holds no re-run, is rejected whatever its summary says")
            handed = tmp / "handed_back"
            _bundle(handed, cal_book, ret_ok)
            check(intake_of("handed_back", handed)["outcome"] == "rejected",
                  "7: the home book handed back as a volunteer's is rejected: it holds no re-run")
            other_word = tmp / "other_word"
            _bundle(other_word, vol_book, {**ret_ok, "verdict": "passed" if t_res["verdict"] == "failed" else "failed"})
            iv_word = intake_of("other_word", other_word)
            check(iv_word["outcome"] == "rejected" and any("bundle_states_what_its_book_gives" in r for r in iv_word["reject_reasons"]),
                  "7: a summary that states another verdict than its book gives is rejected")

            # another card's figures: the volunteer's book written again with every fresh effect moved by half a unit
            moved_book = tmp / "moved" / "volunteer_book.jsonl"
            moved_book.parent.mkdir()
            for ent in lb.entries(vol_book):
                body = json.loads(json.dumps(ent["body"]))
                if ent["kind"] == "paired" and str(body.get("name", "")).endswith("_matched"):
                    for it in body["items"]:
                        for cls in ("small", "large"):
                            for arm in it["classes"][cls]["arms"]:
                                if str(arm.get("key", "")).startswith("edit:1.0"):
                                    arm["metrics"]["odds"]["mean"] += 0.5
                lb.append(ent["kind"], body, path=moved_book)
            _bundle(moved_book.parent, moved_book, ret_ok)
            iv_moved = intake_of("moved", moved_book.parent)
            check(iv_moved["outcome"] == "disagreed" and any("items_agree_target" in r for r in iv_moved["disagree_reasons"])
                  and iv_moved["class_diffs"]["target:small"]["outside_tolerance"] == 4,
                  f"7: figures that differ from the home's by more than the tolerance are a disagreement ({iv_moved['outcome']}: "
                  f"{(iv_moved['disagree_reasons'] or iv_moved['reject_reasons'])[:1]})")

            # more than the items: the control edits' means, the plan, which item is which frame and half, the base
            def named(end: str, ent: Dict[str, Any], body: Dict[str, Any]) -> bool:
                return ent["kind"] == "paired" and str(body.get("name", "")).endswith(end)

            def controls_moved(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                if named("_matched", ent, body):
                    for it in body["items"]:
                        for cls in ("small", "large"):
                            for arm in it["classes"][cls]["arms"]:
                                if str(arm.get("key", "")).startswith("control:"):
                                    arm["metrics"]["odds"]["mean"] += 0.5

            def other_plan(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                if named("_same_site", ent, body):
                    body["plan"]["null_e"] = [0.25, -0.25]

            def halves_swapped(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                if body.get("note_type") == lt.NOTE_RERUN:
                    for row in body["drawn"]["target"]:
                        row["half"] = 1 - row["half"]

            def other_base(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                if body.get("note_type") == "trial_registration":
                    body["base_checksum_before"] = "0" * 64

            iv_ctl = intake_of("controls_moved", written_again("controls_moved", controls_moved))
            # every matched control edit's mean is set beside the home's as read, whether or not the judgement then
            # set it aside (39 of the 78 in this row are the same-site ones, which were not moved)
            check(iv_ctl["outcome"] != "accepted"
                  and iv_ctl["class_diffs"]["target:small:controls"]["outside_tolerance"] == 39
                  and iv_ctl["class_diffs"]["target:small:controls"]["missing"] == 0
                  and iv_ctl["class_diffs"]["target:small"]["outside_tolerance"] == 0
                  and failed(iv_ctl, "figures_agree_target_small_controls"),
                  f"7: control edits that read otherwise than at home are seen, with every item's own effect the same "
                  f"({iv_ctl['outcome']}: {(iv_ctl['disagree_reasons'] or iv_ctl['reject_reasons'])[:1]})")
            def other_controls(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                if named("_matched", ent, body):
                    body["controls"]["ids"][0] = "0" * 64

            iv_ids = intake_of("other_controls", written_again("other_controls", other_controls))
            check(iv_ids["outcome"] == "disagreed" and failed(iv_ids, "control_edits_of_matched_drawn_as_at_home")
                  and not failed(iv_ids, "reading_matched_is_the_home_reading"),
                  f"7: a card that drew other control edits from the same seed is a disagreement the intake names "
                  f"({iv_ids['outcome']}: {iv_ids['disagree_reasons'][:1]})")
            # a control edit at the bound of the matching tolerance: set aside on one card and not on the other. Its
            # mean as read is the home's, so no figure is "missing"; the intake says which trials set aside what.
            aside_home = [rj["judged"]["inputs"]["classes"][c]["controls_aside"]["other_sites_matched"] for c in ("small", "large")]
            c_in = next((c for c in range(39) if not aside_home[0][c] and not aside_home[1][c]), None)
            c_out = next((c for c in range(39) if aside_home[0][c] and aside_home[1][c]), None)
            c_flip, flip_to = (c_in, 1e-9) if c_in is not None else (c_out, 10.0)  # one that counted is made quiet, else one set aside loud

            def one_control_flipped(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                if named("_matched", ent, body):
                    for it in body["items"]:
                        for cls in ("small", "large"):
                            for arm in it["classes"][cls]["arms"]:
                                if arm.get("key") == f"control:{c_flip}":
                                    for key in ("delivered", "delivered_end", "delivered_prompt"):
                                        arm[key] = flip_to

            iv_bound = intake_of("ctl_at_bound", written_again("ctl_at_bound", one_control_flipped))
            check(c_flip is not None and iv_bound["class_diffs"]["target:small:controls"]["missing"] == 0
                  and iv_bound["class_diffs"]["target:small:controls"]["largest_difference"] == 0.0
                  and iv_bound["class_diffs"]["target:small:controls"]["items"] == 78
                  and iv_bound["control_edits_set_aside_differently"] == {"target:small:other_sites_matched": 1,
                                                                           "target:large:other_sites_matched": 1}
                  and iv_bound["class_diffs"]["target:small:delivered"]["outside_tolerance"] == 3
                  and iv_bound["class_diffs"]["target:small:delivered"]["missing"] == 0
                  and iv_bound["outcome"] == "disagreed" and failed(iv_bound, "figures_agree_target_small_delivered")
                  and not failed(iv_bound, "figures_agree_target_small_controls"),
                  f"7: a control edit that counted on one card and was set aside on the other is no figure gone missing: "
                  f"its mean as read is the home's, what it delivered is seen to differ, and the intake says the two "
                  f"trials set aside other control edits ({iv_bound['outcome']}, {iv_bound['control_edits_set_aside_differently']})")

            # what the control edits delivered, and how many separate draws they were counted as, are figures too
            def thrice_as_loud(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                if named("_matched", ent, body):
                    for it in body["items"]:
                        for cls in ("small", "large"):
                            for arm in it["classes"][cls]["arms"]:
                                if str(arm.get("key", "")).startswith("control:"):
                                    for key in ("delivered", "delivered_end", "delivered_prompt"):
                                        arm[key] = 3.0 * arm[key]

            eff_home = int(rj["figures"]["target:small:draws:other_sites_matched"])

            def fewer_draws(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                if named("_matched", ent, body):
                    body["controls"]["coverage"]["disjoint_sets"] = 1 if eff_home > 1 else 0

            iv_loud = intake_of("thrice_as_loud", written_again("thrice_as_loud", thrice_as_loud))
            iv_draws = intake_of("fewer_draws", written_again("fewer_draws", fewer_draws))
            check(iv_loud["outcome"] != "accepted" and failed(iv_loud, "figures_agree_target_small_delivered")
                  and iv_loud["class_diffs"]["target:small:delivered"]["outside_tolerance"] == 39 * 3
                  and iv_loud["class_diffs"]["target:small"]["outside_tolerance"] == 0
                  and iv_draws["outcome"] != "accepted" and failed(iv_draws, "figures_agree_target_small_other")
                  and iv_draws["class_diffs"]["target:small:other"]["outside_tolerance"] == 1
                  and iv_ok["class_diffs"]["target:small:delivered"]["items"] == 2 * 3 * 40
                  and rj["figures"].get("target:small:draws:other_sites_matched") == float(cs_small["effective_controls"]),
                  f"7: a returned book whose control edits delivered three times as much, or had fewer effective draws "
                  f"than the home's ({eff_home}), is not taken for the same figures ({iv_loud['outcome']}, {iv_draws['outcome']})")
            # a value nested deeper than Python will walk, and a number that is no JSON number: a verdict in words
            deep = tmp / "deep_return"
            _bundle(deep, vol_book, ret_ok)
            (deep / "return.json").write_text(json.dumps(ret_ok)[:-1] + ', "says": ' + "[" * 3000 + "]" * 3000 + "}", encoding="utf-8")
            deep_v = tmp / "deep_verdict"
            _bundle(deep_v, vol_book, ret_ok)
            (deep_v / "return.json").write_text(json.dumps({**ret_ok, "verdict": "@@V@@"}).replace('"@@V@@"', "[" * 3000 + "]" * 3000),
                                                encoding="utf-8")
            nan_v = tmp / "nan_verdict"
            _bundle(nan_v, vol_book, ret_ok)
            (nan_v / "return.json").write_text(json.dumps({**ret_ok, "verdict": "@@V@@"}).replace('"@@V@@"', "NaN"), encoding="utf-8")
            for folder_x in (deep, deep_v, nan_v):
                man_x = json.loads((folder_x / "manifest.json").read_text())
                man_x["files"]["return.json"]["sha256"] = hashlib.sha256((folder_x / "return.json").read_bytes()).hexdigest()
                (folder_x / "manifest.json").write_text(json.dumps(man_x), encoding="utf-8")
            try:
                iv_deep, iv_deep_v, iv_nan = intake_of("deep_return", deep), intake_of("deep_verdict", deep_v), intake_of("nan_verdict", nan_v)

                def strict(tag: str) -> Any:
                    def no_constant(name: str) -> Any:
                        raise ValueError(f"{name} is no JSON number")
                    return json.loads((tmp / f"stage_{tag}" / "intake_verdict.json").read_text(), parse_constant=no_constant)

                check(iv_deep["outcome"] == "accepted" and iv_deep_v["outcome"] == "rejected" and iv_nan["outcome"] == "rejected"
                      and any("bundle_states_what_its_book_gives" in r for r in iv_deep_v["reject_reasons"] + iv_nan["reject_reasons"])
                      and strict("deep_return")["outcome"] == "accepted" and strict("deep_verdict")["outcome"] == "rejected"
                      and strict("nan_verdict")["outcome"] == "rejected"
                      and "nested too deep to write" in json.dumps(strict("deep_verdict"))
                      and "not a finite number" in json.dumps(strict("nan_verdict"))
                      and lr._writable(float("inf")) == "inf (not a finite number)" and lr._writable(1.5) == 1.5
                      and lr._s([["x"]], 8) == "(list)" and lr._s("abcdefghij", 4) == "abcd" and lr._s(None, 4) == "",
                      "7: a return that nests a value three thousand deep, or states a verdict that is no JSON number, is "
                      "judged and its verdict written as a file any JSON reader takes")
            except Exception as exc:  # noqa: BLE001
                check(False, f"7: a return nested three thousand deep, or holding NaN, is judged, not an error ({type(exc).__name__}: {exc})")
            walk_was = lr._intake
            lr._intake = lambda *a, **k: (_ for _ in ()).throw(RecursionError("maximum recursion depth exceeded"))
            try:
                iv_rec = lr.intake_rerun_bundle(vol_tar, prereg_dir, cal_book, tmp / "stage_recursion")
            finally:
                lr._intake = walk_was
            check(iv_rec["outcome"] == "rejected" and "nested deeper than can be read" in iv_rec["reject_reasons"][0]
                  and json.loads((tmp / "stage_recursion" / "intake_verdict.json").read_text())["outcome"] == "rejected",
                  "7: and where a value is nested past what Python itself will walk, the intake ends in a rejection that "
                  "is written, not in an error")
            odd_name = tmp / "odd_name"
            _bundle(odd_name, vol_book, {**ret_ok, "volunteer": "Ren\udce9", "says": "\ud800"})
            try:
                iv_name = intake_of("odd_name", odd_name)
                check(iv_name["outcome"] == "accepted" and (tmp / "stage_odd_name" / "intake_verdict.json").is_file()
                      and "\\udce9" in iv_name["volunteer"],
                      "7: a return whose words a file cannot hold (half of a surrogate pair) is judged and written all the same")
            except Exception as exc:  # noqa: BLE001
                check(False, f"7: a return with half a surrogate pair in it is judged, not an error ({type(exc).__name__}: {exc})")
            torn_home = tmp / "torn_home_book.jsonl"
            torn_home.write_bytes(cal_book.read_bytes().replace(b'"note_type":"brief_calibration"', b'"note_type":"brief_calibratioN"', 1))
            check(lb.verify(torn_home)["ok"] is False
                  and refuses(lambda: lr.intake_rerun_bundle(vol_tar, prereg_dir, torn_home, tmp / "stage_torn_home"),
                              lr.RerunRefused, "does not verify"),
                  "7: an intake against a home book that does not verify does not begin")
            iv_plan = intake_of("other_plan", written_again("other_plan", other_plan))
            iv_half = intake_of("halves_swapped", written_again("halves_swapped", halves_swapped))
            iv_base = intake_of("other_base", written_again("other_base", other_base))
            check(iv_plan["outcome"] == "rejected" and failed(iv_plan, "reading_same_site_is_the_home_reading")
                  and iv_half["outcome"] == "rejected" and failed(iv_half, "drawn_items_recorded_as_at_home")
                  and iv_base["outcome"] == "rejected" and failed(iv_base, "base_checksum_is_the_home_base"),
                  "7: a reading taken by another plan, a note that calls other items the two halves, and a base with "
                  "another checksum are each not the home trial's re-run")

            # a book typed by hand ends an intake in words, whatever it holds
            def a_billion_controls(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                if named("_matched", ent, body):
                    body["controls"]["count"] = 10 ** 9

            def odd_shapes(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                if named("_reworded", ent, body):
                    body["summary"], body["items"][0]["classes"] = [1, 2, 3], [7]
                if named("_panel", ent, body):
                    body["base"] = "a string"

            def items_a_string(ent: Dict[str, Any], body: Dict[str, Any]) -> None:
                if named("_neutral", ent, body):
                    body["items"] = "all of them"

            for label, change in (("a billion control edits", a_billion_controls), ("values of other kinds", odd_shapes),
                                  ("items that are a string", items_a_string)):
                tag = "typed_" + re.sub(r"\W+", "_", label)
                try:
                    iv_t = intake_of(tag, written_again(tag, change))
                    check(iv_t["outcome"] == "rejected" and failed(iv_t, "rerun_can_be_judged_from_its_book"),
                          f"7: a returned book that holds {label} is rejected ({iv_t['reject_reasons'][:1]})")
                except Exception as exc:  # noqa: BLE001
                    check(False, f"7: a returned book that holds {label} is rejected, not an error ({type(exc).__name__}: {exc})")
            past_reach = tmp / "past_reach"
            past_reach.mkdir()
            raw_book = vol_book.read_bytes()
            (past_reach / "volunteer_book.jsonl").write_bytes(raw_book.replace(b'"seconds":', b'"a_number":1e999,"seconds":', 1))
            _bundle(past_reach, past_reach / "volunteer_book.jsonl", ret_ok)
            v_past = lb.verify(past_reach / "volunteer_book.jsonl")
            try:
                iv_past = intake_of("past_reach", past_reach)
                check(v_past["ok"] is False and "not finite" in str(v_past["why"]) and iv_past["outcome"] == "rejected"
                      and failed(iv_past, "returned_book_whole"),
                      f"7: a book that holds a number past a float's reach does not verify, and is rejected ({v_past['why']})")
            except Exception as exc:  # noqa: BLE001
                check(False, f"7: a number past a float's reach is a rejection, not an error ({type(exc).__name__}: {exc})")
            (tmp / "lines.txt").write_bytes(b"abc\n" + b"x" * 10 + b"\nfive5")
            long_line = tmp / "long_line"
            _bundle(long_line, vol_book, ret_ok)
            cap_was = lr.MAX_LINE_BYTES
            lr.MAX_LINE_BYTES = 2000
            try:
                iv_long = intake_of("long_line", long_line)
            finally:
                lr.MAX_LINE_BYTES = cap_was
            check(lr._longest_line(tmp / "lines.txt") == 10 and lr._longest_line(vol_book) > 2000
                  and iv_long["outcome"] == "rejected" and failed(iv_long, "returned_book_lines_under_the_cap")
                  and not any(c["name"] == "book_holds_a_rerun_of_this_registration" for c in iv_long["checks"]),
                  "7: a returned book with a line longer than a reading's is rejected before any line of it is parsed")

            # odd JSON is a rejection, not an error
            for label, files in (("a manifest that is a list", {"manifest.json": "[]"}),
                                 ("a manifest whose files are null", {"manifest.json": json.dumps({"files": None})}),
                                 ("a return that is a number", {"return.json": "7"})):
                odd = tmp / ("odd_" + re.sub(r"\W+", "_", label))
                _bundle(odd, vol_book, ret_ok)
                for name, text in files.items():
                    (odd / name).write_text(text)
                try:
                    check(intake_of(odd.name, odd)["outcome"] == "rejected", f"7: {label} is rejected")
                except Exception as exc:  # noqa: BLE001
                    check(False, f"7: {label} is rejected, not an error ({type(exc).__name__}: {exc})")

            def _make_evil_tar(dst: Path, mode: str) -> None:
                with tarfile.open(dst, "w") as tf:
                    if mode == "traversal":
                        ti = tarfile.TarInfo(name="../escape.txt")
                        ti.size = 3
                        tf.addfile(ti, io.BytesIO(b"bad"))
                    elif mode == "symlink":
                        ti = tarfile.TarInfo(name="return.json")
                        ti.type = tarfile.SYMTYPE
                        ti.linkname = "/etc/passwd"
                        tf.addfile(ti)
                    elif mode == "extra":
                        with tarfile.open(vol_tar, "r") as src_tf:
                            for m in src_tf.getmembers():
                                tf.addfile(m, src_tf.extractfile(m))
                        ti = tarfile.TarInfo(name="evil.py")
                        ti.size = 7
                        tf.addfile(ti, io.BytesIO(b"print()"))
                    elif mode == "oversize":
                        with tarfile.open(vol_tar, "r") as src_tf:
                            for m in src_tf.getmembers():
                                if m.name == "return.json":
                                    ti = tarfile.TarInfo(name="return.json")
                                    ti.size = lr.MAX_SMALL_BYTES + 1
                                    tf.addfile(ti, io.BytesIO(b"\0" * ti.size))
                                else:
                                    tf.addfile(m, src_tf.extractfile(m))
                    elif mode == "tamper_sheet":
                        with tarfile.open(vol_tar, "r") as src_tf:
                            for m in src_tf.getmembers():
                                data = src_tf.extractfile(m).read()
                                if m.name == "TRIAL_SHEET.md":
                                    data += b"\ntampered\n"
                                ti = tarfile.TarInfo(name=m.name)
                                ti.size = len(data)
                                tf.addfile(ti, io.BytesIO(data))

            for mode in ("traversal", "symlink", "extra", "oversize"):
                bad_tar = tmp / f"evil_{mode}.tar"
                _make_evil_tar(bad_tar, mode)
                check(refuses(lambda: lr.intake_rerun_bundle(bad_tar, prereg_dir, cal_book, tmp / f"stage_{mode}", allow_dirty=True, allow_other_runner=True),
                              lr.RerunRefused), f"7: the unpacking refuses a bundle with {mode}")
            (tmp / "vol.tar.gz").write_bytes(gzip.compress(vol_tar.read_bytes()))
            check(refuses(lambda: lr.intake_rerun_bundle(tmp / "vol.tar.gz", prereg_dir, cal_book, tmp / "stage_gz", allow_dirty=True, allow_other_runner=True),
                          lr.RerunRefused, "plain tar"),
                  "7: a compressed bundle is refused: nothing is inflated to learn its size")
            tamp_tar = tmp / "evil_tamper.tar"
            _make_evil_tar(tamp_tar, "tamper_sheet")
            iv_tamp = lr.intake_rerun_bundle(tamp_tar, prereg_dir, cal_book, tmp / "stage_tamper", allow_dirty=True, allow_other_runner=True)
            check(iv_tamp["outcome"] == "rejected" and any("TRIAL_SHEET.md" in r for r in iv_tamp["reject_reasons"]),
                  f"7: intake rejects tampered file sha256 ({iv_tamp['reject_reasons'][:1]})")
            check(refuses(lambda: lr.intake_rerun_bundle(vol_tar, prereg_dir, bk_cli, tmp / "stage_wrong_book", allow_dirty=True, allow_other_runner=True),
                          lr.RerunRefused, "home trial"),
                  "7: an intake against a book that does not hold the home trial does not begin")

            kit_cli = tmp / "kit_cli"
            stage_cli = tmp / "stage_cli"
            cli_tar = tmp / "cli_return.tar"
            check(
                lr_cli.main(["pack", str(prereg_dir), "--out", str(kit_cli), "--home-result", str(trial_out / "trial_result.json")]) == 0
                and lr_cli.main(["verify-kit", str(kit_cli)]) == 0
                and lr_cli.main(["run", str(kit_cli), "--out", str(cli_tar), "--volunteer", "bob", "--packed-stand-in"]) == 0
                and lr_cli.main(["intake", str(cli_tar), "--prereg", str(prereg_dir), "--book", str(cal_book),
                                 "--out", str(stage_cli), "--allow-dirty", "--allow-other-runner"]) == 0,
                "7: scripts/levelling_rerun.py pack, verify-kit, run and intake exit 0",
            )

            # ------------------------------------------------------------------ 8. no kept-out word
            section("8. No kept-out word in any Levelling file, sheet, sentence or rules file")
            audit_files = [
                "backend/level_book.py", "backend/weight_edits.py", "backend/levelling.py",
                "backend/weight_reader.py", "backend/level_sandbox.py", "backend/level_session.py",
                "backend/level_mcp.py", "backend/level_briefs.py", "backend/level_claim.py",
                "backend/level_routes.py", "backend/level_trial.py", "backend/level_export.py",
                "backend/level_rerun.py",
                "scripts/levelling.py", "scripts/level_recorded_cards.py",
                "scripts/levelling_trial.py", "scripts/levelling_export.py", "scripts/levelling_rerun.py",
                "frontend/src/screens/vault/compare.ts",
                "frontend/src/screens/vault/compareRecorded.ts",
                "frontend/src/screens/vault/ComparePanel.tsx",
            ]
            for rel in audit_files:
                txt = (ROOT_DIR / rel).read_text(encoding="utf-8")
                hits = [m.group(0) for m in KEPT_OUT_RE.finditer(txt)]
                check(not hits, f"8: {rel} has zero kept-out words (found: {hits})")
            written = ("\n".join(SHEETS) + "\n" + rules_txt + "\n" + rules_txt_t3 + "\n"
                       + json.dumps(iv_ok) + "\n" + json.dumps(exp_own["manifest"]))
            hits = [m.group(0) for m in KEPT_OUT_RE.finditer(written)]
            check(len(SHEETS) >= 5 and not hits,
                  f"8: every sheet, sentence, rules file, intake verdict and manifest written here has zero kept-out words (found: {hits[:5]})")
        finally:
            for env_k, prev in ((we.EDITS_ENV, prev_edits), (lex.EXPORT_ENV, prev_exp), (lb.BOOK_ENV, prev_bk)):
                if prev is None:
                    os.environ.pop(env_k, None)
                else:
                    os.environ[env_k] = prev

    elapsed = time.perf_counter() - t0
    print(f"\nPhase 5 CPU verification complete in {elapsed:.1f} s: {PASSED} passed, {FAILED} failed [ran on CPU stand-ins].")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
