"""High-performance Mikupad-style J-Space Thinking Microscope backend (`backend/pad_routes.py`).

Mounted by `backend/server.py` at `/api/pad/*` under the shared loopback guard (`atlas_routes.local_pages_only`)
and the single `_GPU_LOCK`, dynamically adapting to `len(runtime._decoder_layers)` and `d_ff` (60 / 21504 on
Gemma-4-31B, 6 / 128 on `scripts/atlas_stand_in.py`).

Endpoints:
- `GET  /api/pad/status`
- `POST /api/pad/generate`
- `POST /api/pad/trace`
- `GET  /api/pad/token/{token_idx}`
- `GET  /api/pad/contrast/{token_idx}`
- `GET  /api/pad/neuron_trace`
- `GET  /api/pad/attention/{token_idx}`
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import json
import logging
import math
import secrets
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import anyio
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, StrictInt

from backend import atlas as atlas_routes
from backend import atlas_ops as ao
from backend import cpu_memory
from backend import field_notes as fn
from backend import label_gate
from backend.atlas_index import AtlasIndex
from backend.causal_check import language_model, model_device
from backend.engine_runtime import sampler_chances
from backend.label_gate import LABEL_MIN_LAYER
from backend.runtime_factory import weights_card
from backend.theodolite_math import compute_causal_vector_split, gemma4_rms_norm
from interp_engine.sampling import SamplingSettings, resolve_sampling

logger = logging.getLogger("theodolite.pad")

MAX_GENERATE_SEQ = 2048
MAX_TRACE_TOKENS = 512
MAX_LOGIT_BIAS = 32
LOGIT_BIAS_CLAMP = 20.0
TRACE_CACHE_SIZE = 2
TRACE_CHUNK_T = 64
CANDIDATE_POOL_CAP = 512
LIVE_WORDS_CACHE_CAP = 2048
CONTRAST_CACHE_CAP = 24

_ROLE_HEADERS = ("system", "user", "model", "assistant", "developer")

router = APIRouter(prefix="/api/pad", dependencies=[Depends(atlas_routes.local_pages_only)])

_get_state: Optional[Callable[[], Tuple[Any, Any]]] = None
_gpu_lock: Optional[asyncio.Lock] = None
_trace_lock = threading.Lock()
_TRACE_CACHE: OrderedDict[str, Dict[str, Any]] = OrderedDict()
_LAST_TRACE_ID: Optional[str] = None
_PAD_HELPERS: Dict[int, Dict[str, Any]] = {}
_WRITE_NORM_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}
_LIVE_WORDS_CACHE: OrderedDict[Tuple[int, int, int, int, str], Dict[str, Any]] = OrderedDict()


def bind(get_state: Callable[[], Tuple[Any, Any]], gpu_lock: asyncio.Lock) -> None:
    """Bind `(get_app_state, _GPU_LOCK)` from `backend/server.py`."""
    global _get_state, _gpu_lock
    _get_state, _gpu_lock = get_state, gpu_lock
    _PAD_HELPERS.clear()
    _WRITE_NORM_CACHE.clear()
    _LIVE_WORDS_CACHE.clear()
    with _trace_lock:
        _TRACE_CACHE.clear()
        globals()["_LAST_TRACE_ID"] = None


def _require_state() -> Tuple[Any, Any]:
    if _get_state is None:
        raise HTTPException(status_code=503, detail="Pad routes are not bound to a server.")
    rt, vault = _get_state()
    if rt is None:
        raise HTTPException(status_code=503, detail="TheodoliteRuntime is still initializing.")
    return rt, vault


def _helper_bundle(rt: Any, vault: Any) -> Dict[str, Any]:
    """Return cached `(lm, weights, shapes, index)` for `rt`, sharing `atlas_routes.atlas()` when bound."""
    if getattr(atlas_routes, "_get_state", None) is not None:
        try:
            a = atlas_routes.atlas()
            if a.rt is rt:
                return {
                    "rt": rt,
                    "vault": vault,
                    "lm": a.lm,
                    "w": a.w,
                    "shapes": a.shapes,
                    "index": a.index,
                    "atlas": a,
                }
        except HTTPException:
            pass
    key = id(rt)
    hit = _PAD_HELPERS.get(key)
    if hit is not None and hit["rt"] is rt:
        hit["vault"] = vault
        return hit
    lm = language_model(rt.hf_model)
    w = ao.Weights(lm, rt)
    shapes = [ao.attn_shape(lm, l) for l in range(w.n_layers)]
    index = AtlasIndex(
        model=getattr(rt, "model_id", None),
        shape=(w.n_layers, w.d_ff),
        weights=weights_card(rt),
    )
    hit = {"rt": rt, "vault": vault, "lm": lm, "w": w, "shapes": shapes, "index": index, "atlas": None}
    _PAD_HELPERS.clear()
    _PAD_HELPERS[key] = hit
    return hit


def _active_vault_edits(vault: Any) -> int:
    if vault is None:
        return 0
    fn_edits = getattr(vault, "edits_in_force", None)
    if callable(fn_edits):
        return len(fn_edits())
    patches = getattr(vault, "active_patches", None)
    if isinstance(patches, Mapping):
        return len(patches)
    return 0


def _edited_set(vault: Any) -> set:
    if vault is None:
        return set()
    fn_edits = getattr(vault, "edits_in_force", None)
    if callable(fn_edits):
        return {(int(p.layer_idx), int(p.neuron_idx)) for p in fn_edits()}
    return set()


def _vault_signature(vault: Any) -> int:
    if vault is None:
        return 0
    fn_edits = getattr(vault, "edits_in_force", None)
    if callable(fn_edits):
        items = tuple(sorted((int(p.layer_idx), int(p.neuron_idx), str(getattr(p, "patch_id", ""))) for p in fn_edits()))
        return hash(items)
    return 0


def _has_atlas_index(index: AtlasIndex) -> bool:
    for name in ("lens", "act_scale", "steer_lens", "wiring"):
        if index.get(name) is not None:
            return True
    return False


def _layer_dims(rt: Any, lm: Any) -> Tuple[int, int, int, int]:
    layers = getattr(rt, "_decoder_layers", None) or lm.layers
    n_layers = len(layers)
    d_ff = int(ao.ffn_width(lm, 0))
    d_model = int(rt.final_norm_weight.shape[0])
    vocab_size = int(rt.lm_head_weight.shape[0])
    return n_layers, d_ff, d_model, vocab_size


def _trust_band(layer: int, n_layers: int) -> str:
    """Honest J++ lens validation band adapted dynamically to `n_layers`."""
    if n_layers >= 60:
        if layer < 20:
            return "unvalidated"
        if layer < 30:
            return "ranking_only"
        return "validated"
    lo = max(1, n_layers // 3)
    mid = max(lo + 1, n_layers // 2)
    if layer < lo:
        return "unvalidated"
    if layer < mid:
        return "ranking_only"
    return "validated"


def _jpp_lens_at(rt: Any, layer: int, d_model: int, device: torch.device) -> torch.Tensor:
    lenses = getattr(rt, "jpp_lenses", None) or {}
    J_l = lenses.get(int(layer))
    if J_l is None:
        return torch.eye(d_model, dtype=torch.bfloat16, device=device)
    if J_l.device != device:
        return J_l.to(device=device)
    return J_l


def _decode_piece(tok: Any, tid: int) -> str:
    return tok.decode([int(tid)], clean_up_tokenization_spaces=False)


def _special_id(tok: Any, token: str) -> Optional[int]:
    try:
        tid = tok.convert_tokens_to_ids(token)
    except Exception:
        return None
    if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0:
        unk = getattr(tok, "unk_token_id", None)
        if unk is None or tid != unk:
            return int(tid)
    return None


class _TokenFrameTracker:
    """Tracks chat-template framing (`is_template`) and `<|channel>thought ... <channel|>` spans (`in_thought`).

    Template framing tokens include `<bos>`, `<|turn>`, `<turn|>`, `<|think|>`, `<|channel>`, `<channel|>`,
    turn role headers (`system\\n`, `user\\n`, `model\\n`, `assistant\\n`, `developer\\n`) immediately following
    `<|turn>`, trailing `\\n` immediately after `<turn|>`, and `thought\\n` immediately following `<|channel>`.
    """

    def __init__(self, tok: Any) -> None:
        self.bos_id = getattr(tok, "bos_token_id", None)
        if self.bos_id is None:
            self.bos_id = _special_id(tok, "<bos>")
        self.eos_id = getattr(tok, "eos_token_id", None)
        self.turn_open_id = _special_id(tok, "<|turn>")
        self.turn_close_id = _special_id(tok, "<turn|>")
        self.think_id = _special_id(tok, "<|think|>")
        self.chan_open_id = _special_id(tok, "<|channel>")
        self.chan_close_id = _special_id(tok, "<channel|>")

        self.special_template_ids = {
            int(x)
            for x in (
                self.bos_id,
                self.turn_open_id,
                self.turn_close_id,
                self.think_id,
                self.chan_open_id,
                self.chan_close_id,
            )
            if x is not None
        }

        self.inside_thought = False
        self._pending_role = False
        self._role_buf = ""
        self._expect_role_nl = False
        self._expect_turn_close_nl = False
        self._pending_channel = False
        self._chan_buf = ""
        self._expect_thought_nl = False

    def step(self, tid: int, piece: str) -> Tuple[bool, bool]:
        """Advance by one token; return `(is_template, in_thought)`."""
        tid_i = int(tid)

        # Handle special framing tokens first — they reset pending text states cleanly.
        if tid_i in self.special_template_ids:
            self._pending_role = False
            self._role_buf = ""
            self._expect_role_nl = False
            self._expect_turn_close_nl = False
            self._pending_channel = False
            self._chan_buf = ""
            self._expect_thought_nl = False

            if self.turn_open_id is not None and tid_i == self.turn_open_id:
                self.inside_thought = False
                self._pending_role = True
                return True, False
            if self.turn_close_id is not None and tid_i == self.turn_close_id:
                self.inside_thought = False
                self._expect_turn_close_nl = True
                return True, False
            if self.chan_open_id is not None and tid_i == self.chan_open_id:
                self.inside_thought = False
                self._pending_channel = True
                return True, False
            if self.chan_close_id is not None and tid_i == self.chan_close_id:
                self.inside_thought = False
                return True, False
            # <bos> or <|think|>
            return True, False

        if self.eos_id is not None and tid_i == int(self.eos_id):
            self.inside_thought = False
            self._pending_role = False
            self._expect_role_nl = False
            self._expect_turn_close_nl = False
            self._pending_channel = False
            self._expect_thought_nl = False
            return False, False

        # Single newline right after <turn|>
        if self._expect_turn_close_nl:
            self._expect_turn_close_nl = False
            if piece == "\n":
                return True, False

        # Role header immediately after <|turn>
        if self._pending_role:
            self._role_buf += piece
            if any(self._role_buf == f"{r}\n" for r in _ROLE_HEADERS):
                self._pending_role = False
                self._role_buf = ""
                return True, False
            if self._role_buf in _ROLE_HEADERS:
                self._pending_role = False
                self._role_buf = ""
                self._expect_role_nl = True
                return True, False
            if any(r.startswith(self._role_buf) for r in _ROLE_HEADERS):
                return True, False
            # Not a recognized role header after all
            self._pending_role = False
            self._role_buf = ""

        if self._expect_role_nl:
            self._expect_role_nl = False
            if piece == "\n":
                return True, False

        # Channel header ("thought\n") immediately after <|channel>
        if self._pending_channel:
            self._chan_buf += piece
            if self._chan_buf == "thought\n":
                self._pending_channel = False
                self._chan_buf = ""
                self.inside_thought = True
                return True, False
            if self._chan_buf == "thought":
                self._pending_channel = False
                self._chan_buf = ""
                self._expect_thought_nl = True
                self.inside_thought = True
                return True, False
            if "thought".startswith(self._chan_buf):
                return True, False
            self._pending_channel = False
            self._chan_buf = ""

        if self._expect_thought_nl:
            self._expect_thought_nl = False
            if piece == "\n":
                return True, False

        return False, self.inside_thought


def _softcap_scalar(val: float, softcap: Optional[float]) -> float:
    if softcap is not None and softcap > 0.0:
        return math.tanh(val / float(softcap)) * float(softcap)
    return val


def _softcap_tensor(x: torch.Tensor, softcap: Optional[float]) -> torch.Tensor:
    if softcap is not None and softcap > 0.0:
        return torch.tanh(x / float(softcap)) * float(softcap)
    return x


def _logits_fp32(
    h: torch.Tensor,
    W_U: torch.Tensor,
    softcap: Optional[float],
    chunk: int = 4096,
) -> torch.Tensor:
    """Compute softcapped fp32 logits `[B, V]` from final-RMS-normed states `[B, D]`."""
    hf = h.float()
    V = int(W_U.shape[0])
    out = torch.empty((hf.shape[0], V), device=hf.device, dtype=torch.float32)
    for s in range(0, V, chunk):
        e = min(s + chunk, V)
        out[:, s:e] = hf @ W_U[s:e].to(device=hf.device).float().T
    return _softcap_tensor(out, softcap)


def _unembed_fp32(
    h_raw: torch.Tensor,
    final_norm_weight: torch.Tensor,
    W_U: torch.Tensor,
    softcap: Optional[float],
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply Gemma4 RMSNorm + LM head + softcap in fp32 for `[B, D]` states."""
    h_norm = gemma4_rms_norm(h_raw, final_norm_weight.to(device=h_raw.device), eps=eps)
    return _logits_fp32(h_norm, W_U, softcap)


def _rms_scale_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact RMS scale used by `gemma4_rms_norm` along the last dimension."""
    xf = x.float()
    ms = xf.pow(2).mean(dim=-1)
    eff_eps = torch.where(ms < 1e-3, torch.full_like(ms, 1e-12), torch.full_like(ms, eps))
    return torch.sqrt(ms + eff_eps)


def _entropy_bits(probs: torch.Tensor) -> torch.Tensor:
    """Exact Shannon entropy in bits along the last dimension (parentheses fix operator precedence!)."""
    log2_p = torch.where(probs > 0, torch.log2(probs), torch.zeros_like(probs))
    return (-(probs * log2_p).sum(dim=-1)).clamp(min=0.0)


# ---------------------------------------------------------------------------------------------------- request schemas


class PadPushIn(BaseModel):
    layer: StrictInt
    neuron: Optional[StrictInt] = None
    n: Optional[StrictInt] = None
    all: bool = False
    head: Optional[Union[StrictInt, str]] = None
    mode: Optional[str] = Field(None, max_length=16)
    dose: Optional[float] = None


class PadGenerateRequest(BaseModel):
    prompt: str = Field("", max_length=32000)
    chat: bool = True
    system: str = Field("", max_length=32000)
    thinking: bool = False
    assistant_prefix: str = Field("", max_length=32000)
    prefix_token_ids: Optional[List[StrictInt]] = Field(None, max_length=MAX_GENERATE_SEQ)
    max_new_tokens: int = Field(48, ge=0, le=2048)
    unbounded: bool = False
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    top_k: int = Field(64, ge=0, le=1_000_000)
    top_p: float = Field(0.95, gt=0.0, le=1.0)
    presence_penalty: float = Field(0.0, ge=-2.0, le=2.0)
    seed: Optional[int] = Field(None, ge=0, le=2**53 - 1)
    top_alts: int = Field(10, ge=1, le=50)
    logit_bias: Dict[int, float] = Field(default_factory=dict)
    pushes: List[PadPushIn] = Field(default_factory=list, max_length=ao.MAX_PUSHES)
    stop_at_end_of_turn: bool = True
    stream: bool = True


class PadTraceRequest(BaseModel):
    token_ids: Optional[List[StrictInt]] = Field(None, max_length=65536)
    prompt_len: Optional[StrictInt] = Field(None, ge=0, le=65536)
    text: Optional[str] = Field(None, max_length=32000)
    chat: bool = False
    system: str = Field("", max_length=32000)
    thinking: bool = False
    pushes: List[PadPushIn] = Field(default_factory=list, max_length=ao.MAX_PUSHES)
    landmarks: List[str] = Field(default_factory=lambda: ["she", "he", "it"], max_length=16)
    truncate_tail: bool = False


# ---------------------------------------------------------------------------------------------------- push & validation


def _parse_pushes(lm: Any, pushes: Sequence[PadPushIn]) -> Tuple[List[ao.Push], List[ao.HeadScale]]:
    ps: List[ao.Push] = []
    hs: List[ao.HeadScale] = []
    for item in pushes:
        if item.head is not None:
            head_val: Optional[int]
            if item.head == "all":
                head_val = None
            elif isinstance(item.head, int) and not isinstance(item.head, bool):
                head_val = int(item.head)
            elif isinstance(item.head, str) and item.head.isdigit():
                head_val = int(item.head)
            else:
                raise ValueError(f'Head must be an integer >= 0 or "all", not {item.head!r}.')
            hs.append(ao.HeadScale(int(item.layer), head_val, float(item.dose if item.dose is not None else 0.0)))
            continue
        if item.all:
            ps.append(ao.Push(int(item.layer), None, "mul", float(item.dose if item.dose is not None else 0.0)))
            continue
        nid = item.neuron if item.neuron is not None else item.n
        if nid is None:
            raise ValueError("Each push must specify `neuron` (or `n`), `all: true`, or `head`.")
        mode = item.mode or "add"
        dose = item.dose if item.dose is not None else atlas_routes.DEFAULT_DOSE.get(mode, 0.8)
        ps.append(ao.Push(int(item.layer), int(nid), mode, float(dose)))
    ao.check_pushes(lm, ps, hs)
    return ps, hs


def _resolve_interventions(
    bundle: Dict[str, Any],
    ps: Sequence[ao.Push],
    hs: Sequence[ao.HeadScale],
) -> Optional[ao.Interventions]:
    """Resolve pushes for a single sequence row (`signs=[1]`). Call under `_gpu_lock`."""
    if not ps and not hs:
        return None
    if bundle.get("atlas") is not None:
        iv, _ = bundle["atlas"].interventions(ps, hs, [1])
        return iv
    need_scales = any(p.mode in ("add", "act") for p in ps)
    sc = None
    if need_scales:
        idx: AtlasIndex = bundle["index"]
        s = idx.get("act_scale")
        if s is not None:
            sc = {"p50": [float(x) for x in s["resid_q"][:, 1]], "pos": s["pos"], "neg": s["neg"]}
        else:
            from backend.atlas import study_ids

            ex = ao.activation_extremes(bundle["lm"], study_ids(bundle["rt"]))
            sc = {"p50": ao.stream_p50(ex), "pos": ex.pos.numpy(), "neg": ex.neg.numpy()}
    return ao.resolve(
        bundle["w"],
        ps,
        hs,
        [1],
        p50=lambda l: sc["p50"][l] if sc else 1.0,
        act_scale=lambda l, n: max(abs(float(sc["pos"][l, n])), abs(float(sc["neg"][l, n])), 1e-6) if sc else 1.0,
    )


def _validate_token_ids(ids: Sequence[int], vocab_size: int, max_len: Optional[int], what: str) -> List[int]:
    out = [int(t) for t in ids]
    if not out:
        raise ValueError(f"{what} must contain at least 1 token.")
    if max_len is not None and len(out) > max_len:
        raise ValueError(f"{what} has {len(out)} tokens; maximum is {max_len}.")
    for t in out:
        if t < 0 or t >= vocab_size:
            raise ValueError(f"Token id {t} is out of vocabulary range [0, {vocab_size - 1}].")
    return out


def _validate_logit_bias(logit_bias: Mapping[int, float], vocab_size: int) -> Dict[int, float]:
    if len(logit_bias) > MAX_LOGIT_BIAS:
        raise ValueError(f"At most {MAX_LOGIT_BIAS} logit_bias entries are allowed, got {len(logit_bias)}.")
    out: Dict[int, float] = {}
    for k, v in logit_bias.items():
        tid = int(k)
        if tid < 0 or tid >= vocab_size:
            raise ValueError(f"logit_bias token id {tid} is out of range [0, {vocab_size - 1}].")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"logit_bias for token {tid} must be finite.")
        out[tid] = max(-LOGIT_BIAS_CLAMP, min(LOGIT_BIAS_CLAMP, fv))
    return out


# ---------------------------------------------------------------------------------------------------- GET /api/pad/status


@router.get("/status")
def pad_status() -> Dict[str, Any]:
    """Return runtime readiness, dynamic model dimensions, index/trace state, and lens metadata."""
    empty = {
        "ready": False,
        "model_id": None,
        "n_layers": None,
        "d_ff": None,
        "d_model": None,
        "vocab_size": None,
        "stand_in": False,
        "has_atlas_index": False,
        "has_trace": False,
        "trace_id": None,
        "active_vault_edits": 0,
        "lens": None,
    }
    if _get_state is None:
        return empty
    try:
        rt, vault = _get_state()
    except HTTPException:
        return empty
    if rt is None:
        return empty
    b = _helper_bundle(rt, vault)
    n_layers, d_ff, d_model, vocab_size = _layer_dims(rt, b["lm"])
    with _trace_lock:
        has_trace = _LAST_TRACE_ID is not None and _LAST_TRACE_ID in _TRACE_CACHE
        trace_id = _LAST_TRACE_ID if has_trace else None
    return {
        "ready": True,
        "model_id": getattr(rt, "model_id", None),
        "n_layers": n_layers,
        "d_ff": d_ff,
        "d_model": d_model,
        "vocab_size": vocab_size,
        "stand_in": bool(getattr(rt, "atlas_stand_in", False)),
        "has_atlas_index": _has_atlas_index(b["index"]),
        "has_trace": has_trace,
        "trace_id": trace_id,
        "active_vault_edits": _active_vault_edits(vault),
        "lens": rt.lens_card(),
    }


# -------------------------------------------------------------------------------------------------- POST /api/pad/generate


def _prepare_generate(bundle: Dict[str, Any], req: PadGenerateRequest) -> Dict[str, Any]:
    rt, lm = bundle["rt"], bundle["lm"]
    _, _, _, V = _layer_dims(rt, lm)
    ps, hs = _parse_pushes(lm, req.pushes)
    bias_map = _validate_logit_bias(req.logit_bias, V)

    if req.prefix_token_ids is not None:
        prompt_ids = _validate_token_ids(req.prefix_token_ids, V, MAX_GENERATE_SEQ, "prefix_token_ids")
    else:
        if not req.prompt:
            raise ValueError("Provide either `prompt` or `prefix_token_ids`.")
        composed = rt.compose_prompt(
            req.prompt,
            chat=bool(req.chat),
            system=req.system or None,
            assistant_prefix=req.assistant_prefix,
            thinking=bool(req.thinking),
        )
        prompt_ids = _validate_token_ids(rt.tokenize_prompt(composed), V, MAX_GENERATE_SEQ, "prompt")

    if req.unbounded:
        effective_max = max(0, MAX_GENERATE_SEQ - len(prompt_ids))
    else:
        effective_max = int(req.max_new_tokens)
        if len(prompt_ids) + effective_max > MAX_GENERATE_SEQ:
            raise ValueError(
                f"Prompt ({len(prompt_ids)} tokens) + max_new_tokens ({req.max_new_tokens}) exceeds {MAX_GENERATE_SEQ}."
            )

    seed = req.seed
    if float(req.temperature) > 0.0 and seed is None:
        seed = secrets.randbelow(2**31)

    settings = None
    if float(req.temperature) > 0.0:
        k = int(req.top_k)
        settings = resolve_sampling(
            None,
            temperature=float(req.temperature),
            top_k=0 if k >= V else k,
            top_p=float(req.top_p),
            presence_penalty=float(req.presence_penalty),
        )

    return {
        "prompt_ids": prompt_ids,
        "effective_max_tokens": effective_max,
        "unbounded": bool(req.unbounded),
        "ps": ps,
        "hs": hs,
        "bias_map": bias_map,
        "seed": seed,
        "settings": settings,
        "vocab_size": V,
    }


def _generate_step_metrics(
    logits: torch.Tensor,
    bias_t: Optional[torch.Tensor],
    written: Sequence[int],
    req: PadGenerateRequest,
    settings: Optional[SamplingSettings],
    rng: Optional[torch.Generator],
    tok: Any,
    stop_ids: set,
    tracker: _TokenFrameTracker,
    pos: int,
    index: int,
) -> Tuple[int, Dict[str, Any], bool]:
    """Compute exact fp32 softmax, fixed Shannon entropy, top_alts, template/thought state, and pick next token."""
    V = logits.shape[-1]
    adj = logits if bias_t is None else (logits + bias_t)
    probs = F.softmax(adj.float(), dim=-1)
    entropy = float(_entropy_bits(probs).item())

    k_alts = min(int(req.top_alts), V)
    top_p, top_i = torch.topk(probs, k=k_alts, dim=-1)
    top_l = adj.gather(-1, top_i)
    top_k_list = [
        {
            "id": int(tid),
            "str": _decode_piece(tok, int(tid)),
            "prob": round(float(p), 6),
            "logit": round(float(lv), 4),
        }
        for tid, p, lv in zip(top_i.cpu().tolist(), top_p.cpu().tolist(), top_l.cpu().tolist())
    ]

    if settings is None:
        if float(req.presence_penalty) != 0.0 and written:
            pick = adj.clone()
            uniq = torch.tensor(sorted(set(written)), dtype=torch.long, device=adj.device)
            pick[uniq] = pick[uniq] - float(req.presence_penalty)
            nxt_id = int(pick.argmax().item())
        else:
            nxt_id = int(adj.argmax().item())
    else:
        ch = sampler_chances(adj, settings, written)
        assert ch is not None
        ch_cpu = ch.detach().float().cpu()
        if not bool(torch.isfinite(ch_cpu).all()) or not bool((ch_cpu > 0).any()):
            raise ValueError(
                f"At temperature {float(req.temperature):g} the sampler distribution has no positive finite mass."
            )
        nxt_id = int(torch.multinomial(ch_cpu, num_samples=1, generator=rng).item())

    nxt_str = _decode_piece(tok, nxt_id)
    is_template, in_thought = tracker.step(nxt_id, nxt_str)
    is_stop = bool(req.stop_at_end_of_turn and nxt_id in stop_ids)
    role = "template" if is_template else ("thought" if in_thought else "answer")
    ev = {
        "type": "token",
        "index": index,
        "pos": pos,
        "id": nxt_id,
        "str": nxt_str,
        "role": role,
        "is_template": is_template,
        "in_thought": in_thought,
        "is_stop": is_stop,
        "prob": round(float(probs[nxt_id].item()), 6),
        "logit": round(float(adj[nxt_id].item()), 4),
        "entropy": round(entropy, 4),
        "top_k": top_k_list,
    }
    return nxt_id, ev, is_stop


def _run_generate_sync(
    bundle: Dict[str, Any],
    req: PadGenerateRequest,
    prep: Dict[str, Any],
    emit: Callable[[Dict[str, Any]], None],
    cancel: threading.Event,
) -> None:
    t0 = time.perf_counter()
    rt, lm = bundle["rt"], bundle["lm"]
    tok = rt.tokenizer
    W_U = rt.lm_head_weight
    softcap = ao.softcap_of(rt.hf_model)
    dev = model_device(lm)
    prompt_ids: List[int] = prep["prompt_ids"]
    P = len(prompt_ids)
    effective_max = int(prep["effective_max_tokens"])

    mem_new = min(effective_max, 512) if req.unbounded else effective_max
    cpu_memory.ensure(
        lm,
        cpu_memory.writing_need(lm, 1, P, mem_new),
        "This generation",
        "shorten the prompt or reduce max_new_tokens",
    )

    iv = _resolve_interventions(bundle, prep["ps"], prep["hs"])
    tracker = _TokenFrameTracker(tok)
    prompt_tokens: List[Dict[str, Any]] = []
    for tid in prompt_ids:
        pstr = _decode_piece(tok, tid)
        is_tpl, in_th = tracker.step(tid, pstr)
        role = "template" if is_tpl else ("thought" if in_th else "prompt")
        prompt_tokens.append(
            {
                "id": int(tid),
                "str": pstr,
                "role": role,
                "is_template": is_tpl,
                "in_thought": in_th,
            }
        )

    emit(
        {
            "type": "meta",
            "prompt_token_ids": prompt_ids,
            "prompt_tokens": prompt_tokens,
            "n_prompt": P,
            "seed": prep["seed"],
            "thinking": bool(req.thinking),
            "unbounded": bool(req.unbounded),
            "effective_max_tokens": effective_max,
        }
    )

    bias_t: Optional[torch.Tensor] = None
    if prep["bias_map"]:
        bias_t = torch.zeros(prep["vocab_size"], dtype=torch.float32, device=dev)
        for tid, bv in prep["bias_map"].items():
            bias_t[tid] = float(bv)

    rng: Optional[torch.Generator] = None
    if prep["seed"] is not None and prep["settings"] is not None:
        rng = torch.Generator(device="cpu").manual_seed(int(prep["seed"]))

    stop_ids = set(int(t) for t in rt.end_of_turn_ids())
    gen_ids: List[int] = []
    stop_reason = "length"

    if effective_max > 0:
        bos_id = getattr(tok, "bos_token_id", None)
        ids_t = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        mask_t = torch.ones_like(ids_t)
        pos_t = torch.arange(P, dtype=torch.long, device=dev).unsqueeze(0)
        keep = ao._Keep()
        keep.mask = ao.keep_mask(ids_t, mask_t, bos_id, True)

        with torch.no_grad(), ao.installed(lm, iv, keep):
            out = lm(input_ids=ids_t, attention_mask=mask_t, position_ids=pos_t, use_cache=True)
            cache = out.past_key_values
            h = out.last_hidden_state[:, -1]
            del out

            for step_i in range(effective_max):
                if cancel.is_set():
                    stop_reason = "cancelled"
                    break
                logits = _logits_fp32(h, W_U, softcap)[0]
                nxt_id, ev, is_stop = _generate_step_metrics(
                    logits=logits,
                    bias_t=bias_t,
                    written=gen_ids,
                    req=req,
                    settings=prep["settings"],
                    rng=rng,
                    tok=tok,
                    stop_ids=stop_ids,
                    tracker=tracker,
                    pos=P + step_i,
                    index=step_i,
                )
                gen_ids.append(nxt_id)
                emit(ev)
                if is_stop:
                    stop_reason = "stop_token"
                    break
                if step_i + 1 >= effective_max or cancel.is_set():
                    if cancel.is_set():
                        stop_reason = "cancelled"
                    break
                keep.mask = None
                nxt_t = torch.tensor([[nxt_id]], dtype=torch.long, device=dev)
                mask_t = torch.cat([mask_t, torch.ones((1, 1), dtype=torch.long, device=dev)], dim=-1)
                pos_t = pos_t[:, -1:] + 1
                out = lm(
                    input_ids=nxt_t,
                    attention_mask=mask_t,
                    position_ids=pos_t,
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = out.past_key_values
                h = out.last_hidden_state[:, -1]
                del out

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    emit(
        {
            "type": "done",
            "stop_reason": stop_reason,
            "n_generated": len(gen_ids),
            "elapsed_ms": elapsed_ms,
            "all_token_ids": prompt_ids + gen_ids,
        }
    )


@router.post("/generate")
async def pad_generate(req: PadGenerateRequest, request: Request) -> Any:
    """Stream or return generated tokens with exact fp32 probabilities, entropy, template & thought flags."""
    rt, vault = _require_state()
    bundle = _helper_bundle(rt, vault)
    try:
        prep = _prepare_generate(bundle, req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    assert _gpu_lock is not None

    if not req.stream:
        events_out: List[Dict[str, Any]] = []
        cancel = threading.Event()

        def collect() -> None:
            _run_generate_sync(bundle, req, prep, events_out.append, cancel)

        async with _gpu_lock:
            try:
                await asyncio.to_thread(collect)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except torch.cuda.OutOfMemoryError as exc:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise HTTPException(status_code=400, detail="GPU ran out of memory during generation.") from exc
            except RuntimeError as exc:
                if cpu_memory.is_cpu_oom(exc):
                    raise HTTPException(status_code=400, detail=cpu_memory.plain(exc, "this generation")) from exc
                raise

        meta = next((e for e in events_out if e["type"] == "meta"), None)
        tokens = [e for e in events_out if e["type"] == "token"]
        done = next((e for e in events_out if e["type"] == "done"), None)
        return {"meta": meta, "tokens": tokens, "done": done}

    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()
    cancel = threading.Event()

    def worker() -> None:
        try:
            _run_generate_sync(
                bundle,
                req,
                prep,
                lambda ev: loop.call_soon_threadsafe(q.put_nowait, ev),
                cancel,
            )
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            loop.call_soon_threadsafe(q.put_nowait, {"type": "error", "detail": "GPU ran out of memory during generation."})
        except RuntimeError as exc:
            msg = cpu_memory.plain(exc, "this generation") if cpu_memory.is_cpu_oom(exc) else f"{type(exc).__name__}: {exc}"
            loop.call_soon_threadsafe(q.put_nowait, {"type": "error", "detail": msg})
        except Exception as exc:
            msg = str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"
            loop.call_soon_threadsafe(q.put_nowait, {"type": "error", "detail": msg})

    async def ndjson_stream():
        async with _gpu_lock:
            th = threading.Thread(target=worker, daemon=True)
            th.start()
            try:
                while True:
                    try:
                        ev = await asyncio.wait_for(q.get(), 15.0)
                    except asyncio.TimeoutError:
                        if await request.is_disconnected():
                            cancel.set()
                            break
                        continue
                    yield (json.dumps(ev, ensure_ascii=False) + "\n").encode("utf-8")
                    if ev.get("type") in ("done", "error"):
                        break
                    if await request.is_disconnected():
                        cancel.set()
                        break
            finally:
                cancel.set()
                with anyio.CancelScope(shield=True):
                    await anyio.to_thread.run_sync(th.join)

    return StreamingResponse(
        ndjson_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store"},
    )


# ----------------------------------------------------------------------------------- neuron scoring, write norms & words


def _layer_scores_f32(
    acts_l: torch.Tensor,
    act_scale: Optional[Any],
    layer_max_l: float,
    layer_idx: int,
) -> torch.Tensor:
    """Compute signed normalized scores `[..., N]` float32 for layer `layer_idx` without full `[L, T, N]` float32 copies."""
    a = acts_l.float()
    if act_scale is not None:
        pos_np = np.maximum(act_scale["pos"][layer_idx], np.maximum(0.1 * -act_scale["neg"][layer_idx], 1e-3))
        neg_np = np.minimum(act_scale["neg"][layer_idx], np.minimum(-0.1 * act_scale["pos"][layer_idx], -1e-3))
        pos_t = torch.from_numpy(pos_np.astype(np.float32))
        neg_t = torch.from_numpy(neg_np.astype(np.float32))
        return torch.where(a >= 0, a / pos_t, -(a / neg_t))
    return a / max(float(layer_max_l), 1e-6)


def _neuron_score_scalar(
    act_val: float,
    act_scale: Optional[Any],
    layer_max_l: float,
    layer_idx: int,
    n_idx: int,
) -> float:
    if act_scale is not None:
        pos_v = max(float(act_scale["pos"][layer_idx, n_idx]), max(0.1 * -float(act_scale["neg"][layer_idx, n_idx]), 1e-3))
        neg_v = min(float(act_scale["neg"][layer_idx, n_idx]), min(-0.1 * float(act_scale["pos"][layer_idx, n_idx]), -1e-3))
        return act_val / pos_v if act_val >= 0.0 else -(act_val / neg_v)
    return act_val / max(float(layer_max_l), 1e-6)


@torch.no_grad()
def _write_col_norms_for_layer(bundle: Dict[str, Any], layer_idx: int, chunk: int = 2048) -> torch.Tensor:
    """`[N]` float32 on CPU: `||w_post[l] (.) W_down[l, :, n]||_2` dynamically sized to `d_ff` and vault-edit aware."""
    rt, lm, w = bundle["rt"], bundle["lm"], bundle["w"]
    N = int(w.d_ff)
    l = int(layer_idx)
    key = (id(rt), l)
    base = _WRITE_NORM_CACHE.get(key)
    if base is None:
        # Reuse TheodoliteRuntime's cache when dimensions match (31B).
        rt_cache = getattr(rt, "_write_norm_cache", None)
        if isinstance(rt_cache, dict) and l in rt_cache and int(rt_cache[l].shape[0]) == N:
            base = rt_cache[l].detach().float().cpu()
        else:
            w_post = w.norm(l, "post_feedforward").to(w.device)
            parts: List[torch.Tensor] = []
            for c0 in range(0, N, chunk):
                ns = list(range(c0, min(c0 + chunk, N)))
                cols = w.down_cols(l, ns) * w_post[None, :]
                parts.append(torch.linalg.vector_norm(cols, dim=-1).cpu())
                del cols
            base = torch.cat(parts, dim=0)
        _WRITE_NORM_CACHE[key] = base

    down_proj = lm.layers[l].mlp.down_proj
    overlays: Optional[Dict[int, torch.Tensor]] = getattr(down_proj, "_memit_col_overlays", None)
    if overlays:
        out = base.clone()
        w_post = w.norm(l, "post_feedforward").to(w.device)
        for col_idx, new_col in overlays.items():
            ci = int(col_idx)
            if 0 <= ci < N:
                v = new_col.to(device=w.device).float() * w_post
                out[ci] = float(torch.linalg.vector_norm(v).item())
        return out
    return base


@torch.no_grad()
def _single_neuron_write_size(
    bundle: Dict[str, Any],
    scalars: Sequence[float],
    rms_ffn_val: float,
    layer_idx: int,
    n_idx: int,
    act_val: float,
) -> float:
    """Exact write size `s_l * |a| * ||w_post (.) W_down[:, n]|| / rms(y)` for one neuron in O(1)."""
    w = bundle["w"]
    col = w.down_cols(layer_idx, [n_idx])[0]  # [D] float32
    w_post = w.norm(layer_idx, "post_feedforward").to(col.device)
    col_norm = float(torch.linalg.vector_norm(col * w_post).item())
    return float(scalars[layer_idx]) * abs(float(act_val)) * col_norm / max(float(rms_ffn_val), 1e-8)


@torch.no_grad()
def _compute_live_words_batch(
    bundle: Dict[str, Any],
    vault: Any,
    edited: set,
    requests: Sequence[Tuple[int, int, str]],
) -> Dict[Tuple[int, int, str], Dict[str, Any]]:
    """Compute exact on-the-fly J++ top-5 & Naked-Eye top-5 words + `label_gate.label_check` for unindexed neurons."""
    if not requests:
        return {}
    rt, lm, w = bundle["rt"], bundle["lm"], bundle["w"]
    tok = rt.tokenizer
    _, _, D, V = _layer_dims(rt, lm)
    W_U = rt.lm_head_weight
    fn_w = rt.final_norm_weight
    softcap = ao.softcap_of(rt.hf_model)
    norm_eps = float(getattr(lm.norm, "eps", 1e-6))
    lens_card = rt.lens_card() or {}
    lens_id = lens_card.get("id")
    rt_id = id(rt)
    v_sig = _vault_signature(vault)

    results: Dict[Tuple[int, int, str], Dict[str, Any]] = {}
    by_layer: Dict[int, List[Tuple[int, str]]] = {}

    for l_i, n_i, face in requests:
        key_pair = (int(l_i), int(n_i), str(face))
        if key_pair in results:
            continue
        cache_key = (rt_id, v_sig, key_pair[0], key_pair[1], key_pair[2])
        hit = _LIVE_WORDS_CACHE.get(cache_key)
        if hit is not None:
            _LIVE_WORDS_CACHE.move_to_end(cache_key)
            results[key_pair] = hit
        else:
            by_layer.setdefault(key_pair[0], []).append((key_pair[1], key_pair[2]))

    if not by_layer:
        return results

    top_k_gate = min(label_gate.TOPK, V)
    top_k_show = min(5, V)

    for l_i, items in by_layer.items():
        # Deduplicate per layer
        uniq_items = list(dict.fromkeys(items))
        ns = [n_i for n_i, _ in uniq_items]
        signs = torch.tensor([1.0 if f == "+" else -1.0 for _, f in uniq_items], dtype=torch.float32, device=w.device)
        cols = w.down_cols(l_i, ns)  # [K, D] float32
        w_post = w.norm(l_i, "post_feedforward").to(cols.device)
        v_raw = signs[:, None] * (cols * w_post[None, :])  # [K, D] float32
        silenced_flags = label_gate.writes_nothing(v_raw)

        J_l = _jpp_lens_at(rt, l_i, D, v_raw.device)
        v_jpp = v_raw.to(dtype=J_l.dtype) @ J_l.T

        logits_jpp = _unembed_fp32(v_jpp, fn_w, W_U, softcap, eps=norm_eps)  # [K, V]
        logits_eye = _unembed_fp32(v_raw, fn_w, W_U, softcap, eps=norm_eps)  # [K, V]

        # Exact top-10 ids with deterministic lower-id tie-breaking (matches label_gate.top_ids_from_shortlist)
        s_short = min(label_gate.SHORTLIST, V)

        def _stable_top(lg: torch.Tensor) -> List[List[int]]:
            _, cand = torch.topk(lg, k=s_short, dim=-1)
            cand, _ = cand.sort(dim=-1)
            vals = lg.gather(-1, cand)
            order = vals.sort(dim=-1, descending=True, stable=True).indices[:, :top_k_gate]
            return cand.gather(-1, order).cpu().tolist()

        jpp_top = _stable_top(logits_jpp)
        eye_top = _stable_top(logits_eye)

        for row_idx, (n_i, face) in enumerate(uniq_items):
            is_ed = (l_i, n_i) in edited
            is_sil = bool(silenced_flags[row_idx])
            l_ids = jpp_top[row_idx]
            e_ids = eye_top[row_idx]
            check = label_gate.label_check(
                l_i,
                l_ids,
                e_ids,
                lens_id=lens_id,
                edited=is_ed,
                silenced=is_sil,
            )
            l_words = [_decode_piece(tok, int(t)) for t in l_ids[:top_k_show]]
            e_words = [_decode_piece(tok, int(t)) for t in e_ids[:top_k_show]]
            entry = {
                "lens_words": l_words,
                "eye_words": e_words,
                "label_check": check,
                "words_source": "live",
            }
            results[(l_i, n_i, face)] = entry
            ck = (rt_id, v_sig, l_i, n_i, face)
            _LIVE_WORDS_CACHE[ck] = entry
            _LIVE_WORDS_CACHE.move_to_end(ck)
            while len(_LIVE_WORDS_CACHE) > LIVE_WORDS_CACHE_CAP:
                _LIVE_WORDS_CACHE.popitem(last=False)

    return results


def _enrich_neurons_batch(
    bundle: Dict[str, Any],
    notes_map: Mapping[str, Any],
    edited: set,
    items: Sequence[Tuple[int, int, str]],
) -> Dict[Tuple[int, int, str], Dict[str, Any]]:
    """Enrich `(layer, n, face)` from Atlas indexes + field notes, falling back to exact on-the-fly J++/Eye words."""
    rt, vault, index = bundle["rt"], bundle["vault"], bundle["index"]
    tok = rt.tokenizer
    model_id = getattr(rt, "model_id", None)

    uniq = list(dict.fromkeys((int(l), int(n), str(f)) for l, n, f in items))
    need_live: List[Tuple[int, int, str]] = []
    index_hits: Dict[Tuple[int, int, str], Tuple[List[int], Optional[List[int]], Optional[Dict[str, Any]]]] = {}

    for l_i, n_i, face in uniq:
        is_ed = (l_i, n_i) in edited
        lens_ids = index.face_ids(l_i, n_i, face, "lens", 6)
        eye_ids = index.face_ids(l_i, n_i, face, "eye", 6)
        if lens_ids is not None and len(lens_ids) > 0:
            check = index.face_check(l_i, n_i, face, edited=is_ed)
            index_hits[(l_i, n_i, face)] = (list(lens_ids), list(eye_ids) if eye_ids is not None else [], check)
        else:
            need_live.append((l_i, n_i, face))

    live_hits = _compute_live_words_batch(bundle, vault, edited, need_live) if need_live else {}

    # Cache census per layer
    census_by_layer: Dict[int, Mapping[int, Any]] = {}
    st = index.get("steer_lens")

    out: Dict[Tuple[int, int, str], Dict[str, Any]] = {}
    for key_pair in uniq:
        l_i, n_i, face = key_pair
        note_entry = notes_map.get(fn.note_key(l_i, n_i)) or {}
        note_name = note_entry.get("name") or None
        note_text = note_entry.get("note") or None

        if key_pair in index_hits:
            l_ids, e_ids, check = index_hits[key_pair]
            lens_words = [_decode_piece(tok, int(t)) for t in l_ids[:5]]
            eye_words = [_decode_piece(tok, int(t)) for t in (e_ids or [])[:5]]
            words_source = "atlas"
        else:
            lh = live_hits[key_pair]
            lens_words = list(lh["lens_words"])
            eye_words = list(lh["eye_words"])
            check = lh["label_check"]
            words_source = "live"

        steer_words: List[str] = []
        if st is not None and not index.steer_weak(l_i):
            side = "up" if face == "+" else "down"
            shared = (index.steer_common(l_i) or {}).get(side) or {}
            steer_ids = [int(t) for t in st[side][l_i, n_i] if int(t) not in shared][:5]
            steer_words = [_decode_piece(tok, tid) for tid in steer_ids]

        if l_i not in census_by_layer:
            census_by_layer[l_i] = atlas_routes.census_words(l_i, model_id)
        census_list = list(census_by_layer[l_i].get(n_i, []))

        held_back = bool(check["held_back"]) if check is not None else (l_i < LABEL_MIN_LAYER)
        hold_reason = (
            check["reasons"][0]
            if (check is not None and check.get("reasons"))
            else ("below_layer_40" if held_back else None)
        )

        # Honest primary label (respects label gate when un-named); always pair with `lens_words` for UI display
        label: Optional[str] = note_name
        if not label and census_list:
            label = ", ".join(census_list[:3])
        elif not label and steer_words:
            label = ", ".join(steer_words[:3])
        elif not label and lens_words and not held_back:
            label = ", ".join(lens_words[:3])

        out[key_pair] = {
            "name": note_name,
            "note": note_text,
            "label": label,
            "lens_words": lens_words,
            "eye_words": eye_words,
            "steer_words": steer_words,
            "census_words": census_list,
            "words_source": words_source,
            "label_held_back": held_back,
            "label_hold_reason": hold_reason,
            "label_check": check,
        }
    return out


# ---------------------------------------------------------------------------------------------------- POST /api/pad/trace


def _resolve_landmarks(tok: Any, landmarks: Sequence[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for w in landmarks:
        s = str(w).strip()
        if not s:
            continue
        for cand in (f" {s}", s):
            try:
                ids = tok.encode(cand, add_special_tokens=False)
            except Exception:
                ids = []
            if len(ids) == 1:
                out[s] = int(ids[0])
                break
    return out


def _build_candidate_pool(
    ids: Sequence[int],
    chosen_ids: np.ndarray,
    final_top_ids: np.ndarray,
    vocab_size: int,
    cap: int = CANDIDATE_POOL_CAP,
) -> List[int]:
    """Build compact unique candidate pool (<= min(V, cap)) guaranteed to include every chosen target id."""
    limit = min(int(vocab_size), int(cap))
    seen: set = set()
    pool: List[int] = []

    def add(tid: int) -> bool:
        t = int(tid)
        if t not in seen:
            seen.add(t)
            pool.append(t)
            return len(pool) >= limit
        return False

    # 1. Always include every chosen next token (all actual targets ids[1:] + predicted next at T-1)
    for t in chosen_ids.tolist():
        if add(t):
            return pool
    # 2. Include BOS / remaining sequence tokens
    for t in ids:
        if add(t):
            return pool
    # 3. Fill remaining budget with top-k candidates in rank order (rank 0, then rank 1, ...)
    k_cols = int(final_top_ids.shape[1])
    for col in range(k_cols):
        for t in final_top_ids[:, col].tolist():
            if add(t):
                return pool
    return pool


def _run_trace_sync(
    bundle: Dict[str, Any],
    ids: List[int],
    prompt_len: int,
    ps: Sequence[ao.Push],
    hs: Sequence[ao.HeadScale],
    landmarks: Sequence[str],
    notes_map: Mapping[str, Any],
    truncated: bool = False,
    traced_offset: int = 0,
    prefix_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rt, vault, lm, w, index = bundle["rt"], bundle["vault"], bundle["lm"], bundle["w"], bundle["index"]
    tok = rt.tokenizer
    L, N, D, V = _layer_dims(rt, lm)
    T = len(ids)
    dev = model_device(lm)
    W_U = rt.lm_head_weight
    fn_w = rt.final_norm_weight
    softcap = ao.softcap_of(rt.hf_model)
    norm_eps = float(getattr(lm.norm, "eps", 1e-6))
    bos_id = getattr(tok, "bos_token_id", None)

    est_bytes = (
        cpu_memory.forward_need(lm, 1, T, logit_rows=min(T, TRACE_CHUNK_T))
        + L * T * N * 2  # mlp_act_cpu (bfloat16)
        + 3 * L * T * D * 2  # pre_cpu, mid_cpu, resid_post_cpu (bfloat16)
    )
    cpu_memory.ensure(lm, est_bytes, "This trace", "shorten the text")

    iv = _resolve_interventions(bundle, ps, hs)

    # All residual and MLP activation caches strictly use bfloat16 (zero float16 overflow on 31B!).
    pre_cpu = torch.empty((L, T, D), dtype=torch.bfloat16, device="cpu")
    mid_cpu = torch.empty((L, T, D), dtype=torch.bfloat16, device="cpu")
    resid_post_cpu = torch.empty((L, T, D), dtype=torch.bfloat16, device="cpu")
    mlp_act_cpu = torch.empty((L, T, N), dtype=torch.bfloat16, device="cpu")
    rms_ffn_cpu = torch.empty((L, T), dtype=torch.float32, device="cpu")

    attn_norm_cpu = torch.empty((L, T), dtype=torch.float32, device="cpu")
    ffn_norm_cpu = torch.empty((L, T), dtype=torch.float32, device="cpu")
    ffn_share_cpu = torch.empty((L, T), dtype=torch.float32, device="cpu")
    resid_norm_cpu = torch.empty((L, T), dtype=torch.float32, device="cpu")

    mid_l = max(0, min(L - 1, L // 2))
    h_mid_J_cpu = torch.empty((T, D), dtype=torch.float32, device="cpu")
    h_final_J_cpu = torch.empty((T, D), dtype=torch.float32, device="cpu")

    pre_buf: Dict[int, torch.Tensor] = {}
    mid_buf: Dict[int, torch.Tensor] = {}

    x = torch.tensor([ids], dtype=torch.long, device=dev)
    keep = ao._Keep()
    keep.mask = ao.keep_mask(x, None, bos_id, True)
    scalars = w.scalars.tolist()

    hooks = []
    with torch.no_grad(), ao.installed(lm, iv, keep):
        try:
            for l_idx, layer in enumerate(lm.layers):
                eps_post_l = float(getattr(layer.post_feedforward_layernorm, "eps", 1e-6))

                def pre_hook(_m: nn.Module, args: Tuple[Any, ...], l_i: int = l_idx) -> None:
                    t_pre = args[0][0].detach()
                    pre_buf[l_i] = t_pre
                    pre_cpu[l_i].copy_(t_pre.to("cpu", dtype=torch.bfloat16))

                def mid_hook(_m: nn.Module, args: Tuple[Any, ...], _out: Any, l_i: int = l_idx) -> None:
                    t_mid = args[0][0].detach()
                    mid_buf[l_i] = t_mid
                    mid_cpu[l_i].copy_(t_mid.to("cpu", dtype=torch.bfloat16))

                def act_hook(_m: nn.Module, args: Tuple[Any, ...], l_i: int = l_idx) -> None:
                    mlp_act_cpu[l_i].copy_(args[0][0].detach().to("cpu", dtype=torch.bfloat16))

                def post_ffn_pre_hook(
                    _m: nn.Module,
                    args: Tuple[Any, ...],
                    l_i: int = l_idx,
                    eps_p: float = eps_post_l,
                ) -> None:
                    y_mlp = args[0][0].detach().float()
                    rms_ffn_cpu[l_i].copy_((y_mlp.pow(2).mean(dim=-1) + eps_p).sqrt().cpu())

                def post_hook(_m: nn.Module, _args: Tuple[Any, ...], out: Any, l_i: int = l_idx) -> None:
                    post_l = (out[0] if isinstance(out, tuple) else out)[0].detach()
                    pre_l = pre_buf.pop(l_i)
                    mid_l_t = mid_buf.pop(l_i)
                    J_l = _jpp_lens_at(rt, l_i, D, post_l.device)
                    split_l = compute_causal_vector_split(pre_l, mid_l_t, post_l, J_l, layer_scalar=scalars[l_i])
                    attn_norm_cpu[l_i].copy_(split_l.attn_norm.cpu())
                    ffn_norm_cpu[l_i].copy_(split_l.ffn_norm.cpu())
                    ffn_share_cpu[l_i].copy_(split_l.ffn_dominance_ratio.cpu())
                    resid_norm_cpu[l_i].copy_(torch.linalg.vector_norm(split_l.resid_post_J.float(), dim=-1).cpu())
                    resid_post_cpu[l_i].copy_(post_l.to("cpu", dtype=torch.bfloat16))
                    if l_i == mid_l:
                        h_mid_J_cpu.copy_(split_l.resid_post_J.float().cpu())
                    if l_i == L - 1:
                        h_final_J_cpu.copy_(split_l.resid_post_J.float().cpu())
                    del pre_l, mid_l_t, post_l, split_l

                hooks.append(layer.register_forward_pre_hook(pre_hook))
                hooks.append(layer.pre_feedforward_layernorm.register_forward_hook(mid_hook))
                hooks.append(layer.mlp.down_proj.register_forward_pre_hook(act_hook))
                hooks.append(layer.post_feedforward_layernorm.register_forward_pre_hook(post_ffn_pre_hook))
                hooks.append(layer.register_forward_hook(post_hook))

            out = lm(input_ids=x, attention_mask=None, use_cache=False)
            del out
        finally:
            for h in hooks:
                h.remove()
            pre_buf.clear()
            mid_buf.clear()

    # Step 1: ONLY 1x full-vocab final-layer unembed (L - 1) across all T positions!
    k_final = min(10, V)
    final_top_ids = np.empty((T, k_final), dtype=np.int32)
    final_top_probs = np.empty((T, k_final), dtype=np.float32)
    final_top_logits = np.empty((T, k_final), dtype=np.float32)
    final_entropy = np.empty((T,), dtype=np.float32)
    final_logsumexp = np.empty((T,), dtype=np.float32)
    rms_final_arr = np.empty((T,), dtype=np.float32)

    chosen_ids_arr = np.empty((T,), dtype=np.int32)
    runner_ids_arr = np.empty((T, 2), dtype=np.int32)
    chosen_final_prob = np.empty((T,), dtype=np.float32)
    chosen_final_logit = np.empty((T,), dtype=np.float32)
    chosen_final_rank = np.empty((T,), dtype=np.int32)

    with torch.no_grad():
        r_last = resid_post_cpu[L - 1].to(dev)
        J_last = _jpp_lens_at(rt, L - 1, D, dev)
        h_last = r_last.to(dtype=J_last.dtype) @ J_last.T
        rms_final_arr[:] = _rms_scale_fp32(h_last, eps=norm_eps).cpu().numpy()

        for s in range(0, T, TRACE_CHUNK_T):
            e = min(s + TRACE_CHUNK_T, T)
            logits_c = _unembed_fp32(h_last[s:e], fn_w, W_U, softcap, eps=norm_eps)
            lse_c = torch.logsumexp(logits_c, dim=-1)
            probs_c = torch.exp(logits_c - lse_c[:, None])
            ent_c = _entropy_bits(probs_c)

            tp, ti = torch.topk(probs_c, k=k_final, dim=-1)
            tl = logits_c.gather(-1, ti)

            final_top_ids[s:e] = ti.cpu().numpy()
            final_top_probs[s:e] = tp.cpu().numpy()
            final_top_logits[s:e] = tl.cpu().numpy()
            final_entropy[s:e] = ent_c.cpu().numpy()
            final_logsumexp[s:e] = lse_c.cpu().numpy()

            for offset in range(e - s):
                p = s + offset
                cid = int(ids[p + 1]) if p < T - 1 else int(final_top_ids[p, 0])
                chosen_ids_arr[p] = cid
                runners = [int(cand) for cand in final_top_ids[p] if int(cand) != cid][:2]
                while len(runners) < 2:
                    runners.append(cid)
                runner_ids_arr[p] = runners

            c_t = torch.tensor(chosen_ids_arr[s:e], dtype=torch.long, device=dev)
            idx_t = torch.arange(e - s, device=dev)
            c_logit = logits_c[idx_t, c_t]
            chosen_final_logit[s:e] = c_logit.cpu().numpy()
            chosen_final_prob[s:e] = probs_c[idx_t, c_t].cpu().numpy()
            chosen_final_rank[s:e] = ((logits_c > c_logit[:, None]).sum(dim=-1) + 1).cpu().numpy()
        del r_last, h_last

        # Step 2: Compact candidate-pool batched J-space scan across all L layers (<20ms even on 31B!)
        pool = _build_candidate_pool(ids, chosen_ids_arr, final_top_ids, V, cap=CANDIDATE_POOL_CAP)
        pool_pos = {tid: idx for idx, tid in enumerate(pool)}
        pool_t = torch.tensor(pool, dtype=torch.long, device=dev)
        W_pool = W_U[pool_t].to(dev).float()  # [P_pool, D]
        c_in_pool = torch.tensor([pool_pos[int(cid)] for cid in chosen_ids_arr.tolist()], dtype=torch.long, device=dev)
        row_t = torch.arange(T, device=dev)

        cryst_at_pos = np.full((T,), L, dtype=np.int32)
        found_cryst = np.zeros((T,), dtype=np.bool_)

        l_early = max(0, min(L - 1, L // 6))
        l_mid_g = max(0, min(L - 1, L // 2))
        glimpse_ids: Dict[int, List[int]] = {}
        glimpse_probs: Dict[int, List[float]] = {}

        for l_idx in range(L):
            if l_idx == L - 1:
                ranks_np = chosen_final_rank
                glimpse_ids[l_idx] = final_top_ids[:, 0].tolist()
                glimpse_probs[l_idx] = final_top_probs[:, 0].tolist()
            else:
                r_l = resid_post_cpu[l_idx].to(dev)
                J_l = _jpp_lens_at(rt, l_idx, D, dev)
                h_J_l = r_l.to(dtype=J_l.dtype) @ J_l.T
                h_norm_l = gemma4_rms_norm(h_J_l, fn_w.to(dev), eps=norm_eps).float()
                logits_p = _softcap_tensor(h_norm_l @ W_pool.T, softcap)  # [T, P_pool]
                c_lg = logits_p[row_t, c_in_pool]
                ranks_np = ((logits_p > c_lg[:, None]).sum(dim=-1) + 1).cpu().numpy()
                if l_idx in (l_early, l_mid_g):
                    probs_p = F.softmax(logits_p, dim=-1)
                    top_p_val, top_p_idx = probs_p.max(dim=-1)
                    glimpse_ids[l_idx] = [pool[int(pi)] for pi in top_p_idx.cpu().tolist()]
                    glimpse_probs[l_idx] = top_p_val.cpu().tolist()
                del r_l, h_J_l, h_norm_l, logits_p

            newly = (~found_cryst) & (ranks_np <= 5)
            if bool(newly.any()):
                cryst_at_pos[newly] = l_idx + 1
                found_cryst |= newly

    # Step 3: Per-layer score scaling & winning top neuron per decision position (zero [L, T, N] float32 allocation!)
    act_scale = index.get("act_scale")
    scale_source = "act_scale" if act_scale is not None else "layer_max"
    layer_max_arr = np.ones((L,), dtype=np.float32)

    best_abs_score = np.full((T,), -1.0, dtype=np.float32)
    best_layer = np.zeros((T,), dtype=np.int32)
    best_neuron = np.zeros((T,), dtype=np.int32)
    best_act = np.zeros((T,), dtype=np.float32)

    sl_max = slice(1, None) if T > 1 else slice(None)
    for l_idx in range(L):
        a_l = mlp_act_cpu[l_idx].float()  # [T, N]
        if act_scale is None:
            layer_max_arr[l_idx] = max(float(a_l[sl_max].abs().max().item()), 1e-6)
        s_l = _layer_scores_f32(a_l, act_scale, float(layer_max_arr[l_idx]), l_idx)  # [T, N]
        l_max_vals, l_max_n = s_l.abs().max(dim=-1)
        l_max_np = l_max_vals.numpy()
        l_n_np = l_max_n.numpy()
        better = l_max_np > best_abs_score
        if bool(better.any()):
            best_abs_score[better] = l_max_np[better]
            best_layer[better] = l_idx
            best_neuron[better] = l_n_np[better]
            idx_b = np.nonzero(better)[0]
            best_act[idx_b] = a_l[idx_b, l_n_np[idx_b]].numpy()

    edited = _edited_set(vault)
    top_neuron_keys = [
        (int(best_layer[p]), int(best_neuron[p]), "+" if float(best_act[p]) >= 0.0 else "-")
        for p in range(T)
    ]
    enrichment_map = _enrich_neurons_batch(bundle, notes_map, edited, top_neuron_keys)

    # Cosine shift from mid J-space to final J-space per decision position p in 0..T-1
    cos_sim = F.cosine_similarity(h_mid_J_cpu, h_final_J_cpu, dim=-1).clamp(-1.0, 1.0)
    j_shifts_pos = (1.0 - cos_sim).tolist()
    upper_ffn_pos = ffn_share_cpu[L // 2 :, :].mean(dim=0).tolist()
    is_global = [s.kind == "full" for s in bundle["shapes"]]

    # Helper to format decision metrics computed at decision_pos = p
    glimpse_layers = sorted(set([l_early, l_mid_g, L - 1]))

    def build_top_k_at(p: int) -> List[Dict[str, Any]]:
        return [
            {
                "id": int(tid),
                "str": _decode_piece(tok, int(tid)),
                "prob": round(float(pr), 6),
                "logit": round(float(lg), 4),
            }
            for tid, pr, lg in zip(
                final_top_ids[p].tolist(),
                final_top_probs[p].tolist(),
                final_top_logits[p].tolist(),
            )
        ]

    def build_top_neuron_at(p: int) -> Dict[str, Any]:
        tl = int(best_layer[p])
        tn = int(best_neuron[p])
        tact = float(best_act[p])
        tscore = float(best_abs_score[p])
        tface = "+" if tact >= 0.0 else "-"
        enr = enrichment_map[(tl, tn, tface)]
        w_sz = _single_neuron_write_size(bundle, scalars, float(rms_ffn_cpu[tl, p].item()), tl, tn, tact)
        return {
            "layer": tl,
            "layer_1based": tl + 1,
            "n": tn,
            "face": tface,
            "score": round(tscore, 4),
            "act": round(tact, 4),
            "write_size": round(w_sz, 4),
            "label": enr["label"],
            "lens_words": enr["lens_words"],
            "words_source": enr["words_source"],
            "label_held_back": enr["label_held_back"],
        }

    def build_glimpse_at(p: int) -> List[Dict[str, Any]]:
        out_g: List[Dict[str, Any]] = []
        for gl in glimpse_layers:
            gid = int(glimpse_ids[gl][p])
            gprob = float(glimpse_probs[gl][p])
            out_g.append(
                {
                    "layer": gl,
                    "layer_1based": gl + 1,
                    "id": gid,
                    "str": _decode_piece(tok, gid),
                    "prob": round(gprob, 4),
                }
            )
        return out_g

    # Step 4: Target-token aligned output (Mikupad-native!)
    tracker = _TokenFrameTracker(tok)
    if prefix_ids:
        for ptid in prefix_ids:
            tracker.step(int(ptid), _decode_piece(tok, int(ptid)))
    stop_ids = set(int(t) for t in rt.end_of_turn_ids())
    token_strs = [_decode_piece(tok, tid) for tid in ids]

    tokens_out: List[Dict[str, Any]] = []
    for k in range(T):
        t_str = token_strs[k]
        tid = int(ids[k])
        is_tpl, in_th = tracker.step(tid, t_str)
        if is_tpl:
            role = "template"
        elif in_th:
            role = "thought"
        elif k < prompt_len:
            role = "prompt"
        else:
            role = "answer"
        is_stop = tid in stop_ids

        if k == 0:
            tokens_out.append(
                {
                    "idx": 0,
                    "id": tid,
                    "str": t_str,
                    "role": role,
                    "is_template": is_tpl,
                    "in_thought": in_th,
                    "is_stop": is_stop,
                    "decision_pos": None,
                    "prob": None,
                    "logit": None,
                    "entropy": None,
                    "surprisal": None,
                    "rank": None,
                    "top_k": [],
                    "crystallization_layer": None,
                    "ffn_share": None,
                    "j_shift": None,
                    "top_neuron": None,
                    "j_glimpse": [],
                }
            )
        else:
            p = k - 1
            cprob = float(chosen_final_prob[p])
            clogit = float(chosen_final_logit[p])
            ent = float(final_entropy[p])
            surp = float(-math.log2(max(cprob, 1e-12)))
            tokens_out.append(
                {
                    "idx": k,
                    "id": tid,
                    "str": t_str,
                    "role": role,
                    "is_template": is_tpl,
                    "in_thought": in_th,
                    "is_stop": is_stop,
                    "decision_pos": p,
                    "prob": round(cprob, 6),
                    "logit": round(clogit, 4),
                    "entropy": round(ent, 4),
                    "surprisal": round(surp, 4),
                    "rank": int(chosen_final_rank[p]),
                    "top_k": build_top_k_at(p),
                    "crystallization_layer": int(cryst_at_pos[p]),
                    "ffn_share": round(float(upper_ffn_pos[p]), 4),
                    "j_shift": round(float(j_shifts_pos[p]), 5),
                    "top_neuron": build_top_neuron_at(p),
                    "j_glimpse": build_glimpse_at(p),
                }
            )

    # Interactive "+ next ?" ghost prediction computed at decision_pos = T - 1
    p_last = T - 1
    pred_id = int(final_top_ids[p_last, 0])
    pred_prob = float(final_top_probs[p_last, 0])
    pred_logit = float(final_top_logits[p_last, 0])
    next_prediction = {
        "idx": T,
        "decision_pos": p_last,
        "predicted_id": pred_id,
        "predicted_str": _decode_piece(tok, pred_id),
        "prob": round(pred_prob, 6),
        "logit": round(pred_logit, 4),
        "top_k": build_top_k_at(p_last),
        "entropy": round(float(final_entropy[p_last]), 4),
        "ffn_share": round(float(upper_ffn_pos[p_last]), 4),
        "j_shift": round(float(j_shifts_pos[p_last]), 5),
        "crystallization_layer": int(cryst_at_pos[p_last]),
        "top_neuron": build_top_neuron_at(p_last),
        "j_glimpse": build_glimpse_at(p_last),
    }

    trace_id = uuid.uuid4().hex[:12]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    cached = {
        "trace_id": trace_id,
        "ids": list(ids),
        "token_strs": token_strs,
        "tokens": tokens_out,
        "next_prediction": next_prediction,
        "prompt_len": prompt_len,
        "n_layers": L,
        "d_ff": N,
        "d_model": D,
        "vocab_size": V,
        "is_global": is_global,
        "scalars": scalars,
        "pre": pre_cpu,
        "mid": mid_cpu,
        "resid_post": resid_post_cpu,
        "mlp_act": mlp_act_cpu,
        "rms_ffn": rms_ffn_cpu.numpy(),
        "rms_final": rms_final_arr,
        "scale_source": scale_source,
        "layer_max": layer_max_arr,
        "attn_norm": attn_norm_cpu.numpy(),
        "ffn_norm": ffn_norm_cpu.numpy(),
        "ffn_share": ffn_share_cpu.numpy(),
        "resid_norm": resid_norm_cpu.numpy(),
        "final_top_ids": final_top_ids,
        "final_top_probs": final_top_probs,
        "final_top_logits": final_top_logits,
        "final_entropy": final_entropy,
        "final_logsumexp": final_logsumexp,
        "chosen_ids": chosen_ids_arr,
        "runner_ids": runner_ids_arr,
        "chosen_final_prob": chosen_final_prob,
        "chosen_final_logit": chosen_final_logit,
        "chosen_final_rank": chosen_final_rank,
        "cryst_at_pos": cryst_at_pos,
        "landmarks": _resolve_landmarks(tok, landmarks),
        "iv": iv,
        "head_cap": None,
        "detail_cache": {},
        "contrast_cache": OrderedDict(),
    }
    with _trace_lock:
        _TRACE_CACHE[trace_id] = cached
        _TRACE_CACHE.move_to_end(trace_id)
        while len(_TRACE_CACHE) > TRACE_CACHE_SIZE:
            _TRACE_CACHE.popitem(last=False)
        globals()["_LAST_TRACE_ID"] = trace_id

    return {
        "trace_id": trace_id,
        "n_layers": L,
        "n_tokens": T,
        "prompt_len": prompt_len,
        "truncated": bool(truncated),
        "traced_offset": int(traced_offset),
        "elapsed_ms": elapsed_ms,
        "stand_in": bool(getattr(rt, "atlas_stand_in", False)),
        "lens": rt.lens_card(),
        "tokens": tokens_out,
        "next_prediction": next_prediction,
    }


@router.post("/trace")
async def pad_trace(req: PadTraceRequest) -> Dict[str, Any]:
    """Run one fast forward pass caching bfloat16 pre/mid/post residuals + MLP activations + target-aligned summaries."""
    rt, vault = _require_state()
    bundle = _helper_bundle(rt, vault)
    lm = bundle["lm"]
    _, _, _, V = _layer_dims(rt, lm)

    try:
        ps, hs = _parse_pushes(lm, req.pushes)
        max_allowed = None if req.truncate_tail else MAX_TRACE_TOKENS
        if req.token_ids is not None:
            raw_ids = _validate_token_ids(req.token_ids, V, max_allowed, "token_ids")
        elif req.text is not None and req.text != "":
            composed = rt.compose_prompt(
                req.text,
                chat=bool(req.chat),
                system=req.system or None,
                thinking=bool(req.thinking),
            )
            raw_ids = _validate_token_ids(rt.tokenize_prompt(composed), V, max_allowed, "text")
        else:
            raise ValueError("Provide either `token_ids` or non-empty `text`.")

        truncated = False
        traced_offset = 0
        prefix_ids: Optional[List[int]] = None
        if len(raw_ids) > MAX_TRACE_TOKENS:
            traced_offset = len(raw_ids) - MAX_TRACE_TOKENS
            prefix_ids = raw_ids[:traced_offset]
            ids = raw_ids[traced_offset:]
            truncated = True
        else:
            ids = raw_ids

        if req.prompt_len is None:
            prompt_len = len(ids)
        else:
            prompt_len = max(0, min(int(req.prompt_len) - traced_offset, len(ids)))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    notes_map = (await fn.all_notes()).get("neurons", {})
    assert _gpu_lock is not None
    async with _gpu_lock:
        try:
            return await asyncio.to_thread(
                _run_trace_sync,
                bundle,
                ids,
                prompt_len,
                ps,
                hs,
                req.landmarks,
                notes_map,
                truncated=truncated,
                traced_offset=traced_offset,
                prefix_ids=prefix_ids,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except torch.cuda.OutOfMemoryError as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise HTTPException(status_code=400, detail="GPU ran out of memory during trace; try fewer tokens.") from exc
        except RuntimeError as exc:
            if cpu_memory.is_cpu_oom(exc):
                raise HTTPException(status_code=400, detail=cpu_memory.plain(exc, "this trace")) from exc
            raise


# -------------------------------------------------------------------------------------- cached trace & detail helpers


def _get_trace(trace_id: Optional[str]) -> Dict[str, Any]:
    with _trace_lock:
        tid = trace_id or _LAST_TRACE_ID
        if tid is None:
            raise HTTPException(status_code=404, detail="No cached trace available; run POST /api/pad/trace first.")
        tr = _TRACE_CACHE.get(tid)
        if tr is None:
            raise HTTPException(
                status_code=404,
                detail=f"Trace {tid!r} was not found or was evicted; run POST /api/pad/trace again.",
            )
        return tr


@torch.no_grad()
def _compute_decision_detail(tr: Dict[str, Any], bundle: Dict[str, Any], pos: int) -> Dict[str, Any]:
    """Compute & cache exact full-vocab L-layer J++ and Naked-Eye readouts + 2D PCA for ONE `decision_pos`."""
    hit = tr["detail_cache"].get(pos)
    if hit is not None:
        return hit

    rt, lm = bundle["rt"], bundle["lm"]
    tok = rt.tokenizer
    L, D, V = tr["n_layers"], tr["d_model"], tr["vocab_size"]
    dev = model_device(lm)
    W_U = rt.lm_head_weight
    fn_w = rt.final_norm_weight
    softcap = ao.softcap_of(rt.hf_model)
    norm_eps = float(getattr(lm.norm, "eps", 1e-6))

    cid = int(tr["chosen_ids"][pos])
    r0 = int(tr["runner_ids"][pos, 0])
    r1 = int(tr["runner_ids"][pos, 1])
    k_jpp = min(5, V)
    k_eye = min(3, V)

    r_pos = tr["resid_post"][:, pos, :].to(dev)  # [L, D] bfloat16
    h_J_rows: List[torch.Tensor] = []
    for l_i in range(L):
        J_l = _jpp_lens_at(rt, l_i, D, dev)
        h_J_rows.append((r_pos[l_i].to(dtype=J_l.dtype) @ J_l.T).float())
    H_J = torch.stack(h_J_rows, dim=0)  # [L, D] float32

    # Exact full-vocab unembed for only L vectors (1 fast pass for J++ and 1 for Naked Eye!)
    H_J_norm = gemma4_rms_norm(H_J, fn_w.to(dev), eps=norm_eps).float()
    logits_jpp = _logits_fp32(H_J_norm, W_U, softcap)  # [L, V]
    probs_jpp = F.softmax(logits_jpp, dim=-1)

    logits_eye = _unembed_fp32(r_pos, fn_w, W_U, softcap, eps=norm_eps)  # [L, V]
    probs_eye = F.softmax(logits_eye, dim=-1)

    j_tp, j_ti = torch.topk(probs_jpp, k=k_jpp, dim=-1)
    j_tl = logits_jpp.gather(-1, j_ti)
    e_tp, e_ti = torch.topk(probs_eye, k=k_eye, dim=-1)
    e_tl = logits_eye.gather(-1, e_ti)

    c_jpp_logits = logits_jpp[:, cid]
    c_jpp_probs = probs_jpp[:, cid]
    c_jpp_ranks = (logits_jpp > c_jpp_logits[:, None]).sum(dim=-1) + 1
    c_eye_probs = probs_eye[:, cid]
    r0_probs = probs_jpp[:, r0]
    r1_probs = probs_jpp[:, r1]

    # 2D J-space PCA trajectory normalized to [-1, 1] with deterministic orientation
    H_cpu = H_J.cpu()
    X = H_cpu - H_cpu.mean(dim=0, keepdim=True)
    _, _, Vt = torch.linalg.svd(X, full_matrices=False)
    k_pca = min(2, Vt.shape[0])
    coords = X @ Vt[:k_pca].T
    if k_pca < 2:
        coords = torch.cat([coords, torch.zeros((L, 2 - k_pca), dtype=coords.dtype)], dim=-1)
    if L > 0 and float(coords[-1, 0]) < 0.0:
        coords[:, 0] = -coords[:, 0]
    if L > 1 and float(coords[-1, 1] - coords[0, 1]) < 0.0:
        coords[:, 1] = -coords[:, 1]
    scale = max(float(coords.abs().max().item()), 1e-8)
    coords = (coords / scale).clamp(-1.0, 1.0)
    j2d = [[round(float(coords[l_i, 0]), 4), round(float(coords[l_i, 1]), 4)] for l_i in range(L)]

    j_ti_np = j_ti.cpu().tolist()
    j_tp_np = j_tp.cpu().tolist()
    j_tl_np = j_tl.cpu().tolist()
    e_ti_np = e_ti.cpu().tolist()
    e_tp_np = e_tp.cpu().tolist()
    e_tl_np = e_tl.cpu().tolist()
    c_jpp_p_list = c_jpp_probs.cpu().tolist()
    c_jpp_r_list = c_jpp_ranks.cpu().tolist()
    c_jpp_l_list = c_jpp_logits.cpu().tolist()
    c_eye_p_list = c_eye_probs.cpu().tolist()
    r0_p_list = r0_probs.cpu().tolist()
    r1_p_list = r1_probs.cpu().tolist()

    layers_out: List[Dict[str, Any]] = []
    exact_cryst = L
    for l_i in range(L):
        if exact_cryst == L and int(c_jpp_r_list[l_i]) <= 5:
            exact_cryst = l_i + 1
        jpp_top = [
            {
                "id": int(tid),
                "str": _decode_piece(tok, int(tid)),
                "prob": round(float(pr), 6),
                "logit": round(float(lg), 4),
            }
            for tid, pr, lg in zip(j_ti_np[l_i], j_tp_np[l_i], j_tl_np[l_i])
        ]
        eye_top = [
            {
                "id": int(tid),
                "str": _decode_piece(tok, int(tid)),
                "prob": round(float(pr), 6),
                "logit": round(float(lg), 4),
            }
            for tid, pr, lg in zip(e_ti_np[l_i], e_tp_np[l_i], e_tl_np[l_i])
        ]
        layers_out.append(
            {
                "layer": l_i,
                "layer_1based": l_i + 1,
                "is_global": bool(tr["is_global"][l_i]),
                "trust_band": _trust_band(l_i, L),
                "jpp_top": jpp_top,
                "eye_top": eye_top,
                "chosen_jpp_prob": round(float(c_jpp_p_list[l_i]), 6),
                "chosen_jpp_rank": int(c_jpp_r_list[l_i]),
                "chosen_jpp_logit": round(float(c_jpp_l_list[l_i]), 4),
                "chosen_eye_prob": round(float(c_eye_p_list[l_i]), 6),
                "runners_jpp_prob": [round(float(r0_p_list[l_i]), 6), round(float(r1_p_list[l_i]), 6)],
                "attn_norm": round(float(tr["attn_norm"][l_i, pos]), 4),
                "ffn_norm": round(float(tr["ffn_norm"][l_i, pos]), 4),
                "ffn_share": round(float(tr["ffn_share"][l_i, pos]), 4),
                "resid_norm": round(float(tr["resid_norm"][l_i, pos]), 4),
                "j2d": j2d[l_i],
            }
        )

    phases = _build_concept_phases(layers_out, _decode_piece(tok, cid), exact_cryst)
    summary = _build_thought_summary(
        layers_out=layers_out,
        phases=phases,
        chosen_str=_decode_piece(tok, cid),
        chosen_prob=float(tr["chosen_final_prob"][pos]),
        final_rank=int(tr["chosen_final_rank"][pos]),
        cryst_layer=exact_cryst,
    )

    detail = {
        "layers": layers_out,
        "phases": phases,
        "crystallization_layer": exact_cryst,
        "thought_summary": summary,
        "h_J_norm_cpu": H_J_norm.cpu(),  # [L, D] float32, reused by /contrast in <0.1ms!
    }
    tr["detail_cache"][pos] = detail
    return detail


def _build_concept_phases(
    layers_out: Sequence[Dict[str, Any]],
    chosen_str: str,
    cryst_layer: int,
) -> List[Dict[str, Any]]:
    """Merge consecutive layers 1..L into 3-5 clean, scannable Concept Phases."""
    L = len(layers_out)
    if L == 0:
        return []

    target_max = min(5, L)
    target_min = min(3, L)

    # Initial runs split where (trust_band, top_id, chosen_is_first) changes
    runs: List[List[int]] = []
    prev_sig = None
    for idx, lay in enumerate(layers_out):
        top_id = lay["jpp_top"][0]["id"] if lay["jpp_top"] else -1
        is_win = lay["chosen_jpp_rank"] == 1
        sig = (lay["trust_band"], top_id, is_win)
        if not runs or sig != prev_sig:
            runs.append([idx, idx])
            prev_sig = sig
        else:
            runs[-1][1] = idx

    # Merge adjacent runs down to <= target_max
    while len(runs) > target_max:
        best_i = 0
        best_cost = float("inf")
        for i in range(len(runs) - 1):
            a0, a1 = runs[i]
            b0, b1 = runs[i + 1]
            len_a = a1 - a0 + 1
            len_b = b1 - b0 + 1
            band_a = layers_out[a1]["trust_band"]
            band_b = layers_out[b0]["trust_band"]
            same_band = band_a == band_b
            top_a = layers_out[a1]["jpp_top"][0]["id"] if layers_out[a1]["jpp_top"] else -1
            top_b = layers_out[b0]["jpp_top"][0]["id"] if layers_out[b0]["jpp_top"] else -1
            same_top = top_a == top_b
            # Preserve the final commitment transition whenever possible
            crosses_win = (layers_out[a1]["chosen_jpp_rank"] != 1) and (layers_out[b0]["chosen_jpp_rank"] == 1)

            cost = float(len_a + len_b)
            if not same_band:
                cost += 12.0
            if not same_top:
                cost += 4.0
            if crosses_win:
                cost += 20.0
            if band_a == "unvalidated" and band_b == "unvalidated":
                cost -= 3.0
            if cost < best_cost:
                best_cost = cost
                best_i = i
        runs[best_i] = [runs[best_i][0], runs[best_i + 1][1]]
        runs.pop(best_i + 1)

    # Split longest run if fewer than target_min phases
    while len(runs) < target_min:
        longest_i = max(range(len(runs)), key=lambda i: runs[i][1] - runs[i][0])
        s0, e0 = runs[longest_i]
        if e0 - s0 < 1:
            break
        mid = (s0 + e0) // 2
        runs[longest_i : longest_i + 1] = [[s0, mid], [mid + 1, e0]]

    phases: List[Dict[str, Any]] = []
    n_ph = len(runs)
    for pi, (s0, e0) in enumerate(runs):
        seg = layers_out[s0 : e0 + 1]
        # Representative top word: highest cumulative J++ top-1 probability in segment (final phase favors last layer)
        word_weights: Dict[str, float] = {}
        alt_weights: Dict[str, float] = {}
        for lay in seg:
            if lay["jpp_top"]:
                w0 = lay["jpp_top"][0]["str"]
                word_weights[w0] = word_weights.get(w0, 0.0) + max(float(lay["jpp_top"][0]["prob"]), 0.05)
                for cand in lay["jpp_top"][:3]:
                    ws = cand["str"]
                    alt_weights[ws] = alt_weights.get(ws, 0.0) + max(float(cand["prob"]), 0.02)
        if pi == n_ph - 1 and seg[-1]["jpp_top"]:
            top_word = seg[-1]["jpp_top"][0]["str"]
        elif word_weights:
            top_word = max(word_weights.items(), key=lambda kv: kv[1])[0]
        else:
            top_word = chosen_str

        alt_words = [w for w, _ in sorted(alt_weights.items(), key=lambda kv: -kv[1]) if w != top_word][:3]
        mean_ffn = float(sum(lay["ffn_share"] for lay in seg) / max(len(seg), 1))
        dom_band = seg[len(seg) // 2]["trust_band"]
        end_prob = float(seg[-1]["chosen_jpp_prob"])
        mech = "FFN-led" if mean_ffn >= 0.55 else ("Attention-led" if mean_ffn <= 0.45 else "Balanced")

        if pi == n_ph - 1:
            if seg[-1]["chosen_jpp_rank"] == 1:
                psummary = f"Commits to {chosen_str!r} ({end_prob * 100:.1f}%, {mech})"
            else:
                psummary = f"Converges near {top_word!r}; {chosen_str!r} finishes at {end_prob * 100:.1f}% ({mech})"
        elif dom_band == "unvalidated":
            psummary = f"Early context routing near {top_word!r} ({mech}; unvalidated band)"
        elif s0 + 1 <= cryst_layer <= e0 + 1:
            psummary = f"{chosen_str!r} crystallizes here (L{cryst_layer}) alongside {top_word!r} ({mech})"
        else:
            psummary = f"J-space leans toward {top_word!r} ({mech}, FFN {mean_ffn * 100:.0f}%)"

        phases.append(
            {
                "start_layer": s0 + 1,
                "end_layer": e0 + 1,
                "top_word": top_word,
                "alt_words": alt_words,
                "mean_ffn_share": round(mean_ffn, 4),
                "trust_band": dom_band,
                "chosen_prob_end": round(end_prob, 4),
                "summary": psummary,
            }
        )
    return phases


def _build_thought_summary(
    layers_out: Sequence[Dict[str, Any]],
    phases: Sequence[Dict[str, Any]],
    chosen_str: str,
    chosen_prob: float,
    final_rank: int,
    cryst_layer: int,
) -> str:
    L = len(layers_out)
    if L == 0:
        return ""
    arc = " -> ".join(f"{ph['top_word']!r} (L{ph['start_layer']}-{ph['end_layer']})" for ph in phases[:4])
    upper_ffn = float(sum(lay["ffn_share"] for lay in layers_out[L // 2 :]) / max(L - L // 2, 1))
    if upper_ffn >= 0.55:
        dom = f"FFN-dominated ({upper_ffn * 100:.0f}% recalled)"
    elif upper_ffn <= 0.45:
        dom = f"attention-dominated ({(1.0 - upper_ffn) * 100:.0f}% gathered)"
    else:
        dom = f"balanced between FFN ({upper_ffn * 100:.0f}%) and attention"

    win_layer = next((lay["layer_1based"] for lay in layers_out if lay["chosen_jpp_rank"] == 1), None)
    if win_layer is not None:
        win_part = f"entering top-5 at L{cryst_layer} and taking #1 at L{win_layer}"
    else:
        win_part = f"entering top-5 at L{cryst_layer} (final rank #{final_rank})"

    return (
        f"J-space progresses {arc}, finishing on {chosen_str!r} ({chosen_prob * 100:.1f}%). "
        f"Upper layers are {dom}, with {chosen_str!r} {win_part}."
    )


# ---------------------------------------------------------------------------------------------- GET /api/pad/token/{token_idx}


@router.get("/token/{token_idx}")
async def pad_token(
    token_idx: int,
    trace_id: Optional[str] = None,
    top_neurons: int = Query(24, ge=1, le=200),
    rank_by: Literal["write", "score"] = Query("write"),
    layer_lo: int = Query(0, ge=0),
    layer_hi: int = Query(999, ge=0),
) -> Dict[str, Any]:
    """Inspect why `token_idx` (1..T-1) or next prediction (`T`) was chosen at `decision_pos = token_idx - 1`."""
    rt, vault = _require_state()
    bundle = _helper_bundle(rt, vault)
    tr = _get_trace(trace_id)
    T = len(tr["ids"])
    L = tr["n_layers"]
    N = tr["d_ff"]

    if not 0 <= token_idx <= T:
        raise HTTPException(status_code=400, detail=f"token_idx {token_idx} is out of range [0, {T}].")

    if token_idx == 0:
        tok0 = tr["tokens"][0]
        return {
            "trace_id": tr["trace_id"],
            "token_idx": 0,
            "decision_pos": None,
            "is_bos": True,
            "is_next_predicted": False,
            "n_layers": L,
            "scale_source": tr["scale_source"],
            "rank_by": rank_by,
            "target_token": {
                "idx": 0,
                "id": tok0["id"],
                "str": tok0["str"],
                "role": tok0["role"],
                "is_template": tok0["is_template"],
                "in_thought": tok0["in_thought"],
                "prob": None,
                "logit": None,
                "rank": None,
                "is_next_predicted": False,
            },
            "context_token": None,
            "entropy": None,
            "top_k": [],
            "runner_tokens": [],
            "crystallization_layer": None,
            "phases": [],
            "thought_summary": (
                "Start-of-sequence (<bos>) anchors the attention sink and is not predicted from a prior token; "
                "select any subsequent word or the next-token ghost to inspect how the model chose it."
            ),
            "layers": [],
            "neurons": [],
        }

    decision_pos = token_idx - 1
    lo = max(0, min(int(layer_lo), L - 1))
    hi = max(lo, min(int(layer_hi), L - 1))
    notes_map = (await fn.all_notes()).get("neurons", {})

    def work() -> Dict[str, Any]:
        tok = rt.tokenizer
        index: AtlasIndex = bundle["index"]
        edited = _edited_set(vault)
        scalars = tr["scalars"]
        act_scale = index.get("act_scale")
        layer_max = tr["layer_max"]

        detail = _compute_decision_detail(tr, bundle, decision_pos)

        is_next = token_idx == T
        cid = int(tr["chosen_ids"][decision_pos])
        cstr = _decode_piece(tok, cid)
        cprob = float(tr["chosen_final_prob"][decision_pos])
        clogit = float(tr["chosen_final_logit"][decision_pos])
        crank = int(tr["chosen_final_rank"][decision_pos])

        if is_next:
            target_token = {
                "idx": T,
                "id": cid,
                "str": cstr,
                "role": "answer",
                "is_template": False,
                "in_thought": False,
                "prob": round(cprob, 6),
                "logit": round(clogit, 4),
                "rank": crank,
                "is_next_predicted": True,
            }
        else:
            t_meta = tr["tokens"][token_idx]
            target_token = {
                "idx": token_idx,
                "id": t_meta["id"],
                "str": t_meta["str"],
                "role": t_meta["role"],
                "is_template": t_meta["is_template"],
                "in_thought": t_meta["in_thought"],
                "prob": round(cprob, 6),
                "logit": round(clogit, 4),
                "rank": crank,
                "is_next_predicted": False,
            }

        ctx_meta = tr["tokens"][decision_pos]
        context_token = {
            "idx": decision_pos,
            "id": ctx_meta["id"],
            "str": ctx_meta["str"],
            "role": ctx_meta["role"],
            "is_template": ctx_meta["is_template"],
            "in_thought": ctx_meta["in_thought"],
        }

        top_k_final = [
            {
                "id": int(tid),
                "str": _decode_piece(tok, int(tid)),
                "prob": round(float(p), 6),
                "logit": round(float(lv), 4),
            }
            for tid, p, lv in zip(
                tr["final_top_ids"][decision_pos].tolist(),
                tr["final_top_probs"][decision_pos].tolist(),
                tr["final_top_logits"][decision_pos].tolist(),
            )
        ]

        runner_tokens = [
            {"id": int(rid), "str": _decode_piece(tok, int(rid))}
            for rid in tr["runner_ids"][decision_pos].tolist()
        ]

        # Active neurons across [lo..hi] at decision_pos ranked by write_size or |score|
        k_n = int(top_neurons)
        candidates: List[Tuple[float, int, int, float, float, float]] = []
        # Each tuple: (rank_metric, layer, n, act_val, signed_score, write_size)
        dev_type = model_device(bundle["lm"]).type

        if rank_by == "write":
            use_exact_all = (N <= 4096) or (dev_type == "cuda")
            for l_i in range(lo, hi + 1):
                a_vec = tr["mlp_act"][l_i, decision_pos, :].float()  # [N]
                s_vec = _layer_scores_f32(a_vec, act_scale, float(layer_max[l_i]), l_i)
                rms_y = max(float(tr["rms_ffn"][l_i, decision_pos]), 1e-8)
                scale_factor = float(scalars[l_i]) / rms_y
                if use_exact_all or (id(rt), l_i) in _WRITE_NORM_CACHE:
                    cn = _write_col_norms_for_layer(bundle, l_i)  # [N] float32 CPU
                    ws_vec = scale_factor * a_vec.abs() * cn
                    k_l = min(k_n, N)
                    vals, idxs = torch.topk(ws_vec, k=k_l)
                    for wv, ni in zip(vals.tolist(), idxs.tolist()):
                        candidates.append(
                            (float(wv), l_i, int(ni), float(a_vec[ni].item()), float(s_vec[ni].item()), float(wv))
                        )
                else:
                    # Huge CPU model without cached col norms: shortlist top 512 by |a| per layer
                    k_pre = min(512, N)
                    _, pre_idx = torch.topk(a_vec.abs(), k=k_pre)
                    pre_list = pre_idx.tolist()
                    cols = bundle["w"].down_cols(l_i, pre_list)
                    w_post = bundle["w"].norm(l_i, "post_feedforward").to(cols.device)
                    c_norms = torch.linalg.vector_norm(cols * w_post[None, :], dim=-1).cpu()
                    ws_sub = scale_factor * a_vec[pre_idx].abs() * c_norms
                    k_l = min(k_n, k_pre)
                    vals, loc_i = torch.topk(ws_sub, k=k_l)
                    for wv, li in zip(vals.tolist(), loc_i.tolist()):
                        ni = pre_list[int(li)]
                        candidates.append(
                            (float(wv), l_i, int(ni), float(a_vec[ni].item()), float(s_vec[ni].item()), float(wv))
                        )
            candidates.sort(key=lambda item: -item[0])
            selected = candidates[:k_n]
        else:
            # rank_by == "score": pick top k_n by |score|, then compute exact write_size for selected neurons
            pre_sel: List[Tuple[float, int, int, float, float]] = []
            for l_i in range(lo, hi + 1):
                a_vec = tr["mlp_act"][l_i, decision_pos, :].float()
                s_vec = _layer_scores_f32(a_vec, act_scale, float(layer_max[l_i]), l_i)
                k_l = min(k_n, N)
                vals, idxs = torch.topk(s_vec.abs(), k=k_l)
                for sv, ni in zip(vals.tolist(), idxs.tolist()):
                    pre_sel.append((float(sv), l_i, int(ni), float(a_vec[ni].item()), float(s_vec[ni].item())))
            pre_sel.sort(key=lambda item: -item[0])
            top_sel = pre_sel[:k_n]
            # Batch-compute exact write_size per layer for only the selected neurons
            by_l_ns: Dict[int, List[int]] = {}
            for _, l_i, ni, _, _ in top_sel:
                by_l_ns.setdefault(l_i, []).append(ni)
            col_norm_map: Dict[Tuple[int, int], float] = {}
            for l_i, ns_list in by_l_ns.items():
                uniq_ns = list(dict.fromkeys(ns_list))
                cols = bundle["w"].down_cols(l_i, uniq_ns)
                w_post = bundle["w"].norm(l_i, "post_feedforward").to(cols.device)
                cn_vals = torch.linalg.vector_norm(cols * w_post[None, :], dim=-1).cpu().tolist()
                for ni, cnv in zip(uniq_ns, cn_vals):
                    col_norm_map[(l_i, ni)] = float(cnv)
            selected = []
            for sv, l_i, ni, av, ssv in top_sel:
                rms_y = max(float(tr["rms_ffn"][l_i, decision_pos]), 1e-8)
                ws = float(scalars[l_i]) * abs(av) * col_norm_map[(l_i, ni)] / rms_y
                selected.append((sv, l_i, ni, av, ssv, ws))

        enrich_reqs = [(l_i, ni, "+" if av >= 0.0 else "-") for _, l_i, ni, av, _, _ in selected]
        enrich_map = _enrich_neurons_batch(bundle, notes_map, edited, enrich_reqs)

        neurons_out: List[Dict[str, Any]] = []
        for _, l_i, ni, av, ssv, ws in selected:
            face = "+" if av >= 0.0 else "-"
            enr = enrich_map[(l_i, ni, face)]
            neurons_out.append(
                {
                    "layer": l_i,
                    "layer_1based": l_i + 1,
                    "n": ni,
                    "face": face,
                    "act": round(av, 4),
                    "score": round(abs(ssv), 4),
                    "signed_score": round(ssv, 4),
                    "write_size": round(ws, 4),
                    **enr,
                }
            )

        return {
            "trace_id": tr["trace_id"],
            "token_idx": int(token_idx),
            "decision_pos": int(decision_pos),
            "is_bos": False,
            "is_next_predicted": is_next,
            "n_layers": L,
            "scale_source": tr["scale_source"],
            "rank_by": rank_by,
            "target_token": target_token,
            "context_token": context_token,
            "entropy": round(float(tr["final_entropy"][decision_pos]), 4),
            "top_k": top_k_final,
            "runner_tokens": runner_tokens,
            "crystallization_layer": detail["crystallization_layer"],
            "phases": detail["phases"],
            "thought_summary": detail["thought_summary"],
            "layers": detail["layers"],
            "neurons": neurons_out,
        }

    needs_gpu = (decision_pos not in tr["detail_cache"]) or (model_device(bundle["lm"]).type == "cuda")
    if not needs_gpu:
        return await asyncio.to_thread(work)

    assert _gpu_lock is not None
    async with _gpu_lock:
        try:
            return await asyncio.to_thread(work)
        except torch.cuda.OutOfMemoryError as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise HTTPException(status_code=400, detail="GPU ran out of memory inspecting token.") from exc


# ------------------------------------------------------------------------------------------- GET /api/pad/contrast/{token_idx}


@router.get("/contrast/{token_idx}")
async def pad_contrast(
    token_idx: int,
    trace_id: Optional[str] = None,
    alt_id: Optional[int] = Query(None, ge=0),
    chosen_id: Optional[int] = Query(None, ge=0),
) -> Dict[str, Any]:
    """Exact 'Why A over B?' Direct Logit Attribution decomposed by layer (Attn vs FFN) and by individual neuron."""
    rt, vault = _require_state()
    bundle = _helper_bundle(rt, vault)
    tr = _get_trace(trace_id)
    T, L, N, D, V = len(tr["ids"]), tr["n_layers"], tr["d_ff"], tr["d_model"], tr["vocab_size"]

    if not 1 <= token_idx <= T:
        raise HTTPException(
            status_code=400,
            detail=f"token_idx {token_idx} must be in [1, {T}] for contrast attribution (<bos> at 0 has no prior decision).",
        )

    decision_pos = token_idx - 1
    A = int(chosen_id) if chosen_id is not None else int(tr["chosen_ids"][decision_pos])
    if alt_id is not None:
        B = int(alt_id)
    else:
        # Pick strongest alternative != A
        cand_b = next((int(c) for c in tr["final_top_ids"][decision_pos].tolist() if int(c) != A), int(tr["runner_ids"][decision_pos, 0]))
        B = cand_b

    if not 0 <= A < V:
        raise HTTPException(status_code=400, detail=f"chosen_id {A} is out of vocabulary range [0, {V - 1}].")
    if not 0 <= B < V:
        raise HTTPException(status_code=400, detail=f"alt_id {B} is out of vocabulary range [0, {V - 1}].")

    cache_key = (decision_pos, A, B, _vault_signature(vault))
    cached_hit = tr["contrast_cache"].get(cache_key)
    if cached_hit is not None:
        tr["contrast_cache"].move_to_end(cache_key)
        return cached_hit

    notes_map = (await fn.all_notes()).get("neurons", {})

    @torch.no_grad()
    def work() -> Dict[str, Any]:
        lm, w, index = bundle["lm"], bundle["w"], bundle["index"]
        tok = rt.tokenizer
        dev = model_device(lm)
        W_U = rt.lm_head_weight
        fn_w = rt.final_norm_weight.float().to(dev)
        softcap = ao.softcap_of(rt.hf_model)
        norm_eps = float(getattr(lm.norm, "eps", 1e-6))
        scalars = tr["scalars"]
        act_scale = index.get("act_scale")
        layer_max = tr["layer_max"]
        edited = _edited_set(vault)

        w_A = W_U[A].to(dev).float()
        w_B = W_U[B].to(dev).float()
        u_diff = fn_w * (w_A - w_B)  # V7 exact contrast unembed direction: fnw * (W_U[A] - W_U[B])
        rms_final = max(float(tr["rms_final"][decision_pos]), 1e-12)
        u_scaled = u_diff / rms_final  # [D] float32

        # Exact final logits & full-vocab probabilities for A and B
        r_last = tr["resid_post"][L - 1, decision_pos].to(dev)
        J_last = _jpp_lens_at(rt, L - 1, D, dev)
        h_last_J = (r_last.to(dtype=J_last.dtype) @ J_last.T).float()
        h_last_norm = gemma4_rms_norm(h_last_J, fn_w, eps=norm_eps).float()
        raw_logit_A = float((h_last_norm @ w_A).item())
        raw_logit_B = float((h_last_norm @ w_B).item())
        logit_A = _softcap_scalar(raw_logit_A, softcap)
        logit_B = _softcap_scalar(raw_logit_B, softcap)
        lse = float(tr["final_logsumexp"][decision_pos])
        prob_A = math.exp(max(-80.0, min(0.0, logit_A - lse)))
        prob_B = math.exp(max(-80.0, min(0.0, logit_B - lse)))
        logit_gap = logit_A - logit_B
        raw_logit_gap = raw_logit_A - raw_logit_B

        # Reuse cached H_J_norm if /token/{idx} was already run, else compute cheaply per layer below
        detail_hit = tr["detail_cache"].get(decision_pos)
        h_J_norm_cached = detail_hit["h_J_norm_cpu"].to(dev) if detail_hit is not None else None

        layers_out: List[Dict[str, Any]] = []
        all_neuron_pushes: List[Tuple[float, int, int, float, float, float]] = []
        # Tuple: (logit_push, layer, n, act, signed_score, write_size)

        k_cand = N if N <= 256 else 96
        attn_total = 0.0
        ffn_total = 0.0

        for l_i in range(L):
            s_l = float(scalars[l_i])
            J_l_raw = _jpp_lens_at(rt, l_i, D, dev)
            J_l = J_l_raw.float()
            pre_l = tr["pre"][l_i, decision_pos].to(dev).float()
            mid_l = tr["mid"][l_i, decision_pos].to(dev).float()
            post_raw = tr["resid_post"][l_i, decision_pos].to(dev)
            post_l = post_raw.float()

            # Exact V7 causal split projected through J_l onto u_diff / rms_final
            # Using dual identity <x @ J_l^T, u_scaled> == <x, u_scaled @ J_l> for exact antisymmetry & speed
            u_pull_l = u_scaled @ J_l  # [D] float32

            delta_attn_raw = s_l * (mid_l - pre_l)
            delta_ffn_raw = post_l - s_l * mid_l
            delta_rescale_raw = (s_l - 1.0) * pre_l

            attn_delta = float((delta_attn_raw @ u_pull_l).item())
            ffn_delta = float((delta_ffn_raw @ u_pull_l).item())
            rescale_delta = float((delta_rescale_raw @ u_pull_l).item())
            total_delta = attn_delta + ffn_delta
            attn_total += attn_delta
            ffn_total += ffn_delta

            if h_J_norm_cached is not None:
                h_Jn = h_J_norm_cached[l_i]
            else:
                h_Jl = (post_raw.to(dtype=J_l_raw.dtype) @ J_l_raw.T).float()
                h_Jn = gemma4_rms_norm(h_Jl, fn_w, eps=norm_eps).float()
            lg_j_A = _softcap_scalar(float((h_Jn @ w_A).item()), softcap)
            lg_j_B = _softcap_scalar(float((h_Jn @ w_B).item()), softcap)
            cum_diff = lg_j_A - lg_j_B

            layers_out.append(
                {
                    "layer": l_i,
                    "layer_1based": l_i + 1,
                    "is_global": bool(tr["is_global"][l_i]),
                    "trust_band": _trust_band(l_i, L),
                    "attn_delta": round(attn_delta, 5),
                    "ffn_delta": round(ffn_delta, 5),
                    "rescale_delta": round(rescale_delta, 5),
                    "total_delta": round(total_delta, 5),
                    "cum_jpp_logit_diff": round(cum_diff, 5),
                }
            )

            # Per-neuron exact direct logit push at layer l_i (candidate set depends ONLY on |a| -> exact antisymmetry!)
            a_vec = tr["mlp_act"][l_i, decision_pos, :].float()  # [N] CPU
            if k_cand >= N:
                cand_idx = list(range(N))
                cand_a = a_vec
            else:
                _, top_ci = torch.topk(a_vec.abs(), k=k_cand)
                cand_idx = top_ci.tolist()
                cand_a = a_vec[top_ci]

            cols = w.down_cols(l_i, cand_idx)  # [K, D] float32 on model device
            w_post = w.norm(l_i, "post_feedforward").to(cols.device)
            w_eff = cols * w_post[None, :]  # [K, D] float32
            dots = (w_eff @ u_pull_l.to(w_eff.device)).cpu()  # [K]
            col_norms = torch.linalg.vector_norm(w_eff, dim=-1).cpu()
            rms_ffn_l = max(float(tr["rms_ffn"][l_i, decision_pos]), 1e-8)

            pushes_l = (s_l / rms_ffn_l) * cand_a * dots
            ws_l = (s_l / rms_ffn_l) * cand_a.abs() * col_norms

            for ni, av, pv, wv in zip(cand_idx, cand_a.tolist(), pushes_l.tolist(), ws_l.tolist()):
                if pv != 0.0:
                    ssv = _neuron_score_scalar(av, act_scale, float(layer_max[l_i]), l_i, ni)
                    all_neuron_pushes.append((float(pv), l_i, int(ni), float(av), float(ssv), float(wv)))

        pro_a_raw = sorted([x for x in all_neuron_pushes if x[0] > 0.0], key=lambda x: -x[0])[:12]
        pro_b_raw = sorted([x for x in all_neuron_pushes if x[0] < 0.0], key=lambda x: x[0])[:12]

        enrich_reqs = [
            (l_i, ni, "+" if av >= 0.0 else "-")
            for _, l_i, ni, av, _, _ in (pro_a_raw + pro_b_raw)
        ]
        enrich_map = _enrich_neurons_batch(bundle, notes_map, edited, enrich_reqs)

        def fmt_neuron(rec: Tuple[float, int, int, float, float, float]) -> Dict[str, Any]:
            pv, l_i, ni, av, ssv, wv = rec
            face = "+" if av >= 0.0 else "-"
            enr = enrich_map[(l_i, ni, face)]
            return {
                "layer": l_i,
                "layer_1based": l_i + 1,
                "n": ni,
                "face": face,
                "act": round(av, 4),
                "score": round(abs(ssv), 4),
                "signed_score": round(ssv, 4),
                "write_size": round(wv, 4),
                "logit_push": round(pv, 5),
                **enr,
            }

        pro_chosen = [fmt_neuron(x) for x in pro_a_raw]
        pro_alt = [fmt_neuron(x) for x in pro_b_raw]

        str_A = _decode_piece(tok, A)
        str_B = _decode_piece(tok, B)
        peak_lay = max(layers_out, key=lambda item: item["total_delta"]) if layers_out else None
        top_sup = pro_chosen[0] if pro_chosen else None
        sign_word = "leads" if logit_gap >= 0 else "trails"
        parts = [
            f"{str_A!r} {sign_word} {str_B!r} by {logit_gap:+.2f} logits "
            f"({prob_A * 100:.1f}% vs {prob_B * 100:.1f}%)."
        ]
        parts.append(f"FFN layers contribute {ffn_total:+.2f} and attention contributes {attn_total:+.2f}.")
        if peak_lay is not None:
            parts.append(f"Strongest pro-{str_A!r} layer is L{peak_lay['layer_1based']} ({peak_lay['total_delta']:+.2f}).")
        if top_sup is not None:
            parts.append(
                f"Top supporting neuron: L{top_sup['layer_1based']}·n{top_sup['n']}{top_sup['face']} "
                f"({top_sup['logit_push']:+.2f})."
            )

        res = {
            "trace_id": tr["trace_id"],
            "token_idx": int(token_idx),
            "decision_pos": int(decision_pos),
            "chosen": {
                "id": A,
                "str": str_A,
                "prob": round(prob_A, 6),
                "logit": round(logit_A, 4),
            },
            "alt": {
                "id": B,
                "str": str_B,
                "prob": round(prob_B, 6),
                "logit": round(logit_B, 4),
            },
            "logit_gap": round(logit_gap, 5),
            "raw_logit_gap": round(raw_logit_gap, 5),
            "attn_total": round(attn_total, 5),
            "ffn_total": round(ffn_total, 5),
            "summary": " ".join(parts),
            "layers": layers_out,
            "pro_chosen": pro_chosen,
            "pro_alt": pro_alt,
        }
        tr["contrast_cache"][cache_key] = res
        tr["contrast_cache"].move_to_end(cache_key)
        while len(tr["contrast_cache"]) > CONTRAST_CACHE_CAP:
            tr["contrast_cache"].popitem(last=False)
        return res

    if model_device(bundle["lm"]).type == "cuda":
        assert _gpu_lock is not None
        async with _gpu_lock:
            return await asyncio.to_thread(work)
    return await asyncio.to_thread(work)


# ----------------------------------------------------------------------------------------------- GET /api/pad/neuron_trace


@router.get("/neuron_trace")
async def pad_neuron_trace(
    layer: int = Query(..., ge=0),
    n: int = Query(..., ge=0),
    trace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Return signed activations and normalized scores of neuron `(layer, n)` across all tokens in the cached trace."""
    rt, vault = _require_state()
    bundle = _helper_bundle(rt, vault)
    tr = _get_trace(trace_id)
    L, N = tr["n_layers"], tr["d_ff"]
    if not 0 <= layer < L:
        raise HTTPException(status_code=400, detail=f"Layer {layer} is out of range [0, {L - 1}].")
    if not 0 <= n < N:
        raise HTTPException(status_code=400, detail=f"Neuron {n} is out of range [0, {N - 1}].")

    notes_map = (await fn.all_notes()).get("neurons", {})
    note_entry = notes_map.get(fn.note_key(layer, n)) or {}
    act_scale = bundle["index"].get("act_scale")
    l_max = float(tr["layer_max"][layer])

    a_series = tr["mlp_act"][layer, :, n].float().tolist()
    acts = [round(float(x), 4) for x in a_series]
    scores = [round(_neuron_score_scalar(float(x), act_scale, l_max, layer, n), 4) for x in a_series]
    max_abs = round(max((abs(s) for s in scores), default=0.0), 4)

    # Target-token aligned view (idx k driven by decision_pos k - 1; idx 0 is None; next_prediction uses T - 1)
    decision_acts: List[Optional[float]] = [None] + acts[:-1]
    decision_scores: List[Optional[float]] = [None] + scores[:-1]

    return {
        "trace_id": tr["trace_id"],
        "layer": int(layer),
        "layer_1based": int(layer) + 1,
        "n": int(n),
        "name": note_entry.get("name") or None,
        "acts": acts,
        "scores": scores,
        "decision_acts": decision_acts,
        "decision_scores": decision_scores,
        "next_act": acts[-1] if acts else None,
        "next_score": scores[-1] if scores else None,
        "max_abs_score": max_abs,
    }


# ------------------------------------------------------------------------------------------ GET /api/pad/attention/{token_idx}


@router.get("/attention/{token_idx}")
async def pad_attention(
    token_idx: int,
    layer: int = Query(..., ge=0),
    trace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute attention weights for `token_idx` (1..T), cleanly aligned to query `decision_pos = token_idx - 1`."""
    rt, vault = _require_state()
    bundle = _helper_bundle(rt, vault)
    tr = _get_trace(trace_id)
    T, L = len(tr["ids"]), tr["n_layers"]
    if not 1 <= token_idx <= T:
        raise HTTPException(
            status_code=400,
            detail=f"token_idx {token_idx} is out of range [1, {T}] (<bos> at 0 has no prior decision position).",
        )
    if not 0 <= layer < L:
        raise HTTPException(status_code=400, detail=f"Layer {layer} is out of range [0, {L - 1}].")

    decision_pos = token_idx - 1

    def work() -> Dict[str, Any]:
        cap = tr.get("head_cap")
        if cap is None:
            lm = bundle["lm"]
            dev = model_device(lm)
            bos_id = getattr(rt.tokenizer, "bos_token_id", None)
            x = torch.tensor([tr["ids"]], dtype=torch.long, device=dev)
            keep = ao._Keep()
            keep.mask = ao.keep_mask(x, None, bos_id, True)
            with torch.no_grad(), ao.installed(lm, tr.get("iv"), keep):
                cap = ao.capture_heads(lm, tr["ids"], bundle["w"])
            tr["head_cap"] = cap

        shape = bundle["shapes"][layer]
        patterns = ao.layer_patterns(cap, shape)  # [H, T, T]
        row = patterns[:, decision_pos, : decision_pos + 1]  # [H, decision_pos + 1]
        mean_weights = [round(float(x), 5) for x in row.mean(dim=0).tolist()]

        heads_info: List[Dict[str, Any]] = []
        for h_idx in range(shape.n_heads):
            w_h = row[h_idx]
            peak_pos = int(w_h.argmax().item())
            peak_weight = float(w_h[peak_pos].item())
            heads_info.append(
                {
                    "head": h_idx,
                    "peak_pos": peak_pos,
                    "peak_weight": round(peak_weight, 5),
                    "weights": [round(float(x), 5) for x in w_h.tolist()],
                }
            )
        heads_info.sort(key=lambda item: -item["peak_weight"])
        top_heads = heads_info[: min(len(heads_info), 12)]

        return {
            "trace_id": tr["trace_id"],
            "token_idx": int(token_idx),
            "decision_pos": int(decision_pos),
            "layer": int(layer),
            "layer_1based": int(layer) + 1,
            "is_global": (shape.kind == "full"),
            "n_heads": int(shape.n_heads),
            "mean_weights": mean_weights,
            "top_heads": top_heads,
        }

    if tr.get("head_cap") is not None:
        return await asyncio.to_thread(work)

    assert _gpu_lock is not None
    async with _gpu_lock:
        try:
            return await asyncio.to_thread(work)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except torch.cuda.OutOfMemoryError as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise HTTPException(status_code=400, detail="GPU ran out of memory capturing attention heads.") from exc
        except RuntimeError as exc:
            if cpu_memory.is_cpu_oom(exc):
                raise HTTPException(status_code=400, detail=cpu_memory.plain(exc, "this attention reading")) from exc
            raise
