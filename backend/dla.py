"""Exact, lens-free Direct Logit Attribution (`backend/dla.py`).

Decomposes why the model prefers `target_word` over `foil_word` at the final
prediction position using the exact unembedding difference:

    dir_vec = (final_norm_weight * (W_U[target] - W_U[foil])) / rms(h_final)

with ZERO J++ lens involved (bypassing base-fitted J++ Fault 9).

Gemma 4 decoder layers obey:
    h_mid_l  = h_pre_l + post_attention_layernorm(attn(input_layernorm(h_pre_l)))
    h_post_l = s_l * (h_mid_l + post_feedforward_layernorm(W_down_l @ mlp_act_l))

Multiplying each layer's writes by the downstream `layer_scalar` carry product
`carry_l = prod_{k=l+1}^{L-1} s_k` yields an exact telescoping decomposition of
the final residual stream:

    h_final = (prod_{k=0}^{L-1} s_k) * h_pre_0
            + sum_l carry_l * s_l * (h_mid_l - h_pre_l)          [Attention]
            + sum_l carry_l * (h_post_l - s_l * h_mid_l)         [FFN]

Projecting onto `dir_vec` gives:
    embed_contrib + sum_l (attn_delta_l + ffn_delta_l) == raw_logit(target) - raw_logit(foil)

and within each layer l, every FFN neuron n's exact direct logit contribution:
    logit_delta_{l,n} = act_{l,n} * ((W_down_l[:, n] * w_post_l * (carry_l * s_l / rms(y_l))) @ dir_vec)
sums over all neurons n in 0..d_ff-1 to `ffn_delta_l`.

Works dynamically on both 60-layer Gemma-4-31B (W4A16 / GGUF) and the 6-layer
CPU stand-in (`scripts/atlas_stand_in.py`).
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend import atlas as atlas_routes
from backend import atlas_ops as ao
from backend import cpu_memory
from backend import field_notes as fn
from backend.atlas_index import AtlasIndex
from backend.causal_check import language_model, model_device
from backend.engine_runtime import MAX_SWEEP_POSITIONS
from backend.label_gate import LABEL_MIN_LAYER
from backend.runtime_factory import weights_card

_VOCAB_CHUNK = 8192
_COL_CHUNK = 2048


def _decode_piece(tokenizer: Any, token_id: int) -> str:
    return tokenizer.decode([int(token_id)], clean_up_tokenization_spaces=False)


def _softcap_scalar(val: float, softcap: Optional[float]) -> float:
    if softcap is not None and softcap > 0.0:
        return math.tanh(val / float(softcap)) * float(softcap)
    return val


def _softcap_tensor(x: torch.Tensor, softcap: Optional[float]) -> torch.Tensor:
    if softcap is not None and softcap > 0.0:
        return torch.tanh(x / float(softcap)) * float(softcap)
    return x


def resolve_single_token(
    tokenizer: Any,
    word_or_id: Union[str, int],
    vocab_size: int,
    *,
    role: str = "target_word",
) -> Tuple[int, str]:
    """Resolve a word string or integer token ID to a single vocabulary token ID.

    Tries space-prefixed mid-sentence form first (matching Theodolite landmarks
    and contrast resolution), unless the caller explicitly included leading
    whitespace (e.g. ``" eight"`` or ``" "``), in which case that exact form is
    tried first. Refuses multi-piece strings cleanly rather than silently
    substituting a prefix piece.
    """
    if isinstance(word_or_id, int) and not isinstance(word_or_id, bool):
        tid = int(word_or_id)
        if not 0 <= tid < vocab_size:
            raise ValueError(f"{role} token id {tid} is out of vocabulary range [0, {vocab_size - 1}].")
        return tid, _decode_piece(tokenizer, tid)

    raw = str(word_or_id)
    if raw == "":
        raise ValueError(f"{role} must be a non-empty word or token ID.")

    stripped = raw.strip()
    candidates: List[str] = []
    if raw != raw.lstrip() or not stripped:
        candidates.append(raw)
    if stripped:
        candidates.append(f" {stripped}")
        candidates.append(stripped)
    candidates.append(raw)

    tried: Dict[str, List[str]] = {}
    for form in dict.fromkeys(candidates):
        ids = tokenizer.encode(form, add_special_tokens=False)
        if len(ids) == 1:
            tid = int(ids[0])
            if 0 <= tid < vocab_size:
                return tid, _decode_piece(tokenizer, tid)
        tried[form] = [_decode_piece(tokenizer, int(i)) for i in ids]

    sample_form = next(iter(tried))
    pieces = tried[sample_form]
    raise ValueError(
        f'{role} "{raw}" does not encode to a single word-piece '
        f'(e.g. "{sample_form}" splits into {pieces}). '
        "Direct logit attribution compares two single next-token candidates; pass a single word-piece."
    )


def _lookup_neuron_meta(
    layer: int,
    n: int,
    face: str,
    *,
    tokenizer: Any,
    notes_map: Optional[Mapping[str, Any]],
    index: Optional[AtlasIndex],
    census_cache: Dict[int, Mapping[int, Any]],
    model_id: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(name, label)`` from kept field notes and any built Atlas indexes (zero J++ compute)."""
    note_name: Optional[str] = None
    if notes_map is not None:
        entry = notes_map.get(fn.note_key(layer, n)) or {}
        if isinstance(entry, Mapping):
            note_name = entry.get("name") or None
    else:
        entry = fn.peek_neuron(layer, n) or {}
        note_name = entry.get("name") or None

    if layer not in census_cache:
        try:
            census_cache[layer] = atlas_routes.census_words(layer, model_id)
        except Exception:
            census_cache[layer] = {}
    census_list = list(census_cache[layer].get(n, []))

    steer_words: List[str] = []
    lens_words: List[str] = []
    held_back = layer < LABEL_MIN_LAYER

    if index is not None:
        try:
            st = index.get("steer_lens")
            if st is not None and not index.steer_weak(layer):
                side = "up" if face == "+" else "down"
                shared = (index.steer_common(layer) or {}).get(side) or {}
                steer_ids = [int(t) for t in st[side][layer, n] if int(t) not in shared][:4]
                steer_words = [_decode_piece(tokenizer, tid) for tid in steer_ids]
        except Exception:
            steer_words = []
        try:
            l_ids = index.face_ids(layer, n, face, "lens", 4)
            if l_ids:
                check = index.face_check(layer, n, face, edited=False)
                held_back = bool(check["held_back"]) if check is not None else (layer < LABEL_MIN_LAYER)
                if not held_back:
                    lens_words = [_decode_piece(tokenizer, int(t)) for t in l_ids[:4]]
        except Exception:
            lens_words = []

    label: Optional[str] = note_name
    if not label and census_list:
        label = ", ".join(census_list[:3])
    elif not label and steer_words:
        label = ", ".join(steer_words[:3])
    elif not label and lens_words and not held_back:
        label = ", ".join(lens_words[:3])

    return note_name, label


def _build_summary(
    *,
    target_str: str,
    foil_str: str,
    final_logit_gap: float,
    raw_logit_gap: float,
    target_prob: float,
    foil_prob: float,
    attn_total: float,
    ffn_total: float,
    embed_contrib: float,
    layers: Sequence[Dict[str, Any]],
    top_pro_target: Sequence[Dict[str, Any]],
    top_pro_foil: Sequence[Dict[str, Any]],
) -> str:
    sign_word = "leads" if final_logit_gap >= 0.0 else "trails"
    lead_part = (
        f"{target_str!r} {sign_word} {foil_str!r} by {final_logit_gap:+.2f} logits "
        f"({target_prob * 100:.1f}% vs {foil_prob * 100:.1f}%)."
    )

    # Which subblock family drove the gap in the direction of the winning token?
    gap_sign = 1.0 if raw_logit_gap >= 0.0 else -1.0
    attn_aligned = attn_total * gap_sign
    ffn_aligned = ffn_total * gap_sign
    if ffn_aligned > attn_aligned * 1.15 and ffn_aligned > 0:
        driver = f"FFN blocks drove the choice ({ffn_total:+.2f} FFN vs {attn_total:+.2f} Attention; embed {embed_contrib:+.2f})."
    elif attn_aligned > ffn_aligned * 1.15 and attn_aligned > 0:
        driver = f"Attention drove the choice ({attn_total:+.2f} Attention vs {ffn_total:+.2f} FFN; embed {embed_contrib:+.2f})."
    else:
        driver = f"Attention ({attn_total:+.2f}) and FFN ({ffn_total:+.2f}) jointly shaped the margin (embed {embed_contrib:+.2f})."

    parts = [lead_part, driver]
    if layers:
        peak_pro = max(layers, key=lambda x: x["total_delta"])
        peak_con = min(layers, key=lambda x: x["total_delta"])
        if peak_pro["total_delta"] > 0 and peak_con["total_delta"] < 0:
            parts.append(
                f"Peak pro-{target_str!r} layer is L{peak_pro['layer_1based']} ({peak_pro['total_delta']:+.2f}); "
                f"strongest pro-{foil_str!r} layer is L{peak_con['layer_1based']} ({peak_con['total_delta']:+.2f})."
            )
        else:
            peak_abs = max(layers, key=lambda x: abs(x["total_delta"]))
            parts.append(f"Peak layer is L{peak_abs['layer_1based']} ({peak_abs['total_delta']:+.2f}).")

    deciding = top_pro_target[0] if (final_logit_gap >= 0.0 and top_pro_target) else (
        top_pro_foil[0] if top_pro_foil else (top_pro_target[0] if top_pro_target else None)
    )
    if deciding is not None:
        tag = f"L{deciding['layer_1based']} N{deciding['n']}{deciding['face']}"
        desc = deciding.get("name") or deciding.get("label")
        desc_s = f" ({desc})" if desc else ""
        parts.append(f"Top deciding FFN neuron: {tag}{desc_s} at {deciding['logit_delta']:+.3f} logits.")

    parts.append("Computed via exact lens-free unembedding projection (no J++ lens).")
    return " ".join(parts)


@torch.no_grad()
def compute_dla(
    runtime: Any,
    prompt: str,
    target_word: Optional[Union[str, int]] = None,
    foil_word: Optional[Union[str, int]] = None,
    *,
    chat: bool = True,
    system: str = "",
    assistant_prefix: str = "",
    thinking: bool = False,
    top_neurons: int = 12,
    notes_map: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute exact, lens-free Direct Logit Attribution at the final prediction position.

    Runs ONE forward pass on `runtime`, capturing per-layer Attention writes,
    FFN writes, `post_feedforward_layernorm` RMS scales, and GeGLU `mlp_act`
    at the last prompt position, then projects directly onto the exact final
    unembedding contrast direction `fn_w * (W_U[target] - W_U[foil]) / rms(h_final)`.

    If `target_word` is omitted/blank, defaults to the model's #1 next token.
    If `foil_word` is omitted/blank, defaults to the #2 competing next token
    (or #1 if `target_word` is not #1).
    """
    t0 = time.perf_counter()
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

    lm = language_model(runtime.hf_model)
    w = ao.Weights(lm, runtime)
    tok = runtime.tokenizer
    dev = model_device(lm)
    W_U = runtime.lm_head_weight
    fn_w = runtime.final_norm_weight.to(dev).float()
    norm_eps = float(getattr(lm.norm, "eps", 1e-6))
    softcap = ao.softcap_of(runtime.hf_model)

    L = w.n_layers
    N = w.d_ff
    D = w.d_model
    V = int(W_U.shape[0])
    if V < 2:
        raise ValueError("Vocabulary must contain at least 2 tokens for Direct Logit Attribution.")

    k_top = max(1, min(int(top_neurons), 100))

    # Pre-validate explicitly provided target/foil words before touching the GPU
    target_id: Optional[int] = None
    foil_id: Optional[int] = None
    if target_word is not None and (not isinstance(target_word, str) or target_word != ""):
        if not (isinstance(target_word, str) and not target_word.strip() and len(target_word) == 0):
            target_id, _ = resolve_single_token(tok, target_word, V, role="target_word")
    if foil_word is not None and (not isinstance(foil_word, str) or foil_word != ""):
        foil_id, _ = resolve_single_token(tok, foil_word, V, role="foil_word")
    if target_id is not None and foil_id is not None and target_id == foil_id:
        tok_s = _decode_piece(tok, target_id)
        raise ValueError(
            f"target_word and foil_word both resolve to the same token {tok_s!r} (id {target_id}). "
            "Choose two distinct tokens to compare."
        )

    composed = runtime.compose_prompt(
        prompt,
        chat=bool(chat),
        system=system or None,
        assistant_prefix=assistant_prefix or "",
        thinking=bool(thinking),
    )
    ids = runtime.tokenize_prompt(composed)
    if not ids:
        raise ValueError("Prompt tokenized to zero tokens.")
    if len(ids) > MAX_SWEEP_POSITIONS:
        raise ValueError(
            f"Prompt has {len(ids)} word-pieces, exceeding the maximum of {MAX_SWEEP_POSITIONS}. Shorten the prompt."
        )

    cpu_memory.ensure(
        lm,
        cpu_memory.forward_need(lm, 1, len(ids), logit_rows=1),
        "Direct logit attribution",
        "shorten the prompt",
    )

    # Single forward pass capturing only the final position [-1] at every layer
    pre_cpu: List[Optional[torch.Tensor]] = [None] * L
    mid_cpu: List[Optional[torch.Tensor]] = [None] * L
    post_cpu: List[Optional[torch.Tensor]] = [None] * L
    mlp_act_cpu: List[Optional[torch.Tensor]] = [None] * L
    rms_ffn: List[float] = [1.0] * L

    x = torch.tensor([ids], dtype=torch.long, device=dev)
    hooks = []
    try:
        for l_idx, layer in enumerate(lm.layers):
            eps_post_l = float(getattr(layer.post_feedforward_layernorm, "eps", 1e-6))

            def pre_hook(_m: nn.Module, args: Tuple[Any, ...], li: int = l_idx) -> None:
                pre_cpu[li] = args[0][0, -1].detach().float().cpu()

            def mid_hook(_m: nn.Module, args: Tuple[Any, ...], li: int = l_idx) -> None:
                mid_cpu[li] = args[0][0, -1].detach().float().cpu()

            def act_hook(_m: nn.Module, args: Tuple[Any, ...], li: int = l_idx) -> None:
                mlp_act_cpu[li] = args[0][0, -1].detach().float().cpu()

            def post_ffn_pre_hook(
                _m: nn.Module,
                args: Tuple[Any, ...],
                li: int = l_idx,
                eps_p: float = eps_post_l,
            ) -> None:
                y = args[0][0, -1].detach().float()
                rms_ffn[li] = float(torch.sqrt(y.pow(2).mean() + eps_p).item())

            def post_hook(_m: nn.Module, _args: Tuple[Any, ...], out: Any, li: int = l_idx) -> None:
                h = out[0] if isinstance(out, tuple) else out
                post_cpu[li] = h[0, -1].detach().float().cpu()

            hooks.append(layer.register_forward_pre_hook(pre_hook))
            hooks.append(layer.pre_feedforward_layernorm.register_forward_pre_hook(mid_hook))
            hooks.append(layer.mlp.down_proj.register_forward_pre_hook(act_hook))
            hooks.append(layer.post_feedforward_layernorm.register_forward_pre_hook(post_ffn_pre_hook))
            hooks.append(layer.register_forward_hook(post_hook))

        out = lm(input_ids=x, attention_mask=None, use_cache=False)
        del out
    finally:
        for h in hooks:
            h.remove()

    # Final state, exact RMSNorm scale, and chunked fp32 logits
    h_final_cpu = post_cpu[L - 1]
    assert h_final_cpu is not None
    h_final = h_final_cpu.to(dev)
    rms_final = float(torch.sqrt(h_final.pow(2).mean() + norm_eps).item())
    h_final_norm = (h_final / max(rms_final, 1e-12)) * fn_w

    raw_logits = torch.empty(V, dtype=torch.float32, device=dev)
    for s in range(0, V, _VOCAB_CHUNK):
        e = min(s + _VOCAB_CHUNK, V)
        raw_logits[s:e] = h_final_norm @ W_U[s:e].to(dev).float().T

    logits = _softcap_tensor(raw_logits, softcap)
    probs = F.softmax(logits, dim=-1)

    k_next = min(5, V)
    top_p, top_i = torch.topk(probs, k=k_next)
    top_l = logits.gather(0, top_i)
    top_next_ids = [int(i) for i in top_i.cpu().tolist()]
    top_next_tokens = [
        {
            "id": int(tid),
            "token": _decode_piece(tok, int(tid)),
            "prob": round(float(pr), 6),
            "logit": round(float(lg), 4),
        }
        for tid, pr, lg in zip(top_next_ids, top_p.cpu().tolist(), top_l.cpu().tolist())
    ]

    # Fill omitted target/foil cleanly from the live next-token distribution
    if target_id is None:
        target_id = top_next_ids[0]
    if foil_id is None:
        foil_id = next((tid for tid in top_next_ids if tid != target_id), (target_id + 1) % V)

    if target_id == foil_id:
        tok_s = _decode_piece(tok, target_id)
        raise ValueError(f"target_word and foil_word both resolved to {tok_s!r} (id {target_id}).")

    target_str = _decode_piece(tok, target_id)
    foil_str = _decode_piece(tok, foil_id)

    raw_logit_t = float(raw_logits[target_id].item())
    raw_logit_f = float(raw_logits[foil_id].item())
    logit_t = float(logits[target_id].item())
    logit_f = float(logits[foil_id].item())
    target_prob = float(probs[target_id].item())
    foil_prob = float(probs[foil_id].item())
    target_rank = int((logits > logits[target_id]).sum().item()) + 1
    foil_rank = int((logits > logits[foil_id]).sum().item()) + 1
    final_logit_gap = logit_t - logit_f
    raw_logit_gap = raw_logit_t - raw_logit_f
    del raw_logits, logits, probs

    # Exact lens-free unembedding difference scaled through final RMSNorm
    u_diff = fn_w * (W_U[target_id].to(dev).float() - W_U[foil_id].to(dev).float())
    dir_vec = u_diff / max(rms_final, 1e-12)  # [D] float32 on dev

    # Exact Gemma-4 downstream layer_scalar carry products: carry[l] = prod_{k=l+1}^{L-1} s_k
    scalars = [float(s) for s in w.scalars.tolist()]
    carry = [1.0] * L
    for l_idx in range(L - 2, -1, -1):
        carry[l_idx] = carry[l_idx + 1] * scalars[l_idx + 1]
    total_scalar_prod = carry[0] * scalars[0]

    pre0 = pre_cpu[0]
    assert pre0 is not None
    embed_contrib = float(((total_scalar_prod * pre0.to(dev)) @ dir_vec).item())

    shapes = [ao.attn_shape(lm, l_idx) for l_idx in range(L)]

    layers_out: List[Dict[str, Any]] = []
    pro_target_pool: List[Tuple[float, int, int, float]] = []  # (logit_delta, layer, n, act)
    pro_foil_pool: List[Tuple[float, int, int, float]] = []

    attn_total = 0.0
    ffn_total = 0.0
    cum = embed_contrib

    for l_idx in range(L):
        s_l = scalars[l_idx]
        c_l = carry[l_idx]
        eff_s = c_l * s_l

        pre_l = pre_cpu[l_idx].to(dev)  # type: ignore[union-attr]
        mid_l = mid_cpu[l_idx].to(dev)  # type: ignore[union-attr]
        post_l = post_cpu[l_idx].to(dev)  # type: ignore[union-attr]

        attn_write = eff_s * (mid_l - pre_l)
        ffn_write = c_l * (post_l - s_l * mid_l)

        attn_delta = float((attn_write @ dir_vec).item())
        ffn_delta = float((ffn_write @ dir_vec).item())
        total_delta = attn_delta + ffn_delta

        attn_total += attn_delta
        ffn_total += ffn_delta
        cum += total_delta

        layers_out.append(
            {
                "layer": l_idx,
                "layer_1based": l_idx + 1,
                "is_global": shapes[l_idx].kind == "full",
                "layer_scalar": round(s_l, 5),
                "carry_scalar": round(c_l, 6),
                "attn_delta": round(attn_delta, 5),
                "ffn_delta": round(ffn_delta, 5),
                "total_delta": round(total_delta, 5),
                "cum_margin": round(cum, 5),
            }
        )

        # Exact per-neuron direct logit contribution over ALL d_ff neurons in layer l_idx
        a_l = mlp_act_cpu[l_idx]
        assert a_l is not None
        w_post = w.norm(l_idx, "post_feedforward").to(dev)
        v_l = (w_post * dir_vec) * (eff_s / max(rms_ffn[l_idx], 1e-12))

        w_down = w.w_down(l_idx)  # [D, N] (vault overlays included)
        v_l_dev = v_l.to(device=w_down.device, dtype=torch.float32)
        dots = torch.empty(N, dtype=torch.float32, device=w_down.device)
        for c0 in range(0, N, _COL_CHUNK):
            c1 = min(c0 + _COL_CHUNK, N)
            dots[c0:c1] = v_l_dev @ w_down[:, c0:c1].float()
        del w_down

        neuron_deltas = a_l * dots.cpu()  # [N] float32 on CPU
        k_take = min(k_top, N)

        pos_vals, pos_idx = torch.topk(neuron_deltas, k=k_take, largest=True)
        for dv, ni in zip(pos_vals.tolist(), pos_idx.tolist()):
            if dv > 0.0:
                pro_target_pool.append((float(dv), l_idx, int(ni), float(a_l[ni].item())))

        neg_vals, neg_idx = torch.topk(neuron_deltas, k=k_take, largest=False)
        for dv, ni in zip(neg_vals.tolist(), neg_idx.tolist()):
            if dv < 0.0:
                pro_foil_pool.append((float(dv), l_idx, int(ni), float(a_l[ni].item())))

    # Deterministic tie-breaking keeps exact antisymmetry under target <-> foil swap
    pro_target_pool.sort(key=lambda item: (-item[0], item[1], item[2]))
    pro_foil_pool.sort(key=lambda item: (item[0], item[1], item[2]))
    top_pro_target_raw = pro_target_pool[:k_top]
    top_pro_foil_raw = pro_foil_pool[:k_top]

    # Enrich winning neurons from kept field notes + any built Atlas indexes (zero J++ compute)
    model_id = getattr(runtime, "model_id", None)
    index: Optional[AtlasIndex] = None
    try:
        index = AtlasIndex(model=model_id, shape=(L, N), weights=weights_card(runtime))
    except Exception:
        index = None
    census_cache: Dict[int, Mapping[int, Any]] = {}

    def format_neuron(rec: Tuple[float, int, int, float]) -> Dict[str, Any]:
        delta_v, li, ni, act_v = rec
        face = "+" if act_v >= 0.0 else "-"
        name_s, label_s = _lookup_neuron_meta(
            li,
            ni,
            face,
            tokenizer=tok,
            notes_map=notes_map,
            index=index,
            census_cache=census_cache,
            model_id=model_id,
        )
        return {
            "layer": li,
            "layer_1based": li + 1,
            "n": ni,
            "face": face,
            "act": round(act_v, 4),
            "logit_delta": round(delta_v, 5),
            "name": name_s,
            "label": label_s,
        }

    top_pro_target = [format_neuron(r) for r in top_pro_target_raw]
    top_pro_foil = [format_neuron(r) for r in top_pro_foil_raw]

    recon_err = abs((embed_contrib + attn_total + ffn_total) - raw_logit_gap)
    summary = _build_summary(
        target_str=target_str,
        foil_str=foil_str,
        final_logit_gap=final_logit_gap,
        raw_logit_gap=raw_logit_gap,
        target_prob=target_prob,
        foil_prob=foil_prob,
        attn_total=attn_total,
        ffn_total=ffn_total,
        embed_contrib=embed_contrib,
        layers=layers_out,
        top_pro_target=top_pro_target,
        top_pro_foil=top_pro_foil,
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    read_tid = int(ids[-1])
    return {
        "lens_free": True,
        "prompt": prompt,
        "chat": bool(chat),
        "system": system or None,
        "assistant_prefix": assistant_prefix or "",
        "thinking": bool(thinking),
        "n_tokens": len(ids),
        "read_token_id": read_tid,
        "read_token": _decode_piece(tok, read_tid),
        "n_layers": L,
        "d_model": D,
        "d_ff": N,
        "softcap": softcap,
        "target": {
            "id": target_id,
            "token": target_str,
            "logit": round(logit_t, 5),
            "raw_logit": round(raw_logit_t, 5),
            "prob": round(target_prob, 6),
            "rank": target_rank,
        },
        "foil": {
            "id": foil_id,
            "token": foil_str,
            "logit": round(logit_f, 5),
            "raw_logit": round(raw_logit_f, 5),
            "prob": round(foil_prob, 6),
            "rank": foil_rank,
        },
        "top_next_tokens": top_next_tokens,
        "final_logit_gap": round(final_logit_gap, 5),
        "raw_logit_gap": round(raw_logit_gap, 5),
        "target_prob": round(target_prob, 6),
        "foil_prob": round(foil_prob, 6),
        "attn_total": round(attn_total, 5),
        "ffn_total": round(ffn_total, 5),
        "embed_contrib": round(embed_contrib, 5),
        "reconstruction_error": round(recon_err, 6),
        "layers": layers_out,
        "top_pro_target": top_pro_target,
        "top_pro_foil": top_pro_foil,
        "summary": summary,
        "elapsed_ms": round(elapsed_ms, 1),
    }
