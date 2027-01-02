"""Lightweight PyTorch SDPA drop-in shim for `flash_attn` on NVIDIA GB10 (sm_121a).

Allows importing `inference.model.magi2` and `inference.model.ear_vae` without
building FlashAttention-2/3 from source on aarch64 Blackwell sm_121a, while
the DiT attention path uses native cuDNN 9.19 zero-copy GQA (`sm120_attn_mhc`).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes=None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    """[B, S, H, D] -> [B, S, H, D] using PyTorch native SDPA (cuDNN/Flash/Math)."""
    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2)
    vt = v.transpose(1, 2)
    needs_gqa = qt.shape[1] != kt.shape[1]
    if needs_gqa:
        try:
            out = F.scaled_dot_product_attention(
                qt, kt, vt, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale, enable_gqa=True
            )
        except TypeError:
            repeat = qt.shape[1] // kt.shape[1]
            out = F.scaled_dot_product_attention(
                qt,
                kt.repeat_interleave(repeat, dim=1),
                vt.repeat_interleave(repeat, dim=1),
                dropout_p=dropout_p,
                is_causal=causal,
                scale=softmax_scale,
            )
    else:
        out = F.scaled_dot_product_attention(
            qt, kt, vt, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale
        )
    out = out.transpose(1, 2)
    if return_attn_probs:
        return out, None, None
    return out


__all__ = ["flash_attn_func"]
