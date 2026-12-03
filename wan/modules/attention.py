# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import warnings

import torch

try:
    import flash_attn_interface

    def is_hopper_gpu():
        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability()
            return major >= 9  # Hopper is compute capability 9.0
        return False
    FLASH_ATTN_3_AVAILABLE = is_hopper_gpu()
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

__all__ = [
    'flash_attention',
    'attention',
]

_HALF_DTYPES = (torch.float16, torch.bfloat16)


def flash_attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    version=None,
):
    # q: [B, Lq, Nq, C1], k: [B, Lk, Nk, C1], v: [B, Lk, Nk, C2]; q_lens / k_lens: [B] valid lengths.
    # `dtype` is only applied to inputs that are not already half precision.
    assert dtype in _HALF_DTYPES
    assert q.device.type == 'cuda' and q.size(-1) <= 256
    b, lq, lk, out_dtype = q.size(0), q.size(1), k.size(1), q.dtype

    def pack(x, lens):
        x = x.flatten(0, 1) if lens is None else torch.cat([u[:n] for u, n in zip(x, lens)])
        return x if x.dtype in _HALF_DTYPES else x.to(dtype)

    def offsets(lens, full_length):
        if lens is None:
            lens = torch.tensor([full_length] * b, dtype=torch.int32).to(device=q.device, non_blocking=True)
        return torch.cat([lens.new_zeros([1]), lens]).cumsum(0, dtype=torch.int32).to(q.device, non_blocking=True)

    q, k, v = pack(q, q_lens), pack(k, k_lens), pack(v, k_lens)
    q = q.to(v.dtype)
    k = k.to(v.dtype)
    if q_scale is not None:
        q = q * q_scale

    if version is not None and version == 3 and not FLASH_ATTN_3_AVAILABLE:
        warnings.warn(
            'Flash attention 3 is not available, use flash attention 2 instead.'
        )

    shared = dict(
        q=q, k=k, v=v,
        cu_seqlens_q=offsets(q_lens, lq),
        cu_seqlens_k=offsets(k_lens, lk),
        max_seqlen_q=lq,
        max_seqlen_k=lk,
        softmax_scale=softmax_scale,
        causal=causal,
        deterministic=deterministic,
    )
    if (version is None or version == 3) and FLASH_ATTN_3_AVAILABLE:
        # FA3 has no dropout_p / window_size
        x = flash_attn_interface.flash_attn_varlen_func(**shared)
    else:
        assert FLASH_ATTN_2_AVAILABLE
        x = flash_attn.flash_attn_varlen_func(dropout_p=dropout_p, window_size=window_size, **shared)
    return x.unflatten(0, (b, lq)).type(out_dtype)


def attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    fa_version=None,
):
    if FLASH_ATTN_2_AVAILABLE or FLASH_ATTN_3_AVAILABLE:
        return flash_attention(
            q=q, k=k, v=v, q_lens=q_lens, k_lens=k_lens, dropout_p=dropout_p,
            softmax_scale=softmax_scale, q_scale=q_scale, causal=causal,
            window_size=window_size, deterministic=deterministic, dtype=dtype,
            version=fa_version,
        )
    if q_lens is not None or k_lens is not None:
        warnings.warn(
            'Padding mask is disabled when using scaled_dot_product_attention. It can have a significant impact on performance.'
        )
    q, k, v = (x.transpose(1, 2).to(dtype) for x in (q, k, v))
    out = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=None, is_causal=causal, dropout_p=dropout_p)
    return out.transpose(1, 2).contiguous()
