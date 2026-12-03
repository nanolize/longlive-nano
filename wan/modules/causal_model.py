# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

from utils.debug_option import DEBUG
from wan.modules.attention import attention
from wan.modules.model import (
    WAN_CROSSATTENTION_CLASSES,
    WanLayerNorm,
    WanModel,
    _build_backbone,
    _embed_context,
    _embed_video,
    _feed_forward,
    _qk_norm,
    _rotate,
    _run_block,
    rope_apply,
    sinusoidal_embedding_1d,
)

# The 1.3B channel / head layout only works with flex attention under max-autotune
# (https://github.com/pytorch/pytorch/issues/133254).
flex_attention = torch.compile(
    flex_attention, dynamic=False, mode="max-autotune-no-cudagraphs")


def causal_rope_apply(x, grid_sizes, freqs, start_frame=0):
    return _rotate(x, grid_sizes, freqs, start_frame)


class CausalWanSelfAttention(nn.Module):
    # False: keys are cached already rotated at their absolute frame position.
    # True (infinity variant): keys are cached unrotated and rotated on every call at their
    # position inside the current window, so positions never exceed the window length.
    relative_rope = False

    def __init__(self,
                 dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.qk_norm = qk_norm
        self.eps = eps
        # local_attn_size may be a sequence (e.g. an OmegaConf list); the largest window counts
        if isinstance(local_attn_size, int) or not hasattr(local_attn_size, "__iter__"):
            sizes = [int(local_attn_size)]
        else:
            sizes = [int(size) for size in local_attn_size]
        windows = [size for size in sizes if size != -1]
        # in tokens; 1560 tokens per latent frame, 32760 = 21 frames when attention is global
        self.max_attention_size = max(windows) * 1560 if windows else 32760

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = _qk_norm(dim, eps, qk_norm)
        self.norm_k = _qk_norm(dim, eps, qk_norm)

    def forward(
        self,
        x,
        seq_lens,
        grid_sizes,
        freqs,
        block_mask,
        kv_cache=None,
        current_start=0,
        cache_start=None,
        sink_recache_after_switch=False
    ):
        # x: [B, L, C]. With kv_cache (dict "k", "v": [B, cache_len, N, D] and the 1-element
        # tensors "global_end_index", "local_end_index") the cache is read but not modified:
        # returns (out, (current_end, local_end_index, update)), where update describes the
        # pending roll / insertion for CausalWanModel._apply_cache_updates.
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, s, n, d)
        k = self.norm_k(self.k(x)).view(b, s, n, d)
        v = self.v(x).view(b, s, n, d)

        if kv_cache is None:
            # teacher forcing feeds clean and noisy halves that share the same positions
            halves = 2 if s == seq_lens[0].item() * 2 else 1

            def rotate(tokens):
                return torch.cat(
                    [rope_apply(part, grid_sizes, freqs).type_as(v) for part in tokens.chunk(halves, dim=1)], dim=1)

            # flex attention needs a length that is a multiple of 128
            pad = math.ceil(s / 128) * 128 - s
            query, key, value = (F.pad(tokens, (0, 0, 0, 0, 0, pad)).transpose(2, 1)
                                 for tokens in (rotate(q), rotate(k), v))
            out = flex_attention(query=query, key=key, value=value, block_mask=block_mask)
            return self.o(out[:, :, :-pad].transpose(2, 1).flatten(2))

        frame_seqlen = math.prod(grid_sizes[0][1:]).item()
        current_end = current_start + s
        sink_tokens = self.sink_size * frame_seqlen
        cache_size = kv_cache["k"].shape[1]
        global_end = kv_cache["global_end_index"].item()
        local_end = kv_cache["local_end_index"].item()

        # a call that ends inside what is already cached recomputes those frames
        is_recompute = current_end <= global_end and current_start > 0
        # a full local window makes room by dropping its oldest tokens after the sink frames
        roll = None
        if self.local_attn_size != -1 and current_end > global_end and s + local_end > cache_size:
            evicted = s + local_end - cache_size
            roll = (sink_tokens, evicted, local_end - evicted - sink_tokens)
            local_end -= evicted
        local_end += current_end - global_end
        local_start = local_end - s

        if self.relative_rope:
            new_k = k
        else:
            start_frame = current_start // frame_seqlen
            q = causal_rope_apply(q, grid_sizes, freqs, start_frame=start_frame).type_as(v)
            new_k = causal_rope_apply(k, grid_sizes, freqs, start_frame=start_frame).type_as(v)

        # sink frames are write-protected while recomputing, except right after a prompt switch
        write_start = local_start
        if is_recompute and not (sink_recache_after_switch and roll is None):
            write_start = max(local_start, sink_tokens)
        offset = max(0, write_start - local_start)
        write_len = max(0, local_end - write_start)
        new_k = new_k[:, offset:offset + write_len]
        new_v = v[:, offset:offset + write_len]

        keys, values = kv_cache["k"].clone(), kv_cache["v"].clone()
        for cached in (keys, values):
            _roll(cached, roll)
        if write_len > 0:
            keys[:, write_start:local_end] = new_k
            values[:, write_start:local_end] = new_v

        if self.relative_rope:
            num_new_frames = grid_sizes[0][0].item()
            first = local_start // frame_seqlen if roll is None else self.local_attn_size - num_new_frames
            q = _rotate(q, grid_sizes, freqs,
                        torch.arange(first, first + num_new_frames, device=q.device)).type_as(v)
            cached_frames = local_end // frame_seqlen
            cached_grid = grid_sizes.clone()
            cached_grid[0, 0] = cached_frames
            keys = _rotate(
                keys[:, :local_end].view(b, cached_frames, frame_seqlen, n, d).flatten(1, 2),
                cached_grid, freqs, torch.arange(0, cached_frames, device=k.device)).type_as(v)

        # attend to the sink frames plus the most recent tokens, max_attention_size in total
        if sink_tokens > 0:
            window_start = max(sink_tokens, local_end - (self.max_attention_size - sink_tokens))
            keys = torch.cat([keys[:, :sink_tokens], keys[:, window_start:local_end]], dim=1)
            values = torch.cat([values[:, :sink_tokens], values[:, window_start:local_end]], dim=1)
        else:
            window_start = max(0, local_end - self.max_attention_size)
            keys, values = keys[:, window_start:local_end], values[:, window_start:local_end]

        update = {
            "action": "direct_insert",
            "local_start_index": local_start,
            "local_end_index": local_end,
            "write_start_index": write_start,
            "write_end_index": local_end,
            "new_k": new_k,
            "new_v": new_v,
            "current_end": current_end,
            "is_recompute": is_recompute,
        }
        if roll is not None:
            update.update(action="roll_and_insert", sink_tokens=roll[0], num_evicted_tokens=roll[1],
                          num_rolled_tokens=roll[2])
        return self.o(self._attend(q, keys, values).flatten(2)), (current_end, local_end, update)

    @staticmethod
    def _attend(q, k, v):
        # a method so that each variant resolves `attention` in its own module
        return attention(q, k, v)


def _roll(cached, roll):
    # roll: (sink_tokens, evicted, kept) or None; shifts `kept` tokens left by `evicted`, after the sink
    if roll is not None:
        sink, evicted, kept = roll
        cached[:, sink:sink + kept] = cached[:, sink + evicted:sink + evicted + kept].clone()


class CausalWanAttentionBlock(nn.Module):
    self_attn_class = CausalWanSelfAttention

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.local_attn_size = local_attn_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = self.self_attn_class(dim, num_heads, local_attn_size, sink_size, qk_norm, eps)
        self.norm3 = WanLayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim, num_heads, (-1, -1), qk_norm, eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = _feed_forward(dim, ffn_dim)
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        block_mask,
        kv_cache=None,
        crossattn_cache=None,
        current_start=0,
        cache_start=None,
        sink_recache_after_switch=False,
    ):
        # x: [B, F * L, C]; e: [B, F, 6, C], one modulation per frame.
        # Returns x, or (x, cache update of the self-attention) when kv_cache is given.
        frames = (e.shape[1], x.shape[1] // e.shape[1])
        shift_sa, scale_sa, gate_sa, shift_ff, scale_ff, gate_ff = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)

        def modulated(tokens, scale, shift=None):
            tokens = tokens.unflatten(1, frames) * scale
            return (tokens if shift is None else tokens + shift).flatten(1, 2)

        y = self.self_attn(
            modulated(self.norm1(x), 1 + scale_sa, shift_sa), seq_lens, grid_sizes,
            freqs, block_mask, kv_cache, current_start, cache_start, sink_recache_after_switch)
        cache_update = None
        if kv_cache is not None:
            y, cache_update = y
        x = x + modulated(y, gate_sa)
        x = x + self.cross_attn(self.norm3(x), context, context_lens, crossattn_cache=crossattn_cache)
        x = x + modulated(self.ffn(modulated(self.norm2(x), 1 + scale_ff, shift_ff)), gate_ff)
        return x if cache_update is None else (x, cache_update)


class CausalHead(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, math.prod(patch_size) * out_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        # x: [B, F * L, C]; e: [B, F, 1, C]; returns [B, F, L, out]
        shift, scale = (self.modulation.unsqueeze(1) + e).chunk(2, dim=2)
        frames = (e.shape[1], x.shape[1] // e.shape[1])
        return self.head(self.norm(x).unflatten(1, frames) * (1 + scale) + shift)


def _block_ends(size, total, block, first=0, device=None):
    # For every token index below `size`: exclusive end of its block, where blocks of `block`
    # tokens start at `first` and cover up to `total`; 0 for tokens outside the blocks.
    index = torch.arange(size, device=device)
    covered = first + math.ceil((total - first) / block) * block
    ends = first + ((index - first) // block + 1) * block
    return torch.where((index >= first) & (index < covered), ends, 0)


def _block_mask(mask_fn, size, device):
    return create_block_mask(mask_fn, B=None, H=None, Q_LEN=size, KV_LEN=size, _compile=False, device=device)


def _causal_block_mask(device, num_frames, frame_seqlen, num_frame_per_block, local_attn_size, first=0):
    total = num_frames * frame_seqlen
    size = math.ceil(total / 128) * 128
    ends = _block_ends(size, total, frame_seqlen * num_frame_per_block, first, device)
    ends[:first] = first

    def mask_fn(b, h, q_idx, kv_idx):
        visible = kv_idx < ends[q_idx]
        if local_attn_size != -1:
            visible = visible & (kv_idx >= (ends[q_idx] - local_attn_size * frame_seqlen))
        return visible | (q_idx == kv_idx)

    return _block_mask(mask_fn, size, device)


class CausalWanModel(ModelMixin, ConfigMixin):
    block_class = CausalWanAttentionBlock

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim'
    ]
    _no_split_modules = ['WanAttentionBlock']
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(self,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6):
        # local_attn_size: temporal attention window in latent frames (-1: global);
        # sink_size: leading frames that stay in the KV cache when the window rolls.
        super().__init__()
        _build_backbone(
            self,
            lambda cross_attn_type: self.block_class(
                cross_attn_type, dim, ffn_dim, num_heads, local_attn_size, sink_size, qk_norm,
                cross_attn_norm, eps),
            CausalHead,
            dict(model_type=model_type, patch_size=patch_size, text_len=text_len, in_dim=in_dim, dim=dim,
                 ffn_dim=ffn_dim, freq_dim=freq_dim, text_dim=text_dim, out_dim=out_dim,
                 num_heads=num_heads, num_layers=num_layers, local_attn_size=local_attn_size,
                 qk_norm=qk_norm, cross_attn_norm=cross_attn_norm, eps=eps))
        self.block_mask = None
        self.num_frame_per_block = 1
        self.independent_first_frame = False

    def _set_gradient_checkpointing(self, module, value=False):
        self.gradient_checkpointing = value

    @staticmethod
    def _prepare_blockwise_causal_attn_mask(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=1, local_attn_size=-1
    ) -> BlockMask:
        # tokens see everything up to the end of their own block of frames (within the local window)
        return _causal_block_mask(device, num_frames, frame_seqlen, num_frame_per_block, local_attn_size)

    @staticmethod
    def _prepare_teacher_forcing_mask(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=1
    ) -> BlockMask:
        # sequence = clean frames followed by their noisy copies: clean tokens are block-causal,
        # noisy tokens see their own noisy block and the clean frames of earlier blocks
        clean_ends = num_frames * frame_seqlen
        total = clean_ends * 2
        size = math.ceil(total / 128) * 128
        block = frame_seqlen * num_frame_per_block
        context_ends = _block_ends(size, clean_ends, block, device=device)
        noise_ends = _block_ends(size, clean_ends + math.ceil(clean_ends / block) * block, block, clean_ends, device)
        noise_starts = (noise_ends - block).clamp(min=0)
        noise_context_ends = (noise_starts - clean_ends).clamp(min=0)

        def attention_mask(b, h, q_idx, kv_idx):
            clean_mask = (q_idx < clean_ends) & (kv_idx < context_ends[q_idx])
            own_block = (kv_idx < noise_ends[q_idx]) & (kv_idx >= noise_starts[q_idx])
            noise_mask = (q_idx >= clean_ends) & (own_block | (kv_idx < noise_context_ends[q_idx]))
            return (q_idx == kv_idx) | clean_mask | noise_mask

        if DEBUG:
            import cv2
            import imageio
            import numpy as np
            from torch.nn.attention.flex_attention import create_mask

            mask = create_mask(attention_mask, B=None, H=None, Q_LEN=size, KV_LEN=size, device=device)
            mask = cv2.resize(mask[0, 0].cpu().float().numpy(), (1024, 1024))
            imageio.imwrite("mask_%d.jpg" % (0), np.uint8(255. * mask))

        return _block_mask(attention_mask, size, device)

    @staticmethod
    def _prepare_blockwise_causal_attn_mask_i2v(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=4, local_attn_size=-1
    ) -> BlockMask:
        # as _prepare_blockwise_causal_attn_mask, with the first frame as a block of its own
        return _causal_block_mask(
            device, num_frames, frame_seqlen, num_frame_per_block, local_attn_size, first=frame_seqlen)

    def _apply_cache_updates(self, kv_cache, cache_update_infos):
        # cache_update_infos: [(block_index, (current_end, local_end_index, update))] as returned
        # by the blocks; writes the deferred rolls and insertions into kv_cache.
        for block_index, (current_end, local_end_index, update) in cache_update_infos:
            cache = kv_cache[block_index]
            is_recompute = False
            if update is not None:
                is_recompute = update.get("is_recompute", False)
                if update["action"] == "roll_and_insert":
                    roll = (update["sink_tokens"], update["num_evicted_tokens"], update["num_rolled_tokens"])
                    for name in ("k", "v"):
                        _roll(cache[name], roll)
                start = update.get("write_start_index", update["local_start_index"])
                end = update.get("write_end_index", update["local_end_index"])
                new_k = update["new_k"]
                if end > start and new_k.shape[1] == end - start:
                    cache["k"][:, start:end] = new_k
                    cache["v"][:, start:end] = update["new_v"]
            # recomputing earlier frames must not move the end pointers back
            if not is_recompute:
                cache["global_end_index"].fill_(current_end)
                cache["local_end_index"].fill_(local_end_index)

    def _forward_inference(
        self,
        x,
        t,
        context,
        seq_len,
        clip_fea=None,
        y=None,
        kv_cache: dict = None,
        crossattn_cache: dict = None,
        current_start: int = 0,
        cache_start: int = 0,
        sink_recache_after_switch=False
    ):
        # x: per-sample [C_in, F, H, W] for the frames being generated; t: [B, F];
        # kv_cache / crossattn_cache: one dict per block; current_start: token offset of the
        # first frame in the whole video. Returns [B, C_out, F, H, W].
        if self.model_type == 'i2v':
            assert clip_fea is not None and y is not None
        tokens, grid_sizes, seq_lens = _embed_video(self, x, y, seq_len)
        x = torch.cat(tokens)
        e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t.flatten()).type_as(x))
        kwargs = dict(
            e=self.time_projection(e).unflatten(1, (6, self.dim)).unflatten(dim=0, sizes=t.shape),
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=_embed_context(self, context, clip_fea),
            context_lens=None,
            block_mask=self.block_mask,
            sink_recache_after_switch=sink_recache_after_switch,
            current_start=current_start,
            cache_start=cache_start,
        )

        checkpointing = torch.is_grad_enabled() and self.gradient_checkpointing
        cache_update_infos = []
        for block_index, block in enumerate(self.blocks):
            kwargs["kv_cache"] = kv_cache[block_index]
            if not checkpointing:
                kwargs["crossattn_cache"] = crossattn_cache[block_index]
            result = _run_block(self, block, x, kwargs)
            if kv_cache is not None and isinstance(result, tuple):
                x, cache_update = result
                cache_update_infos.append((block_index, cache_update))
            else:
                x = result
        if kv_cache is not None and cache_update_infos:
            self._apply_cache_updates(kv_cache, cache_update_infos)

        x = self.head(x, e.unflatten(dim=0, sizes=t.shape).unsqueeze(2))
        return torch.stack(self.unpatchify(x, grid_sizes))

    def _forward_train(
        self,
        x,
        t,
        context,
        seq_len,
        clean_x=None,
        aug_t=None,
        clip_fea=None,
        y=None,
    ):
        raise NotImplementedError()

    def forward(
        self,
        *args,
        **kwargs
    ):
        if kwargs.get('kv_cache', None) is not None:
            return self._forward_inference(*args, **kwargs)
        return self._forward_train(*args, **kwargs)

    def unpatchify(self, x, grid_sizes):
        return WanModel.unpatchify(self, x, grid_sizes)

    init_weights = WanModel.init_weights
