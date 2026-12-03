# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin

from .attention import flash_attention

__all__ = ['WanModel']


def sinusoidal_embedding_1d(dim, position):
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)
    angles = torch.outer(position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=1)


def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    angles = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    return torch.polar(torch.ones_like(angles), angles)


def _rotate(x, grid_sizes, freqs, frames=0):
    # x: [B, L, N, C]; grid_sizes: [B, 3] rows of (F, H, W); tokens past F*H*W are left unrotated.
    # frames: first temporal position (int) or a tensor [F] of explicit temporal positions.
    heads, c = x.size(2), x.size(3) // 2
    t_freqs, h_freqs, w_freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    rotated = []
    for sample, (f, h, w) in zip(x, grid_sizes.tolist()):
        length = f * h * w
        t_rows = t_freqs[frames.long()] if torch.is_tensor(frames) else t_freqs[frames:frames + f]
        phases = torch.cat([
            t_rows.view(f, 1, 1, -1).expand(f, h, w, -1),
            h_freqs[:h].view(1, h, 1, -1).expand(f, h, w, -1),
            w_freqs[:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(length, 1, -1)
        pairs = torch.view_as_complex(sample[:length].to(torch.float64).reshape(length, heads, -1, 2))
        rotated.append(torch.cat([torch.view_as_real(pairs * phases).flatten(2), sample[length:]]))
    return torch.stack(rotated).type_as(x)


def rope_apply(x, grid_sizes, freqs):
    return _rotate(x, grid_sizes, freqs)


class WanRMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self._norm(x.float()).type_as(x) * self.weight

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        return super().forward(x).type_as(x)


def _qk_norm(dim, eps, enabled):
    return WanRMSNorm(dim, eps=eps) if enabled else nn.Identity()


def _feed_forward(dim, ffn_dim):
    return nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'), nn.Linear(ffn_dim, dim))


class WanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = _qk_norm(dim, eps, qk_norm)
        self.norm_k = _qk_norm(dim, eps, qk_norm)

    def _heads(self, x):
        # [B, L, C] -> [B, L, num_heads, head_dim]
        return x.view(x.size(0), -1, self.num_heads, self.head_dim)

    def _keys_values(self, context):
        return self._heads(self.norm_k(self.k(context))), self._heads(self.v(context))

    def forward(self, x, seq_lens, grid_sizes, freqs):
        q = self._heads(self.norm_q(self.q(x)))
        k, v = self._keys_values(x)
        x = flash_attention(
            q=rope_apply(q, grid_sizes, freqs),
            k=rope_apply(k, grid_sizes, freqs),
            v=v,
            k_lens=seq_lens,
            window_size=self.window_size)
        return self.o(x.flatten(2))


class WanT2VCrossAttention(WanSelfAttention):

    def forward(self, x, context, context_lens, crossattn_cache=None):
        # crossattn_cache: dict with "k", "v", "is_init"; filled on first use and reused afterwards
        q = self._heads(self.norm_q(self.q(x)))
        if crossattn_cache is not None and crossattn_cache["is_init"]:
            k, v = crossattn_cache["k"], crossattn_cache["v"]
        else:
            k, v = self._keys_values(context)
            if crossattn_cache is not None:
                crossattn_cache.update(is_init=True, k=k, v=v)
        return self.o(flash_attention(q, k, v, k_lens=context_lens).flatten(2))


class WanGanCrossAttention(WanSelfAttention):

    def forward(self, x, context, crossattn_cache=None):
        # the register token (context) queries the video tokens x
        b = x.size(0)
        q = self.norm_q(self.q(context)).view(b, 1, -1, self.head_dim)
        k, v = self._keys_values(x)
        return self.o(flash_attention(q, k, v).flatten(2))


class WanI2VCrossAttention(WanSelfAttention):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        super().__init__(dim, num_heads, window_size, qk_norm, eps)
        self.k_img = nn.Linear(dim, dim)
        self.v_img = nn.Linear(dim, dim)
        self.norm_k_img = _qk_norm(dim, eps, qk_norm)

    def forward(self, x, context, context_lens):
        # the first 257 context tokens are CLIP image tokens, the rest is text
        image_context, context = context[:, :257], context[:, 257:]
        q = self._heads(self.norm_q(self.q(x)))
        k, v = self._keys_values(context)
        k_img = self._heads(self.norm_k_img(self.k_img(image_context)))
        v_img = self._heads(self.v_img(image_context))
        image_out = flash_attention(q, k_img, v_img, k_lens=None)
        text_out = flash_attention(q, k, v, k_lens=context_lens)
        return self.o(text_out.flatten(2) + image_out.flatten(2))


WAN_CROSSATTENTION_CLASSES = {
    't2v_cross_attn': WanT2VCrossAttention,
    'i2v_cross_attn': WanI2VCrossAttention,
}


class WanAttentionBlock(nn.Module):

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm, eps)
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
    ):
        # x: [B, L, C]; e: [B, 6, C] time modulation (shift, scale, gate for attention, then for the ffn)
        shift_sa, scale_sa, gate_sa, shift_ff, scale_ff, gate_ff = (self.modulation + e).chunk(6, dim=1)
        y = self.self_attn(self.norm1(x) * (1 + scale_sa) + shift_sa, seq_lens, grid_sizes, freqs)
        x = x + y * gate_sa
        x = x + self.cross_attn(self.norm3(x), context, context_lens)
        y = self.ffn(self.norm2(x) * (1 + scale_ff) + shift_ff)
        return x + y * gate_ff


class GanAttentionBlock(nn.Module):

    def __init__(self,
                 dim=1536,
                 ffn_dim=8192,
                 num_heads=12,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        self.norm3 = WanLayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = _feed_forward(dim, ffn_dim)
        self.cross_attn = WanGanCrossAttention(dim, num_heads, (-1, -1), qk_norm, eps)

    def forward(self, x, context):
        token = context + self.cross_attn(self.norm3(x), context)
        return self.ffn(self.norm2(token)) + token


class Head(nn.Module):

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
        # x: [B, L, C]; e: [B, C]
        shift, scale = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
        return self.head(self.norm(x) * (1 + scale) + shift)


class MLPProj(torch.nn.Module):

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = torch.nn.Sequential(
            torch.nn.LayerNorm(in_dim), torch.nn.Linear(in_dim, in_dim),
            torch.nn.GELU(), torch.nn.Linear(in_dim, out_dim),
            torch.nn.LayerNorm(out_dim))

    def forward(self, image_embeds):
        return self.proj(image_embeds)


class RegisterTokens(nn.Module):
    def __init__(self, num_registers: int, dim: int):
        super().__init__()
        self.register_tokens = nn.Parameter(torch.randn(num_registers, dim) * 0.02)
        self.rms_norm = WanRMSNorm(dim, eps=1e-6)

    def forward(self):
        return self.rms_norm(self.register_tokens)

    def reset_parameters(self):
        nn.init.normal_(self.register_tokens, std=0.02)


def _build_backbone(model, make_block, head_cls, hp):
    # Constructor body shared with the causal models. hp holds the hyper-parameters and becomes
    # plain attributes; module creation order fixes both state_dict order and RNG consumption.
    assert hp['model_type'] in ['t2v', 'i2v']
    vars(model).update(hp)
    dim, patch_size, num_heads = hp['dim'], hp['patch_size'], hp['num_heads']

    model.patch_embedding = nn.Conv3d(hp['in_dim'], dim, kernel_size=patch_size, stride=patch_size)
    model.text_embedding = nn.Sequential(
        nn.Linear(hp['text_dim'], dim), nn.GELU(approximate='tanh'), nn.Linear(dim, dim))
    model.time_embedding = nn.Sequential(nn.Linear(hp['freq_dim'], dim), nn.SiLU(), nn.Linear(dim, dim))
    model.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

    cross_attn_type = 't2v_cross_attn' if hp['model_type'] == 't2v' else 'i2v_cross_attn'
    model.blocks = nn.ModuleList([make_block(cross_attn_type) for _ in range(hp['num_layers'])])
    model.head = head_cls(dim, hp['out_dim'], patch_size, hp['eps'])

    # plain attribute, not a buffer: .to(dtype) must not cast the complex128 table
    assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
    d = dim // num_heads
    model.freqs = torch.cat([
        rope_params(1024, d - 4 * (d // 6)),
        rope_params(1024, 2 * (d // 6)),
        rope_params(1024, 2 * (d // 6)),
    ], dim=1)

    if hp['model_type'] == 'i2v':
        model.img_emb = MLPProj(1280, dim)

    model.init_weights()
    model.gradient_checkpointing = False


def _embed_video(model, x, y, seq_len):
    # x (and y, concatenated on channels): per-sample [C, F, H, W].
    # Returns per-sample tokens [1, L, dim], grid_sizes [B, 3] and seq_lens [B].
    device = model.patch_embedding.weight.device
    if model.freqs.device != device:
        model.freqs = model.freqs.to(device)
    if y is not None:
        x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]
    patches = [model.patch_embedding(u.unsqueeze(0)) for u in x]
    grid_sizes = torch.stack([torch.tensor(u.shape[2:], dtype=torch.long) for u in patches])
    tokens = [u.flatten(2).transpose(1, 2) for u in patches]
    seq_lens = torch.tensor([u.size(1) for u in tokens], dtype=torch.long)
    assert seq_lens.max() <= seq_len
    return tokens, grid_sizes, seq_lens


def _embed_context(model, context, clip_fea):
    # context: per-sample [L, C] text embeddings, zero-padded to text_len
    context = model.text_embedding(torch.stack([
        torch.cat([u, u.new_zeros(model.text_len - u.size(0), u.size(1))]) for u in context]))
    if clip_fea is not None:
        context = torch.concat([model.img_emb(clip_fea), context], dim=1)
    return context


def _run_block(model, block, x, kwargs):
    if torch.is_grad_enabled() and model.gradient_checkpointing:
        return torch.utils.checkpoint.checkpoint(block, x, **kwargs, use_reentrant=False)
    return block(x, **kwargs)


class WanModel(ModelMixin, ConfigMixin):

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim', 'window_size'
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
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6):
        super().__init__()
        self.local_attn_size = 21
        _build_backbone(
            self,
            lambda cross_attn_type: WanAttentionBlock(
                cross_attn_type, dim, ffn_dim, num_heads, window_size, qk_norm, cross_attn_norm, eps),
            Head,
            dict(model_type=model_type, patch_size=patch_size, text_len=text_len, in_dim=in_dim, dim=dim,
                 ffn_dim=ffn_dim, freq_dim=freq_dim, text_dim=text_dim, out_dim=out_dim,
                 num_heads=num_heads, num_layers=num_layers, window_size=window_size, qk_norm=qk_norm,
                 cross_attn_norm=cross_attn_norm, eps=eps))

    def _set_gradient_checkpointing(self, module, value=False):
        self.gradient_checkpointing = value

    def forward(
        self,
        *args,
        **kwargs
    ):
        return self._forward(*args, **kwargs)

    def _prepare(self, x, t, context, seq_len, clip_fea, y):
        # -> padded tokens [B, seq_len, dim], time embedding e [B, dim], block kwargs, grid_sizes
        if self.model_type == 'i2v':
            assert clip_fea is not None and y is not None
        tokens, grid_sizes, seq_lens = _embed_video(self, x, y, seq_len)
        x = torch.cat([F.pad(u, (0, 0, 0, seq_len - u.size(1))) for u in tokens])
        e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t).type_as(x))
        kwargs = dict(
            e=self.time_projection(e).unflatten(1, (6, self.dim)),
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=_embed_context(self, context, clip_fea),
            context_lens=None)
        return x, e, kwargs, grid_sizes

    def _forward(
        self,
        x,
        t,
        context,
        seq_len,
        classify_mode=False,
        concat_time_embeddings=False,
        register_tokens=None,
        cls_pred_branch=None,
        gan_ca_blocks=None,
        clip_fea=None,
        y=None,
        sink_recache_after_switch=False,
    ):
        # x: per-sample [C_in, F, H, W]; t: [B]; context: per-sample [L, C]; seq_len: padded token count.
        # Returns [B, C_out, F, H, W], plus classifier logits in classify_mode.
        x, e, kwargs, grid_sizes = self._prepare(x, t, context, seq_len, clip_fea, y)

        if classify_mode:
            assert register_tokens is not None
            assert gan_ca_blocks is not None
            assert cls_pred_branch is not None
            registers = register_tokens().unsqueeze(0).expand(x.shape[0], -1, -1)
            features = []

        for index, block in enumerate(self.blocks):
            x = _run_block(self, block, x, kwargs)
            if classify_mode and index in [13, 21, 29]:
                gan_index = len(features)
                features.append(gan_ca_blocks[gan_index](x, registers[:, gan_index: gan_index + 1]))

        if classify_mode:
            features = torch.cat(features, dim=1)
            if concat_time_embeddings:
                features = torch.cat([features, 10 * e[:, None, :]], dim=1)
            logits = cls_pred_branch(features.view(features.shape[0], -1))

        x = torch.stack(self.unpatchify(self.head(x, e), grid_sizes))
        return (x, logits) if classify_mode else x

    def _forward_classify(
        self,
        x,
        t,
        context,
        seq_len,
        register_tokens,
        cls_pred_branch,
        clip_fea=None,
        y=None,
    ):
        # features of the first 16 blocks, unpatchified to [B, dim // 4, F, H, W]
        x, _, kwargs, grid_sizes = self._prepare(x, t, context, seq_len, clip_fea, y)
        for block in self.blocks[:16]:
            x = _run_block(self, block, x, kwargs)
        return torch.stack(self.unpatchify(x, grid_sizes, c=self.dim // 4))

    def unpatchify(self, x, grid_sizes, c=None):
        # x: per-sample [L, c * prod(patch_size)]; grid_sizes: [B, 3] patch grid (F, H, W).
        # Returns a list of [c, F * pt, H * ph, W * pw].
        c = self.out_dim if c is None else c
        videos = []
        for tokens, grid in zip(x, grid_sizes.tolist()):
            patches = tokens[:math.prod(grid)].view(*grid, *self.patch_size, c)
            videos.append(patches.permute(6, 0, 3, 1, 4, 2, 5).reshape(
                c, *[n * p for n, p in zip(grid, self.patch_size)]))
        return videos

    def init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for embedding in (self.text_embedding, self.time_embedding):
            for module in embedding.modules():
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, std=.02)

        nn.init.zeros_(self.head.head.weight)
