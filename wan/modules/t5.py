# Modified from transformers.models.t5.modeling_t5
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizers import HuggingfaceTokenizer

__all__ = [
    'T5Model',
    'T5Encoder',
    'T5Decoder',
    'T5EncoderModel',
]


def fp16_clamp(x):
    if x.dtype == torch.float16 and torch.isinf(x).any():
        limit = torch.finfo(x.dtype).max - 1000
        x = torch.clamp(x, min=-limit, max=limit)
    return x


def init_weights(m):
    def normal(layer, std):
        nn.init.normal_(layer.weight, std=std)

    if isinstance(m, T5LayerNorm):
        nn.init.ones_(m.weight)
    elif isinstance(m, T5Model):
        normal(m.token_embedding, 1.0)
    elif isinstance(m, T5FeedForward):
        normal(m.gate[0], m.dim**-0.5)
        normal(m.fc1, m.dim**-0.5)
        normal(m.fc2, m.dim_ffn**-0.5)
    elif isinstance(m, T5Attention):
        normal(m.q, (m.dim * m.dim_attn)**-0.5)
        normal(m.k, m.dim**-0.5)
        normal(m.v, m.dim**-0.5)
        normal(m.o, (m.num_heads * m.dim_attn)**-0.5)
    elif isinstance(m, T5RelativeEmbedding):
        normal(m.embedding, (2 * m.num_buckets * m.num_heads)**-0.5)


class GELU(nn.Module):

    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(
            math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class T5LayerNorm(nn.Module):

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x = x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        if self.weight.dtype in [torch.float16, torch.bfloat16]:
            x = x.type_as(self.weight)
        return self.weight * x


class T5Attention(nn.Module):

    def __init__(self, dim, dim_attn, num_heads, dropout=0.1):
        assert dim_attn % num_heads == 0
        super().__init__()
        self.dim = dim
        self.dim_attn = dim_attn
        self.num_heads = num_heads
        self.head_dim = dim_attn // num_heads

        self.q = nn.Linear(dim, dim_attn, bias=False)
        self.k = nn.Linear(dim, dim_attn, bias=False)
        self.v = nn.Linear(dim, dim_attn, bias=False)
        self.o = nn.Linear(dim_attn, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, context=None, mask=None, pos_bias=None):
        # x: [B, L1, C]; context: [B, L2, C] (defaults to x); mask: [B, L2] or [B, L1, L2], 0 = hidden
        context = x if context is None else context
        b, n, c = x.size(0), self.num_heads, self.head_dim
        q = self.q(x).view(b, -1, n, c)
        k = self.k(context).view(b, -1, n, c)
        v = self.v(context).view(b, -1, n, c)

        bias = x.new_zeros(b, n, q.size(1), k.size(1))
        if pos_bias is not None:
            bias += pos_bias
        if mask is not None:
            assert mask.ndim in [2, 3]
            mask = mask.view(b, 1, 1, -1) if mask.ndim == 2 else mask.unsqueeze(1)
            bias.masked_fill_(mask == 0, torch.finfo(x.dtype).min)

        # T5 attention is unscaled
        scores = torch.einsum('binc,bjnc->bnij', q, k) + bias
        weights = F.softmax(scores.float(), dim=-1).type_as(scores)
        out = torch.einsum('bnij,bjnc->binc', weights, v).reshape(b, -1, n * c)
        return self.dropout(self.o(out))


class T5FeedForward(nn.Module):

    def __init__(self, dim, dim_ffn, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.dim_ffn = dim_ffn

        self.gate = nn.Sequential(nn.Linear(dim, dim_ffn, bias=False), GELU())
        self.fc1 = nn.Linear(dim, dim_ffn, bias=False)
        self.fc2 = nn.Linear(dim_ffn, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.dropout(self.fc1(x) * self.gate(x))
        return self.dropout(self.fc2(x))


def _set_layer_dims(layer, dim, dim_attn, dim_ffn, num_heads, num_buckets, shared_pos):
    layer.dim = dim
    layer.dim_attn = dim_attn
    layer.dim_ffn = dim_ffn
    layer.num_heads = num_heads
    layer.num_buckets = num_buckets
    layer.shared_pos = shared_pos


def _layer_pos_bias(layer, x, pos_bias):
    # blocks own a relative embedding only when the stack does not share one
    return pos_bias if layer.shared_pos else layer.pos_embedding(x.size(1), x.size(1))


class T5SelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 dim_attn,
                 dim_ffn,
                 num_heads,
                 num_buckets,
                 shared_pos=True,
                 dropout=0.1):
        super().__init__()
        _set_layer_dims(self, dim, dim_attn, dim_ffn, num_heads, num_buckets, shared_pos)

        self.norm1 = T5LayerNorm(dim)
        self.attn = T5Attention(dim, dim_attn, num_heads, dropout)
        self.norm2 = T5LayerNorm(dim)
        self.ffn = T5FeedForward(dim, dim_ffn, dropout)
        self.pos_embedding = None if shared_pos else T5RelativeEmbedding(
            num_buckets, num_heads, bidirectional=True)

    def forward(self, x, mask=None, pos_bias=None):
        bias = _layer_pos_bias(self, x, pos_bias)
        x = fp16_clamp(x + self.attn(self.norm1(x), mask=mask, pos_bias=bias))
        return fp16_clamp(x + self.ffn(self.norm2(x)))


class T5CrossAttention(nn.Module):

    def __init__(self,
                 dim,
                 dim_attn,
                 dim_ffn,
                 num_heads,
                 num_buckets,
                 shared_pos=True,
                 dropout=0.1):
        super().__init__()
        _set_layer_dims(self, dim, dim_attn, dim_ffn, num_heads, num_buckets, shared_pos)

        self.norm1 = T5LayerNorm(dim)
        self.self_attn = T5Attention(dim, dim_attn, num_heads, dropout)
        self.norm2 = T5LayerNorm(dim)
        self.cross_attn = T5Attention(dim, dim_attn, num_heads, dropout)
        self.norm3 = T5LayerNorm(dim)
        self.ffn = T5FeedForward(dim, dim_ffn, dropout)
        self.pos_embedding = None if shared_pos else T5RelativeEmbedding(
            num_buckets, num_heads, bidirectional=False)

    def forward(self,
                x,
                mask=None,
                encoder_states=None,
                encoder_mask=None,
                pos_bias=None):
        bias = _layer_pos_bias(self, x, pos_bias)
        x = fp16_clamp(x + self.self_attn(self.norm1(x), mask=mask, pos_bias=bias))
        x = fp16_clamp(x + self.cross_attn(self.norm2(x), context=encoder_states, mask=encoder_mask))
        return fp16_clamp(x + self.ffn(self.norm3(x)))


class T5RelativeEmbedding(nn.Module):

    def __init__(self, num_buckets, num_heads, bidirectional, max_dist=128):
        super().__init__()
        self.num_buckets = num_buckets
        self.num_heads = num_heads
        self.bidirectional = bidirectional
        self.max_dist = max_dist
        self.embedding = nn.Embedding(num_buckets, num_heads)

    def forward(self, lq, lk):
        # -> [1, num_heads, lq, lk]
        device = self.embedding.weight.device
        rel_pos = torch.arange(lk, device=device).unsqueeze(0) - torch.arange(lq, device=device).unsqueeze(1)
        embeds = self.embedding(self._relative_position_bucket(rel_pos))
        return embeds.permute(2, 0, 1).unsqueeze(0).contiguous()

    def _relative_position_bucket(self, rel_pos):
        if self.bidirectional:
            num_buckets = self.num_buckets // 2
            buckets = (rel_pos > 0).long() * num_buckets
            rel_pos = torch.abs(rel_pos)
        else:
            num_buckets = self.num_buckets
            buckets = 0
            rel_pos = -torch.min(rel_pos, torch.zeros_like(rel_pos))

        # exact buckets for short distances, logarithmic ones up to max_dist
        max_exact = num_buckets // 2
        log_bucket = max_exact + (
            torch.log(rel_pos.float() / max_exact) / math.log(self.max_dist / max_exact)
            * (num_buckets - max_exact)).long()
        log_bucket = torch.min(log_bucket, torch.full_like(log_bucket, num_buckets - 1))
        buckets += torch.where(rel_pos < max_exact, rel_pos, log_bucket)
        return buckets


def _build_stack(stack, block_cls, bidirectional, vocab, dim, dim_attn, dim_ffn, num_heads, num_layers,
                 num_buckets, shared_pos, dropout):
    # constructor body shared by T5Encoder and T5Decoder
    stack.dim = dim
    stack.dim_attn = dim_attn
    stack.dim_ffn = dim_ffn
    stack.num_heads = num_heads
    stack.num_layers = num_layers
    stack.num_buckets = num_buckets
    stack.shared_pos = shared_pos

    stack.token_embedding = vocab if isinstance(vocab, nn.Embedding) else nn.Embedding(vocab, dim)
    stack.pos_embedding = T5RelativeEmbedding(
        num_buckets, num_heads, bidirectional=bidirectional) if shared_pos else None
    stack.dropout = nn.Dropout(dropout)
    stack.blocks = nn.ModuleList([
        block_cls(dim, dim_attn, dim_ffn, num_heads, num_buckets, shared_pos, dropout)
        for _ in range(num_layers)])
    stack.norm = T5LayerNorm(dim)
    stack.apply(init_weights)


def _run_stack(stack, ids, *block_args):
    x = stack.dropout(stack.token_embedding(ids))
    bias = stack.pos_embedding(x.size(1), x.size(1)) if stack.shared_pos else None
    for block in stack.blocks:
        x = block(x, *block_args, pos_bias=bias)
    return stack.dropout(stack.norm(x))


class T5Encoder(nn.Module):

    def __init__(self,
                 vocab,
                 dim,
                 dim_attn,
                 dim_ffn,
                 num_heads,
                 num_layers,
                 num_buckets,
                 shared_pos=True,
                 dropout=0.1):
        super().__init__()
        _build_stack(self, T5SelfAttention, True, vocab, dim, dim_attn, dim_ffn, num_heads, num_layers,
                     num_buckets, shared_pos, dropout)

    def forward(self, ids, mask=None):
        return _run_stack(self, ids, mask)


class T5Decoder(nn.Module):

    def __init__(self,
                 vocab,
                 dim,
                 dim_attn,
                 dim_ffn,
                 num_heads,
                 num_layers,
                 num_buckets,
                 shared_pos=True,
                 dropout=0.1):
        super().__init__()
        _build_stack(self, T5CrossAttention, False, vocab, dim, dim_attn, dim_ffn, num_heads, num_layers,
                     num_buckets, shared_pos, dropout)

    def forward(self, ids, mask=None, encoder_states=None, encoder_mask=None):
        b, s = ids.size()
        # causal mask
        if mask is None:
            mask = torch.tril(torch.ones(1, s, s).to(ids.device))
        elif mask.ndim == 2:
            mask = torch.tril(mask.unsqueeze(1).expand(-1, s, -1))
        return _run_stack(self, ids, mask, encoder_states, encoder_mask)


class T5Model(nn.Module):

    def __init__(self,
                 vocab_size,
                 dim,
                 dim_attn,
                 dim_ffn,
                 num_heads,
                 encoder_layers,
                 decoder_layers,
                 num_buckets,
                 shared_pos=True,
                 dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.dim_attn = dim_attn
        self.dim_ffn = dim_ffn
        self.num_heads = num_heads
        self.encoder_layers = encoder_layers
        self.decoder_layers = decoder_layers
        self.num_buckets = num_buckets

        self.token_embedding = nn.Embedding(vocab_size, dim)
        shared = (self.token_embedding, dim, dim_attn, dim_ffn, num_heads)
        self.encoder = T5Encoder(*shared, encoder_layers, num_buckets, shared_pos, dropout)
        self.decoder = T5Decoder(*shared, decoder_layers, num_buckets, shared_pos, dropout)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        self.apply(init_weights)

    def forward(self, encoder_ids, encoder_mask, decoder_ids, decoder_mask):
        states = self.encoder(encoder_ids, encoder_mask)
        return self.head(self.decoder(decoder_ids, decoder_mask, states, encoder_mask))


def _t5(name,
        encoder_only=False,
        decoder_only=False,
        return_tokenizer=False,
        tokenizer_kwargs={},
        dtype=torch.float32,
        device='cpu',
        **kwargs):
    assert not (encoder_only and decoder_only)
    model_cls = T5Model
    if encoder_only or decoder_only:
        model_cls = T5Encoder if encoder_only else T5Decoder
        layers = {'encoder_layers': kwargs.pop('encoder_layers'), 'decoder_layers': kwargs.pop('decoder_layers')}
        kwargs['vocab'] = kwargs.pop('vocab_size')
        kwargs['num_layers'] = layers['encoder_layers' if encoder_only else 'decoder_layers']

    with torch.device(device):
        model = model_cls(**kwargs)
    model = model.to(dtype=dtype, device=device)

    if return_tokenizer:
        # re-imported so that the tokenizer class is resolved in .tokenizers at call time
        from .tokenizers import HuggingfaceTokenizer
        return model, HuggingfaceTokenizer(f'google/{name}', **tokenizer_kwargs)
    return model


def umt5_xxl(**kwargs):
    cfg = dict(
        vocab_size=256384,
        dim=4096,
        dim_attn=4096,
        dim_ffn=10240,
        num_heads=64,
        encoder_layers=24,
        decoder_layers=24,
        num_buckets=32,
        shared_pos=False,
        dropout=0.1)
    cfg.update(**kwargs)
    return _t5('umt5-xxl', **cfg)


class T5EncoderModel:

    def __init__(
        self,
        text_len,
        dtype=torch.bfloat16,
        device=torch.cuda.current_device(),
        checkpoint_path=None,
        tokenizer_path=None,
        shard_fn=None,
    ):
        self.text_len = text_len
        self.dtype = dtype
        self.device = device
        self.checkpoint_path = checkpoint_path
        self.tokenizer_path = tokenizer_path

        model = umt5_xxl(
            encoder_only=True, return_tokenizer=False, dtype=dtype, device=device,
        ).eval().requires_grad_(False)
        logging.info(f'loading {checkpoint_path}')
        model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
        self.model = model
        if shard_fn is not None:
            self.model = shard_fn(self.model, sync_module_states=False)
        else:
            self.model.to(self.device)
        self.tokenizer = HuggingfaceTokenizer(name=tokenizer_path, seq_len=text_len, clean='whitespace')

    def __call__(self, texts, device):
        # -> list of [L_i, C] embeddings without padding
        ids, mask = self.tokenizer(texts, return_mask=True, add_special_tokens=True)
        ids, mask = ids.to(device), mask.to(device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        return [u[:n] for u, n in zip(self.model(ids, mask), seq_lens)]
