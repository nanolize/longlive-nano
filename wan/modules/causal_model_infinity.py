# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Block-relativistic RoPE adapted from Infinity-RoPE (https://arxiv.org/abs/2511.20649).
from wan.modules import causal_model as _base
from wan.modules.attention import attention
from wan.modules.causal_model import CausalHead, flex_attention  # same names as the base module offers
from wan.modules.model import _rotate


def block_relativistic_rope(x, grid_sizes, freqs, start_frame=0, relative_frame_indices=None):
    # relative_frame_indices: tensor [F] of explicit temporal positions; overrides start_frame
    return _rotate(x, grid_sizes, freqs, start_frame if relative_frame_indices is None else relative_frame_indices)


class CausalWanSelfAttention(_base.CausalWanSelfAttention):
    relative_rope = True

    @staticmethod
    def _attend(q, k, v):
        return attention(q, k, v)


class CausalWanAttentionBlock(_base.CausalWanAttentionBlock):
    self_attn_class = CausalWanSelfAttention


class CausalWanModel(_base.CausalWanModel):
    block_class = CausalWanAttentionBlock
