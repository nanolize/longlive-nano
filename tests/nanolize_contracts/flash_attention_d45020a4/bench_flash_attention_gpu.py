"""Timed attention workloads shaped like the calls of the DiT blocks, on one GPU."""
import torch

from wan.modules.attention import attention, flash_attention

DEVICE = "cuda"
BLOCKS = 30  # the 1.3B DiT has 30 blocks, each with one self and one cross attention
HEADS = 12
HEAD_DIM = 128
FRAME_TOKENS = 1560  # one latent frame of a 480x832 video


def tokens(seed, length):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(1, length, HEADS, HEAD_DIM, generator=generator)
    return x.to(torch.bfloat16).to(DEVICE)


def setup_self_attention_blocks():
    q = tokens(0, FRAME_TOKENS)
    k = tokens(1, 3 * FRAME_TOKENS)
    v = tokens(2, 3 * FRAME_TOKENS)
    torch.cuda.synchronize()
    return q, k, v


def bench_self_attention_blocks(data):
    """Self attention of 30 transformer blocks on a GPU: 1560 query tokens of one latent frame attend to 4680 cached key tokens, 12 heads of width 128, bfloat16, batch 1."""
    q, k, v = data
    out = None
    for _ in range(BLOCKS):
        out = attention(q, k, v)
    torch.cuda.synchronize()
    return out


def setup_cross_attention_blocks():
    q = tokens(3, FRAME_TOKENS)
    k = tokens(4, 512)
    v = tokens(5, 512)
    k_lens = torch.tensor([300], dtype=torch.long, device=DEVICE)
    torch.cuda.synchronize()
    return q, k, v, k_lens


def bench_cross_attention_blocks(data):
    """Cross attention of 30 transformer blocks on a GPU: 1560 query tokens attend to a padded text context of 512 tokens of which 300 are valid, 12 heads of width 128, bfloat16, batch 1."""
    q, k, v, k_lens = data
    out = None
    for _ in range(BLOCKS):
        out = flash_attention(q, k, v, k_lens=k_lens)
    torch.cuda.synchronize()
    return out
