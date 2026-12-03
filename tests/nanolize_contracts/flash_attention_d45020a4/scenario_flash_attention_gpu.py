"""Inputs for flash_attention / attention on a CUDA device whose results are exact.

Every input is built from small values that half precision holds exactly and
is laid out so that the attention weights are 1, 1/2 or 1/4: what a function
returns does not depend on the kind of device.
"""
import torch

import wan.modules
from wan.modules.attention import attention, flash_attention

DEVICE = "cuda"


def filled(values, heads=1, width=8, dtype=torch.float32):
    """A [1, len(values), heads, width] tensor whose token i is filled with values[i]."""
    x = torch.tensor(values, dtype=torch.float32).view(1, len(values), 1, 1)
    return x.expand(1, len(values), heads, width).contiguous().to(dtype).to(DEVICE)


def show(out):
    """Shape, dtype and the first channel of every token and head, rounded."""
    first = out.detach().float().cpu()[..., 0]
    return {
        "shape": list(out.shape),
        "dtype": str(out.dtype),
        "first_channel": [[[round(float(x), 2) + 0.0 for x in token] for token in sample]
                          for sample in first],
        "channels_alike": bool((out.detach().float().cpu()
                                - out.detach().float().cpu()[..., :1]).abs().max() < 0.01),
    }


def scenario_single_query_single_key_float32():
    return show(flash_attention(filled([1.0]), filled([2.0]), filled([3.0])))


def scenario_zero_query_two_keys_float32():
    return show(flash_attention(filled([0.0]), filled([1.0, -1.0]), filled([1.0, 3.0])))


def scenario_zero_query_four_keys_two_heads_bfloat16():
    q = filled([0.0, 0.0, 0.0], heads=2, dtype=torch.bfloat16)
    k = filled([1.0, 2.0, 3.0, 4.0], heads=2, dtype=torch.bfloat16)
    v = filled([2.0, 4.0, 6.0, 8.0], heads=2, dtype=torch.bfloat16)
    return show(flash_attention(q, k, v))


def scenario_float16_inputs_strongly_aligned_query():
    q = filled([4.0, -4.0], dtype=torch.float16)
    k = filled([4.0, -4.0], dtype=torch.float16)
    v = filled([1.0, 3.0], dtype=torch.float16)
    return show(flash_attention(q, k, v))


def scenario_float64_inputs():
    q = filled([0.0], dtype=torch.float64)
    k = filled([1.0, 2.0], dtype=torch.float64)
    v = filled([0.5, 1.5], dtype=torch.float64)
    return show(flash_attention(q, k, v))


def scenario_dtype_float16_for_float32_inputs():
    out = flash_attention(filled([0.0]), filled([1.0, 2.0]), filled([0.5, 1.5]),
                          dtype=torch.float16)
    return show(out)


def scenario_k_lens_one_and_two_in_a_batch_of_two():
    q = filled([0.0, 0.0]).expand(2, 2, 1, 8).contiguous()
    k = filled([1.0, -1.0]).expand(2, 2, 1, 8).contiguous()
    v = filled([1.0, 3.0]).expand(2, 2, 1, 8).contiguous()
    k_lens = torch.tensor([1, 2], dtype=torch.long, device=DEVICE)
    return show(flash_attention(q, k, v, k_lens=k_lens))


def scenario_q_lens_and_k_lens_of_full_length():
    q = filled([0.0, 0.0])
    k = filled([1.0, -1.0])
    v = filled([1.0, 3.0])
    q_lens = torch.tensor([2], dtype=torch.long, device=DEVICE)
    k_lens = torch.tensor([2], dtype=torch.long, device=DEVICE)
    return show(flash_attention(q, k, v, q_lens=q_lens, k_lens=k_lens))


def scenario_causal_zero_query_two_tokens():
    q = filled([0.0, 0.0])
    k = filled([1.0, 2.0])
    v = filled([1.0, 3.0])
    return show(flash_attention(q, k, v, causal=True))


def scenario_window_zero_zero_version_2():
    q = filled([0.0, 0.0, 0.0])
    k = filled([1.0, 2.0, 3.0])
    v = filled([1.0, 3.0, 5.0])
    return show(flash_attention(q, k, v, window_size=(0, 0), version=2))


def scenario_window_one_left_version_2():
    q = filled([0.0, 0.0, 0.0])
    k = filled([1.0, 2.0, 3.0])
    v = filled([1.0, 3.0, 5.0])
    return show(flash_attention(q, k, v, window_size=(1, 0), version=2))


def scenario_softmax_scale_zero_with_aligned_query():
    q = filled([4.0, -4.0])
    k = filled([4.0, -4.0])
    v = filled([1.0, 3.0])
    return show(flash_attention(q, k, v, softmax_scale=0.0))


def scenario_q_scale_zero_with_aligned_query():
    q = filled([4.0, -4.0])
    k = filled([4.0, -4.0])
    v = filled([1.0, 3.0])
    return show(flash_attention(q, k, v, q_scale=0.0))


def scenario_q_scale_minus_one_flips_the_aligned_query():
    q = filled([4.0, -4.0])
    k = filled([4.0, -4.0])
    v = filled([1.0, 3.0])
    return show(flash_attention(q, k, v, q_scale=-1.0))


def scenario_version_3_requested():
    return show(flash_attention(filled([0.0]), filled([1.0, -1.0]), filled([1.0, 3.0]),
                                version=3))


def scenario_version_3_requested_twice():
    first = flash_attention(filled([0.0]), filled([1.0, -1.0]), filled([1.0, 3.0]), version=3)
    second = flash_attention(filled([0.0]), filled([1.0, -1.0]), filled([2.0, 4.0]), version=3)
    return [show(first), show(second)]


def scenario_version_2_requested():
    return show(flash_attention(filled([0.0]), filled([1.0, -1.0]), filled([1.0, 3.0]),
                                version=2))


def scenario_dtype_float32_after_an_accepted_call():
    q, k, v = filled([0.0]), filled([1.0, -1.0]), filled([1.0, 3.0])
    accepted = show(flash_attention(q, k, v, dtype=torch.bfloat16))
    try:
        flash_attention(q, k, v, dtype=torch.float32)
    except AssertionError as error:
        return [accepted, type(error).__name__, str(error)]
    return [accepted, "no error"]


def scenario_processor_tensors_after_an_accepted_call():
    q, k, v = filled([0.0]), filled([1.0, -1.0]), filled([1.0, 3.0])
    accepted = show(flash_attention(q, k, v))
    try:
        flash_attention(q.cpu(), k.cpu(), v.cpu())
    except AssertionError as error:
        return [accepted, type(error).__name__, str(error)]
    return [accepted, "no error"]


def scenario_head_width_256_then_257():
    accepted = show(flash_attention(filled([0.0], width=256), filled([1.0, -1.0], width=256),
                                    filled([1.0, 3.0], width=256)))
    try:
        flash_attention(filled([0.0], width=257), filled([1.0, -1.0], width=257),
                        filled([1.0, 3.0], width=257))
    except AssertionError as error:
        return [accepted, type(error).__name__, str(error)]
    return [accepted, "no error"]


def scenario_attention_zero_query_two_keys():
    return show(attention(filled([0.0]), filled([1.0, -1.0]), filled([1.0, 3.0])))


def scenario_attention_causal_with_k_lens_fa_version_2():
    q = filled([0.0, 0.0])
    k = filled([1.0, 2.0])
    v = filled([1.0, 3.0])
    k_lens = torch.tensor([2], dtype=torch.long, device=DEVICE)
    return show(attention(q, k, v, k_lens=k_lens, causal=True, fa_version=2))


def scenario_attention_fa_version_3_requested():
    return show(attention(filled([0.0]), filled([1.0, -1.0]), filled([1.0, 3.0]),
                          fa_version=3))


def scenario_attention_same_call_twice():
    q, k, v = filled([4.0, -4.0]), filled([4.0, -4.0]), filled([1.0, 3.0])
    return [show(attention(q, k, v)), show(attention(q, k, v))]


def scenario_package_level_flash_attention_k_lens_one():
    q = filled([0.0, 0.0])
    k = filled([1.0, -1.0])
    v = filled([1.0, 3.0])
    k_lens = torch.tensor([1], dtype=torch.long, device=DEVICE)
    return show(wan.modules.flash_attention(q, k, v, k_lens=k_lens))
