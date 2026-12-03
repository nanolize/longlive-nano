"""Behavior of wan.modules.attention.flash_attention / attention on a CUDA device.

Every result is compared with a plain softmax attention computed on the
processor in double precision from the very same inputs, so the tests hold for
whichever FlashAttention backend the project selects for the device.
"""
import warnings

import pytest
import torch

import wan.modules
from wan.modules.attention import attention, flash_attention

DEVICE = "cuda"
FA3_WARNING = "Flash attention 3 is not available, use flash attention 2 instead."

# Largest deviation tolerated between a half precision result of the device
# and the double precision reference.
TOLERANCE = {torch.bfloat16: 0.06, torch.float16: 0.01}


def make(seed, shape, dtype=torch.float32):
    """Seeded normal tensor, drawn on the processor so that it is the same on every device."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator).to(dtype).to(DEVICE)


def rounded(x, dtype):
    """The values the computation sees once x is cast to the half precision dtype."""
    return x.to(dtype).double().cpu()


def reference(q, k, v, k_lens=None, scale=None, causal=False, window=None):
    """Plain softmax attention on [B, L, N, C] tensors, in double precision on the processor."""
    q, k, v = (x.detach().double().cpu() for x in (q, k, v))
    b, lq, c = q.shape[0], q.shape[1], q.shape[3]
    lk = k.shape[1]
    if scale is None:
        scale = c ** -0.5
    logits = torch.einsum("blnc,bmnc->bnlm", q, k) * scale
    blocked = torch.zeros(b, 1, lq, lk, dtype=torch.bool)
    if k_lens is not None:
        for i, valid in enumerate(k_lens):
            blocked[i, :, :, int(valid):] = True
    rows = torch.arange(lq).view(lq, 1)
    cols = torch.arange(lk).view(1, lk)
    if causal:
        blocked |= cols > rows
    if window is not None:
        left, right = window
        blocked |= (cols < rows - left) | (cols > rows + right)
    weights = logits.masked_fill(blocked, float("-inf")).softmax(-1)
    return torch.einsum("bnlm,bmnc->blnc", weights, v)


def max_error(out, expected):
    """Largest absolute difference; the shapes have to agree first."""
    assert tuple(out.shape) == tuple(expected.shape)
    return (out.detach().double().cpu() - expected.detach().double().cpu()).abs().max().item()


def fa3_selected():
    """Whether the project is documented to pick FlashAttention 3 here."""
    try:
        import flash_attn_interface  # noqa: F401
    except ModuleNotFoundError:
        return False
    return torch.cuda.get_device_capability()[0] >= 9


def fa3_warnings(caught):
    return [str(w.message) for w in caught
            if issubclass(w.category, UserWarning) and "Flash attention 3" in str(w.message)]


def test_float32_inputs_are_computed_in_bfloat16_and_returned_as_float32():
    q = make(0, (2, 5, 2, 16))
    k = make(1, (2, 7, 2, 16))
    v = make(2, (2, 7, 2, 16))
    out = flash_attention(q, k, v)
    assert out.dtype == torch.float32
    assert out.device.type == "cuda"
    assert tuple(out.shape) == (2, 5, 2, 16)
    expected = reference(rounded(q, torch.bfloat16), rounded(k, torch.bfloat16),
                         rounded(v, torch.bfloat16))
    assert max_error(out, expected) < TOLERANCE[torch.bfloat16]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_inputs_keep_their_dtype(dtype):
    q = make(3, (2, 4, 3, 32), dtype)
    k = make(4, (2, 6, 3, 32), dtype)
    v = make(5, (2, 6, 3, 32), dtype)
    out = flash_attention(q, k, v)
    assert out.dtype == dtype
    assert tuple(out.shape) == (2, 4, 3, 32)
    assert max_error(out, reference(q, k, v)) < TOLERANCE[dtype]


def test_dtype_argument_selects_float16_for_full_precision_inputs():
    q = make(6, (1, 4, 2, 16))
    k = make(7, (1, 5, 2, 16))
    v = make(8, (1, 5, 2, 16))
    out = flash_attention(q, k, v, dtype=torch.float16)
    assert out.dtype == torch.float32
    expected = reference(rounded(q, torch.float16), rounded(k, torch.float16),
                         rounded(v, torch.float16))
    assert max_error(out, expected) < TOLERANCE[torch.float16]


def test_float64_inputs_come_back_as_float64():
    q = make(9, (1, 3, 1, 8), torch.float64)
    k = make(10, (1, 4, 1, 8), torch.float64)
    v = make(11, (1, 4, 1, 8), torch.float64)
    out = flash_attention(q, k, v)
    assert out.dtype == torch.float64
    expected = reference(rounded(q, torch.bfloat16), rounded(k, torch.bfloat16),
                         rounded(v, torch.bfloat16))
    assert max_error(out, expected) < TOLERANCE[torch.bfloat16]


def test_query_takes_the_half_dtype_of_the_value():
    q = make(12, (1, 4, 2, 16))
    k = make(13, (1, 5, 2, 16))
    v = make(14, (1, 5, 2, 16), torch.float16)
    out = flash_attention(q, k, v)
    assert out.dtype == torch.float32
    expected = reference(rounded(q, torch.bfloat16), rounded(k, torch.bfloat16), v)
    assert max_error(out, expected) < TOLERANCE[torch.bfloat16]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dtype_argument_must_be_half_precision(dtype):
    q = make(15, (1, 2, 1, 8))
    with pytest.raises(AssertionError):
        flash_attention(q, q, q, dtype=dtype)
    # the same inputs are accepted with a half precision dtype
    out = flash_attention(q, q, q, dtype=torch.bfloat16)
    assert tuple(out.shape) == (1, 2, 1, 8)


def test_tensors_on_the_processor_are_rejected():
    generator = torch.Generator().manual_seed(16)
    q = torch.randn(1, 2, 1, 8, generator=generator, device="cpu")
    with pytest.raises(AssertionError):
        flash_attention(q, q, q)
    out = flash_attention(q.to(DEVICE), q.to(DEVICE), q.to(DEVICE))
    assert out.device.type == "cuda"


def test_head_dimension_256_is_the_largest_accepted():
    q = make(17, (1, 3, 1, 256), torch.float16)
    k = make(18, (1, 4, 1, 256), torch.float16)
    v = make(19, (1, 4, 1, 256), torch.float16)
    out = flash_attention(q, k, v)
    assert tuple(out.shape) == (1, 3, 1, 256)
    assert max_error(out, reference(q, k, v)) < TOLERANCE[torch.float16]

    too_wide = make(20, (1, 3, 1, 257), torch.float16)
    with pytest.raises(AssertionError):
        flash_attention(too_wide, too_wide, too_wide)


def test_single_token_single_head_returns_the_value():
    q = make(21, (1, 1, 1, 8), torch.float16)
    k = make(22, (1, 1, 1, 8), torch.float16)
    v = make(23, (1, 1, 1, 8), torch.float16)
    out = flash_attention(q, k, v)
    assert tuple(out.shape) == (1, 1, 1, 8)
    assert max_error(out, v) < 1e-3


def test_k_lens_hides_the_trailing_keys_of_each_sample():
    q = make(24, (2, 4, 2, 16), torch.float16)
    k = make(25, (2, 6, 2, 16), torch.float16)
    v = make(26, (2, 6, 2, 16), torch.float16)
    k_lens = torch.tensor([2, 6], dtype=torch.long, device=DEVICE)
    out = flash_attention(q, k, v, k_lens=k_lens)
    assert tuple(out.shape) == (2, 4, 2, 16)
    masked = reference(q, k, v, k_lens=[2, 6])
    assert max_error(out, masked) < TOLERANCE[torch.float16]
    # the hidden keys really matter for this input: ignoring k_lens is far off
    assert max_error(out, reference(q, k, v)) > 0.2

    # whatever stands in the hidden positions has no influence
    k2, v2 = k.clone(), v.clone()
    k2[0, 2:] = 7.0
    v2[0, 2:] = -50.0
    again = flash_attention(q, k2, v2, k_lens=k_lens)
    assert max_error(again, out) < 1e-3


def test_full_lengths_equal_no_lengths():
    q = make(27, (2, 3, 2, 16), torch.float16)
    k = make(28, (2, 5, 2, 16), torch.float16)
    v = make(29, (2, 5, 2, 16), torch.float16)
    plain = flash_attention(q, k, v)
    q_lens = torch.tensor([3, 3], dtype=torch.long, device=DEVICE)
    k_lens = torch.tensor([5, 5], dtype=torch.long, device=DEVICE)
    with_k = flash_attention(q, k, v, k_lens=k_lens)
    with_q = flash_attention(q, k, v, q_lens=q_lens)
    with_both = flash_attention(q, k, v, q_lens=q_lens, k_lens=k_lens)
    assert max_error(plain, reference(q, k, v)) < TOLERANCE[torch.float16]
    assert max_error(with_k, plain) < 1e-3
    assert max_error(with_q, plain) < 1e-3
    assert max_error(with_both, plain) < 1e-3


def test_q_scale_multiplies_the_query():
    q = make(30, (1, 4, 2, 16), torch.float16)
    k = make(31, (1, 6, 2, 16), torch.float16)
    v = make(32, (1, 6, 2, 16), torch.float16)
    out = flash_attention(q, k, v, q_scale=3.0)
    assert max_error(out, reference(q * 3.0, k, v)) < TOLERANCE[torch.float16]
    assert max_error(out, reference(q, k, v)) > 0.2

    # a query scaled to zero looks at every key alike
    flat = flash_attention(q, k, v, q_scale=0.0)
    mean = v.double().mean(dim=1, keepdim=True).expand(1, 4, 2, 16)
    assert max_error(flat, mean) < TOLERANCE[torch.float16]


def test_softmax_scale_replaces_the_default_scaling():
    q = make(33, (1, 4, 2, 16), torch.float16)
    k = make(34, (1, 6, 2, 16), torch.float16)
    v = make(35, (1, 6, 2, 16), torch.float16)
    default = flash_attention(q, k, v)
    assert max_error(default, reference(q, k, v, scale=0.25)) < TOLERANCE[torch.float16]

    sharp = flash_attention(q, k, v, softmax_scale=1.0)
    assert max_error(sharp, reference(q, k, v, scale=1.0)) < TOLERANCE[torch.float16]
    assert max_error(sharp, default) > 0.2

    # a scale next to zero flattens the weights: every query looks at every key alike
    flat = flash_attention(q, k, v, softmax_scale=1e-6)
    assert max_error(flat, reference(q, k, v, scale=1e-6)) < TOLERANCE[torch.float16]
    mean = v.double().mean(dim=1, keepdim=True).expand(1, 4, 2, 16)
    assert max_error(flat, mean) < TOLERANCE[torch.float16]
    assert max_error(flat, default) > 0.2


def test_causal_mask_hides_later_keys():
    q = make(36, (2, 5, 2, 16), torch.float16)
    k = make(37, (2, 5, 2, 16), torch.float16)
    v = make(38, (2, 5, 2, 16), torch.float16)
    out = flash_attention(q, k, v, causal=True)
    assert max_error(out, reference(q, k, v, causal=True)) < TOLERANCE[torch.float16]
    assert max_error(out, reference(q, k, v)) > 0.2
    # the first query sees the first key only
    assert max_error(out[:, 0], v[:, 0]) < 1e-3

    full = flash_attention(q, k, v, causal=False)
    assert max_error(full, reference(q, k, v)) < TOLERANCE[torch.float16]


def test_window_size_limits_attention_with_flash_attention_2():
    q = make(39, (1, 5, 2, 16), torch.float16)
    k = make(40, (1, 5, 2, 16), torch.float16)
    v = make(41, (1, 5, 2, 16), torch.float16)
    # a window without neighbours: every query sees the key at its own position
    own = flash_attention(q, k, v, window_size=(0, 0), version=2)
    assert max_error(own, v) < 1e-3

    left = flash_attention(q, k, v, window_size=(1, 0), version=2)
    assert max_error(left, reference(q, k, v, window=(1, 0))) < TOLERANCE[torch.float16]
    assert max_error(left, reference(q, k, v)) > 0.2

    unlimited = flash_attention(q, k, v, window_size=(-1, -1), version=2)
    assert max_error(unlimited, reference(q, k, v)) < TOLERANCE[torch.float16]


def test_version_2_and_default_do_not_warn():
    q = make(42, (1, 3, 2, 16), torch.float16)
    k = make(43, (1, 4, 2, 16), torch.float16)
    v = make(44, (1, 4, 2, 16), torch.float16)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        explicit = flash_attention(q, k, v, version=2)
        default = flash_attention(q, k, v)
    assert fa3_warnings(caught) == []
    expected = reference(q, k, v)
    assert max_error(explicit, expected) < TOLERANCE[torch.float16]
    assert max_error(default, expected) < TOLERANCE[torch.float16]


def test_version_3_warns_and_uses_flash_attention_2_when_fa3_is_unavailable():
    q = make(45, (1, 3, 2, 16), torch.float16)
    k = make(46, (1, 4, 2, 16), torch.float16)
    v = make(47, (1, 4, 2, 16), torch.float16)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = flash_attention(q, k, v, version=3)
        second = flash_attention(q, k, v, version=3)
    # one warning for each call that asks for an unavailable FA3, none otherwise
    assert fa3_warnings(caught) == ([] if fa3_selected() else [FA3_WARNING, FA3_WARNING])
    expected = reference(q, k, v)
    assert first.dtype == torch.float16
    assert max_error(first, expected) < TOLERANCE[torch.float16]
    assert max_error(second, expected) < TOLERANCE[torch.float16]


def test_attention_forwards_its_arguments_to_flash_attention():
    q = make(48, (2, 5, 2, 16), torch.float16)
    k = make(49, (2, 5, 2, 16), torch.float16)
    v = make(50, (2, 5, 2, 16), torch.float16)
    plain = attention(q, k, v)
    assert tuple(plain.shape) == (2, 5, 2, 16)
    assert max_error(plain, reference(q, k, v)) < TOLERANCE[torch.float16]
    assert max_error(plain, flash_attention(q, k, v)) < 1e-3

    k_lens = torch.tensor([3, 5], dtype=torch.long, device=DEVICE)
    masked = attention(q, k, v, k_lens=k_lens, fa_version=2)
    assert max_error(masked, reference(q, k, v, k_lens=[3, 5])) < TOLERANCE[torch.float16]
    assert max_error(masked, plain) > 0.2

    shaped = attention(q, k, v, softmax_scale=0.5, q_scale=2.0, causal=True, fa_version=2)
    expected = reference(q * 2.0, k, v, scale=0.5, causal=True)
    assert max_error(shaped, expected) < TOLERANCE[torch.float16]
    assert max_error(shaped, plain) > 0.2

    windowed = attention(q, k, v, window_size=(0, 0), fa_version=2)
    assert max_error(windowed, v) < 1e-3


def test_attention_with_fa_version_3_warns_like_flash_attention():
    q = make(51, (1, 3, 2, 16), torch.float16)
    k = make(52, (1, 4, 2, 16), torch.float16)
    v = make(53, (1, 4, 2, 16), torch.float16)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = attention(q, k, v, fa_version=3)
    assert fa3_warnings(caught) == ([] if fa3_selected() else [FA3_WARNING])
    assert max_error(out, reference(q, k, v)) < TOLERANCE[torch.float16]


def test_package_level_flash_attention_computes_the_same_attention():
    q = make(55, (2, 4, 2, 16), torch.float16)
    k = make(56, (2, 6, 2, 16), torch.float16)
    v = make(57, (2, 6, 2, 16), torch.float16)
    k_lens = torch.tensor([6, 1], dtype=torch.long, device=DEVICE)
    out = wan.modules.flash_attention(q, k, v, k_lens=k_lens)
    assert out.dtype == torch.float16
    assert max_error(out, reference(q, k, v, k_lens=[6, 1])) < TOLERANCE[torch.float16]
    # with a single visible key the result is that key's value
    assert max_error(out[1], v[1, :1].expand(4, 2, 16)) < 1e-3
    assert max_error(out, flash_attention(q, k, v, k_lens=k_lens)) < 1e-3
