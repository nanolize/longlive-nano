"""WanModel.forward on a device: output layout, padding, batching, rejected inputs.

The attention inside the model only runs on a CUDA device (in half precision),
so every model here is moved to it and floating-point results are compared with
a tolerance relative to the size of the output.
"""
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
if (REPO / "wan").is_dir() and str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEVICE = "cuda"

IN_DIM, OUT_DIM, TEXT_DIM, TEXT_LEN = 4, 3, 12, 5


def build(zero_head=False, **overrides):
    from wan.modules.model import WanModel

    kwargs = dict(
        model_type="t2v",
        patch_size=(1, 2, 2),
        text_len=TEXT_LEN,
        in_dim=IN_DIM,
        dim=64,
        ffn_dim=64,
        freq_dim=16,
        text_dim=TEXT_DIM,
        out_dim=OUT_DIM,
        num_heads=2,
        num_layers=2,
    )
    kwargs.update(overrides)
    torch.manual_seed(0)
    model = WanModel(**kwargs)
    if not zero_head:
        # a freshly built model has a zero output layer; give it weights so that
        # the output shows what the blocks computed
        state = model.state_dict()
        gen = torch.Generator().manual_seed(7)
        state["head.head.weight"] = torch.randn(state["head.head.weight"].shape, generator=gen) * 0.3
        # text and time embeddings start out small (std 0.02); make them count
        for name in ("text_embedding.0.weight", "text_embedding.2.weight",
                     "time_embedding.0.weight", "time_embedding.2.weight"):
            state[name] = torch.randn(state[name].shape, generator=gen) * 0.4
        model.load_state_dict(state)
    return model.to(DEVICE).eval()


def video(seed, frames=2, height=4, width=6, channels=IN_DIM):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(channels, frames, height, width, generator=gen).to(DEVICE)


def text(seed, length=3):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(length, TEXT_DIM, generator=gen).to(DEVICE)


def steps(*values):
    return torch.tensor(list(values), dtype=torch.float32).to(DEVICE)


def run(model, *args, **kwargs):
    with torch.no_grad():
        return model(*args, **kwargs).float().cpu()


def gap(a, b):
    """Largest difference of two outputs, relative to the size of the second."""
    assert a.shape == b.shape
    return float((a - b).abs().max()) / float(b.abs().max())


SAME = 0.03      # two computations of the same result agree to this
OTHER = 0.15     # a different input moves the output at least this far


def test_fresh_model_returns_zeros_in_video_layout():
    model = build(zero_head=True)
    out = model([video(1), video(2)], steps(500.0, 20.0), [text(3), text(4)], 12)
    assert isinstance(out, torch.Tensor)
    assert tuple(out.shape) == (2, OUT_DIM, 2, 4, 6)
    assert out.dtype == torch.float32
    assert out.device.type == "cuda"
    # the output layer is initialised with zeros
    assert torch.isfinite(out).all().item() is True
    assert float(out.abs().max()) <= 1e-6


def test_output_shape_follows_frames_height_width_and_out_dim():
    model = build()
    out = run(model, [video(1, frames=3, height=2, width=8)], steps(7.0), [text(3)], 12)
    assert tuple(out.shape) == (1, OUT_DIM, 3, 2, 8)
    assert torch.isfinite(out).all().item() is True
    assert float(out.abs().max()) > 1e-3

    # one frame of one patch is the smallest input: a single token
    small = run(model, [video(1, frames=1, height=2, width=2)], steps(7.0), [text(3)], 1)
    assert tuple(small.shape) == (1, OUT_DIM, 1, 2, 2)
    assert torch.isfinite(small).all().item() is True


def test_patch_size_sets_the_token_grid():
    model = build(patch_size=(2, 2, 2))
    x = video(5, frames=4, height=4, width=4)
    # 2 * 2 * 2 tokens
    out = run(model, [x], steps(100.0), [text(3)], 8)
    assert tuple(out.shape) == (1, OUT_DIM, 4, 4, 4)
    with pytest.raises(AssertionError):
        model([x], steps(100.0), [text(3)], 7)


def test_same_call_twice_gives_the_same_result():
    model = build()
    args = ([video(1), video(2)], steps(500.0, 20.0), [text(3), text(4)], 12)
    first = run(model, *args)
    second = run(model, *args)
    assert gap(first, second) <= SAME
    assert float(first.abs().max()) > 1e-3


def test_seq_len_padding_does_not_change_the_result():
    model = build()
    x, t, ctx = [video(1)], steps(250.0), [text(3)]
    exact = run(model, x, t, ctx, 12)      # 2 * 2 * 3 = 12 tokens
    padded = run(model, x, t, ctx, 19)
    assert tuple(padded.shape) == (1, OUT_DIM, 2, 4, 6)
    assert gap(padded, exact) <= SAME


def test_seq_len_shorter_than_the_tokens_is_rejected_then_model_still_works():
    model = build()
    x, t, ctx = [video(1)], steps(250.0), [text(3)]
    before = run(model, x, t, ctx, 12)
    with pytest.raises(AssertionError):
        model(x, t, ctx, 11)
    after = run(model, x, t, ctx, 12)
    assert gap(after, before) <= SAME


def test_batch_entries_are_computed_independently():
    model = build()
    xa, xb = video(1), video(2)
    ca, cb = text(3), text(4, length=5)
    both = run(model, [xa, xb], steps(900.0, 30.0), [ca, cb], 12)
    only_a = run(model, [xa], steps(900.0), [ca], 12)
    only_b = run(model, [xb], steps(30.0), [cb], 12)
    assert tuple(both.shape) == (2, OUT_DIM, 2, 4, 6)
    assert gap(both[0:1], only_a) <= SAME
    assert gap(both[1:2], only_b) <= SAME
    # and the two entries are not the same result
    assert gap(both[0:1], only_b) >= OTHER


def test_stacked_tensors_are_accepted_like_lists():
    model = build()
    xa, xb = video(1), video(2)
    ca, cb = text(3), text(4)
    t = steps(900.0, 30.0)
    from_lists = run(model, [xa, xb], t, [ca, cb], 12)
    from_tensors = run(model, torch.stack([xa, xb]), t, torch.stack([ca, cb]), 12)
    assert gap(from_tensors, from_lists) <= SAME


def test_keyword_arguments_match_positional_ones():
    model = build()
    x, t, ctx = [video(1)], steps(250.0), [text(3)]
    positional = run(model, x, t, ctx, 12)
    keyword = run(model, x=x, t=t, context=ctx, seq_len=12)
    assert gap(keyword, positional) <= SAME


def test_short_context_is_padded_with_zero_rows_up_to_text_len():
    model = build()
    x, t = [video(1)], steps(250.0)
    short = text(3, length=2)
    explicit = torch.cat([short, torch.zeros(TEXT_LEN - 2, TEXT_DIM).to(DEVICE)])
    assert tuple(explicit.shape) == (TEXT_LEN, TEXT_DIM)
    assert gap(run(model, x, t, [short], 12), run(model, x, t, [explicit], 12)) <= SAME


def test_context_longer_than_text_len_is_rejected():
    model = build()
    x, t = [video(1)], steps(250.0)
    full = run(model, x, t, [text(3, length=TEXT_LEN)], 12)
    assert tuple(full.shape) == (1, OUT_DIM, 2, 4, 6)
    with pytest.raises(RuntimeError):
        model(x, t, [text(3, length=TEXT_LEN + 1)], 12)


def test_result_depends_on_video_timestep_and_text():
    model = build()
    base = run(model, [video(1)], steps(250.0), [text(3)], 12)
    assert gap(run(model, [video(2)], steps(250.0), [text(3)], 12), base) >= OTHER
    assert gap(run(model, [video(1)], steps(900.0), [text(3)], 12), base) >= OTHER
    assert gap(run(model, [video(1)], steps(250.0), [text(4)], 12), base) >= OTHER


def test_integer_and_float_timesteps_agree():
    model = build()
    x, ctx = [video(1)], [text(3)]
    as_float = run(model, x, steps(250.0), ctx, 12)
    as_int = run(model, x, torch.tensor([250]).to(DEVICE), ctx, 12)
    assert gap(as_int, as_float) <= SAME


def test_wrong_channel_count_is_rejected():
    model = build()
    with pytest.raises(RuntimeError):
        model([video(1, channels=IN_DIM + 1)], steps(250.0), [text(3)], 12)


def test_gradients_reach_the_parameters():
    model = build()
    out = model([video(1)], steps(250.0), [text(3)], 12)
    assert out.requires_grad is True
    out.float().pow(2).sum().backward()
    grads = {name: p.grad for name, p in model.named_parameters()}
    for name in ("head.head.weight", "patch_embedding.weight", "blocks.0.self_attn.q.weight",
                 "blocks.1.cross_attn.v.weight", "text_embedding.0.weight", "time_embedding.0.weight"):
        assert grads[name] is not None, name
        assert float(grads[name].abs().max()) > 0.0, name
