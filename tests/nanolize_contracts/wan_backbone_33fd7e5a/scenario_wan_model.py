"""Scenarios for WanModel: what construction, unpatchify and forward show."""
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
if (REPO / "wan").is_dir() and str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEVICE = "cuda"


def build(**overrides):
    from wan.modules.model import WanModel

    kwargs = dict(model_type="t2v", patch_size=(1, 2, 2), text_len=5, in_dim=4, dim=64,
                  ffn_dim=64, freq_dim=16, text_dim=12, out_dim=3, num_heads=2, num_layers=1)
    kwargs.update(overrides)
    torch.manual_seed(0)
    return WanModel(**kwargs)


def layout(model):
    return sorted((name, list(value.shape)) for name, value in model.state_dict().items())


def public_config(model):
    return sorted((k, repr(v)) for k, v in dict(model.config).items() if not k.startswith("_"))


def scenario_config_of_small_t2v_model():
    return public_config(build())


def scenario_config_with_window_size_and_flags_given():
    return public_config(build(window_size=(2, 2), qk_norm=False, cross_attn_norm=False, eps=1e-4))


def scenario_state_dict_layout_one_layer():
    return layout(build())


def scenario_state_dict_layout_without_norms_patch_2_2_2():
    return layout(build(patch_size=(2, 2, 2), qk_norm=False, cross_attn_norm=False))


def scenario_state_dict_layout_zero_layers():
    return layout(build(num_layers=0))


def scenario_parameter_count_three_layers():
    return sum(p.numel() for p in build(num_layers=3).parameters())


def scenario_model_type_unknown():
    return build(model_type="t2i")


def scenario_dim_not_divisible_by_num_heads():
    return build(dim=30, num_heads=4)


def scenario_head_dim_odd():
    return build(dim=30, num_heads=2)


def scenario_freq_dim_and_text_len_of_one():
    return layout(build(freq_dim=2, text_len=1))


def scenario_unpatchify_two_tokens_in_width():
    rows = torch.arange(24, dtype=torch.float32).reshape(2, 12)
    out = build().unpatchify([rows], torch.tensor([[1, 1, 2]]))
    return [u.tolist() for u in out]


def scenario_unpatchify_two_frames_integer_rows():
    rows = torch.arange(24, dtype=torch.int64).reshape(2, 12)
    out = build().unpatchify([rows], torch.tensor([[2, 1, 1]]))
    return [str(out[0].dtype), list(out[0].shape), out[0].tolist()]


def scenario_unpatchify_patch_2_1_1_channel_override_2():
    rows = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    out = build(patch_size=(2, 1, 1)).unpatchify([rows], torch.tensor([[1, 2, 2]]), c=2)
    return [list(out[0].shape), out[0].tolist()]


def scenario_unpatchify_grid_larger_than_rows():
    return build().unpatchify([torch.zeros(2, 12)], torch.tensor([[1, 2, 2]]))


def scenario_unpatchify_zero_sized_grid():
    out = build().unpatchify([torch.zeros(3, 12)], torch.tensor([[0, 2, 2]]))
    return [list(u.shape) for u in out]


def scenario_unpatchify_more_grids_than_tensors():
    out = build().unpatchify([torch.ones(1, 12)], torch.tensor([[1, 1, 1], [1, 1, 1]]))
    return [list(u.shape) for u in out]


def scenario_init_weights_after_filling_with_ones():
    model = build()
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(1.0)
    torch.manual_seed(3)
    returned = model.init_weights()
    state = model.state_dict()
    zero = sorted(k for k, v in state.items() if torch.count_nonzero(v).item() == 0)
    ones = sorted(k for k, v in state.items() if bool((v == 1.0).all()))
    return [repr(returned), zero, ones]


def forward_inputs(frames=1, height=4, width=4, text_rows=3):
    gen = torch.Generator().manual_seed(5)
    x = torch.randn(4, frames, height, width, generator=gen).to(DEVICE)
    ctx = torch.randn(text_rows, 12, generator=gen).to(DEVICE)
    return x, torch.tensor([10.0]).to(DEVICE), ctx


def scenario_forward_fresh_model_shape_dtype_and_zero_output():
    model = build().to(DEVICE)
    x, t, ctx = forward_inputs()
    with torch.no_grad():
        out = model([x], t, [ctx], 4)
    return [list(out.shape), str(out.dtype), out.device.type, int(torch.count_nonzero(out).item())]


def scenario_forward_two_frames_padded_seq_len():
    model = build().to(DEVICE)
    x, t, ctx = forward_inputs(frames=2, height=2, width=6)
    with torch.no_grad():
        out = model([x], t, [ctx], 9)
    return [list(out.shape), bool(torch.isfinite(out).all().item())]


def scenario_forward_seq_len_too_small():
    model = build().to(DEVICE)
    x, t, ctx = forward_inputs()
    return model([x], t, [ctx], 3)


def scenario_forward_context_longer_than_text_len():
    model = build().to(DEVICE)
    x, t, ctx = forward_inputs(text_rows=6)
    return model([x], t, [ctx], 4)


def scenario_forward_odd_height_drops_last_row():
    model = build().to(DEVICE)
    x, t, ctx = forward_inputs(height=5, width=4)
    with torch.no_grad():
        out = model([x], t, [ctx], 4)
    return list(out.shape)
