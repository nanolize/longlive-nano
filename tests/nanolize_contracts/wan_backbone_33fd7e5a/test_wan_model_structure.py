"""WanModel: construction, registered config, checkpoint layout, init_weights, unpatchify.

Everything here is computed on the processor (the models are built and kept on
"cpu"); the file still needs a device to be present because importing
``wan.modules`` asks CUDA for its current device.
"""
import json
import math
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
if (REPO / "wan").is_dir() and str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def tiny_kwargs(**overrides):
    kwargs = dict(
        model_type="t2v",
        patch_size=(1, 2, 2),
        text_len=6,
        in_dim=4,
        dim=24,
        ffn_dim=32,
        freq_dim=16,
        text_dim=10,
        out_dim=3,
        num_heads=2,
        num_layers=1,
    )
    kwargs.update(overrides)
    return kwargs


def build(**overrides):
    from wan.modules.model import WanModel

    torch.manual_seed(0)
    return WanModel(**tiny_kwargs(**overrides)).to("cpu")


def shapes(model):
    return {name: tuple(value.shape) for name, value in model.state_dict().items()}


BLOCK_SHAPES = {
    "modulation": (1, 6, 24),
    "self_attn.q.weight": (24, 24),
    "self_attn.q.bias": (24,),
    "self_attn.k.weight": (24, 24),
    "self_attn.k.bias": (24,),
    "self_attn.v.weight": (24, 24),
    "self_attn.v.bias": (24,),
    "self_attn.o.weight": (24, 24),
    "self_attn.o.bias": (24,),
    "self_attn.norm_q.weight": (24,),
    "self_attn.norm_k.weight": (24,),
    "norm3.weight": (24,),
    "norm3.bias": (24,),
    "cross_attn.q.weight": (24, 24),
    "cross_attn.q.bias": (24,),
    "cross_attn.k.weight": (24, 24),
    "cross_attn.k.bias": (24,),
    "cross_attn.v.weight": (24, 24),
    "cross_attn.v.bias": (24,),
    "cross_attn.o.weight": (24, 24),
    "cross_attn.o.bias": (24,),
    "cross_attn.norm_q.weight": (24,),
    "cross_attn.norm_k.weight": (24,),
    "ffn.0.weight": (32, 24),
    "ffn.0.bias": (32,),
    "ffn.2.weight": (24, 32),
    "ffn.2.bias": (24,),
}

TRUNK_SHAPES = {
    "patch_embedding.weight": (24, 4, 1, 2, 2),
    "patch_embedding.bias": (24,),
    "text_embedding.0.weight": (24, 10),
    "text_embedding.0.bias": (24,),
    "text_embedding.2.weight": (24, 24),
    "text_embedding.2.bias": (24,),
    "time_embedding.0.weight": (24, 16),
    "time_embedding.0.bias": (24,),
    "time_embedding.2.weight": (24, 24),
    "time_embedding.2.bias": (24,),
    "time_projection.1.weight": (144, 24),
    "time_projection.1.bias": (144,),
    "head.modulation": (1, 2, 24),
    "head.head.weight": (12, 24),
    "head.head.bias": (12,),
}


def expected_shapes(num_layers):
    expected = dict(TRUNK_SHAPES)
    for index in range(num_layers):
        for name, shape in BLOCK_SHAPES.items():
            expected["blocks.%d.%s" % (index, name)] = shape
    return expected


# ---------------------------------------------------------------- class and config

def test_class_is_a_diffusers_model_reachable_from_both_modules():
    import wan.modules
    import wan.modules.model
    from diffusers.configuration_utils import ConfigMixin
    from diffusers.models.modeling_utils import ModelMixin

    for cls in (wan.modules.WanModel, wan.modules.model.WanModel):
        assert issubclass(cls, ModelMixin)
        assert issubclass(cls, ConfigMixin)
        assert issubclass(cls, torch.nn.Module)
        assert cls.__name__ == "WanModel"

    torch.manual_seed(0)
    model = wan.modules.WanModel(**tiny_kwargs())
    assert isinstance(model, wan.modules.model.WanModel)
    assert isinstance(model, ModelMixin)


def test_config_registers_the_arguments_that_are_not_ignored():
    model = build(num_layers=2)
    public = {k: v for k, v in dict(model.config).items() if not k.startswith("_")}
    assert public == {
        "model_type": "t2v",
        "text_len": 6,
        "in_dim": 4,
        "dim": 24,
        "ffn_dim": 32,
        "freq_dim": 16,
        "out_dim": 3,
        "num_heads": 2,
        "num_layers": 2,
        "eps": 1e-06,
    }
    # the five arguments the class keeps out of its config
    for ignored in ("patch_size", "text_dim", "window_size", "qk_norm", "cross_attn_norm"):
        assert ignored not in model.config
    assert model.config.dim == 24
    assert model.config.num_layers == 2
    assert model.config["eps"] == pytest.approx(1e-6)


def test_config_takes_explicit_eps_and_model_type():
    model = build(eps=1e-3)
    assert model.config.eps == pytest.approx(1e-3)
    assert model.config.model_type == "t2v"


# ---------------------------------------------------------------- checkpoint layout

def test_state_dict_layout_of_one_layer_model():
    model = build(num_layers=1)
    assert shapes(model) == expected_shapes(1)


def test_state_dict_layout_grows_by_one_block_per_layer():
    one = shapes(build(num_layers=1))
    three = shapes(build(num_layers=3))
    assert three == expected_shapes(3)
    assert len(three) - len(one) == 2 * len(BLOCK_SHAPES)


def test_zero_layers_keeps_only_embeddings_and_head():
    model = build(num_layers=0)
    assert shapes(model) == TRUNK_SHAPES
    assert sum(p.numel() for p in model.parameters()) == 6228


def test_parameter_counts():
    assert sum(p.numel() for p in build(num_layers=1).parameters()) == 12908
    assert sum(p.numel() for p in build(num_layers=2).parameters()) == 19588


def test_all_parameters_are_float32_and_trainable():
    model = build()
    params = list(model.parameters())
    assert len(params) == len(expected_shapes(1))
    assert all(p.dtype == torch.float32 for p in params)
    assert all(p.requires_grad for p in params)
    assert all(p.device.type == "cpu" for p in params)


def test_dimension_arguments_shape_the_layers():
    model = build(patch_size=(2, 1, 3), in_dim=5, dim=16, ffn_dim=20, freq_dim=8,
                  text_dim=7, out_dim=2, num_heads=4)
    got = shapes(model)
    assert got["patch_embedding.weight"] == (16, 5, 2, 1, 3)
    assert got["text_embedding.0.weight"] == (16, 7)
    assert got["text_embedding.2.weight"] == (16, 16)
    assert got["time_embedding.0.weight"] == (16, 8)
    assert got["time_projection.1.weight"] == (96, 16)
    assert got["blocks.0.ffn.0.weight"] == (20, 16)
    assert got["blocks.0.ffn.2.weight"] == (16, 20)
    assert got["blocks.0.modulation"] == (1, 6, 16)
    assert got["head.modulation"] == (1, 2, 16)
    # the head emits out_dim values for every position of a patch: 2 * (2*1*3)
    assert got["head.head.weight"] == (12, 16)
    assert got["head.head.bias"] == (12,)


def test_default_patch_size_text_dim_and_norm_flags():
    from wan.modules.model import WanModel

    torch.manual_seed(0)
    model = WanModel(text_len=6, in_dim=4, dim=24, ffn_dim=32, freq_dim=16,
                     out_dim=3, num_heads=2, num_layers=1)
    got = shapes(model)
    assert got["patch_embedding.weight"] == (24, 4, 1, 2, 2)
    assert got["text_embedding.0.weight"] == (24, 4096)
    assert got["head.head.weight"] == (12, 24)
    assert "blocks.0.norm3.weight" in got
    assert "blocks.0.self_attn.norm_q.weight" in got
    assert "blocks.0.cross_attn.norm_k.weight" in got
    assert model.config.model_type == "t2v"


def test_qk_norm_off_drops_the_query_key_norm_weights():
    got = shapes(build(qk_norm=False))
    want = {k: v for k, v in expected_shapes(1).items() if ".norm_q." not in k and ".norm_k." not in k}
    assert len(want) == len(expected_shapes(1)) - 4
    assert got == want


def test_cross_attn_norm_off_drops_norm3():
    got = shapes(build(cross_attn_norm=False))
    want = {k: v for k, v in expected_shapes(1).items() if ".norm3." not in k}
    assert len(want) == len(expected_shapes(1)) - 2
    assert got == want


# ---------------------------------------------------------------- rejected arguments

def test_unknown_model_type_is_rejected():
    from wan.modules.model import WanModel

    with pytest.raises(AssertionError):
        WanModel(**tiny_kwargs(model_type="v2v"))


def test_dim_not_divisible_by_heads_is_rejected():
    from wan.modules.model import WanModel

    with pytest.raises(AssertionError):
        WanModel(**tiny_kwargs(dim=10, num_heads=4))


def test_odd_head_dimension_is_rejected_and_even_one_accepted():
    from wan.modules.model import WanModel

    # 24 / 8 = 3 channels per head: divisible, but odd
    with pytest.raises(AssertionError):
        WanModel(**tiny_kwargs(dim=24, num_heads=8))
    # 24 / 12 = 2 channels per head is the smallest even head
    model = WanModel(**tiny_kwargs(dim=24, num_heads=12))
    assert shapes(model)["blocks.0.self_attn.q.weight"] == (24, 24)


# ---------------------------------------------------------------- init_weights

def linear_bias_names(names):
    return [n for n in names if n.endswith(".bias") and ".norm3." not in n and n != "patch_embedding.bias"]


def test_fresh_model_has_zero_output_layer_and_zero_linear_biases():
    model = build(num_layers=2)
    state = model.state_dict()
    assert torch.count_nonzero(state["head.head.weight"]).item() == 0
    biases = linear_bias_names(state)
    assert len(biases) == 6 + 2 * 10
    for name in biases:
        assert torch.count_nonzero(state[name]).item() == 0, name
    # the other linear weights are not left at zero
    assert torch.count_nonzero(state["blocks.1.ffn.0.weight"]).item() > 700


def test_init_weights_reinitialises_linear_layers_and_patch_embedding():
    model = build(dim=32, text_dim=20, freq_dim=16, ffn_dim=48, num_heads=2, num_layers=2)
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(1.0)
    before = model.state_dict()
    assert all(bool((v == 1.0).all()) for v in before.values())

    torch.manual_seed(1234)
    result = model.init_weights()
    assert result is None
    state = model.state_dict()

    # output layer and every linear bias are zero again
    assert torch.count_nonzero(state["head.head.weight"]).item() == 0
    biases = linear_bias_names(state)
    assert len(biases) == 6 + 2 * 10
    for name in biases:
        assert torch.count_nonzero(state[name]).item() == 0, name

    # Xavier-uniform linear weights stay inside +-sqrt(6 / (fan_in + fan_out))
    for name in ("blocks.0.ffn.0.weight", "blocks.1.self_attn.q.weight",
                 "blocks.1.cross_attn.o.weight", "time_projection.1.weight"):
        w = state[name]
        bound = math.sqrt(6.0 / (w.shape[0] + w.shape[1]))
        assert float(w.abs().max()) <= bound + 1e-6, name
        assert float(w.abs().max()) > 0.9 * bound, name
        assert float(w.std()) == pytest.approx(bound / math.sqrt(3.0), rel=0.15), name
        assert abs(float(w.mean())) < 0.1 * bound, name

    # patch embedding: Xavier-uniform over (dim, in_dim * prod(patch_size))
    w = state["patch_embedding.weight"]
    bound = math.sqrt(6.0 / (32 + 4 * 4))
    assert float(w.abs().max()) <= bound + 1e-6
    assert float(w.abs().max()) > 0.9 * bound
    assert float(w.std()) == pytest.approx(bound / math.sqrt(3.0), rel=0.15)

    # text and time embeddings: normal with standard deviation 0.02
    for name in ("text_embedding.0.weight", "text_embedding.2.weight",
                 "time_embedding.0.weight", "time_embedding.2.weight"):
        w = state[name]
        assert float(w.std()) == pytest.approx(0.02, rel=0.2), name
        assert float(w.abs().max()) < 0.12, name
        assert abs(float(w.mean())) < 0.005, name

    # what is neither a linear layer nor the patch embedding weight is left alone
    for name in ("patch_embedding.bias", "blocks.0.modulation", "head.modulation",
                 "blocks.0.self_attn.norm_q.weight", "blocks.1.cross_attn.norm_k.weight",
                 "blocks.0.norm3.weight", "blocks.1.norm3.bias"):
        assert bool((state[name] == 1.0).all()), name


def test_init_weights_called_twice_draws_new_weights_and_keeps_zeros():
    model = build()
    first = {k: v.clone() for k, v in model.state_dict().items()}
    model.init_weights()
    second = {k: v.clone() for k, v in model.state_dict().items()}
    model.init_weights()
    third = model.state_dict()
    for name in ("blocks.0.ffn.0.weight", "text_embedding.0.weight", "patch_embedding.weight"):
        assert not torch.equal(first[name], second[name]), name
        assert not torch.equal(second[name], third[name]), name
    for state in (second, third):
        assert torch.count_nonzero(state["head.head.weight"]).item() == 0
        assert torch.count_nonzero(state["head.head.bias"]).item() == 0
        assert torch.equal(state["blocks.0.modulation"], first["blocks.0.modulation"])
        assert torch.equal(state["patch_embedding.bias"], first["patch_embedding.bias"])


# ---------------------------------------------------------------- unpatchify

def reference_unpatchify(rows, grid, patch, channels):
    """out[c][f*pf+p][h*ph+q][w*pw+r] = rows[(f*H+h)*W+w][((p*ph+q)*pw+r)*C+c]"""
    grid_f, grid_h, grid_w = grid
    pf, ph, pw = patch
    out = torch.zeros(channels, grid_f * pf, grid_h * ph, grid_w * pw, dtype=rows.dtype)
    for f in range(grid_f):
        for h in range(grid_h):
            for w in range(grid_w):
                row = rows[(f * grid_h + h) * grid_w + w]
                for p in range(pf):
                    for q in range(ph):
                        for r in range(pw):
                            for c in range(channels):
                                out[c, f * pf + p, h * ph + q, w * pw + r] = row[((p * ph + q) * pw + r) * channels + c]
    return out


def test_unpatchify_places_patch_values_in_video_layout():
    model = build()  # patch (1, 2, 2), out_dim 3
    rows = torch.arange(12 * 12, dtype=torch.float32).reshape(12, 12)
    out = model.unpatchify([rows], torch.tensor([[2, 2, 3]]))
    assert isinstance(out, list)
    assert len(out) == 1
    assert tuple(out[0].shape) == (3, 2, 4, 6)
    assert torch.equal(out[0], reference_unpatchify(rows, (2, 2, 3), (1, 2, 2), 3))
    # a few entries spelled out
    assert out[0][0, 0, 0, 0].item() == 0.0
    assert out[0][1, 0, 0, 0].item() == 1.0
    assert out[0][0, 0, 0, 1].item() == 3.0
    assert out[0][0, 0, 1, 0].item() == 6.0
    assert out[0][0, 0, 0, 2].item() == 12.0
    assert out[0][2, 1, 3, 5].item() == 143.0


def test_unpatchify_with_asymmetric_patch_size():
    model = build(patch_size=(2, 1, 3), out_dim=2)
    grid = (2, 3, 1)
    rows = torch.arange(6 * 12, dtype=torch.float32).reshape(6, 12) * 0.5
    out = model.unpatchify([rows], torch.tensor([list(grid)]))
    assert tuple(out[0].shape) == (2, 4, 3, 3)
    assert torch.equal(out[0], reference_unpatchify(rows, grid, (2, 1, 3), 2))


def test_unpatchify_single_patch_is_the_smallest_grid():
    model = build()
    rows = torch.arange(12, dtype=torch.float32).reshape(1, 12)
    out = model.unpatchify([rows], torch.tensor([[1, 1, 1]]))
    assert tuple(out[0].shape) == (3, 1, 2, 2)
    assert out[0].tolist() == [
        [[[0.0, 3.0], [6.0, 9.0]]],
        [[[1.0, 4.0], [7.0, 10.0]]],
        [[[2.0, 5.0], [8.0, 11.0]]],
    ]


def test_unpatchify_ignores_rows_past_the_grid():
    model = build()
    rows = torch.arange(9 * 12, dtype=torch.float32).reshape(9, 12)
    padded = model.unpatchify([rows], torch.tensor([[1, 2, 2]]))
    exact = model.unpatchify([rows[:4]], torch.tensor([[1, 2, 2]]))
    assert tuple(padded[0].shape) == (3, 1, 4, 4)
    assert torch.equal(padded[0], exact[0])
    assert torch.equal(padded[0], reference_unpatchify(rows, (1, 2, 2), (1, 2, 2), 3))


def test_unpatchify_batch_with_different_grids():
    model = build()
    a = torch.arange(6 * 12, dtype=torch.float32).reshape(6, 12)
    b = -torch.arange(6 * 12, dtype=torch.float32).reshape(6, 12)
    out = model.unpatchify(torch.stack([a, b]), torch.tensor([[1, 2, 3], [2, 1, 1]]))
    assert len(out) == 2
    assert tuple(out[0].shape) == (3, 1, 4, 6)
    assert tuple(out[1].shape) == (3, 2, 2, 2)
    assert torch.equal(out[0], reference_unpatchify(a, (1, 2, 3), (1, 2, 2), 3))
    assert torch.equal(out[1], reference_unpatchify(b, (2, 1, 1), (1, 2, 2), 3))


def test_unpatchify_channel_override():
    model = build()  # out_dim 3, but c=5 asks for five channels
    rows = torch.arange(2 * 20, dtype=torch.float32).reshape(2, 20)
    out = model.unpatchify([rows], torch.tensor([[1, 1, 2]]), c=5)
    assert tuple(out[0].shape) == (5, 1, 2, 4)
    assert torch.equal(out[0], reference_unpatchify(rows, (1, 1, 2), (1, 2, 2), 5))
    # c=None means out_dim
    same = model.unpatchify([rows[:, :12]], torch.tensor([[1, 1, 2]]), c=None)
    assert tuple(same[0].shape) == (3, 1, 2, 4)
    assert torch.equal(same[0], reference_unpatchify(rows[:, :12], (1, 1, 2), (1, 2, 2), 3))


def test_unpatchify_keeps_dtype_and_handles_empty_batch():
    model = build()
    rows = torch.arange(12, dtype=torch.float64).reshape(1, 12)
    out = model.unpatchify([rows], torch.tensor([[1, 1, 1]]))
    assert out[0].dtype == torch.float64
    assert model.unpatchify([], torch.zeros((0, 3), dtype=torch.long)) == []


def test_unpatchify_rejects_too_few_rows_and_wrong_feature_width():
    model = build()
    rows = torch.zeros(3, 12)
    with pytest.raises(RuntimeError):
        model.unpatchify([rows], torch.tensor([[1, 2, 2]]))
    with pytest.raises(RuntimeError):
        model.unpatchify([torch.zeros(4, 11)], torch.tensor([[1, 2, 2]]))
    # the same model still works afterwards
    out = model.unpatchify([torch.ones(4, 12)], torch.tensor([[1, 2, 2]]))
    assert tuple(out[0].shape) == (3, 1, 4, 4)
    assert float(out[0].sum()) == 48.0


# ---------------------------------------------------------------- save / load

def test_save_pretrained_and_from_pretrained_round_trip(tmp_path):
    from wan.modules.model import WanModel

    torch.manual_seed(0)
    # ignored arguments are left at their defaults: the config does not carry them
    model = WanModel(text_len=6, in_dim=4, dim=24, ffn_dim=32, freq_dim=16,
                     out_dim=3, num_heads=2, num_layers=1, eps=1e-5)
    target = tmp_path / "ckpt"
    model.save_pretrained(str(target))

    config = json.loads((target / "config.json").read_text(encoding="utf-8"))
    assert config["_class_name"] == "WanModel"
    assert {k: v for k, v in config.items() if not k.startswith("_")} == {
        "model_type": "t2v",
        "text_len": 6,
        "in_dim": 4,
        "dim": 24,
        "ffn_dim": 32,
        "freq_dim": 16,
        "out_dim": 3,
        "num_heads": 2,
        "num_layers": 1,
        "eps": 1e-05,
    }

    loaded = WanModel.from_pretrained(str(target))
    assert isinstance(loaded, WanModel)
    want = model.state_dict()
    got = loaded.state_dict()
    assert sorted(got) == sorted(want)
    for name in want:
        assert torch.equal(got[name].to("cpu"), want[name]), name
    assert loaded.config.dim == 24
    assert loaded.config.eps == pytest.approx(1e-5)
    assert loaded.config.num_layers == 1


def test_from_config_rebuilds_the_same_layout():
    from wan.modules.model import WanModel

    model = build(text_dim=4096, num_layers=2)
    torch.manual_seed(1)
    clone = WanModel.from_config(model.config)
    assert shapes(clone) == shapes(model)
    assert clone.config.num_layers == 2
    assert clone.config.text_len == 6
