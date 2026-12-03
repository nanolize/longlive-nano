"""The causal DiT's external formats, seen through CausalInferencePipeline.

The pipeline builds its generator from the diffusers directory
``wan_models/Wan2.1-T2V-1.3B/`` (relative to the working directory).  The
text encoder and the VAE are not this leaf: both are handed in through the
constructor's own parameters so that only the causal DiT is loaded.
Everything here stays on the CPU.
"""
import json
import os
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf
from safetensors import safe_open

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

WEIGHTS = Path("/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/shyang/nanolize-work/weights")
WAN_MODELS = WEIGHTS / "wan_models"
WAN_DIR = WAN_MODELS / "Wan2.1-T2V-1.3B"

PREFIX = "generator.model."


def build_pipeline(run_dir, local_attn_size=12, sink_size=3):
    from pipeline import CausalInferencePipeline

    link = run_dir / "wan_models"
    if not link.exists():
        link.symlink_to(WAN_MODELS, target_is_directory=True)
    config = OmegaConf.create({
        "denoising_step_list": [1000, 750, 500, 250],
        "warp_denoising_step": True,
        "num_frame_per_block": 3,
        "context_noise": 0,
        "model_kwargs": {
            "local_attn_size": local_attn_size,
            "timestep_shift": 5.0,
            "sink_size": sink_size,
        },
    })
    before = os.getcwd()
    os.chdir(run_dir)
    try:
        return CausalInferencePipeline(
            config,
            device=torch.device("cpu"),
            text_encoder=torch.nn.Identity(),
            vae=torch.nn.Identity(),
        )
    finally:
        os.chdir(before)


def generator_state(pipeline):
    return {k: v for k, v in pipeline.state_dict().items() if k.startswith("generator.")}


def test_released_wan_weights_are_loaded_as_they_are(tmp_path):
    pipeline = build_pipeline(tmp_path)
    state = generator_state(pipeline)
    with safe_open(str(WAN_DIR / "diffusion_pytorch_model.safetensors"), framework="pt", device="cpu") as released:
        names = list(released.keys())
        assert len(names) > 0
        assert set(state) == {PREFIX + name for name in names}
        for name in names:
            assert tuple(state[PREFIX + name].shape) == tuple(released.get_slice(name).get_shape()), name
        for name in (
            "patch_embedding.weight",
            "time_embedding.0.bias",
            "blocks.0.modulation",
            "blocks.0.self_attn.q.bias",
            "blocks.0.self_attn.norm_q.weight",
            "blocks.29.cross_attn.o.bias",
            "blocks.29.ffn.2.bias",
            "head.modulation",
            "head.head.weight",
        ):
            assert name in names
            value = state[PREFIX + name]
            assert value.dtype == torch.float32
            assert value.device.type == "cpu"
            assert torch.equal(value, released.get_tensor(name).to(torch.float32)), name


def test_parameter_names_of_the_wan_1_3b_layout(tmp_path):
    pipeline = build_pipeline(tmp_path)
    state = generator_state(pipeline)
    assert len(state) == 825
    expected_shapes = {
        "patch_embedding.weight": (1536, 16, 1, 2, 2),
        "patch_embedding.bias": (1536,),
        "text_embedding.0.weight": (1536, 4096),
        "text_embedding.2.weight": (1536, 1536),
        "time_embedding.0.weight": (1536, 256),
        "time_embedding.2.weight": (1536, 1536),
        "time_projection.1.weight": (9216, 1536),
        "blocks.0.modulation": (1, 6, 1536),
        "blocks.0.self_attn.q.weight": (1536, 1536),
        "blocks.0.self_attn.k.weight": (1536, 1536),
        "blocks.0.self_attn.v.weight": (1536, 1536),
        "blocks.0.self_attn.o.weight": (1536, 1536),
        "blocks.0.self_attn.norm_q.weight": (1536,),
        "blocks.0.self_attn.norm_k.weight": (1536,),
        "blocks.0.norm3.weight": (1536,),
        "blocks.0.norm3.bias": (1536,),
        "blocks.0.cross_attn.q.weight": (1536, 1536),
        "blocks.0.cross_attn.norm_k.weight": (1536,),
        "blocks.0.ffn.0.weight": (8960, 1536),
        "blocks.0.ffn.2.weight": (1536, 8960),
        "blocks.29.ffn.2.bias": (1536,),
        "head.modulation": (1, 2, 1536),
        "head.head.weight": (64, 1536),
        "head.head.bias": (64,),
    }
    for name, shape in expected_shapes.items():
        assert PREFIX + name in state, name
        assert tuple(state[PREFIX + name].shape) == shape, name
    per_block = sorted(k[len(PREFIX + "blocks.0."):] for k in state if k.startswith(PREFIX + "blocks.0."))
    assert len(per_block) == 27
    for index in range(30):
        block = sorted(
            k[len(PREFIX + "blocks.%d." % index):] for k in state if k.startswith(PREFIX + "blocks.%d." % index))
        assert block == per_block, index
    assert not any(k.startswith(PREFIX + "blocks.30.") for k in state)


def test_config_items_come_from_the_directory_and_the_model_kwargs(tmp_path):
    with open(WAN_DIR / "config.json", encoding="utf-8") as handle:
        released = json.load(handle)
    pipeline = build_pipeline(tmp_path, local_attn_size=12, sink_size=3)
    config = dict(pipeline.named_modules())["generator.model"].config
    for item in ("dim", "eps", "ffn_dim", "freq_dim", "in_dim", "model_type",
                 "num_heads", "num_layers", "out_dim", "text_len"):
        assert item in released
        assert config[item] == released[item], item
    assert config["local_attn_size"] == 12
    assert config["sink_size"] == 3

    other = build_pipeline(tmp_path, local_attn_size=-1, sink_size=0)
    other_config = dict(other.named_modules())["generator.model"].config
    assert other_config["local_attn_size"] == -1
    assert other_config["sink_size"] == 0
    assert other_config["num_layers"] == released["num_layers"]
    # the window and the sink are configuration, not parameters
    assert set(generator_state(other)) == set(generator_state(pipeline))
