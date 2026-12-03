"""The causal DiT's external formats, seen through CausalInferencePipeline.

The pipeline builds its generator from the diffusers directory
``wan_models/Wan2.1-T2V-1.3B/`` (relative to the working directory).  The
text encoder and the VAE are not this leaf: both are handed in through the
constructor's own parameters so that only the causal DiT is loaded.
Everything here stays on the CPU.
"""
import os
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

WEIGHTS = Path("/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/shyang/nanolize-work/weights")
WAN_MODELS = WEIGHTS / "wan_models"
LONGLIVE_BASE = WEIGHTS / "longlive_models" / "models" / "longlive_base.pt"
LORA = WEIGHTS / "longlive_models" / "models" / "lora.pt"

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


def test_longlive_base_checkpoint_matches_the_generator(tmp_path):
    pipeline = build_pipeline(tmp_path)
    checkpoint = torch.load(str(LONGLIVE_BASE), map_location="cpu")
    weights = checkpoint["generator"]
    state = generator_state(pipeline)
    assert len(weights) > 0
    assert set(state) == {"generator." + name for name in weights}
    for name, value in weights.items():
        assert tuple(state["generator." + name].shape) == tuple(value.shape), name

    chosen = [name for name in weights
              if name.startswith(("model.blocks.0.", "model.head.", "model.time_embedding."))]
    assert len(chosen) == 27 + 3 + 4
    subset = {"generator." + name: weights[name] for name in chosen}
    result = pipeline.load_state_dict(subset, strict=False)
    assert list(result.unexpected_keys) == []
    assert not any(key in subset for key in result.missing_keys)
    assert sorted(k for k in result.missing_keys if k.startswith("generator.")) == sorted(
        k for k in state if k not in subset)
    after = generator_state(pipeline)
    for name in chosen:
        assert torch.equal(after["generator." + name], weights[name].to(torch.float32)), name


def test_lora_keys_name_the_linear_layers_of_the_blocks(tmp_path):
    pipeline = build_pipeline(tmp_path)
    modules = dict(pipeline.named_modules())
    linear = {
        name[len(PREFIX):]: module for name, module in modules.items()
        if name.startswith(PREFIX + "blocks.") and isinstance(module, torch.nn.Linear)
    }
    assert len(linear) == 300
    assert sorted(name[len("blocks.0."):] for name in linear if name.startswith("blocks.0.")) == [
        "cross_attn.k", "cross_attn.o", "cross_attn.q", "cross_attn.v", "ffn.0", "ffn.2",
        "self_attn.k", "self_attn.o", "self_attn.q", "self_attn.v",
    ]

    lora = torch.load(str(LORA), map_location="cpu")["generator_lora"]
    assert len(lora) == 2 * len(linear)
    head = "base_model.model."
    named = {}
    for key, value in lora.items():
        assert key.startswith(head), key
        layer, part, tail = key[len(head):].rsplit(".", 2)
        assert tail == "weight", key
        assert part in ("lora_A", "lora_B"), key
        named.setdefault(layer, {})[part] = value
    assert set(named) == set(linear)
    for layer, parts in named.items():
        assert sorted(parts) == ["lora_A", "lora_B"], layer
        assert parts["lora_A"].shape[1] == linear[layer].in_features, layer
        assert parts["lora_B"].shape[0] == linear[layer].out_features, layer
        assert parts["lora_A"].shape[0] == parts["lora_B"].shape[1], layer
