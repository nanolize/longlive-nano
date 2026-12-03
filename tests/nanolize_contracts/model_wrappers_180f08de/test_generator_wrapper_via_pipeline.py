"""The Wan generator wrapper as CausalInferencePipeline builds it from wan_models/ under the working directory.

Importing the project needs a CUDA driver, so this file asks for one GPU; everything it computes is on the CPU.
"""
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

WAN_MODELS = Path("/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/shyang/nanolize-work/weights/wan_models")


class ZeroTextEncoder(torch.nn.Module):
    """A caller-supplied text encoder, passed through the pipeline's public text_encoder argument."""

    def forward(self, text_prompts):
        return {"prompt_embeds": torch.zeros(len(text_prompts), 512, 4096)}


def build_pipeline(tmp_path, monkeypatch, model_kwargs):
    from pipeline import CausalInferencePipeline

    (tmp_path / "wan_models").symlink_to(WAN_MODELS, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    args = OmegaConf.create({
        "denoising_step_list": [1000, 750, 500, 250],
        "warp_denoising_step": True,
        "num_frame_per_block": 1,
        "model_kwargs": model_kwargs,
        "context_noise": 0,
    })
    return CausalInferencePipeline(args, torch.device("cpu"), text_encoder=ZeroTextEncoder())


def shifted_sigmas(shift):
    sigma = torch.linspace(1.0, 0.0, 1001)[:-1]
    return shift * sigma / (1 + (shift - 1) * sigma)


def test_generator_parameter_names_are_model_prefix_plus_dit_names(tmp_path, monkeypatch):
    pipe = build_pipeline(tmp_path, monkeypatch, {"local_attn_size": -1, "timestep_shift": 5.0, "sink_size": 0})
    names = list(pipe.generator.state_dict().keys())
    assert len(names) == 825
    assert all(name.startswith("model.") for name in names)
    assert names[:3] == ["model.patch_embedding.weight", "model.patch_embedding.bias",
                         "model.text_embedding.0.weight"]
    dit_names = list(pipe.generator.model.state_dict().keys())
    assert names == ["model." + name for name in dit_names]


def test_scheduler_uses_the_configured_timestep_shift(tmp_path, monkeypatch):
    from utils.scheduler import FlowMatchScheduler

    pipe = build_pipeline(tmp_path, monkeypatch, {"local_attn_size": -1, "timestep_shift": 5.0, "sink_size": 0})
    scheduler = pipe.generator.get_scheduler()
    assert isinstance(scheduler, FlowMatchScheduler)
    assert tuple(scheduler.sigmas.shape) == (1000,)
    assert tuple(scheduler.timesteps.shape) == (1000,)
    assert torch.allclose(scheduler.sigmas.cpu(), shifted_sigmas(5.0), atol=1e-5)
    assert torch.allclose(scheduler.timesteps.cpu(), shifted_sigmas(5.0) * 1000, atol=1e-2)
    picked = scheduler.timesteps.cpu()[[0, 250, 500, 750, 999]].tolist()
    assert picked == pytest.approx([1000.0, 937.5, 833.3333, 625.0, 4.9801], abs=1e-3)
    # the pipeline warps its denoising steps with that schedule
    assert pipe.denoising_step_list.tolist() == pytest.approx([1000.0, 937.5, 833.3333, 625.0], abs=1e-3)
    for name in ("convert_x0_to_noise", "convert_noise_to_x0", "convert_velocity_to_x0"):
        assert callable(getattr(scheduler, name))


def test_scheduler_shift_defaults_to_eight(tmp_path, monkeypatch):
    pipe = build_pipeline(tmp_path, monkeypatch, {"local_attn_size": -1})
    scheduler = pipe.generator.get_scheduler()
    assert torch.allclose(scheduler.sigmas.cpu(), shifted_sigmas(8.0), atol=1e-5)
    assert float(scheduler.timesteps[500]) == pytest.approx(888.8889, abs=1e-3)
    assert pipe.denoising_step_list.tolist() == pytest.approx([1000.0, 960.0, 888.8889, 727.2727], abs=1e-3)
