"""CausalInferencePipeline: the core of a run, with every tensor on the CPU.

The pipeline is built through its public constructor with small collaborators
(generator, text encoder, VAE) handed in as the constructor allows, so no model
weights are read.  All tensors of these tests live on the CPU.
"""
import pytest
import torch
from omegaconf import OmegaConf

from pipeline import CausalInferencePipeline
from utils.scheduler import FlowMatchScheduler

FRAME_TOKENS = 1560


class RecordingScheduler(FlowMatchScheduler):
    """The project's flow-matching scheduler; remembers every add_noise call."""

    def add_noise(self, original_samples, noise, timestep):
        result = super().add_noise(original_samples, noise, timestep)
        self.noise_calls.append({
            "original": original_samples.detach().clone(),
            "noise": noise.detach().clone(),
            "timestep": timestep.detach().clone(),
            "result": result.detach().clone(),
        })
        return result


class StubModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_frame_per_block = 1
        self.local_attn_size = -1


class StubGenerator(torch.nn.Module):
    """Predicts a constant clean latent per call: 1.0 for the first call, 2.0 for the second..."""

    def __init__(self, shift=5.0):
        super().__init__()
        self.model = StubModel()
        self.scheduler = RecordingScheduler(shift=shift, sigma_min=0.0, extra_one_step=True)
        self.scheduler.noise_calls = []
        self.scheduler.set_timesteps(1000, training=True)
        self.calls = []

    def get_scheduler(self):
        return self.scheduler

    def forward(self, noisy_image_or_video, conditional_dict, timestep, kv_cache=None,
                crossattn_cache=None, current_start=None, **extra):
        prediction = torch.full_like(noisy_image_or_video, float(len(self.calls) + 1))
        self.calls.append({
            "input": noisy_image_or_video.detach().clone(),
            "timestep": timestep.detach().clone(),
            "prompt_embeds": conditional_dict["prompt_embeds"].detach().clone(),
            "current_start": current_start,
            "prediction": prediction.clone(),
        })
        return torch.zeros_like(noisy_image_or_video), prediction


class StubTextEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, text_prompts):
        self.seen.append(list(text_prompts))
        embeds = torch.stack([torch.full((3, 4), float(len(p))) for p in text_prompts])
        return {"prompt_embeds": embeds}


class StubVAE(torch.nn.Module):
    """decode_to_pixel gives (latent - 5) / 2, decode_to_pixel_chunk the negative of it."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def decode_to_pixel(self, latent, use_cache=False):
        self.calls.append(("decode_to_pixel", use_cache, latent.detach().clone()))
        return (latent[:, :, :3] - 5.0) / 2.0

    def decode_to_pixel_chunk(self, latent, use_cache=False, chunk_size=120):
        self.calls.append(("decode_to_pixel_chunk", use_cache, latent.detach().clone()))
        return (5.0 - latent[:, :, :3]) / 2.0


def make_args(**overrides):
    config = {
        "denoising_step_list": [1000, 750, 500],
        "warp_denoising_step": False,
        "num_frame_per_block": 2,
        "context_noise": 0,
        "model_kwargs": {"local_attn_size": 1},
    }
    config.update(overrides)
    return OmegaConf.create(config)


def build(shift=5.0, **overrides):
    generator, encoder, vae = StubGenerator(shift=shift), StubTextEncoder(), StubVAE()
    pipe = CausalInferencePipeline(make_args(**overrides), torch.device("cpu"),
                                   generator=generator, text_encoder=encoder, vae=vae)
    return pipe, generator, encoder, vae


def make_noise(frames, batch=1, seed=0):
    return torch.randn([batch, frames, 16, 2, 2], generator=torch.Generator().manual_seed(seed))


def timestep_values(call):
    return sorted(set(call["timestep"].flatten().tolist()))


def test_blocks_are_denoised_in_order_with_every_step_then_context_rerun():
    pipe, generator, encoder, vae = build()
    noise = make_noise(4)
    pipe.inference(noise, ["a cat"])

    # 2 blocks of 2 frames; each block: 3 denoising calls and one context call
    assert len(generator.calls) == 8
    assert [timestep_values(c) for c in generator.calls] == [
        [1000], [750], [500], [0], [1000], [750], [500], [0]]
    assert [tuple(c["timestep"].shape) for c in generator.calls] == [(1, 2)] * 8
    assert [c["current_start"] for c in generator.calls] == [0] * 4 + [2 * FRAME_TOKENS] * 4
    assert [tuple(c["input"].shape) for c in generator.calls] == [(1, 2, 16, 2, 2)] * 8
    # the first step of a block starts from that block's slice of the noise
    assert torch.equal(generator.calls[0]["input"], noise[:, 0:2])
    assert torch.equal(generator.calls[4]["input"], noise[:, 2:4])
    assert encoder.seen == [["a cat"]]
    assert len(vae.calls) == 1


def test_latents_are_last_step_predictions_and_video_is_rescaled_and_clamped():
    pipe, generator, encoder, vae = build(denoising_step_list=[1000, 500])
    noise = make_noise(6)
    result = pipe.inference(noise, ["a cat"], return_latents=True)

    assert isinstance(result, tuple) and len(result) == 2
    video, latents = result
    # calls per block: step 1000, step 500, context -> last-step predictions are 2, 5 and 8
    assert tuple(latents.shape) == (1, 6, 16, 2, 2)
    assert latents.dtype == noise.dtype
    assert torch.equal(latents[:, 0:2], torch.full((1, 2, 16, 2, 2), 2.0))
    assert torch.equal(latents[:, 2:4], torch.full((1, 2, 16, 2, 2), 5.0))
    assert torch.equal(latents[:, 4:6], torch.full((1, 2, 16, 2, 2), 8.0))

    # the VAE saw all latents once, without its cache
    assert [(name, use_cache) for name, use_cache, seen in vae.calls] == [("decode_to_pixel", False)]
    assert torch.equal(vae.calls[0][2], latents)

    # decoded pixels -1.5, 0 and 1.5 become 0 (clamped), 0.5 and 1 (clamped)
    assert tuple(video.shape) == (1, 6, 3, 2, 2)
    assert torch.equal(video[:, 0:2], torch.zeros(1, 2, 3, 2, 2))
    assert torch.equal(video[:, 2:4], torch.full((1, 2, 3, 2, 2), 0.5))
    assert torch.equal(video[:, 4:6], torch.ones(1, 2, 3, 2, 2))


def test_frame_count_must_be_a_multiple_of_the_block_size():
    pipe, generator, encoder, vae = build(num_frame_per_block=3)
    with pytest.raises(AssertionError):
        pipe.inference(make_noise(4), ["a cat"])
    assert generator.calls == []
    assert vae.calls == []

    # the refused call leaves the pipeline usable: 3 frames are one block
    video, latents = pipe.inference(make_noise(3), ["a cat"], return_latents=True)
    assert len(generator.calls) == 4
    assert [tuple(c["input"].shape) for c in generator.calls] == [(1, 3, 16, 2, 2)] * 4
    assert tuple(latents.shape) == (1, 3, 16, 2, 2)
    assert torch.equal(latents, torch.full((1, 3, 16, 2, 2), 3.0))
