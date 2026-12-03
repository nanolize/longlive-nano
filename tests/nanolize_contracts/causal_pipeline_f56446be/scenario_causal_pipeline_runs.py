"""Runs of CausalInferencePipeline with small collaborators given to its constructor.

Each function gives one configuration and one noise tensor (on the CUDA device) and
returns what the generator was called with and what the run returned, as plain values.
"""
import torch
from omegaconf import OmegaConf

from pipeline import CausalInferencePipeline
from utils.scheduler import FlowMatchScheduler

DEVICE = torch.device("cuda")


class StubModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_frame_per_block = 1
        self.local_attn_size = -1


class StubGenerator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = StubModel()
        self.scheduler = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
        self.scheduler.set_timesteps(1000, training=True)
        self.calls = []

    def get_scheduler(self):
        return self.scheduler

    def forward(self, noisy_image_or_video, conditional_dict, timestep, kv_cache=None,
                crossattn_cache=None, current_start=None, **extra):
        self.calls.append({
            "frames": int(noisy_image_or_video.shape[1]),
            "timestep": sorted(set(round(float(t), 2) for t in timestep.flatten().tolist())),
            "current_start": current_start,
            "kv_tokens": int(kv_cache[0]["k"].shape[1]),
        })
        prediction = torch.full_like(noisy_image_or_video, float(len(self.calls)))
        return torch.zeros_like(noisy_image_or_video), prediction


class StubTextEncoder(torch.nn.Module):
    def forward(self, text_prompts):
        return {"prompt_embeds": torch.zeros(len(text_prompts), 3, 4)}


class StubVAE(torch.nn.Module):
    def decode_to_pixel(self, latent, use_cache=False):
        return (latent[:, :, :3] - 5.0) / 2.0

    def decode_to_pixel_chunk(self, latent, use_cache=False, chunk_size=120):
        return (5.0 - latent[:, :, :3]) / 2.0


def run(frames, batch=1, noise_dims=5, repeat=1, **overrides):
    config = {
        "denoising_step_list": [1000, 500],
        "warp_denoising_step": False,
        "num_frame_per_block": 1,
        "context_noise": 0,
        "model_kwargs": {"local_attn_size": 1},
    }
    config.update(overrides)
    generator = StubGenerator()
    pipe = CausalInferencePipeline(OmegaConf.create(config), DEVICE, generator=generator,
                                   text_encoder=StubTextEncoder(), vae=StubVAE())
    shape = [batch, frames, 16, 2, 2][:noise_dims]
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(DEVICE)
    for index in range(repeat):
        video, latents = pipe.inference(noise, ["a cat"] * batch, return_latents=True)
    return {
        "calls": generator.calls,
        "video_shape": list(video.shape),
        "latents_shape": list(latents.shape),
        "video_per_frame": [round(float(v), 4) for v in video.float().cpu().flatten(2).mean(dim=2).flatten()],
        "latents_per_frame": [round(float(v), 4) for v in latents.float().cpu().flatten(2).mean(dim=2).flatten()],
        "model_block_size": generator.model.num_frame_per_block,
        "model_window": generator.model.local_attn_size,
    }


def scenario_three_single_frame_blocks_two_steps():
    return run(3)


def scenario_block_of_three_frames_local_window_two():
    return run(6, num_frame_per_block=3, model_kwargs={"local_attn_size": 2})


def scenario_global_attention_minus_one_two_frames():
    return run(2, model_kwargs={"local_attn_size": -1})


def scenario_warped_steps_1000_750_500_250():
    return run(1, denoising_step_list=[1000, 750, 500, 250], warp_denoising_step=True)


def scenario_single_denoising_step():
    return run(2, denoising_step_list=[1000])


def scenario_context_noise_twenty():
    return run(2, context_noise=20)


def scenario_infinite_attention_chunk_decode():
    return run(3, model_kwargs={"local_attn_size": 1, "use_infinite_attention": True})


def scenario_batch_of_two():
    return run(1, batch=2)


def scenario_same_noise_run_twice():
    return run(1, repeat=2)


def scenario_four_frames_with_block_of_three():
    return run(4, num_frame_per_block=3)


def scenario_zero_frames():
    return run(0)


def scenario_noise_with_four_dimensions():
    return run(1, noise_dims=4)
