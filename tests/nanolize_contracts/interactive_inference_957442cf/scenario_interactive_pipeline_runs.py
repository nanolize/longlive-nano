"""What InteractiveCausalInferencePipeline shows for small runs: the codes of the
latent frames it returns and what it prints while it switches prompts.

The pipeline is built through its public constructor with small components of
the caller (no weights are read): the generator predicts, for every frame, the
code of the prompt it was conditioned on, so the returned latents show which
prompt each frame was generated with.
"""
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pipeline import InteractiveCausalInferencePipeline
from utils.scheduler import FlowMatchScheduler

CODES = {"a cat": 0.25, "a dog": -0.5, "a bird": 0.75}
DEVICE = torch.device("cuda")


class LooseModel(torch.nn.Module):
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return lambda *args, **kwargs: None


class CodeGenerator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = LooseModel()
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def get_scheduler(self):
        scheduler = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
        scheduler.set_timesteps(1000, training=True)
        return scheduler

    def forward(self, noisy_image_or_video, conditional_dict, timestep, **extra):
        code = CODES[conditional_dict["prompts"][0]]
        return None, torch.full_like(noisy_image_or_video, code)


class CodeTextEncoder(torch.nn.Module):
    def forward(self, text_prompts):
        return {"prompt_embeds": torch.zeros(len(text_prompts), 1, 1), "prompts": list(text_prompts)}


class ScalingVAE(torch.nn.Module):
    def decode_to_pixel(self, latent, use_cache=False):
        return latent[:, :, :3].float() * 2.0


def run(frames, prompts, switches, num_frame_per_block=1, local_attn_size=1, **overrides):
    settings = {
        "denoising_step_list": [1000, 750, 500, 250],
        "warp_denoising_step": True,
        "num_frame_per_block": num_frame_per_block,
        "context_noise": 0,
        "model_kwargs": {"local_attn_size": local_attn_size, "timestep_shift": 5.0, "sink_size": 1},
    }
    settings.update(overrides)
    pipe = InteractiveCausalInferencePipeline(
        OmegaConf.create(settings),
        DEVICE,
        generator=CodeGenerator(),
        text_encoder=CodeTextEncoder(),
        vae=ScalingVAE(),
    )
    noise = torch.randn([1, frames, 4, 2, 3], generator=torch.Generator().manual_seed(0)).to(DEVICE)
    video, latents = pipe.inference(
        noise, text_prompts_list=prompts, switch_frame_indices=switches, return_latents=True
    )
    return {
        "video_shape": list(video.shape),
        "latent_codes": [round(float(frame.float().mean()), 4) for frame in latents[0]],
        "pixel_values": [round(float(frame.float().mean()), 4) for frame in video[0]],
    }


def scenario_one_segment_three_frames():
    return run(3, [["a cat"]], [])


def scenario_two_segments_switch_at_frame_2_of_4():
    return run(4, [["a cat"], ["a dog"]], [2])


def scenario_two_segments_switch_at_frame_3_window_of_2():
    return run(4, [["a cat"], ["a dog"]], [3], local_attn_size=2)


def scenario_three_segments_blocks_of_3_switch_at_4_and_6():
    return run(9, [["a cat"], ["a dog"], ["a bird"]], [4, 6], num_frame_per_block=3)


def scenario_switch_at_frame_0():
    return run(2, [["a cat"], ["a dog"]], [0])


def scenario_switch_index_past_last_frame():
    return run(2, [["a cat"], ["a dog"]], [5])


def scenario_global_sink_true_switch_at_frame_1():
    return run(2, [["a cat"], ["a dog"]], [1], global_sink=True)


def scenario_two_prompts_without_switch_index():
    return run(2, [["a cat"], ["a dog"]], [])


def scenario_empty_prompt_list():
    return run(2, [], [])


def scenario_four_frames_in_blocks_of_3():
    return run(4, [["a cat"]], [], num_frame_per_block=3)
