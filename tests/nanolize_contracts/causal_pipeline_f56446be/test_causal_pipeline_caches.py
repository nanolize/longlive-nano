"""CausalInferencePipeline: the per-layer KV and cross-attention caches and the attention window.

The pipeline is built through its public constructor with small collaborators
handed in as the constructor allows.  The generator stand-in looks at the caches
it is called with, as the causal Wan model does, and writes into them.  The noise,
and with it the caches, lives on the CUDA device.
"""
import torch
from omegaconf import OmegaConf

from pipeline import CausalInferencePipeline
from utils.scheduler import FlowMatchScheduler

DEVICE = torch.device("cuda")


class WindowedAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.max_attention_size = 7


class StubModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_frame_per_block = 1
        self.local_attn_size = 99
        self.attention = WindowedAttention()
        self.plain = torch.nn.Identity()


class CacheWatchingGenerator(torch.nn.Module):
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
        number = len(self.calls) + 1
        record = {
            "kv_layers": len(kv_cache),
            "kv_k_shapes": sorted(set(tuple(layer["k"].shape) for layer in kv_cache)),
            "kv_v_shapes": sorted(set(tuple(layer["v"].shape) for layer in kv_cache)),
            "kv_dtypes": sorted(set(str(layer[key].dtype) for layer in kv_cache for key in ("k", "v"))),
            "kv_devices": sorted(set(layer[key].device.type for layer in kv_cache for key in ("k", "v"))),
            "global_end": [int(layer["global_end_index"]) for layer in kv_cache],
            "local_end": [int(layer["local_end_index"]) for layer in kv_cache],
            "cross_layers": len(crossattn_cache),
            "cross_k_shapes": sorted(set(tuple(layer["k"].shape) for layer in crossattn_cache)),
            "cross_v_shapes": sorted(set(tuple(layer["v"].shape) for layer in crossattn_cache)),
            "cross_dtypes": sorted(set(str(layer[key].dtype) for layer in crossattn_cache for key in ("k", "v"))),
            "cross_is_init": [layer["is_init"] for layer in crossattn_cache],
            # what earlier calls left in the caches
            "kv_mark": float(kv_cache[0]["k"][0, 0, 0, 0]),
            "kv_last_mark": float(kv_cache[-1]["v"][0, 0, 0, 0]),
            "cross_mark": float(crossattn_cache[0]["k"][0, 0, 0, 0]),
            "window": self.model.local_attn_size,
            "max_attention_size": self.model.attention.max_attention_size,
        }
        if number == 1:
            record["kv_nonzero"] = sum(
                int(torch.count_nonzero(layer[key])) for layer in kv_cache for key in ("k", "v"))
            record["cross_nonzero"] = sum(
                int(torch.count_nonzero(layer[key])) for layer in crossattn_cache for key in ("k", "v"))
        self.calls.append(record)
        # write into the caches like the model does
        kv_cache[0]["k"][0, 0, 0, 0] = float(number)
        kv_cache[-1]["v"][0, 0, 0, 0] = float(number)
        kv_cache[0]["global_end_index"].fill_(number)
        crossattn_cache[0]["k"][0, 0, 0, 0] = float(number)
        crossattn_cache[0]["is_init"] = True
        prediction = torch.full_like(noisy_image_or_video, float(number))
        return torch.zeros_like(noisy_image_or_video), prediction


class StubTextEncoder(torch.nn.Module):
    def forward(self, text_prompts):
        return {"prompt_embeds": torch.zeros(len(text_prompts), 3, 4)}


class StubVAE(torch.nn.Module):
    def decode_to_pixel(self, latent, use_cache=False):
        return latent[:, :, :3] / 4.0

    def decode_to_pixel_chunk(self, latent, use_cache=False, chunk_size=120):
        return latent[:, :, :3] / 4.0


def build(local_attn_size, num_frame_per_block=1, steps=(1000, 500)):
    args = OmegaConf.create({
        "denoising_step_list": list(steps),
        "warp_denoising_step": False,
        "num_frame_per_block": num_frame_per_block,
        "context_noise": 0,
        "model_kwargs": {"local_attn_size": local_attn_size},
    })
    generator = CacheWatchingGenerator()
    pipe = CausalInferencePipeline(args, DEVICE, generator=generator,
                                   text_encoder=StubTextEncoder(), vae=StubVAE())
    return pipe, generator


def make_noise(frames, batch=1, dtype=torch.float32):
    noise = torch.randn([batch, frames, 16, 2, 2], generator=torch.Generator().manual_seed(0))
    return noise.to(device=DEVICE, dtype=dtype)


def test_local_window_sizes_the_kv_cache_of_every_layer():
    pipe, generator = build(local_attn_size=2)
    pipe.inference(make_noise(3), ["a cat"])
    first = generator.calls[0]
    # 30 transformer layers; 2 frames of 1560 tokens; 12 heads of 128 channels
    assert first["kv_layers"] == 30
    assert first["kv_k_shapes"] == [(1, 3120, 12, 128)]
    assert first["kv_v_shapes"] == [(1, 3120, 12, 128)]
    assert first["kv_dtypes"] == ["torch.float32"]
    assert first["kv_devices"] == ["cuda"]
    assert first["kv_nonzero"] == 0
    assert first["global_end"] == [0] * 30
    assert first["local_end"] == [0] * 30


def test_global_attention_sizes_the_kv_cache_by_the_number_of_frames():
    pipe, generator = build(local_attn_size=-1)
    pipe.inference(make_noise(2), ["a cat"])
    first = generator.calls[0]
    assert first["kv_layers"] == 30
    assert first["kv_k_shapes"] == [(1, 2 * 1560, 12, 128)]
    assert first["kv_v_shapes"] == [(1, 2 * 1560, 12, 128)]
    assert first["kv_nonzero"] == 0

    # one frame more, one frame of tokens more
    pipe.inference(make_noise(3), ["a cat"])
    assert len(generator.calls) == 15
    assert generator.calls[6]["kv_k_shapes"] == [(1, 3 * 1560, 12, 128)]


def test_cross_attention_cache_of_every_layer_starts_empty():
    pipe, generator = build(local_attn_size=1)
    pipe.inference(make_noise(1, batch=2), ["a cat", "a dog"])
    first = generator.calls[0]
    assert first["cross_layers"] == 30
    assert first["cross_k_shapes"] == [(2, 512, 12, 128)]
    assert first["cross_v_shapes"] == [(2, 512, 12, 128)]
    assert first["cross_dtypes"] == ["torch.float32"]
    assert first["cross_nonzero"] == 0
    assert first["cross_is_init"] == [False] * 30
    # the batch size is the caches' first dimension
    assert first["kv_k_shapes"] == [(2, 1560, 12, 128)]


def test_caches_take_the_dtype_of_the_noise():
    pipe, generator = build(local_attn_size=1)
    video, latents = pipe.inference(make_noise(1, dtype=torch.bfloat16), ["a cat"], return_latents=True)
    first = generator.calls[0]
    assert first["kv_dtypes"] == ["torch.bfloat16"]
    assert first["cross_dtypes"] == ["torch.bfloat16"]
    assert latents.dtype == torch.bfloat16


def test_caches_are_kept_across_steps_and_blocks_and_rebuilt_for_a_new_run():
    pipe, generator = build(local_attn_size=1)
    pipe.inference(make_noise(2), ["a cat"])
    # 2 blocks x (2 steps + context rerun): every call sees what the call before wrote
    assert len(generator.calls) == 6
    assert [c["kv_mark"] for c in generator.calls] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert [c["kv_last_mark"] for c in generator.calls] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert [c["cross_mark"] for c in generator.calls] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert [c["global_end"][0] for c in generator.calls] == [0, 1, 2, 3, 4, 5]
    assert [c["cross_is_init"][0] for c in generator.calls] == [False, True, True, True, True, True]
    assert [c["cross_is_init"][1] for c in generator.calls] == [False] * 6

    # a second run starts from fresh caches
    pipe.inference(make_noise(1), ["a cat"])
    assert len(generator.calls) == 9
    seventh = generator.calls[6]
    assert seventh["kv_mark"] == 0.0
    assert seventh["kv_last_mark"] == 0.0
    assert seventh["cross_mark"] == 0.0
    assert seventh["global_end"] == [0] * 30
    assert seventh["cross_is_init"] == [False] * 30
    assert [c["kv_mark"] for c in generator.calls[6:]] == [0.0, 7.0, 8.0]


def test_local_attention_window_is_set_on_the_model_before_denoising():
    pipe, generator = build(local_attn_size=2)
    pipe.inference(make_noise(1), ["a cat"])
    assert [c["window"] for c in generator.calls] == [2, 2, 2]
    # 2 frames of 1560 tokens
    assert [c["max_attention_size"] for c in generator.calls] == [3120, 3120, 3120]
    assert generator.model.local_attn_size == 2
    assert generator.model.attention.max_attention_size == 3120


def test_global_attention_window_is_the_default_of_21_frames():
    pipe, generator = build(local_attn_size=-1)
    pipe.inference(make_noise(1), ["a cat"])
    assert [c["window"] for c in generator.calls] == [-1, -1, -1]
    assert [c["max_attention_size"] for c in generator.calls] == [32760, 32760, 32760]
    assert generator.model.attention.max_attention_size == 32760


def test_block_size_above_one_is_given_to_the_generator_model():
    pipe, generator = build(local_attn_size=1, num_frame_per_block=3)
    assert generator.model.num_frame_per_block == 3
    video, latents = pipe.inference(make_noise(3), ["a cat"], return_latents=True)
    assert len(generator.calls) == 3
    assert tuple(latents.shape) == (1, 3, 16, 2, 2)
    assert torch.equal(latents.cpu(), torch.full((1, 3, 16, 2, 2), 2.0))
