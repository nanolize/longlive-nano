"""InteractiveCausalInferencePipeline.inference: where the prompt switches.

The pipeline is built through its public constructor, which takes the
generator, the text encoder and the VAE as keyword arguments.  The tests hand
it small recording components there (no weights are read), so everything a
test asserts is what the pipeline returns, raises, or passes to the components
a caller supplied.  The project can only be imported with a CUDA device, and
the tensors are put on it; only exact codes, shapes and counts are compared.
"""
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

CODES = {"a cat": 0.25, "a dog": -0.5, "a bird": 0.75, "a fish": 4.0, "a frog": -3.0}
DEVICE = torch.device("cuda")


class LooseModel(torch.nn.Module):
    """Stands for the transformer: any helper the pipeline asks of it is a no-op."""

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return lambda *args, **kwargs: None


class RecordingGenerator(torch.nn.Module):
    """Predicts, for every frame, the code of the prompt it was conditioned on."""

    def __init__(self, scheduler_class, mark_cache=False):
        super().__init__()
        self.model = LooseModel()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.scheduler_class = scheduler_class
        self.mark_cache = mark_cache
        self.calls = []

    def get_scheduler(self):
        scheduler = self.scheduler_class(shift=5.0, sigma_min=0.0, extra_one_step=True)
        scheduler.set_timesteps(1000, training=True)
        return scheduler

    def forward(self, noisy_image_or_video, conditional_dict, timestep, kv_cache=None, **extra):
        record = {
            "prompts": list(conditional_dict["prompts"]),
            "frames": noisy_image_or_video.shape[1],
            "input": noisy_image_or_video.detach().clone().float().cpu(),
        }
        if self.mark_cache:
            record["cache_sum"] = sum(
                float(entry["k"].float().abs().sum()) + float(entry["v"].float().abs().sum())
                for entry in kv_cache
            )
            for entry in kv_cache:
                entry["k"].fill_(1)
                entry["v"].fill_(1)
        self.calls.append(record)
        code = CODES[conditional_dict["prompts"][0]]
        return None, torch.full_like(noisy_image_or_video, code)


class CodeTextEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, text_prompts):
        self.seen.append(list(text_prompts))
        return {"prompt_embeds": torch.zeros(len(text_prompts), 1, 1), "prompts": list(text_prompts)}


class ScalingVAE(torch.nn.Module):
    """Decodes a latent to its first three channels, times two."""

    def __init__(self):
        super().__init__()
        self.use_cache_seen = []

    def decode_to_pixel(self, latent, use_cache=False):
        self.use_cache_seen.append(use_cache)
        return latent[:, :, :3].float() * 2.0


@pytest.fixture
def build():
    if not torch.cuda.is_available():
        pytest.skip("the project's modules can only be imported with a CUDA device")
    from pipeline import InteractiveCausalInferencePipeline
    from utils.scheduler import FlowMatchScheduler

    def make(num_frame_per_block=1, local_attn_size=1, mark_cache=False, **overrides):
        settings = {
            "denoising_step_list": [1000, 750, 500, 250],
            "warp_denoising_step": True,
            "num_frame_per_block": num_frame_per_block,
            "context_noise": 0,
            "model_kwargs": {"local_attn_size": local_attn_size, "timestep_shift": 5.0, "sink_size": 1},
        }
        settings.update(overrides)
        generator = RecordingGenerator(FlowMatchScheduler, mark_cache=mark_cache)
        encoder = CodeTextEncoder()
        vae = ScalingVAE()
        pipe = InteractiveCausalInferencePipeline(
            OmegaConf.create(settings), DEVICE, generator=generator, text_encoder=encoder, vae=vae
        )
        return pipe, generator, encoder, vae

    return make


def noise_of(frames, batch=1):
    noise = torch.randn([batch, frames, 4, 2, 3], generator=torch.Generator().manual_seed(0))
    return noise.to(DEVICE)


def frame_codes(latents):
    """The value of each latent frame; every element of a frame must agree."""
    codes = []
    for frame in latents[0]:
        values = frame.float().unique().tolist()
        assert len(values) == 1, values
        codes.append(values[0])
    return codes


def test_single_segment_never_switches(build):
    pipe, generator, encoder, vae = build()
    video, latents = pipe.inference(
        noise_of(3), text_prompts_list=[["a cat"]], switch_frame_indices=[], return_latents=True
    )
    assert latents.shape == (1, 3, 4, 2, 3)
    assert frame_codes(latents) == [0.25, 0.25, 0.25]
    assert encoder.seen == [["a cat"]]
    assert {tuple(call["prompts"]) for call in generator.calls} == {("a cat",)}
    assert {call["frames"] for call in generator.calls} == {1}


def test_switch_on_block_boundary_uses_next_prompt_from_that_frame(build):
    pipe, generator, encoder, vae = build()
    video, latents = pipe.inference(
        noise_of(4),
        text_prompts_list=[["a cat"], ["a dog"]],
        switch_frame_indices=[2],
        return_latents=True,
    )
    assert frame_codes(latents) == [0.25, 0.25, -0.5, -0.5]
    assert encoder.seen == [["a cat"], ["a dog"]]


def test_switch_index_inside_block_takes_effect_at_next_block(build):
    pipe, generator, encoder, vae = build(num_frame_per_block=3)
    video, latents = pipe.inference(
        noise_of(9),
        text_prompts_list=[["a cat"], ["a dog"]],
        switch_frame_indices=[4],
        return_latents=True,
    )
    assert frame_codes(latents) == [0.25] * 6 + [-0.5] * 3


def test_switch_index_equal_to_block_start_switches_in_that_block(build):
    pipe, generator, encoder, vae = build(num_frame_per_block=3)
    video, latents = pipe.inference(
        noise_of(9),
        text_prompts_list=[["a cat"], ["a dog"]],
        switch_frame_indices=[3],
        return_latents=True,
    )
    assert frame_codes(latents) == [0.25] * 3 + [-0.5] * 6


def test_switch_index_zero_skips_first_segment(build):
    pipe, generator, encoder, vae = build()
    video, latents = pipe.inference(
        noise_of(2),
        text_prompts_list=[["a cat"], ["a dog"]],
        switch_frame_indices=[0],
        return_latents=True,
    )
    assert frame_codes(latents) == [-0.5, -0.5]
    assert {tuple(call["prompts"]) for call in generator.calls} == {("a dog",)}
    assert {call["frames"] for call in generator.calls} == {1}


def test_switch_index_past_the_end_never_switches(build):
    pipe, generator, encoder, vae = build()
    video, latents = pipe.inference(
        noise_of(3),
        text_prompts_list=[["a cat"], ["a dog"]],
        switch_frame_indices=[3],
        return_latents=True,
    )
    assert frame_codes(latents) == [0.25, 0.25, 0.25]
    assert encoder.seen == [["a cat"], ["a dog"]]
    assert {tuple(call["prompts"]) for call in generator.calls} == {("a cat",)}


def test_three_segments_switch_twice(build):
    pipe, generator, encoder, vae = build()
    video, latents = pipe.inference(
        noise_of(6),
        text_prompts_list=[["a cat"], ["a dog"], ["a bird"]],
        switch_frame_indices=[1, 4],
        return_latents=True,
    )
    assert frame_codes(latents) == [0.25, -0.5, -0.5, -0.5, 0.75, 0.75]


def test_only_one_switch_per_block(build):
    pipe, generator, encoder, vae = build(num_frame_per_block=3)
    video, latents = pipe.inference(
        noise_of(9),
        text_prompts_list=[["a cat"], ["a dog"], ["a bird"]],
        switch_frame_indices=[1, 2],
        return_latents=True,
    )
    assert frame_codes(latents) == [0.25] * 3 + [-0.5] * 3 + [0.75] * 3


def test_second_call_starts_again_from_first_segment(build):
    pipe, generator, encoder, vae = build()
    arguments = dict(
        text_prompts_list=[["a cat"], ["a dog"]], switch_frame_indices=[1], return_latents=True
    )
    first = pipe.inference(noise_of(3), **arguments)[1]
    second = pipe.inference(noise_of(3), **arguments)[1]
    assert frame_codes(first) == [0.25, -0.5, -0.5]
    assert frame_codes(second) == [0.25, -0.5, -0.5]


def test_video_is_decoded_latents_mapped_to_unit_range(build):
    pipe, generator, encoder, vae = build()
    result = pipe.inference(
        noise_of(4),
        text_prompts_list=[["a cat"], ["a dog"], ["a fish"], ["a frog"]],
        switch_frame_indices=[1, 2, 3],
    )
    assert isinstance(result, torch.Tensor)
    assert result.shape == (1, 4, 3, 2, 3)
    # decode gives 2 * code; the pipeline maps x -> clamp(x * 0.5 + 0.5, 0, 1)
    expected = torch.tensor([0.75, 0.0, 1.0, 0.0]).reshape(1, 4, 1, 1, 1).expand(1, 4, 3, 2, 3)
    assert torch.allclose(result.float().cpu(), expected, atol=1e-6)
    assert vae.use_cache_seen == [False]


def test_return_latents_gives_video_and_latents(build):
    pipe, generator, encoder, vae = build()
    result = pipe.inference(
        noise_of(2), text_prompts_list=[["a bird"]], switch_frame_indices=[], return_latents=True
    )
    assert len(result) == 2
    video, latents = result
    assert video.shape == (1, 2, 3, 2, 3)
    assert torch.allclose(video.float().cpu(), torch.full((1, 2, 3, 2, 3), 1.0), atol=1e-6)
    assert latents.shape == (1, 2, 4, 2, 3)
    assert latents.dtype == torch.float32
    assert torch.allclose(latents.cpu(), torch.full((1, 2, 4, 2, 3), 0.75), atol=1e-6)


def test_batch_of_two_keeps_batch_dimension(build):
    pipe, generator, encoder, vae = build()
    video, latents = pipe.inference(
        noise_of(2, batch=2),
        text_prompts_list=[["a cat", "a cat"], ["a dog", "a dog"]],
        switch_frame_indices=[1],
        return_latents=True,
    )
    assert video.shape == (2, 2, 3, 2, 3)
    assert latents.shape == (2, 2, 4, 2, 3)
    assert frame_codes(latents) == [0.25, -0.5]
    assert frame_codes(latents[1:]) == [0.25, -0.5]
    assert encoder.seen == [["a cat", "a cat"], ["a dog", "a dog"]]


def test_empty_prompt_list_is_rejected(build):
    pipe, generator, encoder, vae = build()
    with pytest.raises(AssertionError, match="text_prompts_list must not be empty"):
        pipe.inference(noise_of(2), text_prompts_list=[], switch_frame_indices=[])
    assert generator.calls == []


@pytest.mark.parametrize("indices", [[], [1, 2]])
def test_switch_count_must_be_segments_minus_one(build, indices):
    pipe, generator, encoder, vae = build()
    with pytest.raises(
        AssertionError, match="length of switch_frame_indices should be one less than text_prompts_list"
    ):
        pipe.inference(
            noise_of(3), text_prompts_list=[["a cat"], ["a dog"]], switch_frame_indices=indices
        )
    assert generator.calls == []


def test_single_segment_with_a_switch_index_is_rejected(build):
    pipe, generator, encoder, vae = build()
    with pytest.raises(AssertionError, match="one less than text_prompts_list"):
        pipe.inference(noise_of(3), text_prompts_list=[["a cat"]], switch_frame_indices=[1])


def test_frame_count_must_be_multiple_of_block(build):
    pipe, generator, encoder, vae = build(num_frame_per_block=3)
    with pytest.raises(AssertionError):
        pipe.inference(noise_of(4), text_prompts_list=[["a cat"]], switch_frame_indices=[])
    assert generator.calls == []
    video = pipe.inference(noise_of(3), text_prompts_list=[["a cat"]], switch_frame_indices=[])
    assert video.shape == (1, 3, 3, 2, 3)


def test_prompts_and_switch_indices_are_keyword_only(build):
    pipe, generator, encoder, vae = build()
    with pytest.raises(TypeError):
        pipe.inference(noise_of(2), [["a cat"]], [])


def test_components_are_keyword_only_and_kept(build):
    if not torch.cuda.is_available():
        pytest.skip("the project's modules can only be imported with a CUDA device")
    from pipeline import CausalInferencePipeline, InteractiveCausalInferencePipeline

    pipe, generator, encoder, vae = build()
    assert isinstance(pipe, CausalInferencePipeline)
    assert isinstance(pipe, torch.nn.Module)
    settings = OmegaConf.create(
        {
            "denoising_step_list": [1000],
            "warp_denoising_step": False,
            "context_noise": 0,
            "model_kwargs": {"local_attn_size": 1},
        }
    )
    with pytest.raises(TypeError):
        InteractiveCausalInferencePipeline(settings, DEVICE, generator, encoder, vae)


def recache_calls(generator, old_code, new_prompt):
    """Calls that feed frames already generated under the old prompt to the new one."""
    return [
        call
        for call in generator.calls
        if call["prompts"] == [new_prompt] and bool((call["input"] == old_code).all())
    ]


@pytest.mark.parametrize("switch_at, recached", [(1, 1), (2, 2), (3, 2)])
def test_switch_recaches_most_recent_frames_with_new_prompt(build, switch_at, recached):
    # the attention window is 2 frames: at most the last 2 generated frames are recached
    pipe, generator, encoder, vae = build(local_attn_size=2)
    video, latents = pipe.inference(
        noise_of(4),
        text_prompts_list=[["a cat"], ["a dog"]],
        switch_frame_indices=[switch_at],
        return_latents=True,
    )
    assert frame_codes(latents) == [0.25] * switch_at + [-0.5] * (4 - switch_at)
    assert [call["frames"] for call in recache_calls(generator, 0.25, "a dog")] == [recached]


def test_switch_at_frame_zero_recaches_nothing(build):
    pipe, generator, encoder, vae = build()
    pipe.inference(noise_of(2), text_prompts_list=[["a cat"], ["a dog"]], switch_frame_indices=[0])
    assert recache_calls(generator, 0.25, "a dog") == []
    assert {call["frames"] for call in generator.calls} == {1}


@pytest.mark.parametrize("overrides, cleared", [({}, True), ({"global_sink": False}, True), ({"global_sink": True}, False)])
def test_global_sink_decides_whether_cache_is_cleared_before_recache(build, overrides, cleared):
    pipe, generator, encoder, vae = build(mark_cache=True, **overrides)
    pipe.inference(noise_of(2), text_prompts_list=[["a cat"], ["a dog"]], switch_frame_indices=[1])
    calls = recache_calls(generator, 0.25, "a dog")
    assert len(calls) == 1
    # the first call of a run sees an empty cache; every call of the generator fills it
    assert generator.calls[0]["cache_sum"] == 0.0
    assert generator.calls[1]["cache_sum"] > 0.0
    if cleared:
        assert calls[0]["cache_sum"] == 0.0
    else:
        assert calls[0]["cache_sum"] > 0.0
