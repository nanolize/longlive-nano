"""CausalInferencePipeline: block-wise few-step denoising, context rerun and VAE decoding.

The pipeline is built through its public constructor with small collaborators
(generator, text encoder, VAE) handed in as the constructor allows, so no model
weights are read.  The noise, and with it every tensor of a run, lives on the CUDA
device, as in the project's inference program; results are compared on the CPU.
"""
import pytest
import torch
from omegaconf import OmegaConf

from pipeline import CausalInferencePipeline
from utils.scheduler import FlowMatchScheduler

FRAME_TOKENS = 1560
DEVICE = torch.device("cuda")


class RecordingScheduler(FlowMatchScheduler):
    """The project's flow-matching scheduler; remembers every add_noise call."""

    def add_noise(self, original_samples, noise, timestep):
        result = super().add_noise(original_samples, noise, timestep)
        self.noise_calls.append({
            "original": original_samples.detach().cpu().clone(),
            "noise": noise.detach().cpu().clone(),
            "timestep": timestep.detach().cpu().clone(),
            "result": result.detach().cpu().clone(),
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
            "input": noisy_image_or_video.detach().cpu().clone(),
            "timestep": timestep.detach().cpu().clone(),
            "prompt_embeds": conditional_dict["prompt_embeds"].detach().cpu().clone(),
            "current_start": current_start,
            "prediction": prediction.detach().cpu().clone(),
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
        self.calls.append(("decode_to_pixel", use_cache, latent.detach().cpu().clone()))
        return (latent[:, :, :3] - 5.0) / 2.0

    def decode_to_pixel_chunk(self, latent, use_cache=False, chunk_size=120):
        self.calls.append(("decode_to_pixel_chunk", use_cache, latent.detach().cpu().clone()))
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
    pipe = CausalInferencePipeline(make_args(**overrides), DEVICE,
                                   generator=generator, text_encoder=encoder, vae=vae)
    return pipe, generator, encoder, vae


def make_noise(frames, batch=1, seed=0):
    noise = torch.randn([batch, frames, 16, 2, 2], generator=torch.Generator().manual_seed(seed))
    return noise.to(DEVICE)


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
    assert torch.equal(generator.calls[0]["input"], noise.cpu()[:, 0:2])
    assert torch.equal(generator.calls[4]["input"], noise.cpu()[:, 2:4])
    assert encoder.seen == [["a cat"]]
    assert len(vae.calls) == 1


def test_latents_are_last_step_predictions_and_video_is_rescaled_and_clamped():
    pipe, generator, encoder, vae = build(denoising_step_list=[1000, 500])
    noise = make_noise(6)
    result = pipe.inference(noise, ["a cat"], return_latents=True)

    assert isinstance(result, tuple) and len(result) == 2
    video, latents = result
    assert latents.device == noise.device and video.device == noise.device
    video, latents = video.cpu(), latents.cpu()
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


def test_without_return_latents_only_the_video_is_returned():
    pipe, generator, encoder, vae = build(denoising_step_list=[1000, 500])
    video = pipe.inference(make_noise(4), ["a cat"]).cpu()
    assert isinstance(video, torch.Tensor)
    assert tuple(video.shape) == (1, 4, 3, 2, 2)
    assert torch.equal(video[:, 0:2], torch.zeros(1, 2, 3, 2, 2))
    assert torch.equal(video[:, 2:4], torch.full((1, 2, 3, 2, 2), 0.5))

    explicit = pipe.inference(make_noise(4), ["a cat"], return_latents=False).cpu()
    assert isinstance(explicit, torch.Tensor)
    # second run on the same pipeline: the generator's call counter went on (predictions 8 and 11)
    assert torch.equal(explicit, torch.ones(1, 4, 3, 2, 2))


def test_prediction_is_renoised_to_the_next_step_between_steps():
    pipe, generator, encoder, vae = build()
    pipe.inference(make_noise(4), ["a cat"])
    noise_calls = generator.scheduler.noise_calls

    # 2 blocks x (3 steps - 1) re-noisings; none after the last step or the context rerun
    assert len(noise_calls) == 4
    pairs = [(0, 750), (1, 500), (4, 750), (5, 500)]
    for record, (call_index, next_step) in zip(noise_calls, pairs):
        prediction = generator.calls[call_index]["prediction"]
        next_input = generator.calls[call_index + 1]["input"]
        assert record["timestep"].numel() == 2  # batch 1 x 2 frames
        assert sorted(set(record["timestep"].flatten().tolist())) == [next_step]
        assert record["original"].numel() == prediction.numel()
        assert torch.equal(record["original"].reshape(prediction.shape), prediction)
        assert record["noise"].numel() == prediction.numel()
        assert float(record["noise"].std()) > 0.5
        assert record["result"].numel() == next_input.numel()
        assert torch.allclose(record["result"].reshape(next_input.shape), next_input)
    # fresh noise for every re-noising
    assert not torch.equal(noise_calls[0]["noise"], noise_calls[1]["noise"])
    assert not torch.equal(noise_calls[0]["noise"], noise_calls[2]["noise"])

    # the scheduler step 750 has sigma 0.75: input = 0.25 * prediction + 0.75 * noise
    expected = 0.25 * 1.0 + 0.75 * noise_calls[0]["noise"]
    assert torch.allclose(generator.calls[1]["input"].flatten(), expected.flatten(), atol=1e-5)


def test_context_rerun_uses_context_noise_timestep_and_the_clean_block():
    pipe, generator, encoder, vae = build(denoising_step_list=[1000, 500], context_noise=7)
    video, latents = pipe.inference(make_noise(4), ["a cat"], return_latents=True)
    assert latents.device == video.device
    video, latents = video.cpu(), latents.cpu()

    assert [timestep_values(c) for c in generator.calls] == [[1000], [500], [7], [1000], [500], [7]]
    for block, context_index in enumerate([2, 5]):
        context_call = generator.calls[context_index]
        last_step_call = generator.calls[context_index - 1]
        assert tuple(context_call["timestep"].shape) == (1, 2)
        assert torch.equal(context_call["input"], last_step_call["prediction"])
        assert torch.equal(context_call["input"], latents[:, 2 * block:2 * block + 2])
        assert context_call["current_start"] == last_step_call["current_start"] == block * 2 * FRAME_TOKENS


def test_warp_maps_steps_to_scheduler_timesteps():
    pipe, generator, encoder, vae = build(denoising_step_list=[1000, 750, 500, 250],
                                          warp_denoising_step=True, num_frame_per_block=1)
    pipe.inference(make_noise(1), ["a cat"])

    # shift 5: timestep = 1000 * 5 s / (1 + 4 s) at s = 1, 0.75, 0.5, 0.25
    assert len(generator.calls) == 5
    observed = [c["timestep"].flatten().tolist() for c in generator.calls]
    assert all(len(values) == 1 for values in observed)
    assert [values[0] for values in observed] == pytest.approx(
        [1000.0, 937.5, 833.3333, 625.0, 0.0], abs=1e-3)
    # the re-noising targets are the warped steps too
    targets = [r["timestep"].flatten().tolist() for r in generator.scheduler.noise_calls]
    assert [values[0] for values in targets] == pytest.approx([937.5, 833.3333, 625.0], abs=1e-3)


def test_warp_follows_the_generator_scheduler_and_maps_step_zero_to_zero():
    # with shift 1 the scheduler's timesteps are 1000, 999, ..., 1: warping keeps the steps
    pipe, generator, encoder, vae = build(shift=1.0, denoising_step_list=[1000, 750, 0],
                                          warp_denoising_step=True, num_frame_per_block=1)
    pipe.inference(make_noise(1), ["a cat"])
    observed = [c["timestep"].flatten().tolist()[0] for c in generator.calls]
    assert observed == pytest.approx([1000.0, 750.0, 0.0, 0.0], abs=1e-3)

    # without warping the list is used as given, whatever the scheduler
    plain, plain_generator, plain_encoder, plain_vae = build(
        denoising_step_list=[1000, 750, 500, 250], warp_denoising_step=False, num_frame_per_block=1)
    plain.inference(make_noise(1), ["a cat"])
    assert [timestep_values(c) for c in plain_generator.calls] == [[1000], [750], [500], [250], [0]]


def test_infinite_attention_decodes_in_chunks():
    pipe, generator, encoder, vae = build(
        denoising_step_list=[1000, 500],
        model_kwargs={"local_attn_size": 1, "use_infinite_attention": True})
    video, latents = pipe.inference(make_noise(4), ["a cat"], return_latents=True)
    assert latents.device == video.device
    video, latents = video.cpu(), latents.cpu()
    assert [(name, use_cache) for name, use_cache, seen in vae.calls] == [("decode_to_pixel_chunk", False)]
    assert torch.equal(vae.calls[0][2], latents)
    # chunk decoder gives 1.5 and 0 for latents 2 and 5 -> 1 (clamped) and 0.5
    assert torch.equal(video[:, 0:2], torch.ones(1, 2, 3, 2, 2))
    assert torch.equal(video[:, 2:4], torch.full((1, 2, 3, 2, 2), 0.5))

    off, off_generator, off_encoder, off_vae = build(
        denoising_step_list=[1000, 500],
        model_kwargs={"local_attn_size": 1, "use_infinite_attention": False})
    off_video = off.inference(make_noise(4), ["a cat"]).cpu()
    assert [(name, use_cache) for name, use_cache, seen in off_vae.calls] == [("decode_to_pixel", False)]
    assert torch.equal(off_video[:, 0:2], torch.zeros(1, 2, 3, 2, 2))


def test_frame_count_must_be_a_multiple_of_the_block_size():
    pipe, generator, encoder, vae = build(num_frame_per_block=3)
    with pytest.raises(AssertionError):
        pipe.inference(make_noise(4), ["a cat"])
    assert generator.calls == []
    assert vae.calls == []

    # the refused call leaves the pipeline usable: 3 frames are one block
    video, latents = pipe.inference(make_noise(3), ["a cat"], return_latents=True)
    assert latents.device == video.device
    video, latents = video.cpu(), latents.cpu()
    assert len(generator.calls) == 4
    assert [tuple(c["input"].shape) for c in generator.calls] == [(1, 3, 16, 2, 2)] * 4
    assert tuple(latents.shape) == (1, 3, 16, 2, 2)
    assert torch.equal(latents, torch.full((1, 3, 16, 2, 2), 3.0))


def test_smallest_run_one_frame_one_step_and_default_block_size():
    # num_frame_per_block absent from the config: blocks of one frame
    args = OmegaConf.create({
        "denoising_step_list": [1000],
        "warp_denoising_step": False,
        "context_noise": 0,
        "model_kwargs": {"local_attn_size": 1},
    })
    generator, encoder, vae = StubGenerator(), StubTextEncoder(), StubVAE()
    pipe = CausalInferencePipeline(args, DEVICE, generator=generator,
                                   text_encoder=encoder, vae=vae)
    noise = make_noise(2)
    video, latents = pipe.inference(noise, ["a cat"], return_latents=True)
    assert latents.device == video.device
    video, latents = video.cpu(), latents.cpu()

    # two blocks of one frame: one denoising call and one context call each, no re-noising
    assert [timestep_values(c) for c in generator.calls] == [[1000], [0], [1000], [0]]
    assert [tuple(c["input"].shape) for c in generator.calls] == [(1, 1, 16, 2, 2)] * 4
    assert [c["current_start"] for c in generator.calls] == [0, 0, FRAME_TOKENS, FRAME_TOKENS]
    assert torch.equal(generator.calls[2]["input"], noise.cpu()[:, 1:2])
    assert generator.scheduler.noise_calls == []
    assert torch.equal(latents[:, 0], torch.full((1, 16, 2, 2), 1.0))
    assert torch.equal(latents[:, 1], torch.full((1, 16, 2, 2), 3.0))


def test_batch_of_prompts_is_encoded_once_and_conditions_every_call():
    pipe, generator, encoder, vae = build(denoising_step_list=[1000, 500])
    noise = make_noise(2, batch=2)
    video, latents = pipe.inference(noise, ["a cat", "a big dog"], return_latents=True)
    assert latents.device == video.device
    video, latents = video.cpu(), latents.cpu()

    assert encoder.seen == [["a cat", "a big dog"]]
    expected_embeds = torch.stack([torch.full((3, 4), 5.0), torch.full((3, 4), 9.0)])
    assert len(generator.calls) == 3
    for call in generator.calls:
        assert torch.equal(call["prompt_embeds"], expected_embeds)
        assert tuple(call["timestep"].shape) == (2, 2)
        assert tuple(call["input"].shape) == (2, 2, 16, 2, 2)
    assert torch.equal(generator.calls[0]["input"], noise.cpu())
    assert generator.scheduler.noise_calls[0]["timestep"].numel() == 4  # batch 2 x 2 frames
    assert tuple(latents.shape) == (2, 2, 16, 2, 2)
    assert tuple(video.shape) == (2, 2, 3, 2, 2)


def test_pipeline_is_a_module_holding_the_given_models():
    generator, encoder, vae = StubGenerator(), StubTextEncoder(), StubVAE()
    generator.weight = torch.nn.Parameter(torch.zeros(2))
    vae.weight = torch.nn.Parameter(torch.zeros(3))
    pipe = CausalInferencePipeline(make_args(), DEVICE, generator=generator,
                                   text_encoder=encoder, vae=vae)
    assert isinstance(pipe, torch.nn.Module)
    assert sorted(p.numel() for p in pipe.parameters()) == [2, 3]
    pipe.to(dtype=torch.float64)
    assert generator.weight.dtype == torch.float64
    assert vae.weight.dtype == torch.float64
