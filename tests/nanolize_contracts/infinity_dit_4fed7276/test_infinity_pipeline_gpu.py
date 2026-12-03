"""Infinity mode (model_kwargs.use_infinite_attention) through CausalInferencePipeline.

The generator is loaded by the pipeline itself from a diffusers from_pretrained
directory (config.json + diffusion_pytorch_model.safetensors) that the tests
write with the published config keys and state_dict names, but with one small
transformer block so that a run takes a moment.  The text encoder and the VAE
are handed to the public constructor.
"""
import json
import os
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pipeline import CausalInferencePipeline  # noqa: E402

DIM = 1536
HEADS = 12
FFN = 32
FREQ = 256
TEXT_DIM = 4096
DEVICE = "cuda"


def state_shapes(num_layers):
    shapes = {
        "patch_embedding.weight": (DIM, 16, 1, 2, 2),
        "patch_embedding.bias": (DIM,),
        "text_embedding.0.weight": (DIM, TEXT_DIM),
        "text_embedding.0.bias": (DIM,),
        "text_embedding.2.weight": (DIM, DIM),
        "text_embedding.2.bias": (DIM,),
        "time_embedding.0.weight": (DIM, FREQ),
        "time_embedding.0.bias": (DIM,),
        "time_embedding.2.weight": (DIM, DIM),
        "time_embedding.2.bias": (DIM,),
        "time_projection.1.weight": (DIM * 6, DIM),
        "time_projection.1.bias": (DIM * 6,),
        "head.head.weight": (64, DIM),
        "head.head.bias": (64,),
        "head.modulation": (1, 2, DIM),
    }
    for i in range(num_layers):
        p = f"blocks.{i}."
        shapes[p + "modulation"] = (1, 6, DIM)
        for attn in ("self_attn", "cross_attn"):
            for lin in ("q", "k", "v", "o"):
                shapes[p + f"{attn}.{lin}.weight"] = (DIM, DIM)
                shapes[p + f"{attn}.{lin}.bias"] = (DIM,)
            shapes[p + f"{attn}.norm_q.weight"] = (DIM,)
            shapes[p + f"{attn}.norm_k.weight"] = (DIM,)
        shapes[p + "norm3.weight"] = (DIM,)
        shapes[p + "norm3.bias"] = (DIM,)
        shapes[p + "ffn.0.weight"] = (FFN, DIM)
        shapes[p + "ffn.0.bias"] = (FFN,)
        shapes[p + "ffn.2.weight"] = (DIM, FFN)
        shapes[p + "ffn.2.bias"] = (DIM,)
    return shapes


def write_model_dir(root, num_layers=1):
    """Write wan_models/Wan2.1-T2V-1.3B/ in the published directory format."""
    model_dir = root / "wan_models" / "Wan2.1-T2V-1.3B"
    model_dir.mkdir(parents=True)
    config = {
        "_class_name": "WanModel",
        "_diffusers_version": "0.30.0",
        "dim": DIM,
        "eps": 1e-06,
        "ffn_dim": FFN,
        "freq_dim": FREQ,
        "in_dim": 16,
        "model_type": "t2v",
        "num_heads": HEADS,
        "num_layers": num_layers,
        "out_dim": 16,
        "text_len": 512,
    }
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    gen = torch.Generator().manual_seed(1234)
    state = {}
    for name, shape in state_shapes(num_layers).items():
        if name.endswith("norm_q.weight") or name.endswith("norm_k.weight"):
            value = torch.full(shape, 0.5)
        elif name.endswith("norm3.weight"):
            value = torch.ones(shape)
        elif name.endswith("norm3.bias"):
            value = torch.zeros(shape)
        elif name.endswith("modulation"):
            value = torch.randn(shape, generator=gen)
        else:
            value = torch.randn(shape, generator=gen) * 0.02
        state[name] = value
    save_file(state, str(model_dir / "diffusion_pytorch_model.safetensors"))
    return model_dir


class PromptEncoder(torch.nn.Module):
    """Text encoder handed to the pipeline: one fixed embedding per prompt text."""

    def forward(self, text_prompts):
        rows = []
        for text in text_prompts:
            gen = torch.Generator().manual_seed(sum(ord(c) for c in text))
            rows.append(torch.randn(512, TEXT_DIM, generator=gen))
        return {"prompt_embeds": torch.stack(rows).to(device=DEVICE, dtype=torch.bfloat16)}


class CropDecoder(torch.nn.Module):
    """VAE handed to the pipeline: 'decodes' by keeping three latent channels."""

    def __init__(self):
        super().__init__()
        self.chunk_calls = 0
        self.plain_calls = 0

    def decode_to_pixel(self, latent, use_cache=False):
        self.plain_calls += 1
        return latent[:, :, :3].float()

    def decode_to_pixel_chunk(self, latent, use_cache=False):
        self.chunk_calls += 1
        return latent[:, :, :3].float()


def build(root, local_attn_size, sink_size, num_frame_per_block=1, steps=(1000,)):
    args = OmegaConf.create({
        "denoising_step_list": list(steps),
        "warp_denoising_step": True,
        "num_frame_per_block": num_frame_per_block,
        "model_name": "Wan2.1-T2V-1.3B",
        "model_kwargs": {
            "local_attn_size": local_attn_size,
            "timestep_shift": 5.0,
            "sink_size": sink_size,
            "use_infinite_attention": True,
        },
        "context_noise": 0,
    })
    decoder = CropDecoder()
    before = os.getcwd()
    os.chdir(root)
    try:
        pipe = CausalInferencePipeline(
            args, device=torch.device(DEVICE),
            text_encoder=PromptEncoder(), vae=decoder)
    finally:
        os.chdir(before)
    # as the inference scripts run it: bfloat16 weights on the device
    pipe.to(dtype=torch.bfloat16)
    pipe.to(torch.device(DEVICE))
    return pipe, decoder


def frames(seeds):
    """Noise [1, len(seeds), 16, 60, 104]; frames with one seed are identical."""
    out = []
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed)
        out.append(torch.randn(16, 60, 104, generator=gen))
    return torch.stack(out).unsqueeze(0).to(device=DEVICE, dtype=torch.bfloat16)


def mean_diff(a, b):
    return float((a.float().cpu() - b.float().cpu()).abs().mean())


def close(a, b):
    # the same computation on one device: at most a rare rounding step apart
    return a.shape == b.shape and mean_diff(a, b) < 1e-3


def max_diff(a, b):
    return float((a.float().cpu() - b.float().cpu()).abs().max())


@pytest.fixture(scope="module")
def model_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("infinity")
    write_model_dir(root)
    return root


@pytest.fixture(scope="module")
def window(model_root):
    # a window of four latent frames, two of them sink frames, blocks of two
    # frames and two denoising steps: the pipeline and the decoder it was given
    return build(model_root, local_attn_size=4, sink_size=2, num_frame_per_block=2, steps=(1000, 500))


@pytest.fixture(scope="module")
def single_frame_pipe(model_root):
    # the window holds exactly the frame that is being generated
    return build(model_root, local_attn_size=1, sink_size=0)[0]


def test_generates_more_frames_than_the_window_holds(window):
    window_pipe, decoder = window
    chunk_calls, plain_calls = decoder.chunk_calls, decoder.plain_calls
    noise = frames([1, 2, 3, 4, 5, 6, 7, 8])
    with torch.no_grad():
        torch.manual_seed(0)
        video, latents = window_pipe.inference(noise, ["a red kite"], return_latents=True)
    # eight frames come out of a window that holds four
    assert tuple(latents.shape) == (1, 8, 16, 60, 104)
    assert latents.dtype == torch.bfloat16
    assert bool(torch.isfinite(latents.float()).all())
    # every frame was denoised: none is left as the zeros the output starts from,
    # and none is the input noise handed back
    for i in range(8):
        assert float(latents[0, i].float().abs().max()) > 0.05
        assert max_diff(latents[0, i], noise[0, i]) > 0.05
    # infinity mode decodes once with the chunked decoder and maps [-1, 1] to [0, 1]
    assert decoder.chunk_calls == chunk_calls + 1
    assert decoder.plain_calls == plain_calls
    assert tuple(video.shape) == (1, 8, 3, 60, 104)
    expected = (latents[:, :, :3].float() * 0.5 + 0.5).clamp(0, 1)
    assert torch.allclose(video.float().cpu(), expected.cpu(), atol=1e-5)
    assert float(video.min()) >= 0.0 and float(video.max()) <= 1.0


def test_same_call_twice_and_a_changed_first_frame(window):
    window_pipe = window[0]
    noise = frames([1, 2, 3, 4, 5, 6])
    with torch.no_grad():
        torch.manual_seed(0)
        first = window_pipe.inference(noise, ["a red kite"], return_latents=True)[1]
        torch.manual_seed(0)
        second = window_pipe.inference(noise, ["a red kite"], return_latents=True)[1]
        torch.manual_seed(0)
        changed = window_pipe.inference(frames([9, 2, 3, 4, 5, 6]), ["a red kite"], return_latents=True)[1]
    assert tuple(first.shape) == (1, 6, 16, 60, 104)
    # every call starts from an empty cache: the same input gives the same latents
    assert close(first, second)
    # only the first frame's noise differs, but that frame's cached keys and
    # values (a sink frame) are attended to by every block after it
    assert mean_diff(first[0, 0], changed[0, 0]) > 0.05
    assert mean_diff(first[0, 2:4], changed[0, 2:4]) > 2e-3
    assert mean_diff(first[0, 4:6], changed[0, 4:6]) > 2e-3


def test_window_of_one_frame_forgets_earlier_frames(single_frame_pipe):
    with torch.no_grad():
        a = single_frame_pipe.inference(frames([1, 7, 7, 7]), ["a red kite"], return_latents=True)[1]
        b = single_frame_pipe.inference(frames([2, 7, 7]), ["a red kite"], return_latents=True)[1]
        c = single_frame_pipe.inference(frames([7]), ["a red kite"], return_latents=True)[1]
    assert tuple(a.shape) == (1, 4, 16, 60, 104)
    assert tuple(b.shape) == (1, 3, 16, 60, 104)
    assert tuple(c.shape) == (1, 1, 16, 60, 104)
    assert mean_diff(a[0, 0], b[0, 0]) > 0.05
    assert mean_diff(a[0, 0], a[0, 1]) > 0.05
    # frames after the first see only themselves: the evicted frame has no influence
    assert close(a[0, 1:3], b[0, 1:3])
    # positions are relative to the window: the same noise gives the same frame
    # wherever in the video it is generated, also as the very first frame
    assert close(a[0, 1], a[0, 2])
    assert close(a[0, 2], a[0, 3])
    assert close(c[0, 0], a[0, 3])
