"""WanVAE on its default device, a CUDA GPU."""
import os
import warnings

import pytest
import torch

CHECKPOINT = ("/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/shyang/nanolize-work/"
              "weights/wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")
CACHE = {}


@pytest.fixture(autouse=True)
def quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def cuda_vae():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    if not os.path.exists(CHECKPOINT):
        pytest.skip("Wan2.1 VAE checkpoint not found")
    from wan.modules.vae import WanVAE
    if "vae" not in CACHE:
        CACHE["vae"] = WanVAE(vae_pth=CHECKPOINT)
    return CACHE["vae"]


def grid(c, t, h, w, amp):
    cc = torch.arange(c, dtype=torch.float32).view(c, 1, 1, 1)
    tt = torch.arange(t, dtype=torch.float32).view(1, t, 1, 1)
    hh = torch.arange(h, dtype=torch.float32).view(1, 1, h, 1)
    ww = torch.arange(w, dtype=torch.float32).view(1, 1, 1, w)
    return amp * torch.sin(1.1 * cc + 0.3 * tt + 0.5 * hh + 0.2 * ww)


def close(actual, expected, atol=2e-2):
    return torch.allclose(actual.float().cpu(), torch.tensor(expected), atol=atol, rtol=0.0)


def test_default_device_encodes_on_the_gpu():
    vae = cuda_vae()
    z = vae.encode([grid(3, 5, 16, 16, 0.8).to("cuda")])
    assert len(z) == 1
    assert z[0].is_cuda
    assert z[0].dtype == torch.float32
    assert tuple(z[0].shape) == (16, 2, 2, 2)
    assert close(z[0][:4, 0, 0, 0], [0.06172, 1.01807, 0.7683, 0.0888])
    assert close(z[0][:4, 1, 1, 1], [-0.19547, 0.81561, 0.78532, 0.50312])


def test_default_device_decodes_on_the_gpu():
    vae = cuda_vae()
    x = vae.decode([grid(16, 2, 2, 2, 0.5).to("cuda")])
    assert len(x) == 1
    assert x[0].is_cuda
    assert x[0].dtype == torch.float32
    assert tuple(x[0].shape) == (3, 5, 16, 16)
    assert close(x[0][:, 0, 0, 0], [-0.77327, -0.71358, -0.83536])
    assert close(x[0][:, 4, 15, 15], [-0.55698, -0.57763, -0.61147])


def test_gpu_decode_repeats_after_an_encode_in_between():
    vae = cuda_vae()
    lat = grid(16, 3, 2, 2, 0.5).to("cuda")
    first = vae.decode([lat])[0]
    vae.encode([grid(3, 5, 16, 16, 0.8).to("cuda")])
    second = vae.decode([lat])[0]
    shorter = vae.decode([lat[:, :2]])[0]
    assert tuple(first.shape) == (3, 9, 16, 16)
    assert torch.allclose(first, second, atol=1e-3, rtol=0.0)
    assert torch.allclose(first[:, :5], shorter, atol=1e-3, rtol=0.0)
