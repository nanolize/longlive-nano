"""WanVAE built on the processor (device='cpu') from the released Wan2.1 VAE checkpoint.

Importing the project's wan package asks torch for the current CUDA device, so the file
is run with a GPU; the VAE itself is placed on the processor here.
"""
import os
import warnings

import pytest
import torch

CHECKPOINT = ("/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/shyang/nanolize-work/"
              "weights/wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")
CACHE = {}


@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
    torch.set_num_threads(before)


def vae_class():
    if not torch.cuda.is_available():
        pytest.skip("importing the wan package needs a CUDA device")
    if not os.path.exists(CHECKPOINT):
        pytest.skip("Wan2.1 VAE checkpoint not found")
    from wan.modules.vae import WanVAE
    return WanVAE


def cpu_vae():
    cls = vae_class()
    if "vae" not in CACHE:
        CACHE["vae"] = cls(vae_pth=CHECKPOINT, device="cpu")
    return CACHE["vae"]


def grid(c, t, h, w, amp):
    cc = torch.arange(c, dtype=torch.float32).view(c, 1, 1, 1)
    tt = torch.arange(t, dtype=torch.float32).view(1, t, 1, 1)
    hh = torch.arange(h, dtype=torch.float32).view(1, 1, h, 1)
    ww = torch.arange(w, dtype=torch.float32).view(1, 1, 1, w)
    return amp * torch.sin(1.1 * cc + 0.3 * tt + 0.5 * hh + 0.2 * ww)


def video(t, h, w):
    return grid(3, t, h, w, 0.8)


def latent(t, h, w):
    return grid(16, t, h, w, 0.5)


def close(actual, expected, atol=5e-3):
    return torch.allclose(actual.cpu(), torch.tensor(expected), atol=atol, rtol=0.0)


# ---------------------------------------------------------------- encode

@pytest.mark.parametrize("frames, latent_frames", [(1, 1), (4, 1), (5, 2), (8, 2), (9, 3)])
def test_encode_latent_frame_count(frames, latent_frames):
    out = cpu_vae().encode([video(frames, 16, 16)])
    assert isinstance(out, list)
    assert len(out) == 1
    assert tuple(out[0].shape) == (16, latent_frames, 2, 2)
    assert out[0].dtype == torch.float32
    assert out[0].requires_grad is False


def test_encode_spatial_downsampling_by_eight():
    out = cpu_vae().encode([video(1, 32, 24)])
    assert tuple(out[0].shape) == (16, 1, 4, 3)


def test_encode_empty_list():
    assert cpu_vae().encode([]) == []


def test_encode_pinned_values():
    z = cpu_vae().encode([video(5, 16, 16)])[0]
    assert tuple(z.shape) == (16, 2, 2, 2)
    assert close(z[:4, 0, 0, 0], [0.06172, 1.01807, 0.7683, 0.0888])
    assert close(z[:4, 1, 1, 1], [-0.19547, 0.81561, 0.78532, 0.50312])
    assert z.mean().item() == pytest.approx(0.11116, abs=5e-3)
    assert z.std().item() == pytest.approx(0.80322, abs=5e-3)


def test_encode_zero_video_pinned_values():
    z = cpu_vae().encode([torch.zeros(3, 1, 16, 16)])[0]
    assert tuple(z.shape) == (16, 1, 2, 2)
    assert close(z[:4, 0, 0, 0], [0.74289, -0.07447, 0.13594, -0.34447])
    assert z.mean().item() == pytest.approx(-0.07876, abs=5e-3)


def test_encode_drops_frames_beyond_last_full_group():
    vae = cpu_vae()
    six = video(6, 16, 16)
    whole = vae.encode([six])[0]
    first_five = vae.encode([six[:, :5]])[0]
    only_first = vae.encode([six[:, :1]])[0]
    four = vae.encode([six[:, :4]])[0]
    assert tuple(whole.shape) == (16, 2, 2, 2)
    assert torch.allclose(whole, first_five, atol=1e-5, rtol=0.0)
    assert tuple(four.shape) == (16, 1, 2, 2)
    assert torch.allclose(four, only_first, atol=1e-5, rtol=0.0)


def test_encode_is_causal_in_time():
    vae = cpu_vae()
    base = video(9, 16, 16)
    changed = base.clone()
    changed[:, 5:] = -changed[:, 5:]
    z_base = vae.encode([base])[0]
    z_changed = vae.encode([changed])[0]
    z_short = vae.encode([base[:, :5]])[0]
    assert tuple(z_base.shape) == (16, 3, 2, 2)
    assert torch.allclose(z_base[:, :2], z_short, atol=1e-5, rtol=0.0)
    assert torch.allclose(z_changed[:, :2], z_base[:, :2], atol=1e-5, rtol=0.0)
    assert (z_changed[:, 2] - z_base[:, 2]).abs().max().item() > 0.5


def test_encode_each_video_of_list_on_its_own_and_repeatably():
    vae = cpu_vae()
    a, b = video(5, 16, 16), video(1, 32, 24)
    alone_a = vae.encode([a])[0]
    alone_b = vae.encode([b])[0]
    both = vae.encode([a, b])
    again = vae.encode([a])[0]
    assert len(both) == 2
    assert tuple(both[0].shape) == (16, 2, 2, 2)
    assert tuple(both[1].shape) == (16, 1, 4, 3)
    assert torch.allclose(both[0], alone_a, atol=1e-5, rtol=0.0)
    assert torch.allclose(both[1], alone_b, atol=1e-5, rtol=0.0)
    assert torch.allclose(again, alone_a, atol=1e-5, rtol=0.0)
    assert close(again[:4, 0, 0, 0], [0.06172, 1.01807, 0.7683, 0.0888])


def test_encode_rejects_four_channel_video_then_still_encodes():
    vae = cpu_vae()
    with pytest.raises(RuntimeError):
        vae.encode([torch.zeros(4, 1, 16, 16)])
    z = vae.encode([video(5, 16, 16)])[0]
    assert close(z[:4, 1, 1, 1], [-0.19547, 0.81561, 0.78532, 0.50312])


# ---------------------------------------------------------------- decode

@pytest.mark.parametrize("latent_frames, frames", [(1, 1), (2, 5), (3, 9)])
def test_decode_frame_count(latent_frames, frames):
    out = cpu_vae().decode([latent(latent_frames, 2, 2)])
    assert isinstance(out, list)
    assert len(out) == 1
    assert tuple(out[0].shape) == (3, frames, 16, 16)
    assert out[0].dtype == torch.float32
    assert out[0].requires_grad is False


def test_decode_spatial_upsampling_by_eight():
    out = cpu_vae().decode([latent(1, 3, 2)])
    assert tuple(out[0].shape) == (3, 1, 24, 16)


def test_decode_empty_list():
    assert cpu_vae().decode([]) == []


def test_decode_pinned_values():
    x = cpu_vae().decode([latent(2, 2, 2)])[0]
    assert tuple(x.shape) == (3, 5, 16, 16)
    assert close(x[:, 0, 0, 0], [-0.77327, -0.71358, -0.83536])
    assert close(x[:, 4, 15, 15], [-0.55698, -0.57763, -0.61147])
    assert x.mean().item() == pytest.approx(-0.53909, abs=5e-3)
    assert x.min().item() == pytest.approx(-0.86432, abs=5e-3)
    assert x.max().item() == pytest.approx(-0.09519, abs=5e-3)


def test_decode_zero_latent_pinned_values():
    x = cpu_vae().decode([torch.zeros(16, 1, 2, 2)])[0]
    assert tuple(x.shape) == (3, 1, 16, 16)
    assert close(x[:, 0, 0, 0], [-0.38592, -0.35916, -0.51929])
    assert x.mean().item() == pytest.approx(-0.34931, abs=5e-3)
    assert x.min().item() == pytest.approx(-0.57937, abs=5e-3)
    assert x.max().item() == pytest.approx(-0.15426, abs=5e-3)


def test_decode_is_causal_in_time():
    vae = cpu_vae()
    base = latent(3, 2, 2)
    changed = base.clone()
    changed[:, 2] = -changed[:, 2]
    x_base = vae.decode([base])[0]
    x_two = vae.decode([base[:, :2]])[0]
    x_one = vae.decode([base[:, :1]])[0]
    x_changed = vae.decode([changed])[0]
    assert tuple(x_base.shape) == (3, 9, 16, 16)
    assert torch.allclose(x_base[:, :5], x_two, atol=1e-5, rtol=0.0)
    assert torch.allclose(x_base[:, :1], x_one, atol=1e-5, rtol=0.0)
    assert torch.allclose(x_changed[:, :5], x_base[:, :5], atol=1e-5, rtol=0.0)
    assert (x_changed[:, 5:] - x_base[:, 5:]).abs().max().item() > 0.2


def test_decode_each_latent_of_list_on_its_own_and_repeatably():
    vae = cpu_vae()
    a, b = latent(2, 2, 2), latent(1, 3, 2)
    alone_a = vae.decode([a])[0]
    alone_b = vae.decode([b])[0]
    both = vae.decode([a, b])
    again = vae.decode([a])[0]
    assert len(both) == 2
    assert tuple(both[0].shape) == (3, 5, 16, 16)
    assert tuple(both[1].shape) == (3, 1, 24, 16)
    assert torch.allclose(both[0], alone_a, atol=1e-5, rtol=0.0)
    assert torch.allclose(both[1], alone_b, atol=1e-5, rtol=0.0)
    assert torch.allclose(again, alone_a, atol=1e-5, rtol=0.0)
    assert close(again[:, 0, 0, 0], [-0.77327, -0.71358, -0.83536])


def test_decode_rejects_eight_channel_latent_then_still_decodes():
    vae = cpu_vae()
    with pytest.raises(RuntimeError):
        vae.decode([torch.zeros(8, 1, 2, 2)])
    x = vae.decode([latent(2, 2, 2)])[0]
    assert close(x[:, 4, 15, 15], [-0.55698, -0.57763, -0.61147])


def test_encode_then_decode_round_trip():
    vae = cpu_vae()
    source = video(9, 16, 16)
    z = vae.encode([source])
    x = vae.decode(z)[0]
    assert tuple(z[0].shape) == (16, 3, 2, 2)
    assert tuple(x.shape) == (3, 9, 16, 16)
    assert x.min().item() >= -1.0
    assert x.max().item() <= 1.0
    assert (x - source).abs().mean().item() == pytest.approx(0.13519, abs=1e-2)


# ---------------------------------------------------------------- construction

def test_package_level_class_gives_the_same_results():
    vae_class()
    from wan.modules import WanVAE
    other = WanVAE(vae_pth=CHECKPOINT, device="cpu")
    z = other.encode([video(5, 16, 16)])[0]
    assert tuple(z.shape) == (16, 2, 2, 2)
    assert close(z[:4, 0, 0, 0], [0.06172, 1.01807, 0.7683, 0.0888])
    x = other.decode([torch.zeros(16, 1, 2, 2)])[0]
    assert close(x[:, 0, 0, 0], [-0.38592, -0.35916, -0.51929])


def test_missing_checkpoint_file(tmp_path):
    cls = vae_class()
    with pytest.raises(FileNotFoundError):
        cls(vae_pth=str(tmp_path / "absent.pth"), device="cpu")


def test_default_checkpoint_path_is_relative_to_working_directory(tmp_path, monkeypatch):
    cls = vae_class()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError) as caught:
        cls(device="cpu")
    assert caught.value.filename == "cache/vae_step_411000.pth"


def test_checkpoint_of_other_latent_width_is_rejected():
    cls = vae_class()
    with pytest.raises(RuntimeError):
        cls(z_dim=8, vae_pth=CHECKPOINT, device="cpu")
