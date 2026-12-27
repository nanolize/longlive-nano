"""What WanVAE (on the processor) returns for edge inputs: shapes and coarse values."""
import os
import warnings
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
WAN_MODELS = Path(os.environ.get("LONGLIVE_WAN_MODELS", REPO / "wan_models")).expanduser().resolve()

CHECKPOINT = str(WAN_MODELS / "Wan2.1-T2V-1.3B" / "Wan2.1_VAE.pth")
CACHE = {}


def cpu_vae():
    from wan.modules.vae import WanVAE
    torch.set_num_threads(1)
    if "vae" not in CACHE:
        CACHE["vae"] = WanVAE(vae_pth=CHECKPOINT, device="cpu")
    return CACHE["vae"]


def grid(c, t, h, w, amp):
    cc = torch.arange(c, dtype=torch.float32).view(c, 1, 1, 1)
    tt = torch.arange(t, dtype=torch.float32).view(1, t, 1, 1)
    hh = torch.arange(h, dtype=torch.float32).view(1, 1, h, 1)
    ww = torch.arange(w, dtype=torch.float32).view(1, 1, 1, w)
    return amp * torch.sin(1.1 * cc + 0.3 * tt + 0.5 * hh + 0.2 * ww)


def show(tensors):
    return [[list(t.shape), str(t.dtype), str(t.device), t.requires_grad] for t in tensors]


def encode(videos):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cpu_vae().encode(videos)


def decode(latents):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cpu_vae().decode(latents)


def scenario_encode_frame_counts_1_to_10():
    return [list(encode([grid(3, t, 16, 16, 0.8)])[0].shape) for t in range(1, 11)]


def scenario_encode_height_20_width_12():
    return show(encode([grid(3, 1, 20, 12, 0.8)]))


def scenario_encode_height_8_width_8():
    return show(encode([grid(3, 1, 8, 8, 0.8)]))


def scenario_encode_two_videos_of_different_size():
    return show(encode([grid(3, 5, 16, 16, 0.8), grid(3, 1, 32, 24, 0.8)]))


def scenario_encode_tuple_of_videos():
    out = encode((grid(3, 1, 16, 16, 0.8),))
    return [type(out).__name__, show(out)]


def scenario_encode_empty_list():
    return encode([])


def scenario_encode_zero_video_coarse_values():
    z = encode([torch.zeros(3, 1, 16, 16)])[0]
    return [round(v, 1) for v in z[:4, 0, 0, 0].tolist()]


def scenario_decode_latent_frame_counts_1_to_4():
    return [list(decode([grid(16, t, 2, 2, 0.5)])[0].shape) for t in range(1, 5)]


def scenario_decode_latent_height_3_width_2():
    return show(decode([grid(16, 1, 3, 2, 0.5)]))


def scenario_decode_latent_height_1_width_1():
    return show(decode([grid(16, 1, 1, 1, 0.5)]))


def scenario_decode_single_channel_latent():
    return show(decode([torch.zeros(1, 1, 2, 2)]))


def scenario_decode_empty_list():
    return decode([])


def scenario_decode_zero_latent_coarse_values():
    x = decode([torch.zeros(16, 1, 2, 2)])[0]
    return [round(v, 1) for v in x[:, 0, 0, 0].tolist()]


def scenario_decode_what_encode_returned():
    return show(decode(encode([grid(3, 6, 16, 16, 0.8)])))


def scenario_decode_twice_after_rejected_latent():
    lat = grid(16, 2, 2, 2, 0.5)
    first = decode([lat])[0]
    try:
        decode([torch.zeros(8, 1, 2, 2)])
        failed = False
    except RuntimeError:
        failed = True
    second = decode([lat])[0]
    return [failed, list(second.shape), bool(torch.allclose(first, second, atol=1e-4))]
