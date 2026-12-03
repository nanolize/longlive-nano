"""End-to-end characterization of the three LongLive inference modes on one GPU.

Each test runs the original command line entry point with the repository's own
config file (only the prompt file, output folder, length and seed overridden),
then checks the written mp4: file name, frame count, resolution, fps, and the
frames themselves against golden frames recorded from LongLive v1.0
(8x average-pooled, compared by PSNR with a tolerance for bf16 / kernel
nondeterminism).

Record goldens from the original code with LONGLIVE_RECORD_GOLDEN=1.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from conftest import (GOLDEN_DIR, REPO, downsample, psnr, read_video_frames,
                      run_script)

pytestmark = pytest.mark.gpu

# Minimum PSNR (dB, on 8x pooled frames) vs golden. The original reproduces itself at 47-49 dB.
MIN_PSNR = float(os.environ.get("LONGLIVE_MIN_PSNR", "35"))

PROMPT = ("A close-up shot of a ceramic teacup slowly pouring water into a glass mug. "
          "The water flows smoothly, creating gentle ripples, warm morning light.")
SEGMENTS = [
    "A little boy in a blue T-shirt stands on a lush green lawn, smiling at the camera, natural realistic style.",
    "A little boy in a blue T-shirt starts running across the lush green lawn, arms swinging, blue sky behind him.",
]


def _write_config(src: str, ws: Path, overrides: dict) -> Path:
    cfg = OmegaConf.load(REPO / "configs" / src)
    for k, v in overrides.items():
        OmegaConf.update(cfg, k, v, merge=False)
    out = ws / f"test_{src}"
    OmegaConf.save(cfg, out)
    return out


def _check_against_golden(name: str, video_path: Path, expect_fps: float = 16.0):
    frames, fps = read_video_frames(video_path)
    assert frames.ndim == 4 and frames.shape[1:] == (480, 832, 3), frames.shape
    assert abs(fps - expect_fps) < 0.5, fps
    pooled = downsample(frames, 8)
    golden_path = GOLDEN_DIR / f"{name}.npz"
    if os.environ.get("LONGLIVE_RECORD_GOLDEN") == "1":
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(golden_path, frames=np.round(pooled).astype(np.uint8),
                            num_frames=frames.shape[0])
        return
    golden = np.load(golden_path)
    assert frames.shape[0] == int(golden["num_frames"]), (frames.shape[0], int(golden["num_frames"]))
    ref = golden["frames"].astype(np.float32)
    overall = psnr(pooled, ref)
    worst = min(psnr(pooled[i], ref[i]) for i in range(len(ref)))
    print(f"{name}: psnr overall={overall:.2f} worst_frame={worst:.2f}")
    assert overall >= MIN_PSNR, f"{name}: PSNR {overall:.2f} dB < {MIN_PSNR} dB vs golden"
    assert worst >= MIN_PSNR - 6, f"{name}: worst frame PSNR {worst:.2f} dB vs golden"


def test_base_inference(require_gpu, workspace, inductor_cache):
    """inference.py: base model + LoRA, local attention window with sink; KV cache rolls."""
    (workspace / "prompts.txt").write_text(PROMPT + "\n", encoding="utf-8")
    cfg = _write_config("longlive_inference.yaml", workspace, {
        "data_path": "prompts.txt",
        "output_folder": "videos/base",
        "num_output_frames": 21,  # 7 blocks of 3 latent frames > local_attn_size 12
        "seed": 0,
    })
    run_script("inference.py", cfg, workspace, inductor_cache)
    out = workspace / "videos" / "base"
    assert sorted(p.name for p in out.iterdir()) == ["rank0-0-0_lora.mp4"]
    _check_against_golden("base_inference", out / "rank0-0-0_lora.mp4")


def test_interactive_inference(require_gpu, workspace, inductor_cache):
    """interactive_inference.py: prompt switch with KV re-cache at the switch frame."""
    (workspace / "prompts.jsonl").write_text(json.dumps({"prompts": SEGMENTS}) + "\n", encoding="utf-8")
    cfg = _write_config("longlive_interactive_inference.yaml", workspace, {
        "data_path": "prompts.jsonl",
        "output_folder": "videos/interactive",
        "num_output_frames": 24,
        "switch_frame_indices": "12",
        "seed": 1,
    })
    run_script("interactive_inference.py", cfg, workspace, inductor_cache)
    out = workspace / "videos" / "interactive"
    assert sorted(p.name for p in out.iterdir()) == ["rank0-0-0_lora.mp4"]
    _check_against_golden("interactive_inference", out / "rank0-0-0_lora.mp4")


def test_infinity_inference(require_gpu, workspace, inductor_cache):
    """inference.py with the infinity config: infinite attention + chunked VAE decode (>120 latents)."""
    (workspace / "prompts.txt").write_text(PROMPT + "\n", encoding="utf-8")
    cfg = _write_config("longlive_inference_infinity.yaml", workspace, {
        "data_path": "prompts.txt",
        "output_folder": "videos/infinity",
        "num_output_frames": 123,  # more than one 120-latent decode chunk
        "seed": 0,
    })
    run_script("inference.py", cfg, workspace, inductor_cache)
    out = workspace / "videos" / "infinity"
    assert sorted(p.name for p in out.iterdir()) == ["rank0-0-0_lora.mp4"]
    _check_against_golden("infinity_inference", out / "rank0-0-0_lora.mp4")
