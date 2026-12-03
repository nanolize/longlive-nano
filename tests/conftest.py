"""Shared fixtures for the LongLive inference characterization tests.

The end-to-end tests run the real command line scripts (inference.py,
interactive_inference.py) with the released LongLive-1.3B weights and compare
the written video with golden frames recorded from the original v1.0 code.

Paths to the weights come from the environment:

* LONGLIVE_WAN_MODELS  directory holding Wan2.1-T2V-1.3B/ (the `wan_models` dir)
* LONGLIVE_MODELS      directory holding models/longlive_base.pt, models/lora.pt
                       (the `longlive_models` dir, i.e. HF Efficient-Large-Model/LongLive-1.3B)

GPU tests are skipped without CUDA unless LONGLIVE_REQUIRE_GPU=1, in which case
they fail instead, so a GPU check can never pass vacuously.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GOLDEN_DIR = Path(__file__).resolve().parent / "golden"

DEFAULT_WAN_MODELS = "/lustre/fsw/portfolios/nvr/users/shyang/nanolize-work/weights/wan_models"
DEFAULT_LONGLIVE_MODELS = "/lustre/fsw/portfolios/nvr/users/shyang/nanolize-work/weights/longlive_models"


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.fixture(scope="session")
def require_gpu():
    if not _cuda_available():
        if os.environ.get("LONGLIVE_REQUIRE_GPU") == "1":
            pytest.fail("CUDA is required (LONGLIVE_REQUIRE_GPU=1) but not available")
        pytest.skip("CUDA not available")


@pytest.fixture(scope="session")
def model_dirs():
    wan = Path(os.environ.get("LONGLIVE_WAN_MODELS", DEFAULT_WAN_MODELS))
    ll = Path(os.environ.get("LONGLIVE_MODELS", DEFAULT_LONGLIVE_MODELS))
    missing = [str(p) for p in (wan / "Wan2.1-T2V-1.3B", ll / "models" / "longlive_base.pt",
                                ll / "models" / "lora.pt") if not p.exists()]
    if missing:
        msg = f"LongLive weights not found: {missing}"
        if os.environ.get("LONGLIVE_REQUIRE_GPU") == "1":
            pytest.fail(msg)
        pytest.skip(msg)
    return wan, ll


@pytest.fixture(scope="session")
def inductor_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("inductor-cache")


@pytest.fixture
def workspace(tmp_path, model_dirs):
    """A run directory laid out like the repository root expects at run time."""
    wan, ll = model_dirs
    (tmp_path / "wan_models").symlink_to(wan, target_is_directory=True)
    (tmp_path / "longlive_models").symlink_to(ll, target_is_directory=True)
    return tmp_path


def run_script(script: str, config_path: Path, cwd: Path, inductor_cache: Path, timeout=3600):
    env = dict(os.environ)
    env.pop("LOCAL_RANK", None)
    env.pop("RANK", None)
    env.pop("WORLD_SIZE", None)
    env["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_cache)
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.run(
        [sys.executable, str(REPO / script), "--config_path", str(config_path)],
        cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout,
    )
    if proc.returncode != 0:
        tail = (proc.stdout[-4000:] + "\n--- stderr ---\n" + proc.stderr[-8000:])
        raise AssertionError(f"{script} exited with {proc.returncode}\n{tail}")
    return proc


def read_video_frames(path: Path):
    """Return (frames uint8 [T,H,W,C] as numpy, fps)."""
    from torchvision.io import read_video
    video, _, info = read_video(str(path), pts_unit="sec", output_format="THWC")
    return video.numpy(), float(info.get("video_fps", 0.0))


def downsample(frames, factor: int = 8):
    """Average-pool uint8 frames [T,H,W,C] by `factor` -> float32."""
    import numpy as np
    t, h, w, c = frames.shape
    h2, w2 = h // factor, w // factor
    f = frames[:, :h2 * factor, :w2 * factor].astype(np.float32)
    return f.reshape(t, h2, factor, w2, factor, c).mean(axis=(2, 4))


def psnr(a, b):
    import numpy as np
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10(255.0 ** 2 / mse)
