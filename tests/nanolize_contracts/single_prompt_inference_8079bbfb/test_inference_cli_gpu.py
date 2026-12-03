"""inference.py as a command line program: its options and what it does before any model is built.

The program is run in-process with runpy, as ``python inference.py ...`` would run it, from a
fresh working directory.  Everything here stops before the pipeline is constructed, so no weights
are read.
"""
import os
import runpy
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
PROGRAM = str(REPO / "inference.py")


def run_program(arguments, monkeypatch, cwd):
    """Run inference.py with the given command line arguments, single-process (no LOCAL_RANK)."""
    for name in ("LOCAL_RANK", "RANK", "WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.syspath_prepend(str(REPO))
    monkeypatch.chdir(cwd)
    saved = sys.argv
    sys.argv = ["inference.py"] + list(arguments)
    try:
        runpy.run_path(PROGRAM, run_name="__main__")
    finally:
        sys.argv = saved


def test_help_lists_config_path_option_and_exits_zero(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as stopped:
        run_program(["--help"], monkeypatch, tmp_path)
    assert stopped.value.code == 0
    out = capsys.readouterr().out
    assert "--config_path" in out
    assert "usage:" in out
    assert os.listdir(tmp_path) == []


def test_short_help_option_prints_the_same_help(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as long_form:
        run_program(["--help"], monkeypatch, tmp_path)
    long_out = capsys.readouterr().out
    with pytest.raises(SystemExit) as short_form:
        run_program(["-h"], monkeypatch, tmp_path)
    short_out = capsys.readouterr().out
    assert long_form.value.code == 0
    assert short_form.value.code == 0
    assert "--config_path" in short_out
    assert short_out == long_out


def test_unknown_option_is_a_usage_error(monkeypatch, tmp_path, capsys):
    config = tmp_path / "config.yaml"
    config.write_text("seed: 0\n", encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        run_program(["--config_path", str(config), "--no_such_option", "1"], monkeypatch, tmp_path)
    assert stopped.value.code == 2
    captured = capsys.readouterr()
    assert "--no_such_option" in captured.err
    assert "Single GPU mode" not in captured.out


def test_config_path_needs_a_value(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as stopped:
        run_program(["--config_path"], monkeypatch, tmp_path)
    assert stopped.value.code == 2
    assert "--config_path" in capsys.readouterr().err


def test_positional_argument_is_rejected(monkeypatch, tmp_path, capsys):
    config = tmp_path / "config.yaml"
    config.write_text("seed: 0\n", encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        run_program([str(config)], monkeypatch, tmp_path)
    assert stopped.value.code == 2
    assert "config.yaml" in capsys.readouterr().err


def test_missing_config_file_is_file_not_found(monkeypatch, tmp_path, capsys):
    missing = tmp_path / "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError):
        run_program(["--config_path", str(missing)], monkeypatch, tmp_path)
    assert "Single GPU mode" not in capsys.readouterr().out
    assert os.listdir(tmp_path) == []


def test_config_without_seed_stops_before_announcing_the_device(monkeypatch, tmp_path, capsys):
    config = tmp_path / "config.yaml"
    config.write_text("data_path: prompts.txt\noutput_folder: videos/out\n", encoding="utf-8")
    with pytest.raises(AttributeError) as failed:
        run_program(["--config_path", str(config)], monkeypatch, tmp_path)
    assert "seed" in str(failed.value)
    assert "Single GPU mode" not in capsys.readouterr().out
    # Nothing was generated: the output folder is only made once the models are loaded.
    assert sorted(os.listdir(tmp_path)) == ["config.yaml"]


def test_single_process_run_announces_cuda_before_it_fails_on_missing_weights(monkeypatch, tmp_path, capsys):
    # A complete configuration, run where there is no wan_models/ directory: the program
    # announces single GPU mode on the device "cuda", then fails building the pipeline,
    # and writes neither the output folder nor a video.
    (tmp_path / "prompts.txt").write_text("a red kite over a green hill\n", encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text(
        "denoising_step_list: [1000, 750, 500, 250]\n"
        "warp_denoising_step: true\n"
        "num_frame_per_block: 3\n"
        "model_kwargs:\n"
        "  local_attn_size: 12\n"
        "  timestep_shift: 5.0\n"
        "  sink_size: 3\n"
        "  no_such_model_option: 1\n"
        "data_path: prompts.txt\n"
        "output_folder: videos/out\n"
        "inference_iter: -1\n"
        "num_output_frames: 3\n"
        "use_ema: false\n"
        "seed: 0\n"
        "num_samples: 1\n"
        "save_with_index: true\n"
        "global_sink: true\n"
        "context_noise: 0\n"
        "generator_ckpt: ''\n",
        encoding="utf-8",
    )
    with pytest.raises(Exception):
        run_program(["--config_path", str(config)], monkeypatch, tmp_path)
    out = capsys.readouterr().out
    assert "Single GPU mode on device cuda\n" in out
    assert "Number of prompts" not in out
    assert sorted(os.listdir(tmp_path)) == ["config.yaml", "prompts.txt"]


# --------------------------------------------------------------------------------------------
# A complete run: models read from wan_models/ under the working directory, an EMA checkpoint,
# one prompt generated, one mp4 written.
# --------------------------------------------------------------------------------------------
import gc
import json
import shlex

import torch
from safetensors.torch import save_file

WAN_ASSETS = Path("/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/shyang/nanolize-work/weights/"
                  "wan_models/Wan2.1-T2V-1.3B")
DIM = 1536
FFN = 32


def dit_shapes():
    """State names and shapes of the published DiT format, with one transformer block."""
    shapes = {
        "patch_embedding.weight": (DIM, 16, 1, 2, 2),
        "patch_embedding.bias": (DIM,),
        "text_embedding.0.weight": (DIM, 4096),
        "text_embedding.0.bias": (DIM,),
        "text_embedding.2.weight": (DIM, DIM),
        "text_embedding.2.bias": (DIM,),
        "time_embedding.0.weight": (DIM, 256),
        "time_embedding.0.bias": (DIM,),
        "time_embedding.2.weight": (DIM, DIM),
        "time_embedding.2.bias": (DIM,),
        "time_projection.1.weight": (DIM * 6, DIM),
        "time_projection.1.bias": (DIM * 6,),
        "head.head.weight": (64, DIM),
        "head.head.bias": (64,),
        "head.modulation": (1, 2, DIM),
        "blocks.0.modulation": (1, 6, DIM),
        "blocks.0.norm3.weight": (DIM,),
        "blocks.0.norm3.bias": (DIM,),
        "blocks.0.ffn.0.weight": (FFN, DIM),
        "blocks.0.ffn.0.bias": (FFN,),
        "blocks.0.ffn.2.weight": (DIM, FFN),
        "blocks.0.ffn.2.bias": (DIM,),
    }
    for attn in ("self_attn", "cross_attn"):
        for lin in ("q", "k", "v", "o"):
            shapes[f"blocks.0.{attn}.{lin}.weight"] = (DIM, DIM)
            shapes[f"blocks.0.{attn}.{lin}.bias"] = (DIM,)
        shapes[f"blocks.0.{attn}.norm_q.weight"] = (DIM,)
        shapes[f"blocks.0.{attn}.norm_k.weight"] = (DIM,)
    return shapes


def dit_state(seed):
    gen = torch.Generator().manual_seed(seed)
    state = {}
    for name, shape in dit_shapes().items():
        if name.endswith("norm_q.weight") or name.endswith("norm_k.weight"):
            state[name] = torch.full(shape, 0.5)
        elif name.endswith("norm3.weight"):
            state[name] = torch.ones(shape)
        elif name.endswith("norm3.bias"):
            state[name] = torch.zeros(shape)
        elif name.endswith("modulation"):
            state[name] = torch.randn(shape, generator=gen)
        else:
            state[name] = torch.randn(shape, generator=gen) * 0.02
    return state


def write_run_directory(root):
    """A working directory as the program expects it: wan_models/Wan2.1-T2V-1.3B/ holds the published
    text encoder, tokenizer and VAE, and a DiT in the published format with one small block."""
    model_dir = root / "wan_models" / "Wan2.1-T2V-1.3B"
    model_dir.mkdir(parents=True)
    for name in ("models_t5_umt5-xxl-enc-bf16.pth", "Wan2.1_VAE.pth", "google"):
        (model_dir / name).symlink_to(WAN_ASSETS / name)
    (model_dir / "config.json").write_text(json.dumps({
        "_class_name": "WanModel", "_diffusers_version": "0.30.0", "dim": DIM, "eps": 1e-06,
        "ffn_dim": FFN, "freq_dim": 256, "in_dim": 16, "model_type": "t2v", "num_heads": 12,
        "num_layers": 1, "out_dim": 16, "text_len": 512,
    }), encoding="utf-8")
    save_file(dit_state(1234), str(model_dir / "diffusion_pytorch_model.safetensors"))


RUN_CONFIG = (
    "denoising_step_list: [1000, 750, 500, 250]\n"
    "warp_denoising_step: true\n"
    "num_frame_per_block: 3\n"
    "model_name: Wan2.1-T2V-1.3B\n"
    "model_kwargs:\n"
    "  local_attn_size: 12\n"
    "  timestep_shift: 5.0\n"
    "  sink_size: 3\n"
    "data_path: prompts.txt\n"
    "output_folder: videos/out\n"
    "inference_iter: 0\n"
    "num_output_frames: 3\n"
    "use_ema: true\n"
    "seed: 0\n"
    "num_samples: 1\n"
    "save_with_index: true\n"
    "global_sink: true\n"
    "context_noise: 0\n"
    "generator_ckpt: ema.pt\n"
)


def test_ema_checkpoint_run_writes_one_indexed_video_and_stops_at_inference_iter(monkeypatch, tmp_path, capsys):
    write_run_directory(tmp_path)
    # An EMA checkpoint as an FSDP training run saves it: every name carries the wrapper prefix.
    ema = {"model._fsdp_wrapped_module." + name: value for name, value in dit_state(99).items()}
    ema["_fsdp_wrapped_module.not_a_parameter"] = torch.zeros(1)
    torch.save({"generator_ema": ema}, str(tmp_path / "ema.pt"))
    (tmp_path / "prompts.txt").write_text(
        "a red kite over a green hill\na blue boat on a calm lake\n", encoding="utf-8")
    (tmp_path / "config.yaml").write_text(RUN_CONFIG, encoding="utf-8")
    try:
        run_program(["--config_path", "config.yaml"], monkeypatch, tmp_path)
    finally:
        torch.set_grad_enabled(True)
        gc.collect()
        torch.cuda.empty_cache()
    out = capsys.readouterr().out
    assert "Single GPU mode on device cuda\n" in out
    # The wrapper prefix is removed from every name: all parameters are found, and the one
    # name the generator does not have is reported without the prefix.
    assert "parameters are missing when loading checkpoint" not in out
    assert ("[Warning] 1 unexpected parameters encountered when loading checkpoint: "
            "['not_a_parameter'] ...\n") in out
    assert "Number of prompts: 2\n" in out
    # inference_iter 0: the run stops after the first prompt.
    assert "prompts ['a red kite over a green hill']\n" in out
    assert "a blue boat on a calm lake" not in out
    assert out.count("sampled_noise.device") == 1
    assert sorted(os.listdir(tmp_path / "videos" / "out")) == ["rank0-0-0_ema.mp4"]
    from torchvision.io import read_video
    frames, audio, info = read_video(
        str(tmp_path / "videos" / "out" / "rank0-0-0_ema.mp4"), pts_unit="sec", output_format="THWC")
    # 3 latent frames decode to 4 * 3 - 3 video frames of 480x832, written at 16 fps.
    assert tuple(frames.shape) == (9, 480, 832, 3)
    assert float(info["video_fps"]) == pytest.approx(16.0, abs=0.01)


def test_inference_sh_is_the_torchrun_launcher_of_the_program():
    text = (REPO / "inference.sh").read_text(encoding="utf-8")
    words = shlex.split(text.replace("\\\r\n", " ").replace("\\\n", " "), comments=True)
    assert words == [
        "torchrun",
        "--nproc_per_node=1",
        "--master_port=29500",
        "inference.py",
        "--config_path",
        "configs/longlive_inference.yaml",
    ]
