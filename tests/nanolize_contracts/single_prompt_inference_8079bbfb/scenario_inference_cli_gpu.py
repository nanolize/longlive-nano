"""inference.py run with command lines and configurations that end before any model is built."""
import os
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PROGRAM = str(REPO / "inference.py")
RANK_VARIABLES = ("LOCAL_RANK", "RANK", "WORLD_SIZE")


def run_program(arguments, cwd=None):
    """Run inference.py single-process with the given arguments, then restore the process."""
    saved_argv = sys.argv
    saved_cwd = os.getcwd()
    saved_env = {name: os.environ.pop(name) for name in RANK_VARIABLES if name in os.environ}
    sys.path.insert(0, str(REPO))
    sys.argv = ["inference.py"] + list(arguments)
    if cwd is not None:
        os.chdir(cwd)
    try:
        runpy.run_path(PROGRAM, run_name="__main__")
    finally:
        os.chdir(saved_cwd)
        sys.argv = saved_argv
        sys.path.remove(str(REPO))
        os.environ.update(saved_env)


def scenario_no_arguments():
    run_program([])


def scenario_help_option():
    run_program(["--help"])


def scenario_unknown_option():
    run_program(["--config_path", "config.yaml", "--no_such_option"])


def scenario_config_path_without_value():
    run_program(["--config_path"])


def scenario_positional_argument_only():
    run_program(["config.yaml"])


def scenario_missing_config_file(tmp_path):
    try:
        run_program(["--config_path", "missing.yaml"], cwd=tmp_path)
    except FileNotFoundError as error:
        return ["FileNotFoundError", error.errno, sorted(os.listdir(tmp_path))]
    return "no error"


def scenario_abbreviated_option_with_missing_config_file(tmp_path):
    try:
        run_program(["--config", "missing.yaml"], cwd=tmp_path)
    except FileNotFoundError as error:
        return ["FileNotFoundError", error.errno, sorted(os.listdir(tmp_path))]
    return "no error"


def scenario_empty_config_file(tmp_path):
    (tmp_path / "config.yaml").write_text("", encoding="utf-8")
    run_program(["--config_path", "config.yaml"], cwd=tmp_path)


def scenario_config_without_seed(tmp_path):
    (tmp_path / "config.yaml").write_text(
        "data_path: prompts.txt\noutput_folder: videos/out\nnum_samples: 1\n", encoding="utf-8")
    run_program(["--config_path", "config.yaml"], cwd=tmp_path)


# A run that loads its models and an EMA checkpoint, with a prompt file that holds no prompt.
import contextlib
import gc
import io
import json
import warnings

import torch
from safetensors.torch import save_file

WAN_ASSETS = Path("/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/shyang/nanolize-work/weights/"
                  "wan_models/Wan2.1-T2V-1.3B")
DIM = 1536
FFN = 32


def dit_state():
    """A DiT state in the published format (names and shapes), with one small transformer block."""
    shapes = {
        "patch_embedding.weight": (DIM, 16, 1, 2, 2), "patch_embedding.bias": (DIM,),
        "text_embedding.0.weight": (DIM, 4096), "text_embedding.0.bias": (DIM,),
        "text_embedding.2.weight": (DIM, DIM), "text_embedding.2.bias": (DIM,),
        "time_embedding.0.weight": (DIM, 256), "time_embedding.0.bias": (DIM,),
        "time_embedding.2.weight": (DIM, DIM), "time_embedding.2.bias": (DIM,),
        "time_projection.1.weight": (DIM * 6, DIM), "time_projection.1.bias": (DIM * 6,),
        "head.head.weight": (64, DIM), "head.head.bias": (64,), "head.modulation": (1, 2, DIM),
        "blocks.0.modulation": (1, 6, DIM),
        "blocks.0.norm3.weight": (DIM,), "blocks.0.norm3.bias": (DIM,),
        "blocks.0.ffn.0.weight": (FFN, DIM), "blocks.0.ffn.0.bias": (FFN,),
        "blocks.0.ffn.2.weight": (DIM, FFN), "blocks.0.ffn.2.bias": (DIM,),
    }
    for attn in ("self_attn", "cross_attn"):
        for lin in ("q", "k", "v", "o"):
            shapes[f"blocks.0.{attn}.{lin}.weight"] = (DIM, DIM)
            shapes[f"blocks.0.{attn}.{lin}.bias"] = (DIM,)
        shapes[f"blocks.0.{attn}.norm_q.weight"] = (DIM,)
        shapes[f"blocks.0.{attn}.norm_k.weight"] = (DIM,)
    gen = torch.Generator().manual_seed(1234)
    state = {}
    for name, shape in shapes.items():
        if name.endswith("norm_q.weight") or name.endswith("norm_k.weight"):
            state[name] = torch.full(shape, 0.5)
        elif name.endswith("norm3.weight"):
            state[name] = torch.ones(shape)
        elif name.endswith("norm3.bias"):
            state[name] = torch.zeros(shape)
        else:
            state[name] = torch.randn(shape, generator=gen) * 0.02
    return state


def scenario_ema_checkpoint_under_model_key_with_empty_prompt_file(tmp_path):
    model_dir = tmp_path / "wan_models" / "Wan2.1-T2V-1.3B"
    model_dir.mkdir(parents=True)
    for name in ("models_t5_umt5-xxl-enc-bf16.pth", "Wan2.1_VAE.pth", "google"):
        (model_dir / name).symlink_to(WAN_ASSETS / name)
    (model_dir / "config.json").write_text(json.dumps({
        "_class_name": "WanModel", "_diffusers_version": "0.30.0", "dim": DIM, "eps": 1e-06,
        "ffn_dim": FFN, "freq_dim": 256, "in_dim": 16, "model_type": "t2v", "num_heads": 12,
        "num_layers": 1, "out_dim": 16, "text_len": 512,
    }), encoding="utf-8")
    state = dit_state()
    save_file(state, str(model_dir / "diffusion_pytorch_model.safetensors"))
    ema = {"model._fsdp_wrapped_module." + name: value for name, value in state.items()}
    ema["module._fsdp_wrapped_module.extra"] = torch.zeros(1)
    torch.save({"model": ema}, str(tmp_path / "ema.pt"))
    (tmp_path / "prompts.txt").write_text("", encoding="utf-8")
    (tmp_path / "config.yaml").write_text(
        "denoising_step_list: [1000, 750, 500, 250]\n"
        "warp_denoising_step: true\n"
        "num_frame_per_block: 3\n"
        "model_kwargs:\n"
        "  local_attn_size: 12\n"
        "  timestep_shift: 5.0\n"
        "  sink_size: 3\n"
        "data_path: prompts.txt\n"
        "output_folder: videos/out\n"
        "inference_iter: -1\n"
        "num_output_frames: 3\n"
        "use_ema: true\n"
        "seed: 0\n"
        "num_samples: 1\n"
        "save_with_index: true\n"
        "global_sink: true\n"
        "context_noise: 0\n"
        "generator_ckpt: ema.pt\n",
        encoding="utf-8")
    printed = io.StringIO()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(io.StringIO()):
                run_program(["--config_path", "config.yaml"], cwd=tmp_path)
    finally:
        torch.set_grad_enabled(True)
        gc.collect()
        torch.cuda.empty_cache()
    kept = ("Single GPU mode", "[Warning]", "Number of prompts")
    lines = [line for line in printed.getvalue().splitlines() if line.startswith(kept)]
    return [lines, sorted(os.listdir(tmp_path / "videos" / "out"))]
