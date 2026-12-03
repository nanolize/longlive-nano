"""The adapter block of an inference configuration, seen through the program inference.py.

The program is run in-process with runpy, as ``python inference.py --config_path config.yaml``
would run it, from a working directory that holds wan_models/Wan2.1-T2V-1.3B/ (the published text
encoder, tokenizer and VAE, and a DiT in the published format with two small transformer blocks),
a configuration with an adapter block (type, rank, alpha, dropout, dtype, verbose) and a LoRA
checkpoint for that generator.  The configuration names a prompts file that does not exist, so the
program stops after the adapter is configured and its checkpoint is loaded, before anything is
generated.  Building the models takes most of the time a file may take, so the program is run
once and the tests read what that run printed.
"""
import contextlib
import gc
import io
import json
import sys
import runpy
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[3]
PROGRAM = str(REPO / "inference.py")
WAN_ASSETS = Path("/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/shyang/nanolize-work/weights/"
                  "wan_models/Wan2.1-T2V-1.3B")
DIM = 1536
FFN = 32
BLOCKS = 2
RANK = 2
LAYERS = ["cross_attn.k", "cross_attn.o", "cross_attn.q", "cross_attn.v", "ffn.0", "ffn.2",
          "self_attn.k", "self_attn.o", "self_attn.q", "self_attn.v"]
COUNT_LINE = "LoRA target modules for generator: 20 Linear layers"

CONFIG = (
    "denoising_step_list: [1000, 750, 500, 250]\n"
    "warp_denoising_step: true\n"
    "num_frame_per_block: 3\n"
    "model_name: Wan2.1-T2V-1.3B\n"
    "model_kwargs:\n"
    "  local_attn_size: 12\n"
    "  timestep_shift: 5.0\n"
    "  sink_size: 3\n"
    "data_path: no_such_prompts.txt\n"
    "output_folder: videos/out\n"
    "inference_iter: 0\n"
    "num_output_frames: 3\n"
    "use_ema: false\n"
    "seed: 0\n"
    "num_samples: 1\n"
    "save_with_index: true\n"
    "global_sink: true\n"
    "context_noise: 0\n"
    "generator_ckpt: ''\n"
    "lora_ckpt: lora.pt\n"
    "adapter:\n"
    "  type: lora\n"
    "  rank: 2\n"
    "  alpha: 4\n"
    "  dropout: 0.0\n"
    "  dtype: bfloat16\n"
    "  verbose: true\n"
)

RUN = {}


def dit_shapes():
    """State names and shapes of the published DiT format, with BLOCKS transformer blocks."""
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
    }
    for index in range(BLOCKS):
        block = "blocks.%d." % index
        shapes[block + "modulation"] = (1, 6, DIM)
        shapes[block + "norm3.weight"] = (DIM,)
        shapes[block + "norm3.bias"] = (DIM,)
        shapes[block + "ffn.0.weight"] = (FFN, DIM)
        shapes[block + "ffn.0.bias"] = (FFN,)
        shapes[block + "ffn.2.weight"] = (DIM, FFN)
        shapes[block + "ffn.2.bias"] = (DIM,)
        for attn in ("self_attn", "cross_attn"):
            for lin in ("q", "k", "v", "o"):
                shapes[block + "%s.%s.weight" % (attn, lin)] = (DIM, DIM)
                shapes[block + "%s.%s.bias" % (attn, lin)] = (DIM,)
            shapes[block + "%s.norm_q.weight" % attn] = (DIM,)
            shapes[block + "%s.norm_k.weight" % attn] = (DIM,)
    return shapes


def dit_state():
    gen = torch.Generator().manual_seed(1234)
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


def lora_state():
    """A LoRA checkpoint of rank RANK for every linear layer of the generator's blocks, and no other."""
    gen = torch.Generator().manual_seed(7)
    state = {}
    for index in range(BLOCKS):
        for layer in LAYERS:
            fan_in = FFN if layer == "ffn.2" else DIM
            fan_out = FFN if layer == "ffn.0" else DIM
            key = "base_model.model.blocks.%d.%s.lora_" % (index, layer)
            state[key + "A.weight"] = torch.randn((RANK, fan_in), generator=gen) * 0.01
            state[key + "B.weight"] = torch.randn((fan_out, RANK), generator=gen) * 0.01
    return state


def write_run_directory(root):
    """A working directory as the program expects it, and the number of weights of the DiT in it."""
    model_dir = root / "wan_models" / "Wan2.1-T2V-1.3B"
    model_dir.mkdir(parents=True)
    for name in ("models_t5_umt5-xxl-enc-bf16.pth", "Wan2.1_VAE.pth", "google"):
        (model_dir / name).symlink_to(WAN_ASSETS / name)
    (model_dir / "config.json").write_text(json.dumps({
        "_class_name": "WanModel", "_diffusers_version": "0.30.0", "dim": DIM, "eps": 1e-06,
        "ffn_dim": FFN, "freq_dim": 256, "in_dim": 16, "model_type": "t2v", "num_heads": 12,
        "num_layers": BLOCKS, "out_dim": 16, "text_len": 512,
    }), encoding="utf-8")
    state = dit_state()
    save_file(state, str(model_dir / "diffusion_pytorch_model.safetensors"))
    torch.save({"generator_lora": lora_state()}, str(root / "lora.pt"))
    (root / "config.yaml").write_text(CONFIG, encoding="utf-8")
    return sum(value.numel() for value in state.values())


def adapter_run(root, monkeypatch):
    """What inference.py printed for CONFIG, as lines, and the size of the DiT it was given.

    The program is run by the first test that asks, single-process (no LOCAL_RANK), in the fresh
    directory root; a later test gets the same lines, or fails as the run did.
    """
    if not RUN:
        RUN["weights"] = write_run_directory(root)
        for name in ("LOCAL_RANK", "RANK", "WORLD_SIZE"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.syspath_prepend(str(REPO))
        monkeypatch.chdir(root)
        printed = io.StringIO()
        saved = sys.argv
        sys.argv = ["inference.py", "--config_path", "config.yaml"]
        try:
            with contextlib.redirect_stdout(printed):
                runpy.run_path(PROGRAM, run_name="__main__")
        except FileNotFoundError:
            # the prompts file: the program got as far as reading it
            RUN["lines"] = printed.getvalue().splitlines()
        except Exception as error:
            RUN["failure"] = "inference.py stopped with %s: %s" % (type(error).__name__, error)
        else:
            RUN["failure"] = "inference.py did not stop at the missing prompts file"
        finally:
            sys.argv = saved
            torch.set_grad_enabled(True)
            gc.collect()
            torch.cuda.empty_cache()
    if "failure" in RUN:
        pytest.fail(RUN["failure"])
    return RUN["lines"], RUN["weights"]


def test_generator_wraps_every_linear_layer_of_its_blocks_and_no_other(monkeypatch, tmp_path):
    lines, weights = adapter_run(tmp_path, monkeypatch)
    assert lines.count(COUNT_LINE) == 1
    start = lines.index(COUNT_LINE)
    # verbose: the 20 layers are listed between the count and peft's configuration
    config_line = lines[start + 21]
    assert config_line.startswith("peft_config LoraConfig(")
    assert " r=2," in config_line
    assert " lora_alpha=4," in config_line
    # 8 layers 1536 -> 1536 and two between 1536 and 32 in each block, each with rank * (in + out) weights
    trainable = BLOCKS * (8 * RANK * (DIM + DIM) + 2 * RANK * (DIM + FFN))
    assert trainable == 110848
    assert lines[start + 22].startswith(
        "trainable params: 110,848 || all params: {:,d} || trainable%: ".format(weights + trainable))
    # the checkpoint holds lora_A and lora_B of rank 2 for exactly these layers, and is loaded
    after = lines[start + 23:]
    assert "Loading LoRA checkpoint from lora.pt" in after
    assert "LoRA weights loaded for generator" in after
    assert after.index("Loading LoRA checkpoint from lora.pt") < after.index("LoRA weights loaded for generator")
    assert "No LoRA checkpoint specified; using base weights with LoRA adapters initialized" not in lines


def test_verbose_lists_the_target_layers_sorted(monkeypatch, tmp_path):
    lines, weights = adapter_run(tmp_path, monkeypatch)
    start = lines.index(COUNT_LINE)
    assert lines[start + 1:start + 21] == ["  - blocks.%d.%s" % (index, layer)
                                           for index in range(BLOCKS) for layer in LAYERS]
    assert lines[start + 21].startswith("peft_config LoraConfig(")
    assert lines[start + 22].startswith("trainable params: ")
