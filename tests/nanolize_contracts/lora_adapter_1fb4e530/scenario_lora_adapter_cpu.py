"""What configure_lora_for_model (utils/lora_utils.py) shows for single adapter settings, on the processor."""
import contextlib
import io
import runpy
from pathlib import Path

import peft
import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[3]


def configure(*args, **kwargs):
    return runpy.run_path(str(REPO / "utils" / "lora_utils.py"))["configure_lora_for_model"](*args, **kwargs)


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q = torch.nn.Linear(4, 4)
        self.o = torch.nn.Linear(4, 4)


class CausalWanAttentionBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention()
        self.ffn = torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.GELU(), torch.nn.Linear(6, 4))


class WanAttentionBlock(CausalWanAttentionBlock):
    pass


class Transformer(torch.nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.blocks = torch.nn.ModuleList(blocks)
        self.head = torch.nn.Linear(4, 2)


def shown(model_name, settings, blocks, **kwargs):
    """The lines printed (without the one that holds peft's own configuration text) and the adapter's weights."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        model = configure(Transformer(blocks), model_name, settings, **kwargs)
    state = peft.get_peft_model_state_dict(model)
    lines = [line for line in printed.getvalue().splitlines() if not line.startswith("peft_config ")]
    return {"printed": lines,
            "weights": sorted((key, list(value.shape), str(value.dtype)) for key, value in state.items())}


def scenario_generator_dtype_bfloat16():
    return shown("generator", OmegaConf.create({"type": "lora", "rank": 2, "alpha": 2, "dropout": 0.0,
                                                "dtype": "bfloat16", "verbose": False}), [CausalWanAttentionBlock()])


def scenario_generator_dtype_float16():
    return shown("generator", OmegaConf.create({"type": "lora", "rank": 2, "dtype": "float16"}),
                 [CausalWanAttentionBlock()])


def scenario_generator_dtype_float32_verbose():
    return shown("generator", OmegaConf.create({"type": "lora", "rank": 2, "dtype": "float32", "verbose": True}),
                 [CausalWanAttentionBlock(), CausalWanAttentionBlock()])


def scenario_generator_plain_dict_with_verbose_true():
    return shown("generator", {"rank": 2, "verbose": True}, [CausalWanAttentionBlock()])


def scenario_generator_empty_settings():
    return shown("generator", OmegaConf.create({}), [CausalWanAttentionBlock()])


def scenario_generator_alpha_zero():
    return shown("generator", OmegaConf.create({"rank": 4, "alpha": 0}), [CausalWanAttentionBlock()])


def scenario_generator_rank_one_not_main_process():
    return shown("generator", OmegaConf.create({"rank": 1, "verbose": True}), [CausalWanAttentionBlock()],
                 is_main_process=False)


def scenario_fake_score_with_blocks_of_both_kinds():
    return shown("fake_score", OmegaConf.create({"rank": 2}),
                 [CausalWanAttentionBlock(), WanAttentionBlock(), WanAttentionBlock()])


def scenario_generator_without_a_block_of_its_kind():
    return shown("generator", OmegaConf.create({"rank": 2}), [WanAttentionBlock()])


def scenario_model_name_in_upper_case():
    return shown("Generator", OmegaConf.create({"rank": 2}), [CausalWanAttentionBlock()])


def scenario_adapter_type_in_upper_case():
    return shown("generator", OmegaConf.create({"type": "LoRA", "rank": 2}), [CausalWanAttentionBlock()])
