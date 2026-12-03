"""configure_lora_for_model (utils/lora_utils.py) against the published lora.pt, on the processor.

The contract names the file utils/lora_utils.py and its function configure_lora_for_model, so the
file is loaded the way a user runs a Python file (runpy.run_path) and the function is called with
a transformer the caller hands in: blocks of the generator's kind (CausalWanAttentionBlock) or of
the critic's kind (WanAttentionBlock) next to linear layers that lie outside every block.
"""
import runpy
from pathlib import Path

import peft
import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[3]
LORA_PT = Path("/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/shyang/nanolize-work/weights/"
               "longlive_models/models/lora.pt")
LAYERS = ["cross_attn.k", "cross_attn.o", "cross_attn.q", "cross_attn.v", "ffn.0", "ffn.2",
          "self_attn.k", "self_attn.o", "self_attn.q", "self_attn.v"]


def configure(*args, **kwargs):
    return runpy.run_path(str(REPO / "utils" / "lora_utils.py"))["configure_lora_for_model"](*args, **kwargs)


class Attention(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q = torch.nn.Linear(dim, dim)
        self.k = torch.nn.Linear(dim, dim)
        self.v = torch.nn.Linear(dim, dim)
        self.o = torch.nn.Linear(dim, dim)
        self.norm_q = torch.nn.LayerNorm(dim)


class CausalWanAttentionBlock(torch.nn.Module):
    def __init__(self, dim=4, ffn_dim=6):
        super().__init__()
        self.norm1 = torch.nn.LayerNorm(dim)
        self.self_attn = Attention(dim)
        self.cross_attn = Attention(dim)
        self.ffn = torch.nn.Sequential(torch.nn.Linear(dim, ffn_dim), torch.nn.GELU(), torch.nn.Linear(ffn_dim, dim))


class WanAttentionBlock(CausalWanAttentionBlock):
    pass


class Transformer(torch.nn.Module):
    def __init__(self, blocks, dim=4):
        super().__init__()
        self.text_embedding = torch.nn.Sequential(torch.nn.Linear(3, dim), torch.nn.GELU(), torch.nn.Linear(dim, dim))
        self.blocks = torch.nn.ModuleList(blocks)
        self.head = torch.nn.Linear(dim, 2)


def test_adapter_keys_match_the_published_lora_checkpoint():
    published = torch.load(str(LORA_PT), map_location="cpu", mmap=True, weights_only=True)["generator_lora"]
    net = Transformer([CausalWanAttentionBlock() for _ in range(30)])
    model = configure(net, "generator", OmegaConf.create({"type": "lora", "rank": 2, "alpha": 2}),
                      is_main_process=False)
    assert sorted(peft.get_peft_model_state_dict(model)) == sorted(published)
    assert len(published) == 600


def test_published_lora_weights_load_into_a_block_of_the_published_size():
    published = torch.load(str(LORA_PT), map_location="cpu", mmap=True, weights_only=True)["generator_lora"]
    first = {key: value for key, value in published.items() if key.startswith("base_model.model.blocks.0.")}
    assert len(first) == 20
    net = Transformer([CausalWanAttentionBlock(dim=1536, ffn_dim=8960)], dim=1536)
    config = OmegaConf.create({"type": "lora", "rank": 256, "alpha": 256, "dropout": 0.0, "dtype": "bfloat16",
                               "verbose": False})
    model = configure(net, "generator", config, is_main_process=False)
    result = peft.set_peft_model_state_dict(model, first)
    assert list(result.unexpected_keys) == []
    loaded = peft.get_peft_model_state_dict(model)
    assert sorted(loaded) == sorted(first)
    for key in sorted(first):
        assert loaded[key].shape == first[key].shape, key
        assert torch.equal(loaded[key].float(), first[key].float()), key
