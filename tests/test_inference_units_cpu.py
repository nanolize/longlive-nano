"""CPU characterization of the pieces the inference scripts build on."""
import json
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


# ----------------------------------------------------------------- prompt datasets

def test_text_dataset_reads_one_prompt_per_line(tmp_path):
    from utils.dataset import TextDataset
    p = tmp_path / "p.txt"
    p.write_text("first prompt  \nsecond prompt\n", encoding="utf-8")
    ds = TextDataset(prompt_path=str(p), extended_prompt_path=str(p))
    assert len(ds) == 2
    assert ds[0] == {"prompts": "first prompt", "idx": 0, "extended_prompts": "first prompt"}
    assert ds[1]["prompts"] == "second prompt"


def test_text_dataset_without_extended_prompts(tmp_path):
    from utils.dataset import TextDataset
    p = tmp_path / "p.txt"
    p.write_text("only\n", encoding="utf-8")
    item = TextDataset(prompt_path=str(p))[0]
    assert item == {"prompts": "only", "idx": 0}


def test_text_dataset_extended_length_mismatch(tmp_path):
    from utils.dataset import TextDataset
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("x\ny\n", encoding="utf-8")
    b.write_text("x\n", encoding="utf-8")
    with pytest.raises(AssertionError):
        TextDataset(prompt_path=str(a), extended_prompt_path=str(b))


def test_multi_text_dataset_segments(tmp_path):
    from utils.dataset import MultiTextDataset
    p = tmp_path / "p.jsonl"
    rows = [{"prompts": ["a cat", "a dog", "a bird"]}, {"prompts": ["x", "y", "z"]}]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    ds = MultiTextDataset(str(p), cache_dir=str(tmp_path / "hf"))
    assert len(ds) == 2
    assert ds[0] == {"idx": 0, "prompts_list": ["a cat", "a dog", "a bird"]}
    assert ds[1]["prompts_list"] == ["x", "y", "z"]


def test_multi_text_dataset_rejects_ragged_segments(tmp_path):
    from utils.dataset import MultiTextDataset
    p = tmp_path / "p.jsonl"
    p.write_text(json.dumps({"prompts": ["a", "b"]}) + "\n" + json.dumps({"prompts": ["c"]}) + "\n",
                 encoding="utf-8")
    with pytest.raises(Exception):
        MultiTextDataset(str(p), cache_dir=str(tmp_path / "hf"))


def test_example_prompt_files_parse():
    from utils.dataset import MultiTextDataset, TextDataset
    ds = MultiTextDataset(str(REPO / "example" / "interactive_example.jsonl"))
    assert len(ds) >= 1 and len(ds[0]["prompts_list"]) == 6
    t = TextDataset(prompt_path=str(REPO / "example" / "long_example.txt"))
    assert len(t) >= 1 and t[0]["prompts"]


# ----------------------------------------------------------------- flow-matching scheduler

def test_flow_match_scheduler_timesteps_shifted():
    from utils.scheduler import FlowMatchScheduler
    s = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
    s.set_timesteps(1000)
    assert s.timesteps.shape == (1000,)
    assert torch.isclose(s.timesteps[0], torch.tensor(1000.0))
    assert torch.all(s.timesteps[1:] < s.timesteps[:-1])
    sig = torch.linspace(1.0, 0.0, 1001)[:-1]
    expected = 5.0 * sig / (1 + 4.0 * sig) * 1000
    assert torch.allclose(s.timesteps, expected, atol=1e-3)


def test_flow_match_add_noise_interpolates():
    from utils.scheduler import FlowMatchScheduler
    s = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
    s.set_timesteps(1000)
    x0 = torch.full((2, 4, 3, 3), 2.0)
    eps = torch.full((2, 4, 3, 3), -1.0)
    t = s.timesteps[[0, 500]]
    xt = s.add_noise(x0, eps, t)
    sigma = s.sigmas[[0, 500]].reshape(-1, 1, 1, 1)
    assert torch.allclose(xt, (1 - sigma) * x0 + sigma * eps, atol=1e-5)


def test_flow_match_step_moves_toward_next_sigma():
    from utils.scheduler import FlowMatchScheduler
    s = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
    s.set_timesteps(10)
    sample = torch.zeros(1, 1, 2, 2)
    out = torch.ones(1, 1, 2, 2)
    t = s.timesteps[3:4]
    prev = s.step(out, t, sample)
    assert torch.allclose(prev, out * (s.sigmas[4] - s.sigmas[3]))
    last = s.step(out, s.timesteps[-1:], sample)
    assert torch.allclose(last, out * (0 - s.sigmas[-1]))


# ----------------------------------------------------------------- inference configs

@pytest.mark.parametrize("name", ["longlive_inference.yaml", "longlive_interactive_inference.yaml",
                                  "longlive_inference_infinity.yaml"])
def test_inference_configs_load(name):
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(REPO / "configs" / name)
    assert cfg.model_name == "Wan2.1-T2V-1.3B"
    assert list(cfg.denoising_step_list) == [1000, 750, 500, 250]
    assert cfg.num_frame_per_block == 3
    assert cfg.num_output_frames % cfg.num_frame_per_block == 0
    assert cfg.adapter.type == "lora" and cfg.adapter.rank == 256
    if "infinity" in name:
        assert cfg.model_kwargs.use_infinite_attention is True
