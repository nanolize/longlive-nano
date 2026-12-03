# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: Apache-2.0
import argparse
import os

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from torchvision.io import write_video
from tqdm import tqdm

from pipeline import (
    CausalInferencePipeline,
)
from utils.dataset import TextDataset
from utils.memory import get_cuda_free_memory_gb, DynamicSwapInstaller
from utils.misc import set_seed

parser = argparse.ArgumentParser()
parser.add_argument("--config_path", type=str, help="Path to the config file")
args = parser.parse_args()

config = OmegaConf.load(args.config_path)

# torchrun sets LOCAL_RANK: one process per GPU, each seeded differently
config.distributed = "LOCAL_RANK" in os.environ
if config.distributed:
    os.environ["NCCL_CROSS_NIC"] = "1"
    os.environ.setdefault("NCCL_DEBUG", "INFO")
    os.environ.setdefault("NCCL_TIMEOUT", "1800")

    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", str(local_rank)))

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if not dist.is_initialized():
        dist.init_process_group(
            backend="nccl",
            rank=rank,
            world_size=world_size,
            timeout=torch.distributed.constants.default_pg_timeout,
        )
    set_seed(config.seed + local_rank)
    if rank == 0:
        print(f"[Rank {rank}] Initialized distributed processing on device {device}")
else:
    local_rank = rank = 0
    device = torch.device("cuda")
    set_seed(config.seed)
    print(f"Single GPU mode on device {device}")
is_main = local_rank == 0

print(f'Free VRAM {get_cuda_free_memory_gb(device)} GB')
low_memory = get_cuda_free_memory_gb(device) < 40
# overridden: the text encoder is always swapped in on demand, whatever the free memory
low_memory = True

torch.set_grad_enabled(False)

pipeline = CausalInferencePipeline(config, device=device)

if config.generator_ckpt:
    state_dict = torch.load(config.generator_ckpt, map_location="cpu")
    if "generator" in state_dict or "generator_ema" in state_dict:
        generator_state = state_dict["generator_ema" if config.use_ema else "generator"]
    elif "model" in state_dict:
        generator_state = state_dict["model"]
    else:
        raise ValueError(f"Generator state dict not found in {config.generator_ckpt}")
    if config.use_ema:
        # EMA weights were saved from an FSDP-wrapped module
        generator_state = {name.replace("_fsdp_wrapped_module.", ""): value for name, value in generator_state.items()}
        missing, unexpected = pipeline.generator.load_state_dict(generator_state, strict=False)
        if is_main and len(missing) > 0:
            print(f"[Warning] {len(missing)} parameters are missing when loading checkpoint: {missing[:8]} ...")
        if is_main and len(unexpected) > 0:
            print(f"[Warning] {len(unexpected)} unexpected parameters encountered when loading checkpoint: {unexpected[:8]} ...")
    else:
        pipeline.generator.load_state_dict(generator_state)

# imported here because importing peft is slow and warns: failures above must not pay for it
from utils.lora_utils import configure_lora_for_model
import peft

pipeline.is_lora_enabled = False
if getattr(config, "adapter", None) and configure_lora_for_model is not None:
    if is_main:
        print(f"LoRA enabled with config: {config.adapter}")
        print("Applying LoRA to generator (inference)...")
    # the adapters wrap the transformer after its base weights are loaded
    pipeline.generator.model = configure_lora_for_model(
        pipeline.generator.model,
        model_name="generator",
        lora_config=config.adapter,
        is_main_process=is_main,
    )

    lora_ckpt_path = getattr(config, "lora_ckpt", None)
    if lora_ckpt_path:
        if is_main:
            print(f"Loading LoRA checkpoint from {lora_ckpt_path}")
        lora_state = torch.load(lora_ckpt_path, map_location="cpu")
        # either the LoRA state dict itself or a checkpoint holding it under `generator_lora`
        if isinstance(lora_state, dict) and "generator_lora" in lora_state:
            lora_state = lora_state["generator_lora"]
        peft.set_peft_model_state_dict(pipeline.generator.model, lora_state)
        if is_main:
            print("LoRA weights loaded for generator")
    elif is_main:
        print("No LoRA checkpoint specified; using base weights with LoRA adapters initialized")

    pipeline.is_lora_enabled = True

pipeline = pipeline.to(dtype=torch.bfloat16)
if low_memory:
    DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
pipeline.generator.to(device=device)
pipeline.vae.to(device=device)

dataset = TextDataset(prompt_path=config.data_path, extended_prompt_path=config.data_path)
num_prompts = len(dataset)
print(f"Number of prompts: {num_prompts}")

if dist.is_initialized():
    sampler = DistributedSampler(dataset, shuffle=False, drop_last=True)
else:
    sampler = SequentialSampler(dataset)
dataloader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=0, drop_last=False)

if is_main:
    os.makedirs(config.output_folder, exist_ok=True)

if dist.is_initialized():
    dist.barrier()

for i, batch_data in tqdm(enumerate(dataloader), disable=not is_main):
    idx = batch_data['idx'].item()
    batch = batch_data[0] if isinstance(batch_data, list) else batch_data

    prompt = batch['prompts'][0]
    extended_prompt = batch['extended_prompts'][0] if 'extended_prompts' in batch else None
    prompts = [prompt if extended_prompt is None else extended_prompt] * config.num_samples

    sampled_noise = torch.randn(
        [config.num_samples, config.num_output_frames, 16, 60, 104], device=device, dtype=torch.bfloat16
    )
    print("sampled_noise.device", sampled_noise.device)
    print("prompts", prompts)

    video, latents = pipeline.inference(
        noise=sampled_noise,
        text_prompts=prompts,
        return_latents=True,
        low_memory=low_memory,
        profile=False,
    )
    # [B, T, C, H, W] in [0, 1] -> [B, T, H, W, C] in [0, 255]
    video = 255.0 * video.permute(0, 1, 3, 4, 2).cpu()

    pipeline.vae.model.clear_cache()

    rank = dist.get_rank() if dist.is_initialized() else 0

    # the distributed sampler may pad with indices past the end
    if idx < num_prompts:
        if getattr(pipeline, 'is_lora_enabled', False):
            model_type = "lora"
        elif getattr(config, 'use_ema', False):
            model_type = "ema"
        else:
            model_type = "regular"

        for seed_idx in range(config.num_samples):
            if config.save_with_index:
                file_name = f'rank{rank}-{idx}-{seed_idx}_{model_type}.mp4'
            else:
                file_name = f'rank{rank}-{prompt[:100]}-{seed_idx}.mp4'
            write_video(os.path.join(config.output_folder, file_name), video[seed_idx], fps=16)

    if config.inference_iter != -1 and i >= config.inference_iter:
        break

if dist.is_initialized():
    dist.destroy_process_group()
