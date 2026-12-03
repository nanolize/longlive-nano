# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# To view a copy of this license, visit http://www.apache.org/licenses/LICENSE-2.0
#
# No warranties are given. The work is provided "AS IS", without warranty of any kind, express or implied.
#
# SPDX-License-Identifier: Apache-2.0
import argparse
import os
from typing import List

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from torchvision.io import write_video
from tqdm import tqdm

from pipeline.interactive_causal_inference import (
    InteractiveCausalInferencePipeline,
)
from utils.dataset import MultiTextDataset
from utils.distributed import barrier
from utils.memory import get_cuda_free_memory_gb, DynamicSwapInstaller
from utils.misc import set_seed

parser = argparse.ArgumentParser("Interactive causal inference")
parser.add_argument("--config_path", type=str, help="Path to the config file")
args = parser.parse_args()

config = OmegaConf.load(args.config_path)

# torchrun sets LOCAL_RANK: one process per GPU, each seeded differently
if "LOCAL_RANK" in os.environ:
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
            timeout=torch.distributed.constants.default_pg_timeout
        )
    set_seed(config.seed + local_rank)
    print(f"[Rank {rank}] Initialized distributed processing on device {device}")
else:
    local_rank = rank = 0
    device = torch.device("cuda")
    set_seed(config.seed)
    print(f"Single GPU mode on device {device}")
is_main = local_rank == 0

low_memory = get_cuda_free_memory_gb(device) < 40
torch.set_grad_enabled(False)

pipeline = InteractiveCausalInferencePipeline(config, device=device)

if config.generator_ckpt:
    state_dict = torch.load(config.generator_ckpt, map_location="cpu")
    generator_state = state_dict["generator_ema" if config.use_ema else "generator"]
    if config.use_ema:
        # EMA weights were saved from an FSDP-wrapped module
        generator_state = {name.replace("_fsdp_wrapped_module.", ""): value for name, value in generator_state.items()}
        missing, unexpected = pipeline.generator.load_state_dict(generator_state, strict=False)
        if is_main and missing:
            print(f"[Warning] {len(missing)} parameters missing: {missing[:8]} ...")
        if is_main and unexpected:
            print(f"[Warning] {len(unexpected)} unexpected params: {unexpected[:8]} ...")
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

print("dtype", pipeline.generator.model.dtype)
pipeline = pipeline.to(dtype=torch.bfloat16)
if low_memory:
    DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
pipeline.generator.to(device=device)
pipeline.vae.to(device=device)

# switch_frame_indices: one latent frame index, or several separated by commas
if isinstance(config.switch_frame_indices, int):
    switch_frame_indices: List[int] = [int(config.switch_frame_indices)]
else:
    switch_frame_indices: List[int] = [
        int(x) for x in str(config.switch_frame_indices).split(",") if str(x).strip()
    ]

dataset = MultiTextDataset(config.data_path)

num_segments = len(dataset[0]["prompts_list"])
assert len(switch_frame_indices) == num_segments - 1, (
    "The number of switch_frame_indices should be the number of prompt segments minus 1"
)

print("Number of segments:", num_segments)
print("Switch frame indices:", switch_frame_indices)
print(f"Number of prompt lines: {len(dataset)}")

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
    idx = batch_data["idx"].item()
    # one entry per segment, each the batch (of one) of that segment's prompts
    prompts_list: List[str] = batch_data["prompts_list"]

    sampled_noise = torch.randn(
        [config.num_samples, config.num_output_frames, 16, 60, 104], device=device, dtype=torch.bfloat16
    )

    video = pipeline.inference(
        noise=sampled_noise,
        text_prompts_list=prompts_list,
        switch_frame_indices=switch_frame_indices,
        return_latents=False,
    )
    # [B, T, C, H, W] in [0, 1] -> [B, T, H, W, C] in [0, 255]
    video = video.permute(0, 1, 3, 4, 2).cpu() * 255.0

    rank = dist.get_rank() if dist.is_initialized() else 0

    if getattr(pipeline, 'is_lora_enabled', False):
        model_type = "lora"
    elif getattr(config, 'use_ema', False):
        model_type = "ema"
    else:
        model_type = "regular"

    for seed_idx in range(config.num_samples):
        if config.save_with_index:
            file_name = f"rank{rank}-{idx}-{seed_idx}_{model_type}.mp4"
        else:
            # named after the start of the first segment's prompt
            short_name = prompts_list[0][0][:100].replace("/", "_")
            file_name = f"rank{rank}-{short_name}-{seed_idx}_{model_type}.mp4"
        write_video(os.path.join(config.output_folder, file_name), video[seed_idx].to(torch.uint8), fps=16)

    if config.inference_iter != -1 and i >= config.inference_iter:
        break

if dist.is_initialized():
    dist.destroy_process_group()
