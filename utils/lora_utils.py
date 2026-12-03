# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# To view a copy of this license, visit http://www.apache.org/licenses/LICENSE-2.0
#
# No warranties are given. The work is provided "AS IS", without warranty of any kind, express or implied.
#
# SPDX-License-Identifier: Apache-2.0
import peft
import torch
from peft import get_peft_model_state_dict
from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, StateDictType

_BLOCK_CLASS = {'generator': 'CausalWanAttentionBlock', 'fake_score': 'WanAttentionBlock'}


def configure_lora_for_model(transformer, model_name, lora_config, is_main_process=True):
    if model_name not in _BLOCK_CLASS:
        raise ValueError(f"Invalid model name: {model_name}")
    targets = sorted({
        f"{block_name}.{name}" if name else block_name
        for block_name, block in transformer.named_modules()
        if type(block).__name__ == _BLOCK_CLASS[model_name]
        for name, layer in block.named_modules()
        if isinstance(layer, torch.nn.Linear)
    })
    if is_main_process:
        print(f"LoRA target modules for {model_name}: {len(targets)} Linear layers")
        if getattr(lora_config, 'verbose', False):
            for name in targets:
                print(f"  - {name}")

    adapter_type = lora_config.get('type', 'lora')
    if adapter_type != 'lora':
        raise NotImplementedError(f'Adapter type {adapter_type} is not implemented')
    rank = lora_config.get('rank', 16)
    peft_config = peft.LoraConfig(
        r=rank,
        lora_alpha=lora_config.get('alpha', None) or rank,
        lora_dropout=lora_config.get('dropout', 0.0),
        target_modules=targets,
    )
    lora_model = peft.get_peft_model(transformer, peft_config)
    if is_main_process:
        print('peft_config', peft_config)
        lora_model.print_trainable_parameters()
    return lora_model


def gather_lora_state_dict(lora_model):
    config = FullStateDictConfig(rank0_only=True, offload_to_cpu=True)
    with FSDP.state_dict_type(lora_model, StateDictType.FULL_STATE_DICT, config):
        full_state = lora_model.state_dict()
    return get_peft_model_state_dict(lora_model, state_dict=full_state)


def load_lora_checkpoint(lora_model, lora_state_dict, model_name, is_main_process=True):
    if is_main_process:
        print(f"Loading LoRA {model_name} weights: {len(lora_state_dict)} keys in checkpoint")
    peft.set_peft_model_state_dict(lora_model, lora_state_dict)
    if is_main_process:
        print(f"LoRA {model_name} weights loaded successfully")
