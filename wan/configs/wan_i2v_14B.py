# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import torch

from .shared_config import wan_model_cfg

i2v_14B = wan_model_cfg(
    'Config: Wan I2V 14B', dim=5120, ffn_dim=13824, num_heads=40, num_layers=40,
    clip_model='clip_xlm_roberta_vit_h_14',
    clip_dtype=torch.float16,
    clip_checkpoint='models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth',
    clip_tokenizer='xlm-roberta-large')
