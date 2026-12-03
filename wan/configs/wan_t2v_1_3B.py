# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
from .shared_config import wan_model_cfg

t2v_1_3B = wan_model_cfg('Config: Wan T2V 1.3B', dim=1536, ffn_dim=8960, num_heads=12, num_layers=30)
