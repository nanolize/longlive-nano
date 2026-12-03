import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False):
    for seeder in (random.seed, np.random.seed, torch.manual_seed, torch.cuda.manual_seed_all):
        seeder(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)


def merge_dict_list(dict_list):
    first = dict_list[0]
    if len(dict_list) == 1:
        return first
    merged = {}
    for key, value in first.items():
        if isinstance(value, torch.Tensor):
            join = torch.cat if value.ndim else torch.stack
            value = join([d[key] for d in dict_list], dim=0)
        merged[key] = value
    return merged
