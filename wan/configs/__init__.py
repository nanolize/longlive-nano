# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import copy
import os

from .wan_t2v_14B import t2v_14B
from .wan_t2v_1_3B import t2v_1_3B
from .wan_i2v_14B import i2v_14B

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# t2i-14B shares the t2v-14B settings
t2i_14B = copy.deepcopy(t2v_14B)
t2i_14B.__name__ = 'Config: Wan T2I 14B'

WAN_CONFIGS = {
    't2v-14B': t2v_14B,
    't2v-1.3B': t2v_1_3B,
    'i2v-14B': i2v_14B,
    't2i-14B': t2i_14B,
}

SIZE_CONFIGS = {
    '720*1280': (720, 1280),
    '1280*720': (1280, 720),
    '480*832': (480, 832),
    '832*480': (832, 480),
    '1024*1024': (1024, 1024),
}

_VIDEO_SIZES = ('720*1280', '1280*720', '480*832', '832*480')

MAX_AREA_CONFIGS = {size: SIZE_CONFIGS[size][0] * SIZE_CONFIGS[size][1] for size in _VIDEO_SIZES}

SUPPORTED_SIZES = {
    't2v-14B': _VIDEO_SIZES,
    't2v-1.3B': ('480*832', '832*480'),
    'i2v-14B': _VIDEO_SIZES,
    't2i-14B': tuple(SIZE_CONFIGS.keys()),
}
