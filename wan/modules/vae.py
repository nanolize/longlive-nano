# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import logging

import torch
import torch.cuda.amp as amp
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    'WanVAE',
]

CACHE_T = 2

# per-channel statistics of the 16-channel latent space
LATENT_MEAN = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921
]
LATENT_STD = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160
]


class CausalConv3d(nn.Conv3d):
    # Pads time only on the past side; cache_x supplies real past frames instead of zeros.

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pad_t, pad_h, pad_w = self.padding
        self._padding = (pad_w, pad_w, pad_h, pad_h, 2 * pad_t, 0)
        self.padding = (0, 0, 0)

    def forward(self, x, cache_x=None):
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        return super().forward(F.pad(x, padding))


class RMS_norm(nn.Module):

    def __init__(self, dim, channel_first=True, images=True, bias=False):
        super().__init__()
        shape = (dim, *((1, 1) if images else (1, 1, 1))) if channel_first else (dim,)
        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.

    def forward(self, x):
        return F.normalize(x, dim=(1 if self.channel_first else -1)) * self.scale * self.gamma + self.bias


class Upsample(nn.Upsample):

    def forward(self, x):
        # nearest interpolation lacks bfloat16 support
        return super().forward(x.float()).type_as(x)


def _cached_conv(conv, x, feat_cache, feat_idx):
    # Streaming call of a causal conv. feat_cache[feat_idx[0]] holds the last CACHE_T input
    # frames this conv saw in the previous chunk; it is replaced and feat_idx[0] advanced.
    if feat_cache is None:
        return conv(x)
    idx = feat_idx[0]
    tail = x[:, :, -CACHE_T:].clone()
    if tail.shape[2] < 2 and feat_cache[idx] is not None:
        tail = torch.cat([feat_cache[idx][:, :, -1:].to(tail.device), tail], dim=2)
    x = conv(x, feat_cache[idx])
    feat_cache[idx] = tail
    feat_idx[0] += 1
    return x


def _run_layers(layers, x, feat_cache, feat_idx):
    for layer in layers:
        if feat_cache is None:
            x = layer(x)
        elif isinstance(layer, CausalConv3d):
            x = _cached_conv(layer, x, feat_cache, feat_idx)
        elif isinstance(layer, (ResidualBlock, Resample)):
            x = layer(x, feat_cache, feat_idx)
        else:
            x = layer(x)
    return x


def _per_frame(module, x):
    # applies a 2D module to every frame of [B, C, T, H, W]
    b, t = x.shape[0], x.shape[2]
    x = module(x.transpose(1, 2).flatten(0, 1))
    return x.unflatten(0, (b, t)).transpose(1, 2)


class Resample(nn.Module):

    def __init__(self, dim, mode):
        assert mode in ('none', 'upsample2d', 'upsample3d', 'downsample2d',
                        'downsample3d')
        super().__init__()
        self.dim = dim
        self.mode = mode

        if mode.startswith('upsample'):
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2., 2.), mode='nearest'),
                nn.Conv2d(dim, dim // 2, 3, padding=1))
            if mode == 'upsample3d':
                self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode.startswith('downsample'):
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=(2, 2)))
            if mode == 'downsample3d':
                self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.resample = nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        b, c, t, h, w = x.size()
        if self.mode == 'upsample3d' and feat_cache is not None:
            idx = feat_idx[0]
            previous = feat_cache[idx]
            if previous is None:
                # the first chunk is not upsampled in time; 'Rep' marks that it has been seen
                feat_cache[idx] = 'Rep'
            else:
                first_after_rep = isinstance(previous, str)
                tail = x[:, :, -CACHE_T:].clone()
                if tail.shape[2] < 2:
                    before = torch.zeros_like(tail) if first_after_rep else previous[:, :, -1:].to(tail.device)
                    tail = torch.cat([before, tail], dim=2)
                x = self.time_conv(x) if first_after_rep else self.time_conv(x, previous)
                feat_cache[idx] = tail
                # the conv doubles the channels: interleave the two halves as consecutive frames
                x = x.reshape(b, 2, c, t, h, w)
                x = torch.stack((x[:, 0], x[:, 1]), 3).reshape(b, c, t * 2, h, w)
            feat_idx[0] += 1

        x = _per_frame(self.resample, x)

        if self.mode == 'downsample3d' and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x.clone()
            else:
                last = x[:, :, -1:].clone()
                x = self.time_conv(torch.cat([feat_cache[idx][:, :, -1:], x], 2))
                feat_cache[idx] = last
            feat_idx[0] += 1
        return x

    def init_weight(self, conv):
        weight = conv.weight
        nn.init.zeros_(weight)
        c1, c2 = weight.shape[:2]
        weight.data[:, :, 1, 0, 0] = torch.eye(c1, c2)
        nn.init.zeros_(conv.bias.data)

    def init_weight2(self, conv):
        weight = conv.weight.data
        nn.init.zeros_(weight)
        c1, c2 = weight.shape[:2]
        identity = torch.eye(c1 // 2, c2)
        weight[:c1 // 2, :, -1, 0, 0] = identity
        weight[c1 // 2:, :, -1, 0, 0] = identity
        nn.init.zeros_(conv.bias.data)


class ResidualBlock(nn.Module):

    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        self.residual = nn.Sequential(
            RMS_norm(in_dim, images=False), nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMS_norm(out_dim, images=False), nn.SiLU(), nn.Dropout(dropout),
            CausalConv3d(out_dim, out_dim, 3, padding=1))
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        return _run_layers(self.residual, x, feat_cache, feat_idx) + self.shortcut(x)


class AttentionBlock(nn.Module):
    # single-head self-attention over the pixels of each frame

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.norm = RMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)
        nn.init.zeros_(self.proj.weight)

    def _attend(self, x):
        n, c, h, w = x.shape
        q, k, v = self.to_qkv(self.norm(x)).reshape(n, 1, c * 3, -1).permute(0, 1, 3, 2).contiguous().chunk(3, dim=-1)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.squeeze(1).permute(0, 2, 1).reshape(n, c, h, w))

    def forward(self, x):
        return _per_frame(self._attend, x) + x


def _middle(dim, dropout):
    return nn.Sequential(ResidualBlock(dim, dim, dropout), AttentionBlock(dim), ResidualBlock(dim, dim, dropout))


def _output_head(dim, out_dim):
    return nn.Sequential(RMS_norm(dim, images=False), nn.SiLU(), CausalConv3d(dim, out_dim, 3, padding=1))


class Encoder3d(nn.Module):

    def __init__(self,
                 dim=128,
                 z_dim=4,
                 dim_mult=[1, 2, 4, 4],
                 num_res_blocks=2,
                 attn_scales=[],
                 temperal_downsample=[True, True, False],
                 dropout=0.0):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample

        dims = [dim * u for u in [1] + dim_mult]
        scale = 1.0
        self.conv1 = CausalConv3d(3, dims[0], 3, padding=1)

        stages = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            for _ in range(num_res_blocks):
                stages.append(ResidualBlock(in_dim, out_dim, dropout))
                if scale in attn_scales:
                    stages.append(AttentionBlock(out_dim))
                in_dim = out_dim
            if i != len(dim_mult) - 1:
                stages.append(Resample(out_dim, mode='downsample3d' if temperal_downsample[i] else 'downsample2d'))
                scale /= 2.0
        self.downsamples = nn.Sequential(*stages)
        self.middle = _middle(out_dim, dropout)
        self.head = _output_head(out_dim, z_dim)

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        x = _cached_conv(self.conv1, x, feat_cache, feat_idx)
        for layers in (self.downsamples, self.middle, self.head):
            x = _run_layers(layers, x, feat_cache, feat_idx)
        return x


class Decoder3d(nn.Module):

    def __init__(self,
                 dim=128,
                 z_dim=4,
                 dim_mult=[1, 2, 4, 4],
                 num_res_blocks=2,
                 attn_scales=[],
                 temperal_upsample=[False, True, True],
                 dropout=0.0):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_upsample = temperal_upsample

        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        scale = 1.0 / 2**(len(dim_mult) - 2)
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)
        self.middle = _middle(dims[0], dropout)

        stages = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            if i in (1, 2, 3):
                # the upsampling Resample before this stage halved the channels
                in_dim = in_dim // 2
            for _ in range(num_res_blocks + 1):
                stages.append(ResidualBlock(in_dim, out_dim, dropout))
                if scale in attn_scales:
                    stages.append(AttentionBlock(out_dim))
                in_dim = out_dim
            if i != len(dim_mult) - 1:
                stages.append(Resample(out_dim, mode='upsample3d' if temperal_upsample[i] else 'upsample2d'))
                scale *= 2.0
        self.upsamples = nn.Sequential(*stages)
        self.head = _output_head(out_dim, 3)

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        x = _cached_conv(self.conv1, x, feat_cache, feat_idx)
        for layers in (self.middle, self.upsamples, self.head):
            x = _run_layers(layers, x, feat_cache, feat_idx)
        return x


def count_conv3d(model):
    return sum(isinstance(m, CausalConv3d) for m in model.modules())


class WanVAE_(nn.Module):

    def __init__(self,
                 dim=128,
                 z_dim=4,
                 dim_mult=[1, 2, 4, 4],
                 num_res_blocks=2,
                 attn_scales=[],
                 temperal_downsample=[True, True, False],
                 dropout=0.0):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample
        self.temperal_upsample = temperal_downsample[::-1]

        self.encoder = Encoder3d(dim, z_dim * 2, dim_mult, num_res_blocks,
                                 attn_scales, self.temperal_downsample, dropout)
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Decoder3d(dim, z_dim, dim_mult, num_res_blocks,
                                 attn_scales, self.temperal_upsample, dropout)
        self.clear_cache()

    def forward(self, x):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        x_recon = self.decode(z)
        return x_recon, mu, log_var

    def _scale(self, scale):
        # scale = [mean, 1 / std], scalars or per-channel tensors
        if isinstance(scale[0], torch.Tensor):
            return [s.view(1, self.z_dim, 1, 1, 1) for s in scale]
        return scale

    def encode(self, x, scale):
        # x: [B, 3, 1 + 4k, H, W] -> normalized latent mean [B, z_dim, 1 + k, H / 8, W / 8]
        self.clear_cache()
        chunks = []
        # the first frame alone, then groups of four frames
        for i in range(1 + (x.shape[2] - 1) // 4):
            self._enc_conv_idx = [0]
            chunks.append(self.encoder(
                x[:, :, max(4 * i - 3, 0):4 * i + 1],
                feat_cache=self._enc_feat_map,
                feat_idx=self._enc_conv_idx))
        mu, log_var = self.conv1(torch.cat(chunks, 2)).chunk(2, dim=1)
        mean, inv_std = self._scale(scale)
        mu = (mu - mean) * inv_std
        self.clear_cache()
        return mu

    def decode(self, z, scale):
        self.clear_cache()
        out = self.cached_decode(z, scale)
        self.clear_cache()
        return out

    def cached_decode(self, z, scale):
        # z: [B, z_dim, T, h, w], decoded one latent frame at a time on top of the feature
        # cache, which is kept afterwards so that a later call continues the same video
        mean, inv_std = self._scale(scale)
        x = self.conv2(z / inv_std + mean)
        frames = []
        for i in range(z.shape[2]):
            self._conv_idx = [0]
            frames.append(self.decoder(
                x[:, :, i:i + 1],
                feat_cache=self._feat_map,
                feat_idx=self._conv_idx))
        return torch.cat(frames, 2)

    def sample(self, imgs, deterministic=False):
        mu, log_var = self.encode(imgs)
        if deterministic:
            return mu
        std = torch.exp(0.5 * log_var.clamp(-30.0, 20.0))
        return mu + std * torch.randn_like(std)

    def clear_cache(self):
        self._conv_num = count_conv3d(self.decoder)
        self._conv_idx = [0]
        self._feat_map = [None] * self._conv_num
        self._enc_conv_num = count_conv3d(self.encoder)
        self._enc_conv_idx = [0]
        self._enc_feat_map = [None] * self._enc_conv_num


def _video_vae(pretrained_path=None, z_dim=None, device='cpu', **kwargs):
    cfg = dict(
        dim=96,
        z_dim=z_dim,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        dropout=0.0)
    cfg.update(**kwargs)

    # meta device: no weights are allocated before the checkpoint is assigned
    with torch.device('meta'):
        model = WanVAE_(**cfg)

    logging.info(f'loading {pretrained_path}')
    model.load_state_dict(torch.load(pretrained_path, map_location=device), assign=True)
    return model


class WanVAE:

    def __init__(self,
                 z_dim=16,
                 vae_pth='cache/vae_step_411000.pth',
                 dtype=torch.float,
                 device="cuda"):
        self.dtype = dtype
        self.device = device
        self.mean = torch.tensor(LATENT_MEAN, dtype=dtype, device=device)
        self.std = torch.tensor(LATENT_STD, dtype=dtype, device=device)
        self.scale = [self.mean, 1.0 / self.std]
        self.model = _video_vae(
            pretrained_path=vae_pth,
            z_dim=z_dim,
        ).eval().requires_grad_(False).to(device)

    def encode(self, videos):
        # videos: list of [C, T, H, W]
        with amp.autocast(dtype=self.dtype):
            return [self.model.encode(u.unsqueeze(0), self.scale).float().squeeze(0) for u in videos]

    def decode(self, zs):
        with amp.autocast(dtype=self.dtype):
            return [self.model.decode(u.unsqueeze(0), self.scale).float().clamp_(-1, 1).squeeze(0) for u in zs]
