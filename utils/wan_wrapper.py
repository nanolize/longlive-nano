# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: Apache-2.0
import types
from typing import List, Optional

import torch
from torch import nn

from utils.scheduler import SchedulerInterface, FlowMatchScheduler
from wan.modules.tokenizers import HuggingfaceTokenizer
from wan.modules.model import WanModel, RegisterTokens, GanAttentionBlock
from wan.modules.vae import _video_vae
from wan.modules.t5 import umt5_xxl
from wan.modules.causal_model import CausalWanModel
from wan.modules.causal_model_infinity import CausalWanModel as CausalWanModelInfinity

_WAN_DIR = "wan_models/Wan2.1-T2V-1.3B"


class WanTextEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.text_encoder = umt5_xxl(
            encoder_only=True,
            return_tokenizer=False,
            dtype=torch.float32,
            device=torch.device('cpu')
        ).eval().requires_grad_(False)
        self.text_encoder.load_state_dict(torch.load(
            f"{_WAN_DIR}/models_t5_umt5-xxl-enc-bf16.pth", map_location='cpu', weights_only=False))
        if torch.cuda.is_available():
            self.text_encoder = self.text_encoder.cuda()
        self.tokenizer = HuggingfaceTokenizer(
            name=f"{_WAN_DIR}/google/umt5-xxl/", seq_len=512, clean='whitespace')

    @property
    def device(self):
        # inputs always go to the current CUDA device, wherever the weights are stored
        return torch.cuda.current_device()

    def forward(self, text_prompts: List[str]) -> dict:
        ids, mask = self.tokenizer(text_prompts, return_mask=True, add_special_tokens=True)
        ids, mask = ids.to(self.device), mask.to(self.device)
        context = self.text_encoder(ids, mask)
        # zero the embeddings of padding tokens
        seq_lens = mask.gt(0).sum(dim=1).long()
        context[torch.arange(context.shape[1], device=context.device) >= seq_lens[:, None]] = 0.0
        return {"prompt_embeds": context}


class WanVAEWrapper(torch.nn.Module):
    # Latents are [B, T, C, h, w] normalized per channel; pixels are [B, T, 3, H, W] in [-1, 1].
    def __init__(self):
        super().__init__()
        self.mean = torch.tensor([
            -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921
        ], dtype=torch.float32)
        self.std = torch.tensor([
            2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
            3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160
        ], dtype=torch.float32)
        self.model = _video_vae(
            pretrained_path=f"{_WAN_DIR}/Wan2.1_VAE.pth",
            z_dim=16,
        ).eval().requires_grad_(False)

    def _scale(self, like: torch.Tensor):
        return [self.mean.to(device=like.device, dtype=like.dtype),
                1.0 / self.std.to(device=like.device, dtype=like.dtype)]

    def _decoder(self, latent: torch.Tensor, use_cache: bool):
        if use_cache:
            assert latent.shape[0] == 1, "Batch size must be 1 when using cache"
        decode = self.model.cached_decode if use_cache else self.model.decode
        scale = self._scale(latent)
        return lambda z: decode(z.unsqueeze(0), scale).float().clamp_(-1, 1).squeeze(0)

    def encode_to_latent(self, pixel: torch.Tensor) -> torch.Tensor:
        # pixel: [B, 3, T, H, W]
        scale = self._scale(pixel)
        latent = torch.stack([self.model.encode(u.unsqueeze(0), scale).float().squeeze(0) for u in pixel], dim=0)
        return latent.permute(0, 2, 1, 3, 4)

    def decode_to_pixel(self, latent: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        decode = self._decoder(latent, use_cache)
        pixel = torch.stack([decode(z) for z in latent.permute(0, 2, 1, 3, 4)], dim=0)
        return pixel.permute(0, 2, 1, 3, 4)

    def decode_to_pixel_chunk(self, latent: torch.Tensor, use_cache: bool = False, chunk_size: int = 120) -> torch.Tensor:
        # Decodes at most chunk_size latent frames at a time to bound GPU memory; the result
        # is on the CPU. Each chunk starts from a cleared VAE cache.
        decode = self._decoder(latent, use_cache)
        videos = []
        for z in latent.permute(0, 2, 1, 3, 4):
            num_frames = z.shape[1]
            if num_frames <= chunk_size:
                videos.append(decode(z).cpu())
                continue
            chunks = []
            for start in range(0, num_frames, chunk_size):
                self.model.clear_cache()
                chunks.append(decode(z[:, start:start + chunk_size]).cpu())
                torch.cuda.empty_cache()
            self.model.clear_cache()
            videos.append(torch.cat(chunks, dim=1))
        return torch.stack(videos, dim=0).permute(0, 2, 1, 3, 4)


class WanDiffusionWrapper(torch.nn.Module):
    def __init__(
            self,
            model_name="Wan2.1-T2V-1.3B",
            timestep_shift=8.0,
            is_causal=False,
            local_attn_size=-1,
            sink_size=0,
            use_infinite_attention=False
    ):
        super().__init__()
        model_dir = f"wan_models/{model_name}/"
        if is_causal:
            model_cls = CausalWanModelInfinity if use_infinite_attention else CausalWanModel
            self.model = model_cls.from_pretrained(model_dir, local_attn_size=local_attn_size, sink_size=sink_size)
        else:
            self.model = WanModel.from_pretrained(model_dir)
        self.model.eval()

        # the bidirectional model takes one timestep per sample, the causal one per frame
        self.uniform_timestep = not is_causal

        self.scheduler = FlowMatchScheduler(
            shift=timestep_shift, sigma_min=0.0, extra_one_step=True
        )
        self.scheduler.set_timesteps(1000, training=True)

        # tokens of the whole sequence: 21 latent frames of 1560 tokens unless the window is longer
        self.seq_len = 1560 * local_attn_size if local_attn_size > 21 else 32760
        self.post_init()

    def enable_gradient_checkpointing(self) -> None:
        self.model.enable_gradient_checkpointing()

    def adding_cls_branch(self, atten_dim=1536, num_class=4, time_embed_dim=0) -> None:
        # sized for Wan2.1-T2V-1.3B: three register tokens read by three GAN attention blocks
        num_registers = 3
        in_dim = atten_dim * num_registers + time_embed_dim
        self._cls_pred_branch = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 1536),
            nn.SiLU(),
            nn.Linear(atten_dim, num_class)
        )
        self._cls_pred_branch.requires_grad_(True)
        self._register_tokens = RegisterTokens(num_registers=num_registers, dim=atten_dim)
        self._register_tokens.requires_grad_(True)
        self._gan_ca_blocks = nn.ModuleList([GanAttentionBlock() for _ in range(num_registers)])
        self._gan_ca_blocks.requires_grad_(True)

    @staticmethod
    def _sigma(scheduler, timestep: torch.Tensor, device) -> torch.Tensor:
        # float64 sigma of the schedule step closest to each timestep [N], shaped [N, 1, 1, 1]
        timesteps = scheduler.timesteps.double().to(device)
        index = (timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs().argmin(dim=1)
        return scheduler.sigmas.double().to(device)[index].reshape(-1, 1, 1, 1)

    def _convert_flow_pred_to_x0(self, flow_pred: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        # flow = noise - x0 and x_t = (1 - sigma) x0 + sigma noise, hence x0 = x_t - sigma flow.
        # All tensors [N, C, H, W], timestep [N]; computed in float64.
        device = flow_pred.device
        sigma = self._sigma(self.scheduler, timestep, device)
        return (xt.double().to(device) - sigma * flow_pred.double()).to(flow_pred.dtype)

    @staticmethod
    def _convert_x0_to_flow_pred(scheduler, x0_pred: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        device = x0_pred.device
        sigma = WanDiffusionWrapper._sigma(scheduler, timestep, device)
        return ((xt.double().to(device) - x0_pred.double()) / sigma).to(x0_pred.dtype)

    def forward(
        self,
        noisy_image_or_video: torch.Tensor, conditional_dict: dict,
        timestep: torch.Tensor, kv_cache: Optional[List[dict]] = None,
        crossattn_cache: Optional[List[dict]] = None,
        current_start: Optional[int] = None,
        classify_mode: Optional[bool] = False,
        concat_time_embeddings: Optional[bool] = False,
        clean_x: Optional[torch.Tensor] = None,
        aug_t: Optional[torch.Tensor] = None,
        cache_start: Optional[int] = None,
        sink_recache_after_switch=False
    ) -> torch.Tensor:
        # noisy_image_or_video: [B, T, C, H, W]; timestep: [B, T].
        # Returns (flow_pred, pred_x0), both [B, T, C, H, W], plus logits in classify_mode.
        model_kwargs = dict(
            t=timestep[:, 0] if self.uniform_timestep else timestep,
            context=conditional_dict["prompt_embeds"],
            seq_len=self.seq_len,
            sink_recache_after_switch=sink_recache_after_switch,
        )
        classify = False
        if kv_cache is not None:
            model_kwargs.update(
                kv_cache=kv_cache, crossattn_cache=crossattn_cache,
                current_start=current_start, cache_start=cache_start)
        elif clean_x is not None:
            # teacher forcing
            model_kwargs.update(clean_x=clean_x.permute(0, 2, 1, 3, 4), aug_t=aug_t)
        elif classify_mode:
            classify = True
            model_kwargs.update(
                classify_mode=True,
                register_tokens=self._register_tokens,
                cls_pred_branch=self._cls_pred_branch,
                gan_ca_blocks=self._gan_ca_blocks,
                concat_time_embeddings=concat_time_embeddings)

        flow_pred = self.model(noisy_image_or_video.permute(0, 2, 1, 3, 4), **model_kwargs)
        if classify:
            flow_pred, logits = flow_pred
        flow_pred = flow_pred.permute(0, 2, 1, 3, 4)

        pred_x0 = self._convert_flow_pred_to_x0(
            flow_pred=flow_pred.flatten(0, 1),
            xt=noisy_image_or_video.flatten(0, 1),
            timestep=timestep.flatten(0, 1)
        ).unflatten(0, flow_pred.shape[:2])

        if classify:
            return flow_pred, pred_x0, logits
        return flow_pred, pred_x0

    def get_scheduler(self) -> SchedulerInterface:
        # gives the flow scheduler the x0 / noise / velocity conversions of SchedulerInterface
        for name in ("convert_x0_to_noise", "convert_noise_to_x0", "convert_velocity_to_x0"):
            setattr(self.scheduler, name, types.MethodType(getattr(SchedulerInterface, name), self.scheduler))
        return self.scheduler

    def post_init(self):
        self.get_scheduler()
