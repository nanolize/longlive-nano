# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: Apache-2.0
from typing import List

import torch
import torch.distributed as dist

from utils.debug_option import DEBUG
from utils.memory import gpu, get_cuda_free_memory_gb, move_model_to_device_with_memory_preservation
from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper


class CausalInferencePipeline(torch.nn.Module):
    def __init__(
            self,
            args,
            device,
            generator=None,
            text_encoder=None,
            vae=None
    ):
        super().__init__()
        if DEBUG:
            print(f"args.model_kwargs: {args.model_kwargs}")
        self.generator = WanDiffusionWrapper(
            **getattr(args, "model_kwargs", {}), is_causal=True) if generator is None else generator
        self.text_encoder = WanTextEncoder() if text_encoder is None else text_encoder
        self.vae = WanVAEWrapper() if vae is None else vae

        self.scheduler = self.generator.get_scheduler()
        self.denoising_step_list = torch.tensor(args.denoising_step_list, dtype=torch.long)
        if args.warp_denoising_step:
            # map nominal steps (1000 .. 0) onto the shifted scheduler timesteps
            timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
            self.denoising_step_list = timesteps[1000 - self.denoising_step_list]

        # Wan2.1-T2V-1.3B: 30 blocks, 1560 tokens per 60x104 latent frame
        self.num_transformer_blocks = 30
        self.frame_seq_length = 1560

        self.kv_cache1 = None
        self.args = args
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.local_attn_size = args.model_kwargs.local_attn_size

        if not dist.is_initialized() or dist.get_rank() == 0:
            print(f"KV inference with {self.num_frame_per_block} frames per block")

        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

    def _start_generation(self, noise: torch.Tensor, low_memory: bool) -> torch.Tensor:
        # Allocates the latent output (on the CPU in low-memory mode) and resets the caches.
        batch_size, num_output_frames = noise.shape[:2]
        output = torch.zeros(
            noise.shape, device=torch.device('cpu') if low_memory else noise.device, dtype=noise.dtype)

        local_attn_cfg = getattr(self.args.model_kwargs, "local_attn_size", -1)
        if local_attn_cfg != -1:
            kv_cache_size = local_attn_cfg * self.frame_seq_length
            kv_policy = f"int->local, size={local_attn_cfg}"
        else:
            kv_cache_size = num_output_frames * self.frame_seq_length
            kv_policy = "global (-1)"
        print(f"kv_cache_size: {kv_cache_size} (policy: {kv_policy}, frame_seq_length: {self.frame_seq_length}, num_output_frames: {num_output_frames})")

        self._initialize_kv_cache(
            batch_size=batch_size, dtype=noise.dtype, device=noise.device, kv_cache_size_override=kv_cache_size)
        self._initialize_crossattn_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device)

        self.generator.model.local_attn_size = self.local_attn_size
        print(f"[inference] local_attn_size set on model: {self.generator.model.local_attn_size}")
        self._set_all_modules_max_attention_size(self.local_attn_size)
        return output

    def _generate_block(self, noise: torch.Tensor, output: torch.Tensor, start_frame: int, conditional_dict: dict):
        # Few-step denoising of one block of frames, then one more pass on the clean result
        # at the context_noise timestep so that the KV cache holds clean context.
        batch_size, num_frames = noise.shape[0], self.num_frame_per_block
        end_frame = start_frame + num_frames
        noisy_input = noise[:, start_frame:end_frame]
        cached = dict(
            kv_cache=self.kv_cache1,
            crossattn_cache=self.crossattn_cache,
            current_start=start_frame * self.frame_seq_length,
        )
        last_index = len(self.denoising_step_list) - 1
        for index, current_timestep in enumerate(self.denoising_step_list):
            timestep = torch.ones(
                [batch_size, num_frames], device=noise.device, dtype=torch.int64) * current_timestep
            _, denoised_pred = self.generator(
                noisy_image_or_video=noisy_input, conditional_dict=conditional_dict, timestep=timestep, **cached)
            if index < last_index:
                flat_pred = denoised_pred.flatten(0, 1)
                next_timestep = self.denoising_step_list[index + 1] * torch.ones(
                    [batch_size * num_frames], device=noise.device, dtype=torch.long)
                noisy_input = self.scheduler.add_noise(
                    flat_pred, torch.randn_like(flat_pred), next_timestep
                ).unflatten(0, denoised_pred.shape[:2])

        output[:, start_frame:end_frame] = denoised_pred.to(output.device)
        self.generator(
            noisy_image_or_video=denoised_pred,
            conditional_dict=conditional_dict,
            timestep=torch.ones_like(timestep) * self.args.context_noise,
            **cached)

    def inference(
        self,
        noise: torch.Tensor,
        text_prompts: List[str],
        return_latents: bool = False,
        profile: bool = False,
        low_memory: bool = False,
    ) -> torch.Tensor:
        # noise: [B, T, C, h, w] latent noise, T a multiple of num_frame_per_block.
        # Returns the video [B, 4T - 3, 3, H, W] in [0, 1] (and the latents if return_latents).
        _, num_output_frames, _, _, _ = noise.shape  # anything but 5-D noise raises ValueError here
        assert num_output_frames % self.num_frame_per_block == 0

        conditional_dict = self.text_encoder(text_prompts=text_prompts)

        if low_memory:
            gpu_memory_preservation = get_cuda_free_memory_gb(gpu) + 5
            move_model_to_device_with_memory_preservation(
                self.text_encoder, target_device=gpu, preserved_memory_gb=gpu_memory_preservation)

        if profile:
            init_start, init_end, diffusion_start, diffusion_end, vae_start, vae_end, block_start, block_end = (
                torch.cuda.Event(enable_timing=True) for _ in range(8))
            block_times = []
            init_start.record()

        output = self._start_generation(noise, low_memory)

        if profile:
            init_end.record()
            torch.cuda.synchronize()
            diffusion_start.record()

        for start_frame in range(0, num_output_frames, self.num_frame_per_block):
            if profile:
                block_start.record()
            self._generate_block(noise, output, start_frame, conditional_dict)
            if profile:
                block_end.record()
                torch.cuda.synchronize()
                block_times.append(block_start.elapsed_time(block_end))

        if profile:
            diffusion_end.record()
            torch.cuda.synchronize()
            diffusion_time = diffusion_start.elapsed_time(diffusion_end)
            init_time = init_start.elapsed_time(init_end)
            vae_start.record()

        if getattr(self.args.model_kwargs, "use_infinite_attention", False):
            video = self.vae.decode_to_pixel_chunk(output.to(noise.device), use_cache=False)
        else:
            video = self.vae.decode_to_pixel(output.to(noise.device), use_cache=False)
        video = (video * 0.5 + 0.5).clamp(0, 1)

        if profile:
            vae_end.record()
            torch.cuda.synchronize()
            vae_time = vae_start.elapsed_time(vae_end)
            total_time = init_time + diffusion_time + vae_time

            print("Profiling results:")
            print(f"  - Initialization/caching time: {init_time:.2f} ms ({100 * init_time / total_time:.2f}%)")
            print(f"  - Diffusion generation time: {diffusion_time:.2f} ms ({100 * diffusion_time / total_time:.2f}%)")
            for i, block_time in enumerate(block_times):
                print(f"    - Block {i} generation time: {block_time:.2f} ms ({100 * block_time / diffusion_time:.2f}% of diffusion)")
            print(f"  - VAE decoding time: {vae_time:.2f} ms ({100 * vae_time / total_time:.2f}%)")
            print(f"  - Total time: {total_time:.2f} ms")

        if return_latents:
            return video, output.to(noise.device)
        return video

    def _initialize_kv_cache(self, batch_size, dtype, device, kv_cache_size_override: int | None = None):
        # One dict per transformer block; sizes in tokens, 12 heads of 128 channels.
        kv_cache_size = kv_cache_size_override
        if kv_cache_size is None:
            # global attention defaults to 21 frames
            kv_cache_size = 32760 if self.local_attn_size == -1 else self.local_attn_size * self.frame_seq_length

        self.kv_cache1 = [{
            "k": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
            "v": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
            "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
            "local_end_index": torch.tensor([0], dtype=torch.long, device=device),
        } for _ in range(self.num_transformer_blocks)]

    def _initialize_crossattn_cache(self, batch_size, dtype, device):
        self.crossattn_cache = [{
            "k": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
            "v": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
            "is_init": False,
        } for _ in range(self.num_transformer_blocks)]

    def _set_all_modules_max_attention_size(self, local_attn_size_value: int):
        # max_attention_size is in tokens: the 21-frame default for -1, else that many frames
        if local_attn_size_value == -1:
            target_size = 32760
        else:
            target_size = int(local_attn_size_value) * self.frame_seq_length

        model = self.generator.model
        if hasattr(model, "max_attention_size"):
            model.max_attention_size = target_size
        for _, module in model.named_modules():
            if hasattr(module, "max_attention_size"):
                try:
                    module.max_attention_size = target_size
                except Exception:
                    pass
