# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# To view a copy of this license, visit http://www.apache.org/licenses/LICENSE-2.0
#
# No warranties are given. The work is provided "AS IS", without warranty of any kind, express or implied.
#
# SPDX-License-Identifier: Apache-2.0
from typing import List

import torch

from pipeline.causal_inference import CausalInferencePipeline
from utils.debug_option import DEBUG
from utils.memory import gpu, get_cuda_free_memory_gb, move_model_to_device_with_memory_preservation
from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper


class InteractiveCausalInferencePipeline(CausalInferencePipeline):
    def __init__(
        self,
        args,
        device,
        *,
        generator: WanDiffusionWrapper | None = None,
        text_encoder: WanTextEncoder | None = None,
        vae: WanVAEWrapper | None = None,
    ):
        super().__init__(args, device, generator=generator, text_encoder=text_encoder, vae=vae)
        self.global_sink = getattr(args, "global_sink", False)

    def _reset_crossattn_cache(self):
        for cache in self.crossattn_cache:
            cache["k"].zero_()
            cache["v"].zero_()
            cache["is_init"] = False

    def _recache_after_switch(self, output, current_start_frame, new_conditional_dict):
        # Rebuilds the KV cache of the most recent frames under the new prompt. Without
        # global_sink the old keys / values (sink frames included) are dropped first.
        if not self.global_sink:
            for cache in self.kv_cache1[:self.num_transformer_blocks]:
                cache["k"].zero_()
                cache["v"].zero_()
        self._reset_crossattn_cache()

        if current_start_frame == 0:
            return

        num_recache_frames = current_start_frame if self.local_attn_size == -1 else min(self.local_attn_size, current_start_frame)
        recache_start_frame = current_start_frame - num_recache_frames
        frames_to_recache = output[:, recache_start_frame:current_start_frame]
        if frames_to_recache.device.type == 'cpu':
            frames_to_recache = frames_to_recache.to(next(self.generator.parameters()).device)
        print(f"num_recache_frames: {num_recache_frames}, recache_start_frame: {recache_start_frame}, current_start_frame: {current_start_frame}")

        device = frames_to_recache.device
        self.generator.model.block_mask = self.generator.model._prepare_blockwise_causal_attn_mask(
            device=device,
            num_frames=num_recache_frames,
            frame_seqlen=self.frame_seq_length,
            num_frame_per_block=self.num_frame_per_block,
            local_attn_size=self.local_attn_size
        )
        context_timestep = torch.ones(
            [frames_to_recache.shape[0], num_recache_frames], device=device, dtype=torch.int64) * self.args.context_noise

        with torch.no_grad():
            self.generator(
                noisy_image_or_video=frames_to_recache,
                conditional_dict=new_conditional_dict,
                timestep=context_timestep,
                kv_cache=self.kv_cache1,
                crossattn_cache=self.crossattn_cache,
                current_start=recache_start_frame * self.frame_seq_length,
                sink_recache_after_switch=not self.global_sink,
            )

        self._reset_crossattn_cache()

    def inference(
        self,
        noise: torch.Tensor,
        *,
        text_prompts_list: List[List[str]],
        switch_frame_indices: List[int],
        return_latents: bool = False,
        low_memory: bool = False,
    ):
        # text_prompts_list[i]: the batch of prompts of segment i. Segment i + 1 starts at the
        # first block whose start frame reaches switch_frame_indices[i] (latent frames).
        _, num_output_frames, _, _, _ = noise.shape  # anything but 5-D noise raises ValueError here
        assert len(text_prompts_list) >= 1, "text_prompts_list must not be empty"
        assert len(switch_frame_indices) == len(text_prompts_list) - 1, (
            "length of switch_frame_indices should be one less than text_prompts_list"
        )
        assert num_output_frames % self.num_frame_per_block == 0

        print(text_prompts_list)
        cond_list = [self.text_encoder(text_prompts=prompts) for prompts in text_prompts_list]

        if low_memory:
            gpu_memory_preservation = get_cuda_free_memory_gb(gpu) + 5
            move_model_to_device_with_memory_preservation(
                self.text_encoder, target_device=gpu, preserved_memory_gb=gpu_memory_preservation)
        output = self._start_generation(noise, low_memory)

        if DEBUG:
            print("[MultipleSwitch] all_num_frames",
                  [self.num_frame_per_block] * (num_output_frames // self.num_frame_per_block))
            print("[MultipleSwitch] switch_frame_indices", switch_frame_indices)

        segment_idx = 0
        for start_frame in range(0, num_output_frames, self.num_frame_per_block):
            if segment_idx < len(switch_frame_indices) and start_frame >= switch_frame_indices[segment_idx]:
                segment_idx += 1
                self._recache_after_switch(output, start_frame, cond_list[segment_idx])
                if DEBUG:
                    print(f"[MultipleSwitch] Switch to segment {segment_idx} at frame {start_frame}")
                print(f"segment_idx: {segment_idx}")
                print(f"text_prompts_list[segment_idx]: {text_prompts_list[segment_idx]}")
            self._generate_block(noise, output, start_frame, cond_list[segment_idx])

        video = self.vae.decode_to_pixel(output.to(noise.device), use_cache=False)
        video = (video * 0.5 + 0.5).clamp(0, 1)

        if return_latents:
            return video, output
        return video
