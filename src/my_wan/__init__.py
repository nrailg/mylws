# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from Diffusers v0.37.0 WanPipeline for single-video Wan2.2-A14B T2V.

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

import numpy as np
import torch
from diffusers import WanPipeline


def enable_dit_layerwise_offload(
    pipe: WanPipeline, device: torch.device, *, pin_weights: bool = True
) -> None:
    """为未启用 Accelerate offload 的两套 DiT 安装 SGLang layerwise manager。"""
    models = (pipe.transformer, pipe.transformer_2)
    for model in models:
        if hasattr(model, '_mylws_layerwise_offload') or hasattr(model, '_hf_hook'):
            raise ValueError('DiT layerwise offload requires models without offload hooks')

    from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
        LayerwiseOffloadManager,
    )

    with torch.cuda.device(device):
        for model in models:
            manager = LayerwiseOffloadManager(
                model=model,
                layers_attr_str='blocks',
                num_layers=len(model.blocks),
                enabled=True,
                pin_cpu_memory=pin_weights,
                prefetch_size=2,
            )
            # 初始化会预取开头的 blocks，等 expert 实际执行时再上卡。
            manager.release_after_use()
            model._mylws_layerwise_offload = manager


@contextmanager
def _use_layerwise_dit(model: torch.nn.Module, device: torch.device) -> Iterator[None]:
    # 同一 expert 的多次 forward 共享 prefetch window，离开阶段时统一释放。
    with torch.cuda.device(device):
        try:
            yield
        finally:
            model._mylws_layerwise_offload.release_after_use()


def _token_major_output(
    _module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor
) -> torch.Tensor:
    return output.contiguous(memory_format=torch.channels_last_3d)


def enable_token_major_patches(pipe: WanPipeline) -> None:
    """让两套 DiT 的 patch_embedding 经 flatten 和 transpose 后得到连续的 token layout。"""
    pipe.transformer.patch_embedding.register_forward_hook(_token_major_output)
    pipe.transformer_2.patch_embedding.register_forward_hook(_token_major_output)


@contextmanager
def _use_component(
    module: torch.nn.Module, device: torch.device, snapshot_offload: bool
) -> Iterator[None]:
    if not snapshot_offload or next(module.parameters()).device == device:
        yield
        return

    # 保留原始 CPU 权重的 storage，释放 GPU 权重时只搬回 live buffers。
    host_weights = {name: weight.detach() for name, weight in module.named_parameters()}
    try:
        module.to(device, non_blocking=True)
        yield
    finally:
        torch.cuda.current_stream(device).synchronize()
        for name, weight in module.named_parameters():
            weight.data = host_weights[name]
        module.to('cpu')


@torch.no_grad()
def encode_conditioning(
    pipe: WanPipeline,
    prompt: str,
    negative_prompt: str,
    device: torch.device,
    *,
    snapshot_offload: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """编码一个请求的两路 CFG prompt。"""
    with _use_component(pipe.text_encoder, device, snapshot_offload):
        prompt_embeds, negative_prompt_embeds = pipe.encode_prompt(
            prompt=prompt,
            negative_prompt=negative_prompt,
            do_classifier_free_guidance=True,
            max_sequence_length=512,
            device=device,
        )
    dtype = pipe.transformer.dtype
    return prompt_embeds.to(dtype), negative_prompt_embeds.to(dtype)


@torch.no_grad()
def generate_video(
    pipe: WanPipeline,
    prompt: str,
    *,
    negative_prompt: str,
    width: int,
    height: int,
    num_frames: int,
    num_inference_steps: int,
    generator: torch.Generator,
    snapshot_offload: bool = False,
    dit_layerwise_offload: bool = False,
    text_kv_cache: bool = False,
    conditioning: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> np.ndarray:
    """使用两套 DiT 去噪并通过 VAE 解码，返回 [T, H, W, 3] 视频。

    generator 的设备须与 pipeline 的执行设备一致。启用 DiT layerwise offload 后，
    snapshot offload 只用于 text encoder 和 VAE，需先调用 enable_dit_layerwise_offload。
    conditioning 可以复用同一 prompt 和 negative_prompt 的 encode_conditioning 输出。
    """
    assert pipe.transformer is not None and pipe.transformer_2 is not None
    assert pipe.config.boundary_ratio is not None and not pipe.config.expand_timesteps
    patch_size = pipe.transformer.config.patch_size
    assert height > 0 and height % (pipe.vae_scale_factor_spatial * patch_size[1]) == 0
    assert width > 0 and width % (pipe.vae_scale_factor_spatial * patch_size[2]) == 0
    assert num_frames > 0 and (num_frames - 1) % pipe.vae_scale_factor_temporal == 0
    assert num_inference_steps > 0

    device = generator.device
    dtype = pipe.transformer.dtype
    if conditioning is None:
        conditioning = encode_conditioning(
            pipe, prompt, negative_prompt, device, snapshot_offload=snapshot_offload
        )
    prompt_embeds, negative_prompt_embeds = conditioning
    latents = pipe.prepare_latents(
        batch_size=1,
        num_channels_latents=pipe.transformer.config.in_channels,
        height=height,
        width=width,
        num_frames=num_frames,
        dtype=torch.float32,
        device=device,
        generator=generator,
    )

    scheduler = pipe.scheduler
    scheduler.set_timesteps(num_inference_steps, device=device)
    boundary = pipe.config.boundary_ratio * scheduler.config.num_train_timesteps
    active_model = None
    text_kv = None
    with ExitStack() as expert:
        for t in pipe.progress_bar(scheduler.timesteps):
            model, guidance_scale = (
                (pipe.transformer, 4.0) if t >= boundary else (pipe.transformer_2, 3.0)
            )
            if model is not active_model:
                expert.close()
                placement = (
                    _use_layerwise_dit(model, device)
                    if dit_layerwise_offload
                    else _use_component(model, device, snapshot_offload)
                )
                expert.enter_context(placement)
                if text_kv_cache:
                    from .text_kv import cache_text_kv

                    text_kv = expert.enter_context(cache_text_kv(model))
                active_model = model

            latent_model_input = latents.to(dtype)
            timestep = t.expand(latents.shape[0])
            with model.cache_context('cond'):
                if text_kv is not None:
                    text_kv.select('cond')
                noise_cond = model(
                    hidden_states=latent_model_input,
                    timestep=timestep,
                    encoder_hidden_states=prompt_embeds,
                    return_dict=False,
                )[0]
            with model.cache_context('uncond'):
                if text_kv is not None:
                    text_kv.select('uncond')
                noise_uncond = model(
                    hidden_states=latent_model_input,
                    timestep=timestep,
                    encoder_hidden_states=negative_prompt_embeds,
                    return_dict=False,
                )[0]
            noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
            latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    latents = latents.to(pipe.vae.dtype)
    stat_shape = (1, pipe.vae.config.z_dim, 1, 1, 1)
    latents_mean = latents.new_tensor(pipe.vae.config.latents_mean).view(stat_shape)
    latents_inv_std = 1.0 / latents.new_tensor(pipe.vae.config.latents_std).view(stat_shape)
    latents = latents / latents_inv_std + latents_mean
    with _use_component(pipe.vae, device, snapshot_offload):
        try:
            video = pipe.vae.decode(latents, return_dict=False)[0]
        finally:
            # VAE 在 decode 中途抛出异常时仍可能持有 GPU feature cache。
            pipe.vae.clear_cache()
    frames = pipe.video_processor.postprocess_video(video, output_type='np')[0]
    pipe.maybe_free_model_hooks()
    return frames
