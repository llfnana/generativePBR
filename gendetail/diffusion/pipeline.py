from __future__ import annotations

import inspect
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
from PIL import Image


def torch_dtype_from_string(name: str) -> torch.dtype:
    name = name.lower()
    if name in {"fp16", "float16", "half"}:
        return torch.float16
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def load_controlnet_img2img_pipeline(cfg: dict[str, Any]):
    from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline, UniPCMultistepScheduler, DDIMScheduler

    diffusion_cfg = cfg["diffusion"]
    device = cfg["project"].get("device", "cuda")
    dtype = torch_dtype_from_string(cfg["project"].get("dtype", "float16"))

    tile = ControlNetModel.from_pretrained(diffusion_cfg["controlnet_tile"], torch_dtype=dtype)
    normal = ControlNetModel.from_pretrained(diffusion_cfg["controlnet_normal"], torch_dtype=dtype)
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        diffusion_cfg["base_model"],
        controlnet=[tile, normal],
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)

    scheduler_name = str(diffusion_cfg.get("scheduler", "UniPC")).lower()
    if scheduler_name == "ddim":
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    else:
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    if diffusion_cfg.get("enable_vae_tiling", True):
        pipe.enable_vae_tiling()
    if diffusion_cfg.get("enable_attention_slicing", True):
        pipe.enable_attention_slicing()
    if diffusion_cfg.get("enable_xformers", False):
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception as exc:  # pragma: no cover - optional dependency
            print(f"[warning] xFormers unavailable: {exc}")
    return pipe


@torch.no_grad()
def encode_image_to_latents(pipe: Any, image: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    posterior = pipe.vae.encode(image).latent_dist
    latents = posterior.sample(generator=generator)
    scaling_factor = getattr(pipe.vae.config, "scaling_factor", 0.18215)
    return latents * scaling_factor


@contextmanager
def patch_prepare_latents_with_custom_noise(pipe: Any, custom_noise: torch.Tensor) -> Iterator[None]:
    """Temporarily patch Diffusers img2img prepare_latents to use custom noise.

    This targets StableDiffusionControlNetImg2ImgPipeline-style signatures:
        prepare_latents(image, timestep, batch_size, num_images_per_prompt, dtype, device, generator=None)

    The patch deliberately keeps the rest of Diffusers' pipeline intact: prompt
    encoding, ControlNet, CFG, scheduler stepping, VAE decode, and image
    postprocessing are all handled by Diffusers.
    """
    original = pipe.prepare_latents

    def patched_prepare_latents(
        image: torch.Tensor,
        timestep: torch.Tensor,
        batch_size: int,
        num_images_per_prompt: int,
        dtype: torch.dtype,
        device: torch.device | str,
        generator: torch.Generator | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        nonlocal custom_noise
        if not isinstance(image, torch.Tensor):
            raise TypeError("Expected pipeline image tensor after preprocessing")
        image_t = image.to(device=device, dtype=dtype)
        if image_t.shape[1] == 4:
            init_latents = image_t
        else:
            init_latents = encode_image_to_latents(pipe, image_t, generator=generator).to(device=device, dtype=dtype)
        # Duplicate for num_images_per_prompt if needed.
        expected_batch = batch_size * num_images_per_prompt
        if init_latents.shape[0] != expected_batch:
            if expected_batch % init_latents.shape[0] != 0:
                raise ValueError(f"Cannot repeat latents from {init_latents.shape[0]} to {expected_batch}")
            init_latents = init_latents.repeat(expected_batch // init_latents.shape[0], 1, 1, 1)
        noise = custom_noise.to(device=device, dtype=dtype)
        if noise.shape[0] != init_latents.shape[0]:
            if init_latents.shape[0] % noise.shape[0] != 0:
                raise ValueError(f"Custom noise batch {noise.shape[0]} does not match latent batch {init_latents.shape[0]}")
            noise = noise.repeat(init_latents.shape[0] // noise.shape[0], 1, 1, 1)
        if noise.shape != init_latents.shape:
            raise ValueError(f"Custom noise shape {noise.shape} != init latent shape {init_latents.shape}")
        return pipe.scheduler.add_noise(init_latents, noise, timestep)

    pipe.prepare_latents = patched_prepare_latents  # type: ignore[method-assign]
    try:
        yield
    finally:
        pipe.prepare_latents = original  # type: ignore[method-assign]


def run_controlnet_img2img(
    pipe: Any,
    rgb_image: Image.Image,
    normal_image: Image.Image,
    prompt: str,
    negative_prompt: str,
    output_path: str | Path,
    custom_noise: torch.Tensor | None = None,
    width: int = 1024,
    height: int = 1024,
    steps: int = 30,
    strength: float = 0.52,
    guidance_scale: float = 7.0,
    tile_scale: float = 0.60,
    normal_scale: float = 0.75,
    control_guidance_start: float = 0.0,
    control_guidance_end: float = 1.0,
    seed: int = 1234,
) -> Image.Image:
    device = pipe._execution_device if hasattr(pipe, "_execution_device") else pipe.device
    generator = torch.Generator(device=device).manual_seed(seed)
    rgb = rgb_image.convert("RGB").resize((width, height), Image.BICUBIC)
    normal = normal_image.convert("RGB").resize((width, height), Image.BICUBIC)
    kwargs = dict(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=rgb,
        control_image=[rgb, normal],
        strength=strength,
        guidance_scale=guidance_scale,
        controlnet_conditioning_scale=[tile_scale, normal_scale],
        control_guidance_start=[control_guidance_start, control_guidance_start],
        control_guidance_end=[control_guidance_end, control_guidance_end],
        num_inference_steps=steps,
        generator=generator,
        width=width,
        height=height,
    )
    if custom_noise is None:
        image = pipe(**kwargs).images[0]
    else:
        with patch_prepare_latents_with_custom_noise(pipe, custom_noise):
            image = pipe(**kwargs).images[0]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    return image
