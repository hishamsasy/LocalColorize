from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from PIL import Image, ImageEnhance

# Default checkpoint path — place juggernautXL_v9.safetensors here after downloading.
DEFAULT_CHECKPOINT = "ComfyUI/models/checkpoints/juggernautXL_v9.safetensors"
DEFAULT_CONTROLNET = "xinsir/controlnet-tile-sdxl-1.0"
DEFAULT_VAE = "stabilityai/sdxl-vae"

DEFAULT_POSITIVE_PROMPT = (
    "beautifully restored colorized historical photo, rich realistic color, "
    "vibrant but believable tones, cinematic, Kodachrome color grading, "
    "natural daylight, warm skin tones, blue sky, green foliage, richly "
    "colored clothing, sharp detail, high resolution"
)
DEFAULT_NEGATIVE_PROMPT = (
    "black and white, grayscale, monochrome, desaturated, cartoon, anime, "
    "painting, illustration, oversaturated, neon colors, CGI, unrealistic "
    "skin, washed out, blurry, deformed, modern clothing"
)


@dataclass
class SDXLConfig:
    checkpoint: str = DEFAULT_CHECKPOINT
    controlnet_id: str = DEFAULT_CONTROLNET
    vae_id: str = DEFAULT_VAE
    positive_prompt: str = DEFAULT_POSITIVE_PROMPT
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    denoise: float = 0.72
    controlnet_scale: float = 0.60
    guidance_scale: float = 8.0
    num_steps: int = 36
    seed: int = 42
    color_boost: float = 1.18
    contrast_boost: float = 1.05


class SDXLService:
    """
    Pipeline B — SDXL + ControlNet (Tile) colorization.

    Requires:
        pip install diffusers>=0.25 transformers accelerate controlnet-aux

    Models (download once, then place at the paths in SDXLConfig):
        - juggernautXL_v9.safetensors  →  ComfyUI/models/checkpoints/
        - ControlNet loaded from HuggingFace automatically on first run
        - VAE loaded from HuggingFace automatically on first run
    """

    def __init__(self, config: Optional[SDXLConfig] = None) -> None:
        self.config = config or SDXLConfig()
        self._pipe = None

    def checkpoint_path(self) -> Path:
        return Path(self.config.checkpoint).resolve()

    def checkpoint_error(self) -> str | None:
        checkpoint = self.checkpoint_path()
        if checkpoint.exists():
            return None
        return (
            f"SDXL unavailable: checkpoint not found at {checkpoint}. "
            "Download juggernautXL_v9.safetensors from "
            "civitai.com/models/133005 and place it there."
        )

    # ── Lazy load ──────────────────────────────────────────────────────────────

    def _load(self) -> None:
        if self._pipe is not None:
            return

        try:
            from diffusers import (
                AutoencoderKL,
                ControlNetModel,
                StableDiffusionXLControlNetImg2ImgPipeline,
            )
        except ImportError as exc:
            raise RuntimeError(
                "SDXL dependencies are not installed. "
                "Run: pip install diffusers>=0.25 transformers accelerate controlnet-aux"
            ) from exc

        checkpoint = self.checkpoint_path()
        error = self.checkpoint_error()
        if error is not None:
            raise FileNotFoundError(error)

        print("Loading ControlNet…")
        controlnet = ControlNetModel.from_pretrained(
            self.config.controlnet_id,
            torch_dtype=torch.float16,
        )

        print("Loading VAE…")
        vae = AutoencoderKL.from_pretrained(
            self.config.vae_id,
            torch_dtype=torch.float16,
        )

        print(f"Loading SDXL checkpoint: {checkpoint.name}…")
        self._pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_single_file(
            str(checkpoint),
            controlnet=controlnet,
            vae=vae,
            torch_dtype=torch.float16,
        )
        self._pipe.to("cuda")
        print("SDXL pipeline ready ✓")

    # ── Public API ─────────────────────────────────────────────────────────────

    def colorize(
        self,
        image: Image.Image,
        *,
        positive_prompt: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        denoise: Optional[float] = None,
        controlnet_scale: Optional[float] = None,
        guidance_scale: Optional[float] = None,
        num_steps: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> Image.Image:
        from .service import colorize_image

        self._load()

        cfg = self.config
        rgb = image.convert("RGB")
        init_image = colorize_image(rgb)
        # Tile ControlNet uses the source image itself as the structural guide.
        control_image = rgb

        generator = torch.Generator("cuda").manual_seed(
            seed if seed is not None else cfg.seed
        )

        result = self._pipe(
            prompt=positive_prompt or cfg.positive_prompt,
            negative_prompt=negative_prompt or cfg.negative_prompt,
            image=init_image,
            control_image=control_image,
            strength=denoise if denoise is not None else cfg.denoise,
            controlnet_conditioning_scale=(
                controlnet_scale if controlnet_scale is not None else cfg.controlnet_scale
            ),
            guidance_scale=guidance_scale if guidance_scale is not None else cfg.guidance_scale,
            num_inference_steps=num_steps if num_steps is not None else cfg.num_steps,
            generator=generator,
        ).images[0]

        result = ImageEnhance.Color(result).enhance(cfg.color_boost)
        result = ImageEnhance.Contrast(result).enhance(cfg.contrast_boost)

        return result.convert("RGB")

    def colorize_file(
        self,
        source: Path,
        destination: Path,
        **kwargs,
    ) -> Path:
        image = Image.open(source).convert("RGB")
        output = self.colorize(image, **kwargs)
        destination.parent.mkdir(parents=True, exist_ok=True)
        output.save(destination)
        return destination


# ── Module-level convenience ──────────────────────────────────────────────────

_service: Optional[SDXLService] = None


def colorize_sdxl(
    image: Image.Image,
    **kwargs,
) -> Image.Image:
    global _service
    if _service is None:
        _service = SDXLService()
    return _service.colorize(image, **kwargs)


def get_sdxl_status() -> tuple[bool, str]:
    service = SDXLService()
    error = service.checkpoint_error()
    if error is not None:
        return False, error
    return True, "SDXL ready."
