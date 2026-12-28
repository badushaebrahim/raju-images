"""Local SDXL image generator tuned for an 8 GB NVIDIA RTX 5060 GPU."""

import gc
import threading
from pathlib import Path
from PIL import Image
import torch
from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, StableDiffusionXLPipeline

from app.config import (
    DEFAULT_CFG,
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_STEPS,
    DIFFUSION_MODEL,
    DIFFUSION_VAE,
    GEN_HEIGHT,
    GEN_WIDTH,
    IMAGES_DIR,
    JPEG_QUALITY,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
)

_pipe_lock = threading.Lock()
_pipe: StableDiffusionXLPipeline | None = None


def _get_pipeline() -> StableDiffusionXLPipeline:
    """Lazy-load the SDXL pipeline onto CUDA with 8 GB VRAM-safe settings."""
    global _pipe
    if _pipe is not None:
        return _pipe

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available in PyTorch; cannot run on RTX 5060.")

    vae = AutoencoderKL.from_pretrained(DIFFUSION_VAE, torch_dtype=torch.float16)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        DIFFUSION_MODEL,
        vae=vae,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        use_karras_sigmas=True,
    )
    # Keep 8 GB VRAM safe while maintaining fast GPU execution
    pipe.vae.enable_slicing()
    pipe.enable_model_cpu_offload()
    _pipe = pipe
    return _pipe


def generate_image(
    prompt: str,
    output_path: Path,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    seed: int = 42,
    steps: int = DEFAULT_STEPS,
    guidance_scale: float = DEFAULT_CFG,
) -> Path:
    """Generate a single image and save it as an 800x569 RGB JPEG."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with _pipe_lock:
        pipe = _get_pipeline()
        generator = torch.Generator(device="cuda").manual_seed(int(seed))
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=GEN_WIDTH,
            height=GEN_HEIGHT,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance_scale),
            generator=generator,
        )
        image: Image.Image = result.images[0].convert("RGB")

    resized = image.resize((OUTPUT_WIDTH, OUTPUT_HEIGHT), Image.Resampling.LANCZOS)
    tmp_path = output_path.with_suffix(".tmp.jpg")
    resized.save(tmp_path, format="JPEG", quality=JPEG_QUALITY, subsampling=0, optimize=True)
    tmp_path.replace(output_path)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return output_path
