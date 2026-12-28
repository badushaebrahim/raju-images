"""Local 4-bit quantized FLUX.2-klein-4B generator tuned for an 8 GB NVIDIA RTX 5060 GPU."""

import gc
import threading
from pathlib import Path
from PIL import Image
import torch
from diffusers import (
    BitsAndBytesConfig as DiffusersBnbConfig,
    Flux2KleinPipeline,
    Flux2Transformer2DModel,
)
from transformers import BitsAndBytesConfig as TransformersBnbConfig, Qwen3ForCausalLM

from app.config import (
    DEFAULT_CFG,
    DEFAULT_STEPS,
    DIFFUSION_MODEL,
    GEN_HEIGHT,
    GEN_WIDTH,
    IMAGES_DIR,
    JPEG_QUALITY,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
)

_pipe_lock = threading.Lock()
_pipe: Flux2KleinPipeline | None = None


def _get_pipeline() -> Flux2KleinPipeline:
    """Lazy-load 4-bit NF4 FLUX.2-klein-4B onto RTX 5060 (~5.1 GB VRAM total)."""
    global _pipe
    if _pipe is not None:
        return _pipe

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available in PyTorch; cannot run on RTX 5060.")

    te_bnb = TransformersBnbConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tr_bnb = DiffusersBnbConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    text_encoder = Qwen3ForCausalLM.from_pretrained(
        DIFFUSION_MODEL,
        subfolder="text_encoder",
        quantization_config=te_bnb,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    transformer = Flux2Transformer2DModel.from_pretrained(
        DIFFUSION_MODEL,
        subfolder="transformer",
        quantization_config=tr_bnb,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    pipe = Flux2KleinPipeline.from_pretrained(
        DIFFUSION_MODEL,
        text_encoder=text_encoder,
        transformer=transformer,
        torch_dtype=torch.bfloat16,
    )
    pipe.vae.to("cuda")
    if hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()

    _pipe = pipe
    return _pipe


def generate_image(
    prompt: str,
    output_path: Path,
    seed: int = 42,
    steps: int = DEFAULT_STEPS,
    guidance_scale: float = DEFAULT_CFG,
    **_ignored: object,
) -> Path:
    """Generate a single image and save it as an 800x569 RGB JPEG."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with _pipe_lock:
        pipe = _get_pipeline()
        generator = torch.Generator(device="cuda").manual_seed(int(seed))
        result = pipe(
            prompt=prompt,
            width=GEN_WIDTH,
            height=GEN_HEIGHT,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance_scale),
            generator=generator,
            max_sequence_length=512,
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
