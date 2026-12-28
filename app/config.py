"""Central configuration for the workout image generation pipeline."""

from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGES_DIR = BASE_DIR / "images"
METADATA_DIR = BASE_DIR / "metadata"
STATIC_DIR = BASE_DIR / "static"
MANIFEST_PATH = METADATA_DIR / "manifest.json"

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "sample-workout-images")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "exercises")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

# SDXL DreamShaper XL v2 Turbo produces crisp 3D semi-realistic anatomy in 8 steps,
# or override DIFFUSION_MODEL to stabilityai/stable-diffusion-xl-base-1.0.
DIFFUSION_MODEL = os.getenv("DIFFUSION_MODEL", "Lykon/dreamshaper-xl-v2-turbo")
DIFFUSION_VAE = os.getenv("DIFFUSION_VAE", "madebyollin/sdxl-vae-fp16-fix")
GEN_WIDTH = int(os.getenv("GEN_WIDTH", "1024"))
GEN_HEIGHT = int(os.getenv("GEN_HEIGHT", "728"))
DEFAULT_STEPS = int(os.getenv("DEFAULT_STEPS", "10"))
DEFAULT_CFG = float(os.getenv("DEFAULT_CFG", "2.5"))

OUTPUT_WIDTH = 800
OUTPUT_HEIGHT = 569
JPEG_QUALITY = 90

GITHUB_RAW_BASE = os.getenv(
    "GITHUB_RAW_BASE",
    "https://raw.githubusercontent.com/badushaebrahim/raju-images/main/images",
)

CHARACTER_ANCHOR = "single adult male athlete in black sleeveless top and black shorts"
STYLE_SUFFIX = "3D CGI fitness illustration, plain light-gray studio background, full body in frame"

DEFAULT_NEGATIVE_PROMPT = (
    "multiple people, two men, duplicate, photo, watermark, text, label, split screen, "
    "cropped body, extra limbs, detached limb, deformed anatomy, extra fingers, blurry"
)
