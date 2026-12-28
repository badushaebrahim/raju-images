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

# FLUX.2-klein-4B (4-bit NF4 quantized) for accurate human physics, gravity, and equipment geometry.
DIFFUSION_MODEL = os.getenv("DIFFUSION_MODEL", "black-forest-labs/FLUX.2-klein-4B")
GEN_WIDTH = int(os.getenv("GEN_WIDTH", "832"))
GEN_HEIGHT = int(os.getenv("GEN_HEIGHT", "592"))
DEFAULT_STEPS = int(os.getenv("DEFAULT_STEPS", "8"))
DEFAULT_CFG = float(os.getenv("DEFAULT_CFG", "1.0"))
DEFAULT_IMAGES_PER_EXERCISE = int(os.getenv("DEFAULT_IMAGES_PER_EXERCISE", "3"))

OUTPUT_WIDTH = 800
OUTPUT_HEIGHT = 569
JPEG_QUALITY = 92

GITHUB_RAW_BASE = os.getenv(
    "GITHUB_RAW_BASE",
    "https://raw.githubusercontent.com/badushaebrahim/raju-images/main/images",
)

CHARACTER_ANCHOR = (
    "A single simplified smooth matte light-gray 3D mannequin fitness figure wearing plain dark-gray shorts, "
    "featureless smooth head with no hair, clean 3D anatomical sketch proportions with exactly two arms and two legs"
)
STYLE_SUFFIX = (
    "GymVisual-style minimalist 3D anatomical fitness illustration on a pure solid white background, "
    "soft neutral floor shadow under contact points, smooth 3D drawn render, "
    "natural human joint limits, realistic gravity, full body completely inside frame, no text or labels."
)
