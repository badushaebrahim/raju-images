# Raju Workout Images Pipeline

Local automated workout image generation pipeline using:
- **MongoDB** (`sample-workout-images.exercises`) as source of exercise `instructions` and `musclesTrained`
- **Ollama** (`qwen3.5:4b`) to craft consistent visual prompts strictly from `instructions` and `musclesTrained`
- **PyTorch CUDA + Diffusers (`FLUX.2-klein-4B`, 4-bit)** on local NVIDIA RTX 5060 GPU
- **FastAPI + Web UI** (`http://localhost:8000`) to review, search by `exerciseId`, edit prompts, regenerate & replace images, and push to GitHub

## Folder Structure
- `images/<exerciseId>/1.jpg`, `2.jpg`, `3.jpg` — Generated `800x569` JPEGs (served via `raw.githubusercontent.com`)
- `metadata/manifest.json` — Local prompt, seed, and generation history
- `app/` — Prompt builder, SDXL generator, MongoDB sync, and FastAPI server
- `static/` — Local evaluation & regeneration UI
