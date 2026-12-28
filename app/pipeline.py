"""End-to-end exercise generation and regeneration orchestrator."""

from datetime import datetime, timezone
import hashlib
from typing import Any

from app import db, generator, manifest, prompt_builder
from app.config import (
    DEFAULT_CFG,
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_STEPS,
    GITHUB_RAW_BASE,
    IMAGES_DIR,
)


def default_seed(exercise_id: str, pose_idx: int) -> int:
    """Deterministic seed per exerciseId + pose so visual character stays consistent."""
    digest = hashlib.sha256(f"{exercise_id}:{pose_idx}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def cdn_url_for(exercise_id: str, pose_idx: int) -> str:
    """Return the raw.githubusercontent.com URL for an exercise pose JPEG."""
    return f"{GITHUB_RAW_BASE}/{exercise_id}-{pose_idx}.jpg"


def file_path_for(exercise_id: str, pose_idx: int):
    """Return local path images/<exerciseId>-<pose_idx>.jpg."""
    return IMAGES_DIR / f"{exercise_id}-{pose_idx}.jpg"


def generate_for_exercise(
    exercise: dict[str, Any],
    style_notes: str = "",
    sync_mongo: bool = True,
) -> dict[str, Any]:
    """Generate both pose 1 and pose 2 images for a single MongoDB exercise document."""
    exercise_id = exercise["exerciseId"]
    instructions = exercise.get("instructions") or []
    muscles_trained = exercise.get("musclesTrained") or []

    prompts = prompt_builder.generate_pose_prompts(
        instructions=instructions,
        muscles_trained=muscles_trained,
        style_notes=style_notes,
        unload_after=True,
    )
    prompt_builder.unload_ollama_model()

    # Use a shared base seed per exercise so pose 1 and pose 2 keep coherent subject appearance
    base_seed = default_seed(exercise_id, 1)
    poses_meta: dict[str, Any] = {}
    urls: list[str] = []

    for pose_idx in (1, 2):
        prompt = prompts[f"pose_{pose_idx}_prompt"]
        seed = base_seed if pose_idx == 1 else base_seed + 1
        out_path = file_path_for(exercise_id, pose_idx)
        generator.generate_image(
            prompt=prompt,
            output_path=out_path,
            negative_prompt=DEFAULT_NEGATIVE_PROMPT,
            seed=seed,
            steps=DEFAULT_STEPS,
            guidance_scale=DEFAULT_CFG,
        )
        url = cdn_url_for(exercise_id, pose_idx)
        urls.append(url)
        poses_meta[str(pose_idx)] = {
            "scene": prompts[f"pose_{pose_idx}_scene"],
            "prompt": prompt,
            "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
            "seed": seed,
            "steps": DEFAULT_STEPS,
            "guidance_scale": DEFAULT_CFG,
            "file": f"images/{exercise_id}-{pose_idx}.jpg",
            "cdn_url": url,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    entry = {
        "exerciseId": exercise_id,
        "instructions": instructions,
        "musclesTrained": muscles_trained,
        "style_notes": style_notes,
        "poses": poses_meta,
    }
    manifest.upsert_entry(exercise_id, entry)

    if sync_mongo:
        db.update_exercise_images(exercise_id, urls)

    return entry


def regenerate_exercise_poses(
    exercise_id: str,
    poses_to_regen: list[int],
    custom_instructions: list[str] | None = None,
    custom_muscles: list[str] | None = None,
    pose_1_prompt: str | None = None,
    pose_2_prompt: str | None = None,
    negative_prompt: str | None = None,
    seed_1: int | None = None,
    seed_2: int | None = None,
    steps: int = DEFAULT_STEPS,
    guidance_scale: float = DEFAULT_CFG,
    style_notes: str = "",
    recompute_from_ollama: bool = False,
    sync_mongo: bool = True,
) -> dict[str, Any]:
    """Regenerate selected poses (1, 2, or both) for an exerciseId and replace existing files."""
    exercise = db.get_exercise(exercise_id)
    if not exercise:
        raise ValueError(f"Exercise '{exercise_id}' not found in MongoDB.")

    existing = manifest.get_entry(exercise_id) or {
        "exerciseId": exercise_id,
        "instructions": exercise.get("instructions") or [],
        "musclesTrained": exercise.get("musclesTrained") or [],
        "poses": {},
    }

    instructions = custom_instructions if custom_instructions is not None else exercise.get("instructions") or []
    muscles_trained = custom_muscles if custom_muscles is not None else exercise.get("musclesTrained") or []

    ollama_prompts: dict[str, str] | None = None
    if recompute_from_ollama or not existing.get("poses"):
        ollama_prompts = prompt_builder.generate_pose_prompts(
            instructions=instructions,
            muscles_trained=muscles_trained,
            style_notes=style_notes,
            unload_after=True,
        )
        prompt_builder.unload_ollama_model()

    neg = (negative_prompt or "").strip() or DEFAULT_NEGATIVE_PROMPT
    poses_meta = existing.get("poses", {})

    for pose_idx in poses_to_regen:
        key = str(pose_idx)
        prev = poses_meta.get(key, {})
        explicit_prompt = pose_1_prompt if pose_idx == 1 else pose_2_prompt
        if explicit_prompt and explicit_prompt.strip():
            prompt = explicit_prompt.strip()
        elif ollama_prompts:
            prompt = ollama_prompts[f"pose_{pose_idx}_prompt"]
        else:
            prompt = prev.get("prompt") or prompt_builder.build_sdxl_prompt(
                f"pose {pose_idx}", muscles_trained, style_notes
            )

        explicit_seed = seed_1 if pose_idx == 1 else seed_2
        seed = explicit_seed if explicit_seed is not None else prev.get("seed", default_seed(exercise_id, pose_idx))

        out_path = file_path_for(exercise_id, pose_idx)
        generator.generate_image(
            prompt=prompt,
            output_path=out_path,
            negative_prompt=neg,
            seed=seed,
            steps=steps,
            guidance_scale=guidance_scale,
        )

        poses_meta[key] = {
            "scene": (
                ollama_prompts[f"pose_{pose_idx}_scene"]
                if ollama_prompts
                else prev.get("scene", "")
            ),
            "prompt": prompt,
            "negative_prompt": neg,
            "seed": seed,
            "steps": steps,
            "guidance_scale": guidance_scale,
            "file": f"images/{exercise_id}-{pose_idx}.jpg",
            "cdn_url": cdn_url_for(exercise_id, pose_idx),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    entry = {
        "exerciseId": exercise_id,
        "instructions": instructions,
        "musclesTrained": muscles_trained,
        "style_notes": style_notes,
        "poses": poses_meta,
    }
    manifest.upsert_entry(exercise_id, entry)

    if sync_mongo:
        urls = [cdn_url_for(exercise_id, idx) for idx in (1, 2) if file_path_for(exercise_id, idx).exists()]
        if urls:
            db.update_exercise_images(exercise_id, urls)

    return entry
