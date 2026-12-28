"""End-to-end exercise generation and regeneration orchestrator (per-exerciseId folders)."""

from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import Any

from app import db, generator, manifest, prompt_builder
from app.config import (
    DEFAULT_CFG,
    DEFAULT_IMAGES_PER_EXERCISE,
    DEFAULT_STEPS,
    GITHUB_RAW_BASE,
    IMAGES_DIR,
)


def default_seed(exercise_id: str, pose_idx: int) -> int:
    """Deterministic seed per exerciseId + pose index."""
    digest = hashlib.sha256(f"{exercise_id}:{pose_idx}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def exercise_dir(exercise_id: str) -> Path:
    """Return folder images/<exerciseId>/."""
    return IMAGES_DIR / exercise_id


def file_path_for(exercise_id: str, pose_idx: int) -> Path:
    """Return local path images/<exerciseId>/<pose_idx>.jpg."""
    return exercise_dir(exercise_id) / f"{pose_idx}.jpg"


def cdn_url_for(exercise_id: str, pose_idx: int) -> str:
    """Return the raw.githubusercontent.com URL for an exercise pose JPEG."""
    return f"{GITHUB_RAW_BASE}/{exercise_id}/{pose_idx}.jpg"


def list_pose_files(exercise_id: str) -> list[int]:
    """Return sorted 1-based pose indices that exist on disk for an exerciseId."""
    folder = exercise_dir(exercise_id)
    if not folder.is_dir():
        return []
    indices = []
    for p in folder.glob("*.jpg"):
        if p.stem.isdigit():
            indices.append(int(p.stem))
    return sorted(indices)


def generate_for_exercise(
    exercise: dict[str, Any],
    num_poses: int = DEFAULT_IMAGES_PER_EXERCISE,
    style_notes: str = "",
    sync_mongo: bool = True,
) -> dict[str, Any]:
    """Generate N sequential pose images in images/<exerciseId>/ for a MongoDB document."""
    exercise_id = exercise["exerciseId"]
    num_poses = max(2, min(4, int(num_poses)))

    pose_prompts = prompt_builder.generate_pose_prompts(
        exercise=exercise,
        num_poses=num_poses,
        style_notes=style_notes,
        unload_after=True,
    )
    prompt_builder.unload_ollama_model()

    base_seed = default_seed(exercise_id, 1)
    poses_meta: dict[str, Any] = {}
    urls: list[str] = []

    for pose_idx, pdata in enumerate(pose_prompts, start=1):
        seed = base_seed + (pose_idx - 1)
        out_path = file_path_for(exercise_id, pose_idx)
        generator.generate_image(
            prompt=pdata["prompt"],
            output_path=out_path,
            seed=seed,
            steps=DEFAULT_STEPS,
            guidance_scale=DEFAULT_CFG,
        )
        url = cdn_url_for(exercise_id, pose_idx)
        urls.append(url)
        poses_meta[str(pose_idx)] = {
            "scene": pdata["scene"],
            "prompt": pdata["prompt"],
            "seed": seed,
            "steps": DEFAULT_STEPS,
            "guidance_scale": DEFAULT_CFG,
            "file": f"images/{exercise_id}/{pose_idx}.jpg",
            "cdn_url": url,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    entry = {
        "exerciseId": exercise_id,
        "name": exercise.get("name", ""),
        "category": exercise.get("category", ""),
        "bodyPart": exercise.get("bodyPart", ""),
        "equipment": exercise.get("equipment", ""),
        "primaryMuscles": exercise.get("primaryMuscles") or [],
        "secondaryMuscles": exercise.get("secondaryMuscles") or [],
        "instructions": exercise.get("instructions") or [],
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
    custom_context: dict[str, Any] | None = None,
    pose_prompts_override: dict[str, str] | None = None,
    seeds_override: dict[str, int] | None = None,
    steps: int = DEFAULT_STEPS,
    guidance_scale: float = DEFAULT_CFG,
    style_notes: str = "",
    recompute_from_ollama: bool = False,
    sync_mongo: bool = True,
) -> dict[str, Any]:
    """Regenerate selected poses (e.g. [1], [2], [1, 2, 3]) in images/<exerciseId>/ and replace files."""
    exercise = db.get_exercise(exercise_id)
    if not exercise:
        raise ValueError(f"Exercise '{exercise_id}' not found in MongoDB.")

    ctx = {**exercise, **(custom_context or {})}
    existing = manifest.get_entry(exercise_id) or {"exerciseId": exercise_id, "poses": {}}
    poses_meta = dict(existing.get("poses", {}))

    target_count = max(
        max(poses_to_regen),
        len(poses_meta) or DEFAULT_IMAGES_PER_EXERCISE,
    )

    ollama_poses: list[dict[str, str]] | None = None
    if recompute_from_ollama or not poses_meta:
        ollama_poses = prompt_builder.generate_pose_prompts(
            exercise=ctx,
            num_poses=target_count,
            style_notes=style_notes,
            unload_after=True,
        )
        prompt_builder.unload_ollama_model()

    primary = ctx.get("primaryMuscles") or ctx.get("musclesTrained") or []
    secondary = ctx.get("secondaryMuscles") or []
    overrides = pose_prompts_override or {}
    seeds = seeds_override or {}

    for pose_idx in poses_to_regen:
        key = str(pose_idx)
        prev = poses_meta.get(key, {})
        explicit = (overrides.get(key) or "").strip()

        if explicit:
            prompt = explicit
            scene = prev.get("scene", "")
        elif ollama_poses and pose_idx - 1 < len(ollama_poses):
            prompt = ollama_poses[pose_idx - 1]["prompt"]
            scene = ollama_poses[pose_idx - 1]["scene"]
        else:
            prompt = prev.get("prompt") or prompt_builder.build_flux_prompt(
                f"phase {pose_idx} of {ctx.get('name', 'exercise')}",
                primary,
                secondary,
                style_notes,
            )
            scene = prev.get("scene", "")

        seed = seeds.get(key)
        if seed is None:
            seed = prev.get("seed", default_seed(exercise_id, pose_idx))

        out_path = file_path_for(exercise_id, pose_idx)
        generator.generate_image(
            prompt=prompt,
            output_path=out_path,
            seed=int(seed),
            steps=steps,
            guidance_scale=guidance_scale,
        )

        poses_meta[key] = {
            "scene": scene,
            "prompt": prompt,
            "seed": int(seed),
            "steps": steps,
            "guidance_scale": guidance_scale,
            "file": f"images/{exercise_id}/{pose_idx}.jpg",
            "cdn_url": cdn_url_for(exercise_id, pose_idx),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    entry = {
        "exerciseId": exercise_id,
        "name": ctx.get("name", ""),
        "category": ctx.get("category", ""),
        "bodyPart": ctx.get("bodyPart", ""),
        "equipment": ctx.get("equipment", ""),
        "primaryMuscles": primary,
        "secondaryMuscles": secondary,
        "instructions": ctx.get("instructions") or [],
        "style_notes": style_notes,
        "poses": poses_meta,
    }
    manifest.upsert_entry(exercise_id, entry)

    if sync_mongo:
        urls = [cdn_url_for(exercise_id, idx) for idx in list_pose_files(exercise_id)]
        if urls:
            db.update_exercise_images(exercise_id, urls)

    return entry
