"""Ollama-powered biomechanics & physics-first visual prompt builder (GymVisual 3D style)."""

import json
import re
from typing import Any
import httpx

from app.config import (
    CHARACTER_ANCHOR,
    DEFAULT_IMAGES_PER_EXERCISE,
    OLLAMA_MODEL,
    OLLAMA_URL,
    STYLE_SUFFIX,
)

SYSTEM_PROMPT = """You are a biomechanics & 3D fitness storyboard director creating clean GymVisual-style 3D anatomical exercise illustrations.
Given an exercise's `name`, `category`, `bodyPart`, `equipment`, `primaryMuscles`, `secondaryMuscles`, and `instructions`, generate `num_poses` visually distinct, physically accurate keyframe descriptions (`1` = Start Position, `2` = Active Movement, `3` = Peak Contraction / Hold).

CRITICAL PHYSICS & LIMB-COUNT RULES:
1. Third person only ("the 3D figure", NEVER "you" or "your"). NEVER include idiomatic exercise names in the output.
2. `viewpoint`: Choose ONE consistent camera angle ("Side profile view" or "Three-quarter front view") for all poses.
3. `base_posture`: ONLY 6-14 words giving the exact body orientation, facing direction (face-up, face-down, upright), and surface (no arm/leg angles).
4. `description` (18-28 words per pose — concise, concrete visual geometry only, no abstract commentary like "maintaining balance" or "feeling a stretch"):
   - Account for all four limbs (left arm, right arm, left leg, right leg) with zero conflicts.
   - Follow `instructions` literally: if hands stay behind the head, keep both hands behind the head in every pose; if on hands and knees, keep palms under shoulders and supporting knee/shin on the mat.
   - If `equipment` is "body weight", write "bodyweight only" (no weights/machines); otherwise describe exact `equipment` geometry and grip.

Return STRICT JSON ONLY:
{
  "viewpoint": "...",
  "base_posture": "torso orientation and surface ONLY, no arm/leg positions",
  "poses": [
    {
      "phase": "Start position",
      "description": "..."
    }
  ]
}"""


AUDITOR_PROMPT = """You are a strict biomechanics & anatomy editor checking 3D fitness figure poses before image generation.
Given `instructions`, `equipment`, `viewpoint`, `base_posture`, and draft `poses`, fix EVERY error:
1. Ensure `base_posture` strictly matches ONLY the torso orientation and surface stated in `instructions`, with ZERO arm or leg positions. Remove any foreign posture that contradicts `instructions`.
2. Check EVERY pose for limb conflicts that cause extra limbs: each pose must give ONE unambiguous position for left arm, right arm, left leg, and right leg (total 2 arms, 2 legs).
3. Remove impossible/contradictory geometry or floating limbs (e.g., when hands and knees are both supporting weight on the floor in a tabletop stance, the torso MUST be horizontal parallel to the floor, NEVER upright or vertical; never write nonsensical phrases like 'grip on the air').
4. Ensure Pose 1, Pose 2, and Pose 3 show distinct chronological progression strictly matching `instructions` (for alternating left/right movements: Pose 1 = start, Pose 2 = first side active, Pose 3 = opposite side active).
5. Never include idiomatic exercise names.
Return STRICT JSON ONLY: {"viewpoint": "...", "base_posture": "...", "poses": [{"phase": "...", "description": "..."}]}."""


def _normalize_physics_text(exercise: dict[str, Any], text: str) -> str:
    """Fix common 4B-LLM physics slips deterministically."""
    joined_inst = " ".join(exercise.get("instructions") or []).lower()
    out = text
    if "all fours" in joined_inst or "hands and knees" in joined_inst:
        out = re.sub(
            r"all fours\s*\([^)]*\)",
            "kneeling on hands and knees with palms under shoulders and supporting knee and shin resting flat on the mat",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(
            r"\btorso\s+(is\s+)?(upright|vertical)\b",
            "torso horizontal parallel to the mat, facing downward",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(
            r"\bleft leg remains straight to support weight\b",
            "left knee remains bent and resting flat on the mat",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(
            r"\bboth arms are extended forward\b",
            "both arms are straight down with palms flat under the shoulders",
            out,
            flags=re.IGNORECASE,
        )
    return out


def _audit_poses(
    exercise: dict[str, Any],
    viewpoint: str,
    base_posture: str,
    raw_poses: list[dict[str, str]],
) -> tuple[str, str, list[dict[str, str]]]:
    """Run a fast physics & limb-consistency audit on draft poses via Ollama."""
    audit_payload = {
        "equipment": exercise.get("equipment", ""),
        "instructions": exercise.get("instructions") or [],
        "viewpoint": viewpoint,
        "base_posture": base_posture,
        "poses": raw_poses,
    }
    body: dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "think": False,
        "format": "json",
        "keep_alive": "5m",
        "messages": [
            {"role": "system", "content": AUDITOR_PROMPT},
            {"role": "user", "content": json.dumps(audit_payload, ensure_ascii=False)},
        ],
        "options": {"temperature": 0.1},
    }
    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(f"{OLLAMA_URL}/api/chat", json=body)
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "")
            cleaned = content.strip()
            fence = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if fence:
                cleaned = fence.group(0)
            data = json.loads(cleaned)
            new_vp = str(data.get("viewpoint", viewpoint)).strip() or viewpoint
            new_bp = str(data.get("base_posture", base_posture)).strip() or base_posture
            new_poses = data.get("poses") or []
            if len(new_poses) >= len(raw_poses):
                return new_vp, new_bp, new_poses[: len(raw_poses)]
    except Exception:
        pass
    return viewpoint, base_posture, raw_poses


def _extract_structured(text: str, num_poses: int) -> tuple[str, str, list[dict[str, str]]]:
    """Parse structured viewpoint, base_posture, and pose dicts from Ollama output."""
    cleaned = text.strip()
    fence = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(0)
    data = json.loads(cleaned)
    viewpoint = str(data.get("viewpoint", "Side profile view")).strip()
    base_posture = str(data.get("base_posture", "")).strip()
    raw_poses = data.get("poses") or []
    poses: list[dict[str, str]] = []
    for item in raw_poses[:num_poses]:
        if isinstance(item, dict) and str(item.get("description", "")).strip():
            poses.append(
                {
                    "phase": str(item.get("phase", "")).strip(),
                    "description": str(item.get("description", "")).strip(),
                }
            )
    return viewpoint, base_posture, poses


def _fallback_scenes(exercise: dict[str, Any], num_poses: int) -> list[str]:
    """Deterministic biomechanics-safe fallback if Ollama output fails."""
    name = exercise.get("name") or "workout exercise"
    equipment = exercise.get("equipment") or "body weight"
    instructions = exercise.get("instructions") or []
    equip_note = (
        "no weights or machines, bodyweight only"
        if equipment == "body weight"
        else f"using {equipment}"
    )
    out = []
    for i in range(num_poses):
        hint = instructions[min(i, len(instructions) - 1)] if instructions else name
        out.append(
            f"Side profile view: {CHARACTER_ANCHOR}, step {i + 1}: {hint}. "
            f"Equipment: {equip_note}. Body supported naturally under gravity."
        )
    return out


def build_flux_prompt(
    pose_description: str,
    primary_muscles: list[str],
    secondary_muscles: list[str],
    style_notes: str = "",
) -> str:
    """Assemble the complete GymVisual 3D sketch prompt with bright red muscle highlighting."""
    prim = ", ".join(primary_muscles) if primary_muscles else "target muscles"
    sec = ", ".join(secondary_muscles) if secondary_muscles else ""
    muscle_note = (
        f"Bright crimson-red anatomical muscle highlighting on {prim}"
        + (f" and subtle light-red shading on {sec}" if sec else "")
        + "."
    )
    extra = f" {style_notes.strip()}" if style_notes.strip() else ""
    return f"{pose_description.strip()} {muscle_note} {STYLE_SUFFIX}{extra}"


def generate_pose_prompts(
    exercise: dict[str, Any],
    num_poses: int = DEFAULT_IMAGES_PER_EXERCISE,
    style_notes: str = "",
    unload_after: bool = True,
) -> list[dict[str, str]]:
    """Ask local Ollama to craft N physics-grounded GymVisual 3D pose prompts from MongoDB context."""
    primary = exercise.get("primaryMuscles") or exercise.get("musclesTrained") or []
    secondary = exercise.get("secondaryMuscles") or []
    context_payload = {
        "num_poses": num_poses,
        "name": exercise.get("name", ""),
        "category": exercise.get("category", ""),
        "bodyPart": exercise.get("bodyPart", ""),
        "equipment": exercise.get("equipment", ""),
        "primaryMuscles": primary,
        "secondaryMuscles": secondary,
        "instructions": exercise.get("instructions") or [],
    }

    body: dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "think": False,
        "format": "json",
        "keep_alive": "5m",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(context_payload, ensure_ascii=False)},
        ],
        "options": {"temperature": 0.15},
    }

    scenes: list[str] = []
    try:
        with httpx.Client(timeout=180.0) as client:
            resp = client.post(f"{OLLAMA_URL}/api/chat", json=body)
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "")
            vp, bp, parsed_poses = _extract_structured(content, num_poses)
            if len(parsed_poses) >= num_poses:
                vp, bp, audited = _audit_poses(exercise, vp, bp, parsed_poses)
                prefix = f"{vp}: {CHARACTER_ANCHOR}" + (f", {bp.rstrip('.')}." if bp else ",")
                scenes = [
                    _normalize_physics_text(
                        exercise,
                        f"{prefix} {str(p.get('description', '')).strip()}",
                    )
                    for p in audited
                    if str(p.get("description", "")).strip()
                ]
    except Exception:
        scenes = []
    finally:
        if unload_after:
            unload_ollama_model()

    if len(scenes) < num_poses:
        scenes = _fallback_scenes(exercise, num_poses)

    return [
        {
            "scene": scene,
            "prompt": build_flux_prompt(scene, primary, secondary, style_notes),
        }
        for scene in scenes[:num_poses]
    ]


def unload_ollama_model() -> None:
    """Explicitly release Ollama model from GPU VRAM before running diffusion."""
    try:
        with httpx.Client(timeout=15.0) as client:
            client.post(
                f"{OLLAMA_URL}/api/chat",
                json={"model": OLLAMA_MODEL, "messages": [], "keep_alive": 0},
            )
    except Exception:
        pass
