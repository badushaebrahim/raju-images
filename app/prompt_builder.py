"""Ollama-powered biomechanics & physics-first visual prompt builder."""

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

SYSTEM_PROMPT = """You are a biomechanics & 3D fitness storyboard director.
Given an exercise's `name`, `category`, `bodyPart`, `equipment`, `primaryMuscles`, `secondaryMuscles`, and `instructions`, generate `num_poses` visually distinct, sequential keyframe descriptions (`1` = Start Position, `2` = Active Movement / Twist, `3` = Peak Hold / Opposite Side).

CRITICAL PHYSICS & COHERENCE RULES:
1. Third person only ("the athlete", "his knees", NEVER "you" or "your"). NEVER include idiomatic exercise names (like "air bike" or "bicycle") in the output.
2. `viewpoint`: Choose ONE consistent camera angle ("Side profile view" for floor/mat exercises, or "Three-quarter front view" for standing/machine exercises) for all poses.
3. Each pose's `description` (35-55 words) MUST follow this exact order and NEVER contradict itself:
   - First: state the athlete's full body orientation and what touches the floor, dark-gray mat, bench, or machine seat under gravity (and explicitly say if feet are lifted in the air).
   - Second: state the exact arm, hand, elbow, knee, and foot angles for THAT single phase only (every pose must be noticeably different: Phase 1 start, Phase 2 movement/first side, Phase 3 peak stretch or opposite side).
   - Third: if `equipment` is "body weight", state "no weights or machines"; otherwise describe the exact `equipment` geometry, anchor, and natural grip under gravity.

Return STRICT JSON ONLY:
{
  "viewpoint": "...",
  "base_posture": "short shared posture + surface contact phrase (e.g., lying flat on his back on a dark-gray exercise mat, or kneeling on hands and knees on a dark-gray exercise mat, or standing upright on a flat gray studio floor)",
  "poses": [
    {
      "phase": "Start position",
      "description": "..."
    }
  ]
}"""


AUDITOR_PROMPT = """You are a strict biomechanics & physics editor.
Given `instructions`, `equipment`, `viewpoint`, `base_posture`, and draft `poses`, fix ANY physical, anatomical, or logical error:
1. Ensure `base_posture` accurately states the main body orientation & surface contact from `instructions` (note: "on all fours" means kneeling on hands and knees with straight arms, NEVER lying flat/prone).
2. Remove contradictory geometry (never say "vertical and parallel to the floor", never say "straight with knee bent 90 degrees", never say "torso flat against the surface" for a hands-and-knees pose, never claim a knee is grounded if legs are lifted in the air).
3. Ensure Pose 1, Pose 2, and Pose 3 clearly show distinct sequential progression matching `instructions` (for alternating exercises: Pose 1 = start position, Pose 2 = right side crunch/extension, Pose 3 = opposite left side crunch/extension).
4. Never include idiomatic names (like "air bike").
Return STRICT JSON ONLY: {"viewpoint": "...", "base_posture": "...", "poses": [{"phase": "...", "description": "..."}]}."""


def _audit_poses(
    exercise: dict[str, Any],
    viewpoint: str,
    base_posture: str,
    raw_poses: list[dict[str, str]],
) -> tuple[str, str, list[dict[str, str]]]:
    """Run a fast physics & consistency audit on draft poses via Ollama."""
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
            f"Side profile view: {CHARACTER_ANCHOR} on a dark-gray mat, step {i + 1}: {hint}. "
            f"Equipment: {equip_note}. Body supported naturally under gravity."
        )
    return out


def build_flux_prompt(
    pose_description: str,
    primary_muscles: list[str],
    secondary_muscles: list[str],
    style_notes: str = "",
) -> str:
    """Assemble the complete Flux2-Klein prompt with consistent character, muscles, and studio style."""
    prim = ", ".join(primary_muscles) if primary_muscles else "target muscles"
    sec = ", ".join(secondary_muscles) if secondary_muscles else ""
    muscle_note = (
        f"Visible anatomical muscle engagement on {prim}"
        + (f" and {sec}" if sec else "")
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
    """Ask local Ollama to craft N physics-grounded sequential pose prompts from full MongoDB context."""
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
                    f"{prefix} {str(p.get('description', '')).strip()}"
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
