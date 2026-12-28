"""Ollama-powered visual prompt builder using ONLY instructions and musclesTrained."""

import json
import re
from typing import Any
import httpx

from app.config import CHARACTER_ANCHOR, OLLAMA_MODEL, OLLAMA_URL, STYLE_SUFFIX

SYSTEM_PROMPT = """You are an expert fitness visual prompt writer for SDXL text-to-image generation.
Given ONLY an exercise's `instructions` list and `musclesTrained` list, output two short, concrete visual pose descriptions:
1. `pose_1`: The STARTING position of the exercise.
2. `pose_2`: The PEAK / END position of the exercise.

Rules:
- Start each pose with camera angle ("side view," or "three-quarter view,") followed by the exact body posture, surface/mat/bench/machine, limb angles, and grip from `instructions`.
- BOTH `pose_1` (starting position) and `pose_2` (peak contraction / hold) MUST stay faithful to `instructions` and explicitly repeat the body orientation and equipment so each pose is self-contained.
- Never invent a posture not stated in `instructions` and never repeat the word "Person".
- Write 18 to 25 words per pose, literal visual geometry only, no background/lighting/color/text words.
- Return STRICT JSON only with keys "pose_1" and "pose_2"."""


def _extract_json(text: str) -> dict[str, str]:
    """Parse JSON from Ollama output, tolerating fenced blocks."""
    cleaned = text.strip()
    fence = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(0)
    data = json.loads(cleaned)
    return {
        "pose_1": str(data.get("pose_1", "")).strip(),
        "pose_2": str(data.get("pose_2", "")).strip(),
    }


def _fallback_poses(instructions: list[str], muscles_trained: list[str]) -> dict[str, str]:
    """Deterministic fallback pose descriptions if Ollama output cannot be parsed."""
    start_hint = instructions[0] if instructions else "standing in starting workout stance"
    mid_hint = (
        instructions[min(3, len(instructions) - 1)]
        if instructions
        else "performing the peak contraction"
    )
    muscles = ", ".join(muscles_trained) if muscles_trained else "target muscles"
    return {
        "pose_1": (
            f"athlete in starting position: {start_hint}, "
            f"subtle glowing orange-red highlight on {muscles}"
        ),
        "pose_2": (
            f"athlete at peak contraction: {mid_hint}, "
            f"subtle glowing orange-red highlight on {muscles}"
        ),
    }


def build_sdxl_prompt(pose_description: str, muscles_trained: list[str], style_notes: str = "") -> str:
    """Wrap a pose description with the consistent 3D studio art-style specification."""
    muscles = ", ".join(muscles_trained) if muscles_trained else "active muscles"
    extra = f", {style_notes.strip()}" if style_notes.strip() else ""
    return (
        f"{pose_description.strip()}, {CHARACTER_ANCHOR}, "
        f"highlighted red-orange {muscles} muscles, {STYLE_SUFFIX}{extra}"
    )


def generate_pose_prompts(
    instructions: list[str],
    muscles_trained: list[str],
    style_notes: str = "",
    unload_after: bool = True,
) -> dict[str, str]:
    """Ask local Ollama to craft pose_1 and pose_2 SDXL prompts from instructions & musclesTrained."""
    user_payload = json.dumps(
        {
            "instructions": instructions,
            "musclesTrained": muscles_trained,
        },
        ensure_ascii=False,
    )

    body: dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "think": False,
        "format": "json",
        "keep_alive": "0s" if unload_after else "5m",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_payload},
        ],
        "options": {"temperature": 0.3},
    }

    poses: dict[str, str]
    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(f"{OLLAMA_URL}/api/chat", json=body)
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "")
            poses = _extract_json(content)
            if not poses["pose_1"] or not poses["pose_2"]:
                poses = _fallback_poses(instructions, muscles_trained)
    except Exception:
        poses = _fallback_poses(instructions, muscles_trained)

    return {
        "pose_1_scene": poses["pose_1"],
        "pose_2_scene": poses["pose_2"],
        "pose_1_prompt": build_sdxl_prompt(poses["pose_1"], muscles_trained, style_notes),
        "pose_2_prompt": build_sdxl_prompt(poses["pose_2"], muscles_trained, style_notes),
    }


def unload_ollama_model() -> None:
    """Explicitly release Ollama model from GPU VRAM before running SDXL."""
    try:
        with httpx.Client(timeout=15.0) as client:
            client.post(
                f"{OLLAMA_URL}/api/chat",
                json={"model": OLLAMA_MODEL, "messages": [], "keep_alive": 0},
            )
    except Exception:
        pass
