"""Lightweight request/model contract shared by the RunPod handler and generator.

No CUDA/ML imports here, so it can be tested locally and in CI.
"""
from __future__ import annotations

SUPPORTED_MODEL = "TI2V-5B"
SUPPORTED_PRESETS = {"480p", "720p"}
NATIVE_SIZES = {"horizontal": "1280*704", "vertical": "704*1280"}
OUTPUT_SIZES = {"480p": (854, 480), "720p": (1280, 720)}


TRUE_VALUES = {"1", "true", "yes", "on"}
FALSE_VALUES = {"0", "false", "no", "off"}


def parse_bool(value: str | bool | None, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in TRUE_VALUES:
        return True
    if normalized in FALSE_VALUES:
        return False
    raise ValueError(f"invalid boolean value: {value!r}")


def validate_prompt(value) -> str:
    if not isinstance(value, str):
        raise ValueError("prompt must be a string")
    prompt = value.strip()
    if len(prompt) < 3:
        raise ValueError("prompt must contain at least 3 characters")
    if len(prompt) > 2000:
        raise ValueError("prompt must not exceed 2000 characters")
    return prompt


def validate_request(input_data: dict) -> dict:
    if not isinstance(input_data, dict):
        raise ValueError("input must be an object")

    prompt = validate_prompt(input_data.get("prompt"))
    negative = input_data.get("negative_prompt") or ""
    if not isinstance(negative, str) or len(negative) > 2000:
        raise ValueError("negative_prompt must be a string up to 2000 characters")

    preset = input_data.get("resolution_preset", "480p")
    if preset not in SUPPORTED_PRESETS:
        raise ValueError("resolution_preset must be 480p or 720p")

    duration = float(input_data.get("duration_seconds", 5.0))
    if duration != 5.0:
        raise ValueError("this worker generates exactly 5-second segments")

    fps = int(input_data.get("fps", 24))
    if fps != 24:
        raise ValueError("this worker supports exactly 24 fps")

    steps = int(input_data.get("num_inference_steps", 50))
    if not 5 <= steps <= 50:
        raise ValueError("num_inference_steps must be between 5 and 50")

    guidance = float(input_data.get("guidance_scale", 5.0))
    if not 1.0 <= guidance <= 10.0:
        raise ValueError("guidance_scale must be between 1 and 10")

    seed = input_data.get("seed")
    if seed is not None:
        seed = int(seed)
        if seed < 0:
            raise ValueError("seed must be zero or greater")

    image = input_data.get("image")
    if image is not None:
        raise ValueError("image input is not supported by this prompt-only worker")

    return {
        "prompt": prompt,
        "negative_prompt": negative,
        "resolution_preset": preset,
        "duration_seconds": duration,
        "fps": fps,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "seed": seed,
    }


def native_size_for(model_type: str, preset: str) -> str:
    if model_type != SUPPORTED_MODEL:
        raise ValueError(f"unsupported WAN_MODEL_TYPE: {model_type}; use {SUPPORTED_MODEL}")
    if preset not in SUPPORTED_PRESETS:
        raise ValueError(f"unsupported resolution preset: {preset}")
    # TI2V-5B only supports 1280x704 horizontally. 480p/720p are delivery sizes after generation.
    return NATIVE_SIZES["horizontal"]


def output_size_for(preset: str) -> tuple[int, int]:
    try:
        return OUTPUT_SIZES[preset]
    except KeyError as exc:
        raise ValueError(f"unsupported resolution preset: {preset}") from exc
