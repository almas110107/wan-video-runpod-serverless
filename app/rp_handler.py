"""RunPod Serverless handler for the VidAI Wan2.2 TI2V-5B worker."""
from __future__ import annotations

import logging
import os

import runpod

from check_cuda import is_cuda_available
from cli_video_generator import create_cli_generator
from contract import parse_bool, validate_request
from model_downloader import ModelDownloader

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

generator = None
model_info = None


def initialize_models() -> None:
    """Initialize exactly one real model, or an explicit CPU-only mock.

    Production failures are fatal. The worker never silently falls back to mock output.
    """
    global generator, model_info
    use_mock = parse_bool(os.getenv("USE_MOCK_GENERATOR"), default=False)
    wan_repo_path = os.getenv("WAN_REPO_PATH", "/wan")

    if use_mock:
        logger.warning("USE_MOCK_GENERATOR=true: returning synthetic videos; no model/GPU is used")
        model_info = {"model_type": "mock", "model_revision": None}
        generator = create_cli_generator(use_mock=True, wan_repo_path=wan_repo_path)
        return

    if not is_cuda_available():
        raise RuntimeError("CUDA is required when USE_MOCK_GENERATOR=false")

    logger.info("Initializing pinned WAN 2.2 TI2V-5B model")
    model_info = ModelDownloader().setup_models()
    generator = create_cli_generator(
        model_path=model_info["model_path"],
        model_type=model_info["model_type"],
        use_mock=False,
        wan_repo_path=wan_repo_path,
    )
    logger.info("WAN worker initialized: %s @ %s", model_info["model_type"], model_info["model_revision"])


def handler(job):
    """Validate one 5-second request and return a base64 MP4 plus truthful metadata."""
    if generator is None:
        raise RuntimeError("Worker is not initialized")

    try:
        request = validate_request(job.get("input"))
        result = generator.generate_video(**request)
        return {
            **result,
            "prompt": request["prompt"],
            "requested_quality": request["resolution_preset"],
            "has_input_image": False,
            "model_type": model_info["model_type"],
            "model_revision": model_info.get("model_revision"),
            "mock": model_info["model_type"] == "mock",
        }
    except ValueError as exc:
        logger.warning("Invalid request: %s", exc)
        return {"error": str(exc), "error_type": "validation"}
    except Exception as exc:
        # No synthetic fallback: VidAI sees the error and refunds Stone.
        logger.exception("Generation failed")
        return {"error": str(exc), "error_type": "generation"}


initialize_models()
runpod.serverless.start({"handler": handler})
