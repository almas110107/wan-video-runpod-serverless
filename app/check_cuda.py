"""CUDA availability check. PyTorch is imported lazily so CPU-only mock mode can start without it."""
import glob
import logging
import os
import subprocess

logger = logging.getLogger(__name__)


def _get_cuda_versions() -> list[str]:
    versions = []
    try:
        output = subprocess.check_output(["nvcc", "--version"], stderr=subprocess.STDOUT, timeout=10)
        versions.append(output.decode(errors="replace"))
    except Exception:
        versions.extend(path for path in glob.glob("/usr/local/cuda*") if os.path.exists(path))
    return versions or ["CUDA not found"]


def is_cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        logger.error("PyTorch is not installed")
        return False
    if not torch.cuda.is_available():
        logger.error("CUDA is not available: %s", _get_cuda_versions())
        return False
    logger.info("CUDA available; device capability: %s", torch.cuda.get_device_capability())
    return True
