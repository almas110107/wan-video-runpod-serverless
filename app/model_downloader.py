"""Pinned, resumable WAN model download for the first TI2V production worker.

LoRA and unsupported model variants are deliberately disabled until they are implemented and tested.
"""
from __future__ import annotations

import logging
import os
import re
import subprocess
from pathlib import Path

from contract import SUPPORTED_MODEL, parse_bool

logger = logging.getLogger(__name__)

MODEL_REPO = "Wan-AI/Wan2.2-TI2V-5B"
# Audited Hugging Face revision (2025-08-07). Change deliberately, then rebuild/retest.
DEFAULT_REVISION = "921dbaf3f1674a56f47e83fb80a34bac8a8f203e"
REQUIRED_FILES = (
    "config.json",
    "Wan2.2_VAE.pth",
    "models_t5_umt5-xxl-enc-bf16.pth",
    "diffusion_pytorch_model-00001-of-00003.safetensors",
    "diffusion_pytorch_model-00002-of-00003.safetensors",
    "diffusion_pytorch_model-00003-of-00003.safetensors",
    "diffusion_pytorch_model.safetensors.index.json",
    "google/umt5-xxl/special_tokens_map.json",
    "google/umt5-xxl/spiece.model",
    "google/umt5-xxl/tokenizer.json",
    "google/umt5-xxl/tokenizer_config.json",
)


class ModelDownloader:
    def __init__(self):
        self.volume_root = Path(os.getenv("RUNPOD_VOLUME_PATH", "/runpod-volume"))
        self.models_dir = Path(os.getenv("MODEL_ROOT", str(self.volume_root / "models")))
        self.revision = os.getenv("HF_MODEL_REVISION", DEFAULT_REVISION).strip().lower()
        if not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("HF_MODEL_REVISION must be a full 40-character commit SHA")
        self.require_volume = parse_bool(os.getenv("REQUIRE_NETWORK_VOLUME"), default=True)
        self._validate_storage()

    def _validate_storage(self) -> None:
        volume = self.volume_root.resolve()
        model_root = self.models_dir.resolve()
        if self.require_volume:
            if not volume.is_mount():
                raise RuntimeError(
                    f"Network volume is not mounted at {volume}. "
                    "Attach a RunPod network volume (recommendation: 100 GB)."
                )
            if model_root != volume and volume not in model_root.parents:
                raise RuntimeError(f"MODEL_ROOT must be inside the mounted volume {volume}; got {model_root}")
        self.models_dir.mkdir(parents=True, exist_ok=True)
        probe = self.models_dir / ".write_test"
        try:
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
        except OSError as exc:
            raise RuntimeError(f"Model directory is not writable: {self.models_dir}") from exc

    @staticmethod
    def _invalid_files(model_path: Path) -> list[str]:
        invalid = []
        for name in REQUIRED_FILES:
            path = model_path / name
            if not path.is_file() or path.stat().st_size <= 0:
                invalid.append(name)
        return invalid

    def download_wan_model(self) -> str:
        # Revision-specific directory prevents an old marker from certifying files from another revision.
        model_path = self.models_dir / f"Wan2.2-TI2V-5B-{self.revision[:12]}"
        marker = model_path / ".download_complete"

        if marker.is_file() and marker.read_text(encoding="utf-8").strip() == self.revision and not self._invalid_files(model_path):
            logger.info("Pinned WAN model already available at %s", model_path)
            return str(model_path)

        model_path.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading %s at revision %s to %s", MODEL_REPO, self.revision, model_path)
        cmd = [
            "hf", "download", MODEL_REPO,
            "--revision", self.revision,
            "--local-dir", str(model_path),
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=7200)
            if result.stdout:
                logger.info("Hugging Face download: %s", result.stdout[-2000:])
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Model download failed: {exc.stderr[-2000:] if exc.stderr else exc}") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Model download exceeded 2 hours") from exc

        invalid = self._invalid_files(model_path)
        if invalid:
            raise RuntimeError(f"Model download is incomplete or corrupt; invalid: {', '.join(invalid)}")
        marker.write_text(self.revision, encoding="utf-8")
        logger.info("Model download verified and marked complete")
        return str(model_path)

    def setup_models(self) -> dict:
        model_type = os.getenv("WAN_MODEL_TYPE", SUPPORTED_MODEL)
        if model_type != SUPPORTED_MODEL:
            raise ValueError(f"Only {SUPPORTED_MODEL} is supported in this worker; got {model_type}")
        if any(key.startswith("LORA_URL") and value for key, value in os.environ.items()):
            raise ValueError("LoRA variables are set, but LoRA application is not implemented; remove LORA_URL* variables")
        return {
            "model_path": self.download_wan_model(),
            "model_type": model_type,
            "model_revision": self.revision,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(ModelDownloader().setup_models())
