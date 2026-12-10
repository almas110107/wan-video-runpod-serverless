"""WAN CLI wrapper for a single-GPU RunPod Serverless worker.

Production scope: Wan2.2 TI2V-5B, prompt-only or optional image, one native 5-second/24fps
segment at 1280x704. Delivery output is post-processed to 854x480 or 1280x720.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from contract import native_size_for, output_size_for

logger = logging.getLogger(__name__)


class CLIVideoGenerator:
    def __init__(self, model_path, model_type="TI2V-5B", wan_repo_path="/wan"):
        self.model_path = Path(model_path)
        self.model_type = model_type
        self.wan_repo_path = Path(wan_repo_path)
        self.timeout = int(os.getenv("GENERATION_TIMEOUT_SECONDS", "1800"))
        self.max_output_bytes = int(float(os.getenv("MAX_OUTPUT_MB", "7")) * 1024 * 1024)
        if not self.model_path.is_dir():
            raise RuntimeError(f"Model path does not exist: {self.model_path}")
        if not (self.wan_repo_path / "generate.py").is_file():
            raise RuntimeError(f"WAN generate.py not found under {self.wan_repo_path}")

    def build_generation_command(
        self,
        *,
        prompt: str,
        negative_prompt: str,
        native_size: str,
        output_path: Path,
        num_inference_steps: int,
        guidance_scale: float,
        seed: int | None,
    ) -> list[str]:
        cmd = [
            "python", str(self.wan_repo_path / "generate.py"),
            "--task", "ti2v-5B",
            "--size", native_size,
            "--ckpt_dir", str(self.model_path),
            "--prompt", prompt,
            "--save_file", str(output_path),
            "--frame_num", "121",
            "--sample_steps", str(num_inference_steps),
            "--sample_guide_scale", str(guidance_scale),
            "--offload_model", "True",
            "--convert_model_dtype",
            # Official 24 GB TI2V command keeps T5 on CPU to avoid OOM.
            "--t5_cpu",
        ]
        if negative_prompt:
            cmd.extend(["--negative_prompt", negative_prompt])
        if seed is not None:
            cmd.extend(["--base_seed", str(seed)])
        return cmd

    def _run_generation(self, cmd: list[str]) -> None:
        env = os.environ.copy()
        env.update({
            "CUDA_VISIBLE_DEVICES": "0",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TOKENIZERS_PARALLELISM": "false",
        })
        logger.info("Starting WAN generation: task=ti2v-5B")
        try:
            result = subprocess.run(
                cmd,
                cwd=str(self.wan_repo_path),
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env,
                check=True,
            )
            if result.stdout:
                logger.info("WAN output tail: %s", result.stdout[-3000:])
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Video generation exceeded {self.timeout} seconds") from exc
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or str(exc))[-4000:]
            raise RuntimeError(f"WAN generation failed: {detail}") from exc

    @staticmethod
    def _postprocess(source: Path, target: Path, preset: str) -> tuple[int, int]:
        width, height = output_size_for(preset)
        # Native TI2V is 1280x704. Pad minimally to delivery aspect ratio; do not stretch faces.
        if preset == "720p":
            vf = "scale=1280:704:flags=lanczos,pad=1280:720:0:8:black"
        else:
            vf = "scale=854:-2:flags=lanczos,pad=854:480:(ow-iw)/2:(oh-ih)/2:black"
        cmd = [
            "ffmpeg", "-v", "error", "-y", "-i", str(source),
            "-an", "-vf", vf,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "25",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target),
        ]
        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"FFmpeg post-processing failed: {(exc.stderr or str(exc))[-2000:]}") from exc
        return width, height

    @staticmethod
    def _probe(path: Path) -> dict:
        cmd = [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames:format=duration",
            "-of", "json", str(path),
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True)
            data = json.loads(result.stdout)
            stream = data["streams"][0]
            rate = float(Fraction(stream.get("r_frame_rate", "0/1")))
            frames = int(stream.get("nb_read_frames", 0))
            return {
                "width": int(stream["width"]),
                "height": int(stream["height"]),
                "fps": rate,
                "frames": frames,
                "duration": float(data.get("format", {}).get("duration", 0)),
            }
        except Exception as exc:
            raise RuntimeError("Generated MP4 could not be validated by ffprobe") from exc

    @staticmethod
    def _validate_metadata(metadata: dict, expected_size: tuple[int, int]) -> None:
        if (metadata["width"], metadata["height"]) != expected_size:
            raise RuntimeError(f"Unexpected output resolution: {metadata['width']}x{metadata['height']}")
        if abs(metadata["fps"] - 24.0) > 0.01:
            raise RuntimeError(f"Unexpected output frame rate: {metadata['fps']}")
        if metadata["frames"] != 121:
            raise RuntimeError(f"Incomplete output: expected 121 frames, got {metadata['frames']}")
        if not 4.9 <= metadata["duration"] <= 5.2:
            raise RuntimeError(f"Unexpected output duration: {metadata['duration']:.3f} seconds")

    def generate_video(
        self,
        *,
        prompt: str,
        negative_prompt: str = "",
        resolution_preset: str = "480p",
        duration_seconds: float = 5.0,
        fps: int = 24,
        guidance_scale: float = 5.0,
        num_inference_steps: int = 50,
        seed: int | None = None,
        **_,
    ) -> dict:
        # Handler validates these too; keep generator safe when called directly.
        if duration_seconds != 5.0 or fps != 24:
            raise ValueError("TI2V worker supports exactly 5 seconds at 24 fps")

        job_dir = Path(tempfile.mkdtemp(prefix="wan_job_", dir="/tmp"))
        native_output = job_dir / "native.mp4"
        delivery_output = job_dir / f"delivery-{resolution_preset}.mp4"
        try:
            native_size = native_size_for(self.model_type, resolution_preset)
            cmd = self.build_generation_command(
                prompt=prompt,
                negative_prompt=negative_prompt,
                native_size=native_size,
                output_path=native_output,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                seed=seed,
            )
            self._run_generation(cmd)
            if not native_output.is_file() or native_output.stat().st_size == 0:
                raise RuntimeError("WAN did not create a valid output file")

            expected = self._postprocess(native_output, delivery_output, resolution_preset)
            metadata = self._probe(delivery_output)
            self._validate_metadata(metadata, expected)

            video_bytes = delivery_output.read_bytes()
            if len(video_bytes) > self.max_output_bytes:
                raise RuntimeError(
                    f"Encoded MP4 is {len(video_bytes) / 1024 / 1024:.1f} MB, above the "
                    f"{self.max_output_bytes / 1024 / 1024:.1f} MB base64 response limit. "
                    "Use object storage output before raising this limit."
                )
            return {
                "video_base64": base64.b64encode(video_bytes).decode("ascii"),
                "resolution": f"{metadata['width']}x{metadata['height']}",
                "fps": metadata["fps"],
                "duration_seconds": round(metadata["duration"], 3),
                "frames": metadata["frames"],
                "bytes": len(video_bytes),
            }
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)


class MockCLIVideoGenerator:
    """CPU-only mock for contract/API testing. Never downloads or reports a real model."""

    model_type = "mock"

    def generate_video(self, *, prompt: str, resolution_preset="480p", fps=24, **_) -> dict:
        width, height = output_size_for(resolution_preset)
        job_dir = Path(tempfile.mkdtemp(prefix="wan_mock_", dir="/tmp"))
        output = job_dir / "mock.mp4"
        try:
            # Exactly 121 frames at 24 fps (~5.04 s), matching the real TI2V contract.
            cmd = [
                "ffmpeg", "-v", "error", "-y",
                "-f", "lavfi", "-i", f"color=c=0x312e81:s={width}x{height}:r={fps}:d=6",
                "-frames:v", "121",
                "-vf", "drawtext=text='MOCK - NOT AI VIDEO':fontcolor=white:fontsize=30:x=(w-text_w)/2:y=(h-text_h)/2",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "30",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
            ]
            subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True)
            metadata = CLIVideoGenerator._probe(output)
            CLIVideoGenerator._validate_metadata(metadata, (width, height))
            data = output.read_bytes()
            return {
                "video_base64": base64.b64encode(data).decode("ascii"),
                "resolution": f"{width}x{height}",
                "fps": metadata["fps"],
                "duration_seconds": round(metadata["duration"], 3),
                "frames": metadata["frames"],
                "bytes": len(data),
            }
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)


def create_cli_generator(model_path="", model_type="TI2V-5B", use_mock=False, wan_repo_path="/wan"):
    if use_mock:
        return MockCLIVideoGenerator()
    return CLIVideoGenerator(model_path, model_type, wan_repo_path)
