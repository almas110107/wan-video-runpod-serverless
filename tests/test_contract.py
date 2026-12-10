import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from contract import native_size_for, output_size_for, parse_bool, validate_request
from cli_video_generator import CLIVideoGenerator
from model_downloader import ModelDownloader


class ModelDownloaderTests(unittest.TestCase):
    def test_rejects_unsupported_model_and_lora_claims(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "REQUIRE_NETWORK_VOLUME": "false", "RUNPOD_VOLUME_PATH": root,
            "MODEL_ROOT": str(Path(root) / "models"), "WAN_MODEL_TYPE": "T2V-A14B",
        }, clear=False):
            with self.assertRaises(ValueError):
                ModelDownloader().setup_models()

        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "REQUIRE_NETWORK_VOLUME": "false", "RUNPOD_VOLUME_PATH": root,
            "MODEL_ROOT": str(Path(root) / "models"), "WAN_MODEL_TYPE": "TI2V-5B",
            "LORA_URL_1": "https://example.test/untrusted.safetensors",
        }, clear=False):
            with self.assertRaises(ValueError):
                ModelDownloader().setup_models()

    def test_rejects_mutable_revision_and_model_root_outside_volume(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "REQUIRE_NETWORK_VOLUME": "false", "RUNPOD_VOLUME_PATH": root,
            "MODEL_ROOT": str(Path(root) / "models"), "HF_MODEL_REVISION": "main",
        }, clear=False):
            with self.assertRaises(ValueError):
                ModelDownloader()

        with tempfile.TemporaryDirectory() as volume, tempfile.TemporaryDirectory() as outside, patch.dict(os.environ, {
            "REQUIRE_NETWORK_VOLUME": "true", "RUNPOD_VOLUME_PATH": volume,
            "MODEL_ROOT": outside, "HF_MODEL_REVISION": "921dbaf3f1674a56f47e83fb80a34bac8a8f203e",
        }, clear=False), patch.object(Path, "is_mount", return_value=True):
            with self.assertRaises(RuntimeError):
                ModelDownloader()

    def test_accepts_only_verified_ti2v_setup_contract(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "REQUIRE_NETWORK_VOLUME": "false", "RUNPOD_VOLUME_PATH": root,
            "MODEL_ROOT": str(Path(root) / "models"), "WAN_MODEL_TYPE": "TI2V-5B",
            "LORA_URL_1": "",
        }, clear=False):
            downloader = ModelDownloader()
            with patch.object(downloader, "download_wan_model", return_value="/model"):
                info = downloader.setup_models()
            self.assertEqual(info["model_type"], "TI2V-5B")
            self.assertEqual(info["model_path"], "/model")


class ContractTests(unittest.TestCase):
    def test_valid_prompt_only_request(self):
        value = validate_request({"prompt": "Cinematic library", "resolution_preset": "720p"})
        self.assertNotIn("image", value)
        self.assertEqual(value["duration_seconds"], 5.0)
        self.assertEqual(value["fps"], 24)

    def test_rejects_unsupported_duration_fps_and_preset(self):
        for field, value in (("duration_seconds", 3), ("fps", 16), ("resolution_preset", "1080p")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_request({"prompt": "valid prompt", field: value})

    def test_rejects_large_or_invalid_prompt(self):
        with self.assertRaises(ValueError):
            validate_request({"prompt": "x"})
        with self.assertRaises(ValueError):
            validate_request({"prompt": "x" * 2001})

    def test_rejects_image_and_malformed_boolean(self):
        with self.assertRaises(ValueError):
            validate_request({"prompt": "valid prompt", "image": "base64"})
        with self.assertRaises(ValueError):
            parse_bool("treu")
        with self.assertRaises(ValueError):
            parse_bool("tru")

    def test_ti2v_native_and_delivery_sizes(self):
        self.assertEqual(native_size_for("TI2V-5B", "480p"), "1280*704")
        self.assertEqual(native_size_for("TI2V-5B", "720p"), "1280*704")
        self.assertEqual(output_size_for("480p"), (854, 480))
        self.assertEqual(output_size_for("720p"), (1280, 720))


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.model = root / "model"
        self.wan = root / "wan"
        self.model.mkdir()
        self.wan.mkdir()
        (self.wan / "generate.py").write_text("# test", encoding="utf-8")
        self.generator = CLIVideoGenerator(self.model, "TI2V-5B", self.wan)

    def tearDown(self):
        self.temp.cleanup()

    def command(self):
        return self.generator.build_generation_command(
            prompt="A book in a library",
            negative_prompt="blurry",
            native_size="1280*704",
            output_path=Path(self.temp.name) / "out.mp4",
            num_inference_steps=10,
            guidance_scale=4.5,
            seed=123,
        )

    def test_prompt_only_command_uses_real_wan_cli_names(self):
        cmd = self.command()
        self.assertNotIn("--image", cmd)
        self.assertIn("--base_seed", cmd)
        self.assertIn("--sample_steps", cmd)
        self.assertIn("--sample_guide_scale", cmd)
        self.assertIn("--negative_prompt", cmd)
        self.assertIn("--t5_cpu", cmd)
        self.assertNotIn("--seed", cmd)
        self.assertNotIn("--num_inference_steps", cmd)
        self.assertNotIn("--guidance_scale", cmd)
        self.assertEqual(cmd[cmd.index("--size") + 1], "1280*704")

    def test_temporal_output_validation(self):
        good = {"width": 854, "height": 480, "fps": 24.0, "frames": 121, "duration": 5.042}
        self.generator._validate_metadata(good, (854, 480))
        for field, value in (("fps", 23.0), ("frames", 120), ("duration", 4.0), ("width", 640)):
            bad = {**good, field: value}
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                self.generator._validate_metadata(bad, (854, 480))


if __name__ == "__main__":
    unittest.main()
