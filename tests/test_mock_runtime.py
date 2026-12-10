import base64
import shutil
import tempfile
import unittest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from cli_video_generator import CLIVideoGenerator, MockCLIVideoGenerator


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
class MockRuntimeTests(unittest.TestCase):
    def test_mock_matches_public_temporal_contract(self):
        result = MockCLIVideoGenerator().generate_video(
            prompt="contract test", resolution_preset="480p", fps=24
        )
        self.assertEqual(result["resolution"], "854x480")
        self.assertEqual(result["fps"], 24.0)
        self.assertEqual(result["frames"], 121)
        self.assertGreaterEqual(result["duration_seconds"], 4.9)
        self.assertLessEqual(result["duration_seconds"], 5.2)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mock.mp4"
            path.write_bytes(base64.b64decode(result["video_base64"], validate=True))
            metadata = CLIVideoGenerator._probe(path)
            CLIVideoGenerator._validate_metadata(metadata, (854, 480))


if __name__ == "__main__":
    unittest.main()
