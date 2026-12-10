# VidAI WAN 2.2 TI2V RunPod Worker

A narrow RunPod Serverless worker for **Wan2.2 TI2V-5B prompt-to-video**.
It creates exactly one native 5-second, 24 fps, 1280x704 segment and delivers it as:

- `480p`: 854x480 (scale + minimal padding)
- `720p`: 1280x720 (8 px top/bottom padding)

This fork intentionally removes unimplemented claims from the upstream repository: no LoRA, no VACE,
no arbitrary duration/fps, no square/vertical mode, and no silent fallback to a fake video.

## Safety contract

- Real initialization **fails closed**. It never silently returns mock output.
- Mock output is explicit: `mock: true`, `model_type: "mock"`, no CUDA/model download.
- Prompt-only API. `image` input is rejected in this first worker.
- Model repository is pinned to Hugging Face commit
  `921dbaf3f1674a56f47e83fb80a34bac8a8f203e`.
- Production requires a writable network volume; model files are validated before a completion marker is written.
- Output must be 121 frames, 24 fps, about 5.04 seconds, and the requested delivery dimensions.
- Base64 MP4 is limited to 7 MB raw by default. Object storage is required before production scale.

## RunPod requirements

### Mock contract test

- RunPod Hub test compute: `cpu3c-2-4` (2 vCPU / 4 GB), so GPU availability cannot block the mock.
- `USE_MOCK_GENERATOR=true`
- `REQUIRE_NETWORK_VOLUME=false`
- Any compatible GPU image can start, but no model/CUDA is used by the handler.

### First real test

- GPU pools: **AMPERE_24** (L4/A5000/RTX 3090, cheaper) with **ADA_24** (RTX 4090) fallback
- Network volume: **100 GB**, mounted at `/runpod-volume`
  - The pinned model repository is about 54 GB; 40 GB is not enough.
- `Active workers = 0`
- `Max workers = 1`
- `GPUs per worker = 1`
- `Idle timeout = 5 seconds`
- Initialization timeout: `7200` seconds for first model download
- Execution timeout: `1800` seconds
- Auto-pay: off during testing

Environment:

```env
WAN_MODEL_TYPE=TI2V-5B
USE_MOCK_GENERATOR=false
REQUIRE_NETWORK_VOLUME=true
RUNPOD_VOLUME_PATH=/runpod-volume
MODEL_ROOT=/runpod-volume/models
HF_MODEL_REVISION=921dbaf3f1674a56f47e83fb80a34bac8a8f203e
GENERATION_TIMEOUT_SECONDS=1800
MAX_OUTPUT_MB=7
```

Do not set `LORA_URL*`; LoRA application is not implemented.

## Request

```json
{
  "input": {
    "prompt": "Cinematic shot of a person reading a book in warm library light",
    "negative_prompt": "blurry, text, watermark",
    "resolution_preset": "480p",
    "duration_seconds": 5,
    "fps": 24,
    "num_inference_steps": 10,
    "guidance_scale": 5,
    "seed": 42
  }
}
```

For a quality run, raise `num_inference_steps` from `10` to `50` after the smoke test works.

## Successful response

```json
{
  "video_base64": "...",
  "resolution": "854x480",
  "fps": 24.0,
  "duration_seconds": 5.042,
  "frames": 121,
  "bytes": 1234567,
  "requested_quality": "480p",
  "model_type": "TI2V-5B",
  "model_revision": "921dbaf3f1674a56f47e83fb80a34bac8a8f203e",
  "mock": false
}
```

Errors return `{"error": "...", "error_type": "validation|generation"}`. VidAI treats mock or error
responses as failure and refunds Stone.

## Local lightweight validation

No GPU/model required:

```bash
python -m unittest discover -s tests -v
python -m py_compile app/*.py wan/generate.py wan/wan/utils/utils.py
```

A full real test requires a RunPod GPU. The repository's `.runpod/tests.json` is a mock contract test,
not evidence that real inference works.

## Known limitations before production

1. Every job starts a new WAN subprocess and reloads the model; benchmark the real cost before pricing.
2. `480p` and `720p` have the same GPU inference cost because both originate from native 1280x704.
3. Base64 responses are for the first smoke test only. Upload output directly to authenticated S3/R2 before production.
4. Concurrency must remain 1 until the subprocess lifecycle and storage path are load-tested.
5. Long VidAI videos still require segment continuity, assembly, audio merge, and durable object storage in the main app.
