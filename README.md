# ViT Deepfake Detection Component

A production-oriented FastAPI component for image and video deepfake detection.
It uses a fine-tuned Vision Transformer with lazy model loading, frame sampling,
confidence scores, a live-camera capture page, and a client-side 3D face-landmark preview.

## Run locally

```bash
cd identity-verification
python -m pip install -r requirements.txt
DEEPFAKE_MODEL_PATH=models/deepfake-vit \
python -m uvicorn app:app --host 127.0.0.1 --port 8080
```

The app loads `.env` from this project directory. Copy `.env.example` to `.env`
and adjust settings as needed. Relative model paths resolve from this project
directory.

The fine-tuned ViT weights (`models/deepfake-vit/model.safetensors`, 343 MB)
are excluded from this public repository because of GitHub's file-size limit
and unverified redistribution rights. Supply a checkpoint you are authorized to
use at `models/deepfake-vit` or point `DEEPFAKE_MODEL_PATH` to its location.
Without the weights, deepfake endpoints report the model as not ready.

```bash
DEEPFAKE_MODEL_PATH=models/deepfake-vit
DECA_MODEL_PATH=models/deca/deca_model.tar
INSIGHTFACE_ROOT=/absolute/path/to/insightface-models
DEEPSEEK_BASE_URL=http://127.0.0.1:11434
DEEPSEEK_MODEL=deepseek-r1
```

If `DECA_MODEL_PATH` is unset, the app uses `models/deca/deca_model.tar`. This
is a target location, not a bundled model. Obtain DECA/FLAME files through the
upstream project's access and license process, then put the checkpoint at that
path (or change the variable to its actual path). No DECA checkpoint is
included in Git. The checkpoint alone is not sufficient: the licensed DECA
`decalib` runtime and its required FLAME support assets must also be installed
locally. The upstream DECA setup uses older Python/PyTorch versions; use a
separate compatible environment and do not add restricted third-party code or
assets to this public repository. `/health` reports checkpoint and runtime
availability separately, and liveness returns HTTP 503 until both are
available. InsightFace downloads or resolves
the configured ArcFace model on first use. DeepSeek-R1 falls back to
deterministic evidence-based assessment text when its Ollama endpoint is
unavailable.

Open `http://127.0.0.1:8080/` to use the camera capture page. Camera access is
available on localhost or HTTPS in a supported browser. After you grant
permission and capture a frame, the browser loads MediaPipe Face Landmarker
and estimates 478 3D surface landmarks locally; the frame is not uploaded.
This is a landmark surface preview, not a complete 3D head reconstruction,
liveness check, or identity verification. Its model card lists identity
recognition and surveillance as out of scope, so do not use it to authenticate
or identify people. The model card lists Apache-2.0 licensing; review the
[model card](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker)
and your use requirements before deployment. Model and browser runtime assets
are loaded from public CDNs/Google Storage on first use, so the browser needs
internet access.

The model path must contain a Hugging Face `AutoModelForImageClassification`
checkpoint and its `id2label` mapping. `id2label` must distinguish fake,
synthetic, or spoof content from real/authentic content.

## API

- `GET /health` reports model readiness.
- `POST /v1/deepfake/image` accepts an image upload.
- `POST /v1/deepfake/video` accepts a video upload and samples frames.
- `POST /v1/faces/compare` compares reference and live photos with ArcFace.
- `POST /v1/liveness/assess` runs the server-side DECA adapter and requires a
  licensed DECA/FLAME checkpoint.
- `POST /v1/verify` performs the combined verification and risk assessment.

The DECA API endpoints remain unavailable until a valid DECA/FLAME checkpoint
and the DECA package are installed. The browser landmark preview does not call
these endpoints and does not provide liveness or identity results.

Example:

```bash
curl -F "file=@sample.jpg" http://127.0.0.1:8080/v1/deepfake/image
```

Example response:

```json
{
  "decision": "review",
  "deepfake_probability": 0.81,
  "confidence": 0.62,
  "threshold": 0.75,
  "model": "/absolute/path/to/fine-tuned-vit"
}
```
