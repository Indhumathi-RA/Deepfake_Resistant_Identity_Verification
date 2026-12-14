import asyncio
import io
import os
import tempfile
import uuid
from pathlib import Path
from typing import Annotated, Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from deepfake_detector import VitDeepfakeDetector
from biometric_provider import ArcFaceProvider
from deca_provider import DecaLivenessProvider
from risk_provider import DeepSeekRiskProvider


PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

MODEL_PATH = os.getenv("DEEPFAKE_MODEL_PATH", "").strip()
if MODEL_PATH:
    model_path = Path(MODEL_PATH).expanduser()
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    MODEL_PATH = str(model_path.resolve())
DEFAULT_DECA_MODEL_PATH = "models/deca/deca_model.tar"
DECA_MODEL_PATH = os.getenv("DECA_MODEL_PATH", DEFAULT_DECA_MODEL_PATH).strip()
deca_path = Path(DECA_MODEL_PATH).expanduser()
if not deca_path.is_absolute():
    deca_path = PROJECT_ROOT / deca_path
DECA_MODEL_PATH = str(deca_path.resolve())
REVIEW_THRESHOLD = float(os.getenv("DEEPFAKE_REVIEW_THRESHOLD", "0.75"))
FRAME_INTERVAL_SECONDS = float(os.getenv("DEEPFAKE_FRAME_INTERVAL_SECONDS", "1.0"))
MAX_VIDEO_SECONDS = float(os.getenv("DEEPFAKE_MAX_VIDEO_SECONDS", "20.0"))

if not 0.0 <= REVIEW_THRESHOLD <= 1.0:
    raise RuntimeError("DEEPFAKE_REVIEW_THRESHOLD must be between 0 and 1.")

app = FastAPI(
    title="ViT Deepfake Detection",
    description="Fine-tuned Vision Transformer image and video deepfake detection.",
    version="1.0.0",
)
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

detector = VitDeepfakeDetector(MODEL_PATH)
arcface = ArcFaceProvider(
    model_name=os.getenv("ARCFACE_MODEL_NAME", "buffalo_l"),
    insightface_root=os.getenv("INSIGHTFACE_ROOT", "").strip() or None,
)
deca = DecaLivenessProvider(
    model_path=DECA_MODEL_PATH,
)
risk_provider = DeepSeekRiskProvider(
    base_url=os.getenv("DEEPSEEK_BASE_URL", "http://127.0.0.1:11434"),
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-r1"),
)


class FrameResult(BaseModel):
    timestamp_seconds: float
    deepfake_probability: float = Field(ge=0.0, le=1.0)


class DetectionResult(BaseModel):
    decision: str
    deepfake_probability: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    model: str | None
    frame_results: list[FrameResult] | None = None


class FaceMatchResult(BaseModel):
    similarity: float = Field(ge=-1.0, le=1.0)
    match: bool
    threshold: float


class LivenessResult(BaseModel):
    liveness_score: float = Field(ge=0.0, le=1.0)
    liveness_verified: bool
    reconstruction_ready: bool
    details: dict[str, object]


class RiskAssessment(BaseModel):
    decision: Literal["recommend_approval", "manual_review", "recommend_rejection"]
    risk_level: Literal["low", "medium", "high"]
    risk_score: float = Field(ge=0.0, le=1.0)
    explanation: str
    key_findings: list[str]
    recommended_action: str
    model_recommendation: Literal[
        "recommend_approval",
        "manual_review",
        "recommend_rejection",
    ] | None
    recommendation_conflict: bool | None
    report_status: Literal["generated", "fallback", "review_conflict"]
    report_error: str | None
    human_review_required: bool


class VerificationResult(BaseModel):
    verification_id: str
    status: str
    face_match: FaceMatchResult
    deepfake: DetectionResult
    liveness: LivenessResult
    risk_assessment: RiskAssessment


def require_ready() -> None:
    if not detector.ready:
        raise HTTPException(
            status_code=503,
            detail="Deepfake model is not configured. Set DEEPFAKE_MODEL_PATH.",
        )


def read_image(contents: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image.load()
        return image
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc


def make_result(probability: float, frame_results: list[FrameResult] | None = None) -> DetectionResult:
    probability = float(np.clip(probability, 0.0, 1.0))
    decision = "review" if probability >= REVIEW_THRESHOLD else "likely_real"
    confidence = abs(probability - 0.5) * 2.0
    return DetectionResult(
        decision=decision,
        deepfake_probability=round(probability, 6),
        confidence=round(confidence, 6),
        threshold=REVIEW_THRESHOLD,
        model=MODEL_PATH or None,
        frame_results=frame_results,
    )


def validate_image_upload(file: UploadFile, contents: bytes) -> None:
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MB limit.")


@app.get("/", include_in_schema=False)
def identity_capture_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "deepfake": {
            "ready": detector.ready,
            "model": MODEL_PATH or None,
        },
        "arcface": {
            "ready": arcface.ready,
            "model": arcface.model_name,
        },
        "deca": {
            "ready": deca.ready,
            "model": deca.model_path or None,
            "checkpoint_present": deca.checkpoint_present,
            "runtime_available": deca.runtime_available,
        },
        "risk": {
            "framework": risk_provider.framework,
            "model": risk_provider.model,
            "endpoint": risk_provider.base_url,
        },
    }


@app.post("/v1/deepfake/image", response_model=DetectionResult)
async def detect_image(file: Annotated[UploadFile, File(description="JPEG or PNG image")]) -> DetectionResult:
    require_ready()
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MB limit.")
    probability = detector.predict(read_image(contents))
    return make_result(probability)


@app.post("/v1/deepfake/video", response_model=DetectionResult)
async def detect_video(file: Annotated[UploadFile, File(description="MP4, MOV, or WebM video")]) -> DetectionResult:
    require_ready()
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded video is empty.")
    if len(contents) > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Video exceeds the 50 MB limit.")

    suffix = Path(file.filename or "").suffix.lower() or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
        temporary.write(contents)
        video_path = temporary.name

    frame_results: list[FrameResult] = []
    capture = cv2.VideoCapture(video_path)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0
        frame_step = max(1, int(round(fps * FRAME_INTERVAL_SECONDS)))
        frame_number = 0

        while capture.isOpened():
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = frame_number / fps
            if timestamp > MAX_VIDEO_SECONDS:
                break
            if frame_number % frame_step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
                probability = detector.predict(image)
                frame_results.append(
                    FrameResult(
                        timestamp_seconds=round(timestamp, 3),
                        deepfake_probability=round(float(probability), 6),
                    )
                )
            frame_number += 1
    finally:
        capture.release()
        os.unlink(video_path)

    if not frame_results:
        raise HTTPException(status_code=400, detail="No decodable frames were found in the video.")

    probabilities = np.asarray([frame.deepfake_probability for frame in frame_results])
    aggregate_probability = float(np.mean(probabilities) + 0.5 * np.max(probabilities)) / 1.5
    return make_result(aggregate_probability, frame_results)


@app.post("/v1/faces/compare", response_model=FaceMatchResult)
async def compare_faces(
    reference: Annotated[UploadFile, File(description="Reference identity photo")],
    live: Annotated[UploadFile, File(description="Live selfie")],
    threshold: float = 0.45,
) -> FaceMatchResult:
    if not 0.0 <= threshold <= 1.0:
        raise HTTPException(status_code=422, detail="threshold must be between 0 and 1.")
    reference_contents = await reference.read()
    live_contents = await live.read()
    validate_image_upload(reference, reference_contents)
    validate_image_upload(live, live_contents)
    try:
        similarity, matched = arcface.compare(
            read_image(reference_contents),
            read_image(live_contents),
            threshold=threshold,
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return FaceMatchResult(similarity=similarity, match=matched, threshold=threshold)


@app.post("/v1/liveness/assess", response_model=LivenessResult)
async def assess_liveness(
    selfie: Annotated[UploadFile, File(description="Live selfie")],
    threshold: float = 0.55,
) -> LivenessResult:
    if not 0.0 <= threshold <= 1.0:
        raise HTTPException(status_code=422, detail="threshold must be between 0 and 1.")
    if not deca.ready:
        raise HTTPException(status_code=503, detail=deca.unavailable_reason())
    contents = await selfie.read()
    validate_image_upload(selfie, contents)
    try:
        score, verified, details = deca.assess(
            read_image(contents),
            threshold=threshold,
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return LivenessResult(
        liveness_score=score,
        liveness_verified=verified,
        reconstruction_ready=details["reconstruction_ready"],
        details=details,
    )


@app.post("/v1/verify", response_model=VerificationResult)
async def verify_identity(
    reference: Annotated[UploadFile, File(description="Reference identity photo")],
    selfie: Annotated[UploadFile, File(description="Live selfie")],
    video: Annotated[UploadFile | None, File(description="Optional short liveness video")] = None,
) -> VerificationResult:
    reference_contents = await reference.read()
    selfie_contents = await selfie.read()
    validate_image_upload(reference, reference_contents)
    validate_image_upload(selfie, selfie_contents)
    if not detector.ready:
        raise HTTPException(status_code=503, detail="Configure DEEPFAKE_MODEL_PATH.")
    if not deca.ready:
        raise HTTPException(status_code=503, detail=deca.unavailable_reason())

    reference_image = read_image(reference_contents)
    selfie_image = read_image(selfie_contents)

    try:
        similarity, face_match = arcface.compare(reference_image, selfie_image)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Face verification failed: {exc}") from exc

    deepfake_probability = detector.predict(selfie_image)
    deepfake = make_result(deepfake_probability)

    liveness_score, liveness_verified, liveness_details = deca.assess(selfie_image)
    liveness = LivenessResult(
        liveness_score=liveness_score,
        liveness_verified=liveness_verified,
        reconstruction_ready=liveness_details["reconstruction_ready"],
        details=liveness_details,
    )

    if video is not None:
        video_result = await detect_video(video)
        deepfake_probability = max(deepfake_probability, video_result.deepfake_probability)
        deepfake = make_result(deepfake_probability)

    risk = await asyncio.to_thread(
        risk_provider.assess,
        face_similarity=similarity,
        face_match=face_match,
        deepfake_probability=deepfake_probability,
        liveness_score=liveness_score,
    )
    risk_assessment = RiskAssessment(**risk)

    return VerificationResult(
        verification_id=f"ivr_{uuid.uuid4().hex}",
        status="review",
        face_match=FaceMatchResult(
            similarity=similarity,
            match=face_match,
            threshold=0.45,
        ),
        deepfake=deepfake,
        liveness=liveness,
        risk_assessment=risk_assessment,
    )
