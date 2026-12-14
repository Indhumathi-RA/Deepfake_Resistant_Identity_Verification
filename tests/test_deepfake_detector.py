import importlib.util
import io
from pathlib import Path
import sys

from fastapi.testclient import TestClient
from PIL import Image


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
sys.path.insert(0, str(APP_PATH.parent))
from deca_provider import DecaLivenessProvider

SPEC = importlib.util.spec_from_file_location("identity_deepfake_app", APP_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

client = TestClient(MODULE.app)


def test_health_reports_unconfigured_model() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["deepfake"]["ready"] is False


def test_image_endpoint_requires_configured_model() -> None:
    response = client.post(
        "/v1/deepfake/image",
        files={"file": ("sample.jpg", b"not-a-real-image", "image/jpeg")},
    )
    assert response.status_code == 503


def test_integrated_health_reports_components() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert "deepfake" in body
    assert "arcface" in body
    assert "deca" in body
    assert "checkpoint_present" in body["deca"]
    assert "runtime_available" in body["deca"]
    assert "risk" in body
    assert body["risk"]["framework"] == "LangGraph"


def test_verify_returns_recommendation_for_human_review(monkeypatch) -> None:
    monkeypatch.setattr(MODULE.detector, "ready", True)
    monkeypatch.setattr(MODULE.detector, "predict", lambda image: 0.10)
    monkeypatch.setattr(MODULE.arcface, "compare", lambda *args, **kwargs: (0.91, True))
    monkeypatch.setattr(MODULE.deca, "ready", True)
    monkeypatch.setattr(
        MODULE.deca,
        "assess",
        lambda *args, **kwargs: (
            0.88,
            True,
            {"reconstruction_ready": True, "mesh": {}},
        ),
    )
    monkeypatch.setattr(
        MODULE.risk_provider,
        "assess",
        lambda **kwargs: {
            "decision": "recommend_approval",
            "risk_level": "low",
            "risk_score": 0.12,
            "explanation": "Generated report.",
            "key_findings": ["The signals indicate low risk."],
            "recommended_action": "A human reviewer may consider approval.",
            "model_recommendation": "recommend_approval",
            "recommendation_conflict": False,
            "report_status": "generated",
            "report_error": None,
            "human_review_required": True,
        },
    )

    image_buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(image_buffer, format="JPEG")
    image_contents = image_buffer.getvalue()
    response = client.post(
        "/v1/verify",
        files={
            "reference": ("reference.jpg", image_contents, "image/jpeg"),
            "selfie": ("selfie.jpg", image_contents, "image/jpeg"),
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "review"
    assert body["risk_assessment"]["decision"] == "recommend_approval"
    assert body["risk_assessment"]["human_review_required"] is True
    assert body["risk_assessment"]["report_status"] == "generated"


def test_capture_page_and_assets_are_served() -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "Reference identity photo" in page.text
    assert "Always require human review" in page.text

    script = client.get("/static/capture.js")
    assert script.status_code == 200
    assert "getUserMedia" in script.text
    assert "detectForVideo(video, timestamp)" in script.text
    assert "eyeAspectRatio" in script.text
    assert "triangulateEdges" in script.text
    assert "drawTexturedTriangle" in script.text
    assert 'postForm("/v1/faces/compare"' in script.text
    assert 'postForm("/v1/deepfake/video"' in script.text
    assert "SURFACE TRIANGLES" in page.text
    assert "textured 3D face surface" in page.text
    assert "Browser challenges can be spoofed" in page.text


def test_mesh_payload_is_bounded_and_uses_compact_vertex_indices() -> None:
    mesh = DecaLivenessProvider._mesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
        faces=[[0, 1, 2], [1, 3, 2]],
        max_faces=1,
    )

    assert mesh == {
        "vertices": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "faces": [[0, 1, 2]],
    }


def test_liveness_endpoint_reports_missing_deca_model(monkeypatch) -> None:
    monkeypatch.setattr(MODULE.deca, "checkpoint_present", False)
    monkeypatch.setattr(MODULE.deca, "runtime_available", False)
    monkeypatch.setattr(MODULE.deca, "ready", False)
    response = client.post(
        "/v1/liveness/assess",
        files={"selfie": ("capture.jpg", b"image", "image/jpeg")},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Configure DECA_MODEL_PATH to an existing checkpoint."


def test_liveness_endpoint_reports_missing_deca_runtime(monkeypatch) -> None:
    monkeypatch.setattr(MODULE.deca, "checkpoint_present", True)
    monkeypatch.setattr(MODULE.deca, "runtime_available", False)
    monkeypatch.setattr(MODULE.deca, "ready", False)
    response = client.post(
        "/v1/liveness/assess",
        files={"selfie": ("capture.jpg", b"image", "image/jpeg")},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Install the licensed DECA runtime and its dependencies."
