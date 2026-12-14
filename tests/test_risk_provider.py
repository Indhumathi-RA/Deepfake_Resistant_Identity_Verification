import json
from pathlib import Path
import sys

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import risk_provider
from risk_provider import DeepSeekRiskProvider


def test_langgraph_generates_report_without_changing_recommendation(monkeypatch) -> None:
    response = httpx.Response(
        200,
        json={
            "response": json.dumps(
                {
                    "report": "Signals are consistent with a low-risk match. Human review remains required.",
                    "decision_recommendation": "recommend_approval",
                }
            )
        },
        request=httpx.Request("POST", "http://localhost:11434/api/generate"),
    )
    monkeypatch.setattr(risk_provider.httpx, "post", lambda *args, **kwargs: response)

    result = DeepSeekRiskProvider("http://localhost:11434", "deepseek-r1").assess(
        face_similarity=0.91,
        face_match=True,
        deepfake_probability=0.12,
        liveness_score=0.88,
    )

    assert result["decision"] == "recommend_approval"
    assert result["risk_level"] == "low"
    assert result["report_status"] == "generated"
    assert result["report_error"] is None
    assert result["human_review_required"] is True
    assert result["model_recommendation"] == "recommend_approval"
    assert result["recommendation_conflict"] is False
    assert "low-risk match" in result["explanation"]


def test_langgraph_flags_conflicting_model_recommendation(monkeypatch) -> None:
    response = httpx.Response(
        200,
        json={
            "response": json.dumps(
                {
                    "report": "The deterministic rule indicates low risk; a reviewer should inspect the evidence.",
                    "decision_recommendation": "recommend_rejection",
                }
            )
        },
        request=httpx.Request("POST", "http://localhost:11434/api/generate"),
    )
    monkeypatch.setattr(risk_provider.httpx, "post", lambda *args, **kwargs: response)

    result = DeepSeekRiskProvider("http://localhost:11434", "deepseek-r1").assess(
        face_similarity=0.91,
        face_match=True,
        deepfake_probability=0.12,
        liveness_score=0.88,
    )

    assert result["decision"] == "recommend_approval"
    assert result["model_recommendation"] == "recommend_rejection"
    assert result["recommendation_conflict"] is True
    assert result["report_status"] == "review_conflict"
    assert result["human_review_required"] is True


def test_langgraph_exposes_deepseek_failure_and_returns_review_fallback(monkeypatch) -> None:
    def fail_request(*args, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(risk_provider.httpx, "post", fail_request)

    result = DeepSeekRiskProvider("http://localhost:11434", "deepseek-r1").assess(
        face_similarity=0.10,
        face_match=False,
        deepfake_probability=0.20,
        liveness_score=0.80,
    )

    assert result["decision"] == "recommend_rejection"
    assert result["risk_score"] == 1.0
    assert result["report_status"] == "fallback"
    assert result["report_error"] == "ConnectError"
    assert result["model_recommendation"] is None
    assert result["human_review_required"] is True
    assert "Automated verification report" in result["explanation"]
