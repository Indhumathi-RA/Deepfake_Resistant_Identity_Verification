import json
import logging
from typing import Literal, TypedDict

import httpx
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, ValidationError


logger = logging.getLogger(__name__)

DecisionRecommendation = Literal[
    "recommend_approval",
    "manual_review",
    "recommend_rejection",
]


class RiskState(TypedDict, total=False):
    face_similarity: float
    face_match: bool
    deepfake_probability: float
    liveness_score: float
    risk_score: float
    risk_level: str
    decision: DecisionRecommendation
    explanation: str
    key_findings: list[str]
    recommended_action: str
    model_recommendation: DecisionRecommendation | None
    recommendation_conflict: bool | None
    report_status: Literal["generated", "fallback", "review_conflict"]
    report_error: str | None


class GeneratedReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report: str = Field(min_length=1, max_length=2400)
    decision_recommendation: DecisionRecommendation


class DeepSeekRiskProvider:
    """LangGraph risk workflow with deterministic scoring and DeepSeek reporting."""

    framework = "LangGraph"

    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

        graph = StateGraph(RiskState)
        graph.add_node("score_evidence", self._score_evidence)
        graph.add_node("generate_report", self._generate_report)
        graph.add_edge(START, "score_evidence")
        graph.add_edge("score_evidence", "generate_report")
        graph.add_edge("generate_report", END)
        self._graph = graph.compile()

    def _score_evidence(self, state: RiskState) -> dict[str, object]:
        face_similarity = state["face_similarity"]
        face_match = state["face_match"]
        deepfake_probability = state["deepfake_probability"]
        liveness_score = state["liveness_score"]

        risk_score = min(
            1.0,
            max(
                0.0,
                deepfake_probability,
                1.0 - liveness_score,
                1.0 - face_similarity if face_match else 1.0,
            ),
        )
        if face_match and deepfake_probability < 0.40 and liveness_score >= 0.55:
            risk_level = "low"
            decision: DecisionRecommendation = "recommend_approval"
            recommended_action = (
                "A human reviewer may consider approval after confirming the "
                "evidence and applicable policy."
            )
        elif deepfake_probability >= 0.75 or not face_match or liveness_score < 0.35:
            risk_level = "high"
            decision = "recommend_rejection"
            recommended_action = (
                "Escalate for supervised review; a human must make the final decision."
            )
        else:
            risk_level = "medium"
            decision = "manual_review"
            recommended_action = (
                "Send the evidence to a trained human reviewer before deciding."
            )

        key_findings = [
            f"Face match: {str(face_match).lower()} (similarity {face_similarity:.3f}).",
            f"Deepfake probability: {deepfake_probability:.3f}.",
            f"Liveness score: {liveness_score:.3f}.",
            f"Rule-based risk: {risk_level} ({risk_score:.3f}).",
        ]
        explanation = (
            "Automated verification report based on the supplied biometric signals. "
            + " ".join(key_findings)
        )
        return {
            "risk_score": round(risk_score, 6),
            "risk_level": risk_level,
            "decision": decision,
            "recommended_action": recommended_action,
            "key_findings": key_findings,
            "explanation": explanation,
            "model_recommendation": None,
            "recommendation_conflict": None,
            "report_status": "fallback",
            "report_error": "DeepSeek report has not been generated.",
        }

    def _generate_report(self, state: RiskState) -> dict[str, object]:
        evidence = {
            "face_similarity": state["face_similarity"],
            "face_match": state["face_match"],
            "deepfake_probability": state["deepfake_probability"],
            "liveness_score": state["liveness_score"],
            "rule_based_risk_level": state["risk_level"],
            "rule_based_risk_score": state["risk_score"],
            "decision_recommendation": state["decision"],
            "key_findings": state["key_findings"],
        }
        prompt = (
            "Write a concise identity-verification report from only the supplied "
            "numeric and boolean evidence. Return JSON with exactly two keys: "
            "\"report\" and \"decision_recommendation\". The recommendation must be "
            "one of recommend_approval, manual_review, or recommend_rejection. Do "
            "not invent identity details, claim certainty, change the rule-based "
            "risk level, or make an access decision. State that a human reviewer "
            "must make the final decision.\n"
            f"evidence={json.dumps(evidence, sort_keys=True)}"
        )

        try:
            response = httpx.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "format": GeneratedReport.model_json_schema(),
                    "think": False,
                    "options": {"temperature": 0.0, "num_predict": 500},
                },
                timeout=30.0,
            )
            response.raise_for_status()
            payload = response.json()
            generated = payload.get("response") if isinstance(payload, dict) else None
            if not isinstance(generated, str):
                raise ValueError("DeepSeek response did not contain a report.")
            report = GeneratedReport.model_validate_json(generated)
        except (
            httpx.HTTPError,
            json.JSONDecodeError,
            ValidationError,
            ValueError,
        ) as exc:
            logger.warning("DeepSeek report generation failed (%s).", type(exc).__name__)
            return {
                "report_status": "fallback",
                "report_error": type(exc).__name__,
            }

        recommendation_conflict = report.decision_recommendation != state["decision"]
        return {
            "explanation": report.report,
            "model_recommendation": report.decision_recommendation,
            "recommendation_conflict": recommendation_conflict,
            "report_status": "review_conflict" if recommendation_conflict else "generated",
            "report_error": (
                "DeepSeek recommendation conflicts with the deterministic assessment."
                if recommendation_conflict
                else None
            ),
        }

    def assess(
        self,
        *,
        face_similarity: float,
        face_match: bool,
        deepfake_probability: float,
        liveness_score: float,
    ) -> dict[str, object]:
        result = self._graph.invoke(
            {
                "face_similarity": face_similarity,
                "face_match": face_match,
                "deepfake_probability": deepfake_probability,
                "liveness_score": liveness_score,
            }
        )
        return {
            "decision": result["decision"],
            "risk_level": result["risk_level"],
            "risk_score": result["risk_score"],
            "explanation": result["explanation"],
            "key_findings": result["key_findings"],
            "recommended_action": result["recommended_action"],
            "model_recommendation": result["model_recommendation"],
            "recommendation_conflict": result["recommendation_conflict"],
            "report_status": result["report_status"],
            "report_error": result["report_error"],
            "human_review_required": True,
        }
