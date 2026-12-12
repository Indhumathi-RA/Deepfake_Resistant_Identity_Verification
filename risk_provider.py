import json

import httpx


class DeepSeekRiskProvider:
    """DeepSeek-R1 risk report adapter using an OpenAI-compatible or Ollama endpoint."""

    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def assess(
        self,
        *,
        face_similarity: float,
        face_match: bool,
        deepfake_probability: float,
        liveness_score: float,
    ) -> dict:
        risk_score = float(
            max(
                deepfake_probability,
                1.0 - liveness_score,
                1.0 - face_similarity if face_match else 1.0,
            )
        )
        if face_match and deepfake_probability < 0.40 and liveness_score >= 0.55:
            risk_level = "low"
            decision = "approve"
            action = "Complete authentication and record an audit event."
        elif deepfake_probability >= 0.75 or not face_match or liveness_score < 0.35:
            risk_level = "high"
            decision = "reject"
            action = "Reject authentication and require supervised manual review."
        else:
            risk_level = "medium"
            decision = "review"
            action = "Escalate to a human reviewer before authentication."

        prompt = (
            "You are an identity-verification risk analyst. Return strict JSON only with keys "
            "explanation and recommended_action. Explain the supplied biometric evidence without "
            "claiming certainty, and do not invent missing evidence.\n"
            f"face_similarity={face_similarity:.6f}\n"
            f"face_match={str(face_match).lower()}\n"
            f"deepfake_probability={deepfake_probability:.6f}\n"
            f"liveness_score={liveness_score:.6f}\n"
            f"preliminary_decision={decision}\n"
            f"risk_level={risk_level}\n"
        )

        explanation = (
            f"Face match={face_match}; similarity={face_similarity:.3f}; "
            f"deepfake probability={deepfake_probability:.3f}; "
            f"liveness score={liveness_score:.3f}. "
            f"The combined evidence produces a {risk_level} risk result."
        )
        recommended_action = action

        try:
            response = httpx.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json",
                },
                timeout=20.0,
            )
            response.raise_for_status()
            generated = response.json().get("response", "")
            parsed = json.loads(generated)
            if isinstance(parsed, dict):
                if isinstance(parsed.get("explanation"), str):
                    explanation = parsed["explanation"]
                if isinstance(parsed.get("recommended_action"), str):
                    recommended_action = parsed["recommended_action"]
        except (httpx.HTTPError, json.JSONDecodeError, ValueError):
            pass

        return {
            "decision": decision,
            "risk_level": risk_level,
            "risk_score": round(max(0.0, min(1.0, risk_score)), 6),
            "explanation": explanation,
            "recommended_action": recommended_action,
        }
