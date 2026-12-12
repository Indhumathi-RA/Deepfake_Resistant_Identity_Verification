import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


logger = logging.getLogger(__name__)


class ArcFaceProvider:
    """InsightFace-backed ArcFace enrollment and biometric matching."""

    def __init__(self, model_name: str = "buffalo_l", insightface_root: str | None = None) -> None:
        self.model_name = model_name
        self.insightface_root = insightface_root
        self._analysis = None
        self.ready = False

    def _load(self) -> None:
        if self._analysis is not None:
            return
        try:
            import insightface
        except ImportError as exc:
            raise RuntimeError("InsightFace is not installed.") from exc

        kwargs = {"name": self.model_name, "providers": ["CPUExecutionProvider"]}
        if self.insightface_root:
            kwargs["root"] = str(Path(self.insightface_root))
        self._analysis = insightface.app.FaceAnalysis(**kwargs)
        self._analysis.prepare(ctx_id=-1, det_size=(640, 640))
        self.ready = True

    def embedding(self, image: Image.Image) -> np.ndarray:
        self._load()
        rgb = np.asarray(image.convert("RGB"))
        faces = self._analysis.get(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not faces:
            raise ValueError("No face detected.")
        best = max(faces, key=lambda face: float(face.det_score))
        embedding = np.asarray(best.embedding, dtype=np.float32)
        norm = np.linalg.norm(embedding)
        if norm == 0:
            raise ValueError("Invalid face embedding.")
        return embedding / norm

    def compare(
        self,
        reference: Image.Image,
        live: Image.Image,
        threshold: float = 0.45,
    ) -> tuple[float, bool]:
        reference_embedding = self.embedding(reference)
        live_embedding = self.embedding(live)
        similarity = float(np.dot(reference_embedding, live_embedding))
        return similarity, similarity >= threshold
