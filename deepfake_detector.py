import logging
from pathlib import Path

from PIL import Image


logger = logging.getLogger(__name__)


class VitDeepfakeDetector:
    """Lazy loader for a fine-tuned ViT image-classification checkpoint."""

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self._model = None
        self._processor = None
        self._fake_label_id: int | None = None
        self.ready = bool(model_path and Path(model_path).exists())

        if model_path and not self.ready:
            logger.warning("DEEPFAKE_MODEL_PATH does not exist: %s", model_path)

    def _load(self) -> None:
        if self._model is not None:
            return
        if not self.ready:
            raise RuntimeError("The deepfake model is not configured.")

        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification
        except ImportError as exc:
            raise RuntimeError(
                "Install torch and transformers to use the ViT deepfake detector."
            ) from exc

        self._processor = AutoImageProcessor.from_pretrained(
            self.model_path,
            local_files_only=True,
        )
        self._model = AutoModelForImageClassification.from_pretrained(
            self.model_path,
            local_files_only=True,
        )
        self._model.eval()

        id2label = getattr(self._model.config, "id2label", {}) or {}
        normalized = {
            int(label_id): str(label_name).strip().lower()
            for label_id, label_name in id2label.items()
        }
        for label_id, label_name in normalized.items():
            if any(token in label_name for token in ("fake", "spoof", "synthetic", "ai")):
                self._fake_label_id = label_id
                break

        if self._fake_label_id is None:
            raise RuntimeError(
                "Model id2label must contain a fake/spoof/synthetic/AI label "
                "and a real/authentic/live label."
            )

    def predict(self, image: Image.Image) -> float:
        self._load()

        import torch

        inputs = self._processor(images=image, return_tensors="pt")
        device = next(self._model.parameters()).device
        inputs = {name: value.to(device) for name, value in inputs.items()}

        with torch.inference_mode():
            logits = self._model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1).cpu().numpy()[0]

        return float(probabilities[self._fake_label_id])
