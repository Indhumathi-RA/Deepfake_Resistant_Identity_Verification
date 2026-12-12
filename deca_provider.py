import copy
import importlib.util
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


logger = logging.getLogger(__name__)
MAX_MESH_FACES = 8_000


class DecaLivenessProvider:
    """DECA 3D reconstruction adapter with explicit provider readiness checks."""

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self.checkpoint_present = bool(model_path and Path(model_path).is_file())
        self.runtime_available = importlib.util.find_spec("decalib") is not None
        self.ready = self.checkpoint_present and self.runtime_available
        self._deca = None
        self._image_size = 224
        if model_path and not self.checkpoint_present:
            logger.warning("DECA_MODEL_PATH does not exist: %s", model_path)
        elif self.checkpoint_present and not self.runtime_available:
            logger.warning("DECA checkpoint is configured but the decalib runtime is not installed.")

    def unavailable_reason(self) -> str:
        if not self.checkpoint_present:
            return "Configure DECA_MODEL_PATH to an existing checkpoint."
        if not self.runtime_available:
            return "Install the licensed DECA runtime and its dependencies."
        return "DECA is not ready."

    def _load(self) -> None:
        if self._deca is not None:
            return
        if not self.checkpoint_present or not self.runtime_available:
            raise RuntimeError(self.unavailable_reason())
        try:
            import torch
            from decalib.deca import DECA
            from decalib.utils.config import cfg
        except ImportError as exc:
            raise RuntimeError(
                "Install the licensed DECA runtime and its dependencies."
            ) from exc

        config = copy.deepcopy(cfg)
        config.pretrained_modelpath = self.model_path
        self._image_size = int(config.dataset.image_size)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._deca = DECA(config=config, device=device)
        self._deca.eval()

    @staticmethod
    def _numpy(value: Any) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value)

    @staticmethod
    def _mesh(
        vertices: Any,
        faces: Any,
        max_faces: int = MAX_MESH_FACES,
    ) -> dict[str, list[Any]] | None:
        if vertices is None or faces is None:
            return None

        vertex_array = DecaLivenessProvider._numpy(vertices).reshape(-1, 3)
        face_array = DecaLivenessProvider._numpy(faces).reshape(-1, 3)
        if not len(vertex_array) or not len(face_array):
            return None

        face_array = face_array[::max(1, math.ceil(len(face_array) / max_faces))]
        valid = np.all((face_array >= 0) & (face_array < len(vertex_array)), axis=1)
        face_array = face_array[valid].astype(np.int64, copy=False)
        if not len(face_array):
            return None

        used_vertices, inverse = np.unique(face_array, return_inverse=True)
        compact_faces = inverse.reshape(-1, 3)
        compact_vertices = vertex_array[used_vertices]
        if not np.isfinite(compact_vertices).all():
            return None
        return {
            "vertices": np.round(compact_vertices, 6).tolist(),
            "faces": compact_faces.tolist(),
        }

    def _reconstruct(self, image: Image.Image) -> tuple[np.ndarray | None, Any]:
        import torch

        rgb = image.convert("RGB")
        encoder = getattr(self._deca, "encode_image", None)
        if callable(encoder):
            result = encoder(np.asarray(rgb))
            if not isinstance(result, dict):
                return None, None
            vertices = result.get("vertices")
            if vertices is None:
                vertices = result.get("verts")
        else:
            width, height = rgb.size
            side = min(width, height)
            left = (width - side) // 2
            top = (height - side) // 2
            crop = rgb.crop((left, top, left + side, top + side))
            resized = crop.resize((self._image_size, self._image_size), Image.Resampling.BILINEAR)
            pixels = np.asarray(resized, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(pixels.transpose(2, 0, 1)).unsqueeze(0)
            tensor = tensor.to(self._deca.device)
            with torch.inference_mode():
                codedict = self._deca.encode(tensor, use_detail=False)
                result = self._deca.decode(
                    codedict,
                    rendering=False,
                    return_vis=False,
                    use_detail=False,
                    vis_lmk=False,
                )
            vertices = result.get("verts")

        faces = getattr(getattr(self._deca, "flame", None), "faces_tensor", None)
        if faces is None:
            faces = getattr(getattr(self._deca, "render", None), "faces", None)
        return (self._numpy(vertices) if vertices is not None else None), faces

    def assess(self, image: Image.Image, threshold: float = 0.55) -> tuple[float, bool, dict[str, object]]:
        self._load()
        rgb = np.asarray(image.convert("RGB"))
        mean_brightness = float(np.mean(rgb))
        contrast = float(np.std(rgb))
        vertices, faces = self._reconstruct(image)
        mesh = self._mesh(vertices, faces) if vertices is not None else None
        geometry = float(np.mean(np.abs(vertices))) if vertices is not None and vertices.size else 0.0

        brightness_score = min(1.0, mean_brightness / 180.0)
        contrast_score = min(1.0, contrast / 70.0)
        geometry_score = min(1.0, geometry if geometry <= 1.0 else geometry / 200.0)
        liveness_score = float(
            np.clip(0.45 * contrast_score + 0.35 * brightness_score + 0.20 * geometry_score, 0.0, 1.0)
        )
        details: dict[str, object] = {
            "reconstruction_ready": mesh is not None,
            "image_contrast": round(contrast, 4),
            "image_brightness": round(mean_brightness, 4),
            "geometry_score": round(geometry_score, 6),
        }
        if mesh is not None:
            details["mesh"] = mesh
        return liveness_score, liveness_score >= threshold, details
