"""
Face detection wrapper using InsightFace.
Auto-selects GPU provider (CUDA) if available, falls back to CPU.
"""

import logging
from typing import Optional

import cv2
import numpy as np

from config import Config

logger = logging.getLogger(__name__)


class FaceDetector:
    """Detect faces in images using InsightFace's RetinaFace / SCRFD."""

    def __init__(self, model_name: str = Config.DETECTION_MODEL, device: Optional[str] = None):
        self.device = device or Config.DEVICE
        self.confidence = Config.DETECTION_CONFIDENCE
        self.max_faces = Config.MAX_FACES
        self._model = None
        self._model_name = model_name
        self._init_model()

    def _init_model(self) -> None:
        """Initialize the InsightFace detection model."""
        import insightface
        from insightface.model_zoo import model_zoo

        ctx_id = 0 if self.device == "cuda" else -1

        logger.info(f"Loading detection model '{self._model_name}' (ctx_id={ctx_id})")
        self._model = model_zoo.get_model(
            self._model_name,
            download=True,
            download_zip=True,
        )
        self._model.prepare(ctx_id=ctx_id)
        logger.info("Detection model loaded successfully")

    def detect(self, image: np.ndarray) -> list:
        """
        Detect faces in an image.

        Args:
            image: BGR numpy array (cv2 format)

        Returns:
            List of dicts with keys: bbox, kps, det_score, and aligned face crop
        """
        if self._model is None:
            raise RuntimeError("Detection model not initialized")

        # Resize if needed
        h, w = image.shape[:2]

        detections = self._model.get(image)

        results = []
        for det in detections:
            bbox = det["bbox"].astype(int)
            score = float(det["det_score"])

            if score < self.confidence:
                continue

            # Extract face crop
            x1, y1, x2, y2 = max(0, bbox[0]), max(0, bbox[1]), min(w, bbox[2]), min(h, bbox[3])
            face_crop = image[y1:y2, x1:x2]

            results.append({
                "bbox": bbox.tolist(),
                "kps": det.get("kps", None),
                "det_score": score,
                "face_crop": face_crop,
            })

            if self.max_faces > 0 and len(results) >= self.max_faces:
                break

        logger.debug(f"Detected {len(results)} faces")
        return results

    def draw_detections(self, image: np.ndarray, detections: list, color: tuple = (0, 255, 0)) -> np.ndarray:
        """Draw bounding boxes on image."""
        img = image.copy()
        for det in detections:
            bbox = det["bbox"]
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"{det['det_score']:.2f}"
            cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        return img
