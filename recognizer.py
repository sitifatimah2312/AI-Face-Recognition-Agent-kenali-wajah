"""
Face recognition: extract embeddings and compare against known faces.
Uses InsightFace recognition model (ArcFace).
"""

import logging
import pickle
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config import Config

logger = logging.getLogger(__name__)


class FaceRecognizer:
    """Extract face embeddings and match against registered faces."""

    def __init__(self, model_name: str = Config.RECOGNITION_MODEL, device: Optional[str] = None):
        self.device = device or Config.DEVICE
        self.metric = Config.RECOGNITION_METRIC
        self.threshold = Config.SIMILARITY_THRESHOLD
        self._model = None
        self._model_name = model_name
        self.known_embeddings = []   # list of np arrays
        self.known_labels = []       # list of str

        self._init_model()
        self._load_cache()

    def _init_model(self) -> None:
        """Initialize InsightFace recognition model."""
        import insightface
        from insightface.model_zoo import model_zoo

        ctx_id = 0 if self.device == "cuda" else -1

        logger.info(f"Loading recognition model '{self._model_name}' (ctx_id={ctx_id})")
        self._model = model_zoo.get_model(
            self._model_name,
            download=True,
            download_zip=True,
        )
        self._model.prepare(ctx_id=ctx_id)
        logger.info("Recognition model loaded successfully")

    def get_embedding(self, face_crop: np.ndarray) -> np.ndarray:
        """
        Extract face embedding from a cropped face image.

        Args:
            face_crop: BGR numpy array of the face region

        Returns:
            512-dim float32 embedding vector
        """
        if self._model is None:
            raise RuntimeError("Recognition model not initialized")

        # InsightFace expects RGB
        if face_crop.shape[-1] == 3:
            rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        else:
            rgb = face_crop

        embedding = self._model.get_embedding(rgb)
        # Normalize for cosine similarity
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding.astype(np.float32)

    def register(self, label: str, embedding: np.ndarray) -> None:
        """
        Register a face embedding with a label.

        Args:
            label: Person's name/ID
            embedding: Face embedding vector
        """
        self.known_embeddings.append(embedding)
        self.known_labels.append(label)
        self._save_cache()
        logger.info(f"Registered face: '{label}'")

    def register_from_image(self, label: str, image_path: Path, detector) -> bool:
        """
        Detect and register a face from an image file.

        Args:
            label: Person's name/ID
            image_path: Path to image file
            detector: FaceDetector instance

        Returns:
            True if face detected and registered
        """
        img = cv2.imread(str(image_path))
        if img is None:
            logger.error(f"Cannot read image: {image_path}")
            return False

        detections = detector.detect(img)
        if not detections:
            logger.warning(f"No face found in {image_path}")
            return False

        # Use the highest confidence face
        best = max(detections, key=lambda d: d["det_score"])
        embedding = self.get_embedding(best["face_crop"])
        self.register(label, embedding)
        return True

    def recognize(self, embedding: np.ndarray, top_k: int = 1) -> list:
        """
        Match an embedding against known faces.

        Args:
            embedding: Query face embedding
            top_k: Number of top matches to return

        Returns:
            List of (label, similarity) tuples sorted by similarity descending
        """
        if not self.known_embeddings:
            return []

        known_arr = np.array(self.known_embeddings)  # (N, 512)
        query = embedding.reshape(1, -1)              # (1, 512)

        if self.metric == "cosine":
            # Already normalized, just dot product
            similarities = np.dot(known_arr, query.T).flatten()
        elif self.metric == "euclidean":
            distances = np.linalg.norm(known_arr - query, axis=1)
            similarities = 1.0 / (1.0 + distances)
        elif self.metric == "euclidean_l2":
            # L2 distance directly
            distances = np.linalg.norm(known_arr - query, axis=1)
            similarities = -distances
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            label = self.known_labels[idx]
            sim = float(similarities[idx])
            results.append((label, sim))

        return results

    def recognize_with_decision(self, embedding: np.ndarray, top_k: int = 1) -> list:
        """
        Recognize with threshold-based decision. Returns only matches above threshold.

        Returns:
            List of (label, similarity, is_match) tuples
        """
        results = self.recognize(embedding, top_k=top_k)
        return [(label, sim, sim >= self.threshold) for label, sim in results]

    def _save_cache(self) -> None:
        """Cache embeddings to disk for fast reload."""
        try:
            np.save(Config.EMBEDDING_CACHE_FILE, np.array(self.known_embeddings))
            np.save(Config.LABEL_CACHE_FILE, np.array(self.known_labels, dtype=object))
            logger.debug(f"Cached {len(self.known_embeddings)} embeddings")
        except Exception as e:
            logger.warning(f"Failed to cache embeddings: {e}")

    def _load_cache(self) -> None:
        """Load cached embeddings from disk."""
        try:
            emb_path = Config.EMBEDDING_CACHE_FILE
            lab_path = Config.LABEL_CACHE_FILE
            if emb_path.exists() and lab_path.exists():
                self.known_embeddings = list(np.load(str(emb_path)))
                self.known_labels = list(np.load(str(lab_path), allow_pickle=True))
                logger.info(f"Loaded {len(self.known_embeddings)} cached embeddings")
        except Exception as e:
            logger.debug(f"No embedding cache to load: {e}")

    def clear_cache(self) -> None:
        """Clear cached embeddings."""
        self.known_embeddings = []
        self.known_labels = []
        self._save_cache()
        logger.info("Cleared all registered faces")
