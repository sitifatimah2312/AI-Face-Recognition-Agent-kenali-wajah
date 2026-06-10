"""
Configuration for AI Face Recognition Agent.
Auto-detects GPU/CPU and sets optimal parameters.
"""

import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def detect_device() -> str:
    """Auto-detect best available device (GPU > CPU)."""
    try:
        import torch
        if torch.cuda.is_available():
            logger.info("CUDA GPU detected")
            return "cuda"
        logger.info("CUDA not available, checking ONNX providers...")
    except ImportError:
        pass

    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        if "CUDAExecutionProvider" in providers:
            logger.info("ONNX CUDA provider available")
            return "cuda"
        if "CoreMLExecutionProvider" in providers:
            logger.info("CoreML provider available")
            return "coreml"
        if "OpenVINOExecutionProvider" in providers:
            logger.info("OpenVINO provider available")
            return "openvino"
    except ImportError:
        pass

    logger.info("Falling back to CPU")
    return "cpu"


class Config:
    # Paths
    BASE_DIR = Path(__file__).parent.resolve()
    KNOWN_FACES_DIR = BASE_DIR / "data" / "known_faces"
    MODELS_DIR = BASE_DIR / "models"

    # Ensure dirs exist
    KNOWN_FACES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Device
    DEVICE = os.getenv("FACE_DEVICE", detect_device())

    # Detection
    DETECTION_MODEL = "buffalo_l"        # insightface model: buffalo_l (best) / buffalo_s / antelopev2
    DETECTION_CONFIDENCE = 0.5           # min confidence threshold
    MAX_FACES = 0                        # 0 = unlimited

    # Recognition
    RECOGNITION_MODEL = "buffalo_l"      # same model pack includes recognition
    RECOGNITION_METRIC = "cosine"        # cosine / euclidean / euclidean_l2
    SIMILARITY_THRESHOLD = 0.42          # lower = stricter; ~0.35-0.45 typical for cosine

    # Preprocessing
    FACE_ALIGN = True                    # align faces before embedding
    INPUT_SIZE = (640, 640)              # detection input size

    # Embedding cache
    EMBEDDING_CACHE_FILE = BASE_DIR / "data" / "embeddings.npy"
    LABEL_CACHE_FILE = BASE_DIR / "data" / "labels.npy"
