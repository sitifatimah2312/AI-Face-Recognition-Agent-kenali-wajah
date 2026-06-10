#!/usr/bin/env python3
"""
Demo: AI Face Recognition Agent
Registers 3 test faces and performs a recognition test.

Prerequisites:
    Place 3 face images in examples/ dir:
      - person1.jpg, person2.jpg, person3.jpg  (one face each, front-facing)
      - test.jpg  (group photo or single face to test recognition)

Usage:
    python examples/demo.py
"""

import logging
import sys
from pathlib import Path

import cv2
import numpy as np

# Add parent dir to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face_agent import FaceAgent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("demo")

EXAMPLES_DIR = Path(__file__).parent.resolve()


def generate_synthetic_face(person_id: int) -> np.ndarray:
    """
    Generate a synthetic face image for testing when real images aren't available.
    Creates a simple face-like shape so the detector at least has something to find.
    """
    img = np.ones((200, 200, 3), dtype=np.uint8) * 200  # light gray bg

    # Skin tone oval
    colors = [(60, 60, 200), (200, 60, 60), (60, 200, 60)]  # BGR
    color = colors[person_id % len(colors)]
    cv2.ellipse(img, (100, 110), (50, 60), 0, 0, 360, color, -1)

    # Eyes
    cv2.circle(img, (80, 95), 6, (30, 30, 30), -1)
    cv2.circle(img, (120, 95), 6, (30, 30, 30), -1)
    cv2.circle(img, (78, 93), 2, (255, 255, 255), -1)
    cv2.circle(img, (118, 93), 2, (255, 255, 255), -1)

    # Mouth
    cv2.ellipse(img, (100, 130), (15, 8), 0, 0, 180, (30, 30, 30), 2)

    # Nose
    cv2.line(img, (100, 108), (95, 118), (30, 30, 30), 2)
    cv2.line(img, (100, 108), (105, 118), (30, 30, 30), 2)

    return img


def main():
    logger.info("=" * 50)
    logger.info("AI Face Recognition Agent — Demo")
    logger.info("=" * 50)

    # ── Create synthetic test images ──────────────────────
    logger.info("\n[1] Generating test images...")
    persons = ["Alice", "Bob", "Charlie"]
    test_files = []

    for i, name in enumerate(persons):
        path = EXAMPLES_DIR / f"{name.lower()}.jpg"
        img = generate_synthetic_face(i)
        cv2.imwrite(str(path), img)
        test_files.append(path)
        logger.info(f"  Created {path.name}")

    # Also create a 'test' image (same as Alice for match test)
    test_path = EXAMPLES_DIR / "test.jpg"
    cv2.imwrite(str(test_path), generate_synthetic_face(0))
    logger.info(f"  Created {test_path.name}")

    # ── Initialize Agent ──────────────────────────────────
    logger.info("\n[2] Initializing FaceAgent...")
    try:
        agent = FaceAgent()
    except Exception as e:
        logger.error(f"Failed to initialize FaceAgent: {e}")
        logger.error("Make sure to run setup.sh first: bash setup.sh")
        sys.exit(1)

    # ── Register faces ────────────────────────────────────
    logger.info("\n[3] Registering known faces...")
    for i, name in enumerate(persons):
        success = agent.register(name, str(test_files[i]))
        if success:
            logger.info(f"  ✅ Registered '{name}'")
        else:
            logger.warning(f"  ⚠️  Could not register '{name}' (no face detected)")

    # ── List registered ───────────────────────────────────
    logger.info("\n[4] Registered faces:")
    agent.list_faces()

    # ── Test recognition ──────────────────────────────────
    logger.info("\n[5] Testing recognition on test.jpg...")
    results = agent.recognize(str(test_path), top_k=3)

    if results:
        for r in results:
            if r["is_match"]:
                logger.info(f"  ✅ Recognized: {r['best_match']} (sim={r['similarity']:.4f})")
            else:
                logger.info(f"  ❌ Unknown face — best guess: {r['best_match']} (sim={r['similarity']:.4f})")
            if len(r["all_matches"]) > 1:
                logger.info(f"     All matches: {r['all_matches']}")
    else:
        logger.warning("  No faces detected in test image")

    # ── Summary ────────────────────────────────────────────
    logger.info("\n" + "=" * 50)
    logger.info("Demo complete!")
    logger.info("Registered: Alice, Bob, Charlie")
    logger.info("Test result: see above")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
