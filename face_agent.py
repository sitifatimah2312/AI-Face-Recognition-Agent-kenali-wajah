"""
AI Face Recognition Agent — main entry point.
Register known faces → detect & recognize in new images.

Usage:
    python face_agent.py register --label "John" --image path/to/john.jpg
    python face_agent.py recognize --image path/to/test.jpg
    python face_agent.py list
    python face_agent.py clear
"""

import argparse
import logging
import sys
from pathlib import Path

import cv2

from config import Config
from detector import FaceDetector
from recognizer import FaceRecognizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("face_agent")


class FaceAgent:
    """High-level agent combining detection + recognition."""

    def __init__(self):
        logger.info(f"Initializing FaceAgent (device={Config.DEVICE})")
        self.detector = FaceDetector()
        self.recognizer = FaceRecognizer()
        logger.info("FaceAgent ready")

    def register(self, label: str, image_path: str) -> bool:
        """Register a face from an image with a label."""
        path = Path(image_path)
        if not path.exists():
            logger.error(f"Image not found: {image_path}")
            return False
        return self.recognizer.register_from_image(label, path, self.detector)

    def recognize(self, image_path: str, top_k: int = 1, draw: bool = False):
        """
        Detect and recognize faces in an image.

        Args:
            image_path: Path to input image
            top_k: Number of top matches per face
            draw: If True, save annotated output image

        Returns:
            List of recognition results per face
        """
        img = cv2.imread(str(image_path))
        if img is None:
            logger.error(f"Cannot read image: {image_path}")
            return []

        detections = self.detector.detect(img)
        if not detections:
            logger.info("No faces detected")
            return []

        results = []
        for det in detections:
            embedding = self.recognizer.get_embedding(det["face_crop"])
            matches = self.recognizer.recognize_with_decision(embedding, top_k=top_k)
            best_label, best_sim, is_match = matches[0]
            results.append({
                "bbox": det["bbox"],
                "confidence": det["det_score"],
                "best_match": best_label if is_match else "unknown",
                "similarity": round(best_sim, 4),
                "is_match": is_match,
                "all_matches": [(l, round(s, 4)) for l, s, _ in matches],
            })

        # Print results
        for i, r in enumerate(results):
            status = "✅ MATCH" if r["is_match"] else "❌ UNKNOWN"
            logger.info(f"Face #{i+1}: {status}")
            logger.info(f"  BBox: {r['bbox']}")
            logger.info(f"  Detection confidence: {r['confidence']:.3f}")
            if r["is_match"]:
                logger.info(f"  Recognized as: {r['best_match']} (sim={r['similarity']:.4f})")
            else:
                logger.info(f"  Best guess: {r['best_match']} (sim={r['similarity']:.4f}) — below threshold")
            if len(r["all_matches"]) > 1:
                logger.info(f"  Top matches: {r['all_matches']}")

        # Draw & save if requested
        if draw:
            output = img.copy()
            for r in results:
                x1, y1, x2, y2 = map(int, r["bbox"])
                color = (0, 200, 0) if r["is_match"] else (0, 0, 200)
                cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
                label_text = f"{r['best_match']} ({r['similarity']:.2f})"
                cv2.putText(output, label_text, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            out_path = f"output_{Path(image_path).name}"
            cv2.imwrite(out_path, output)
            logger.info(f"Annotated output saved to {out_path}")

        return results

    def list_faces(self) -> list:
        """List all registered faces."""
        labels = self.recognizer.known_labels
        count = len(labels)
        logger.info(f"Registered faces ({count}):")
        for i, label in enumerate(labels):
            logger.info(f"  [{i+1}] {label}")
        return labels

    def clear(self) -> None:
        """Clear all registered faces."""
        self.recognizer.clear_cache()


def main():
    parser = argparse.ArgumentParser(
        description="AI Face Recognition Agent — detect & recognize faces",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Register
    reg_parser = subparsers.add_parser("register", help="Register a face")
    reg_parser.add_argument("--label", "-l", required=True, help="Person name / ID")
    reg_parser.add_argument("--image", "-i", required=True, help="Path to face image")

    # Recognize
    rec_parser = subparsers.add_parser("recognize", aliases=["rec"], help="Recognize faces in image")
    rec_parser.add_argument("--image", "-i", required=True, help="Path to image")
    rec_parser.add_argument("--top-k", "-k", type=int, default=1, help="Top K matches")
    rec_parser.add_argument("--draw", "-d", action="store_true", help="Draw annotated output")

    # List
    subparsers.add_parser("list", help="List registered faces")

    # Clear
    subparsers.add_parser("clear", help="Clear all registered faces")

    args = parser.parse_args()

    agent = FaceAgent()

    if args.command == "register":
        success = agent.register(args.label, args.image)
        sys.exit(0 if success else 1)

    elif args.command in ("recognize", "rec"):
        results = agent.recognize(args.image, top_k=args.top_k, draw=args.draw)
        sys.exit(0)

    elif args.command == "list":
        agent.list_faces()

    elif args.command == "clear":
        agent.clear()


if __name__ == "__main__":
    main()
