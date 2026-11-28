from __future__ import annotations

from pathlib import Path

from src.camera.webcam import recognize_from_webcam
from src.recognition.service import FaceRecognitionService


def recognize_from_image(image_path: str, threshold: float | None = None) -> Path:
    output_path, results = FaceRecognitionService().recognize_image(image_path, threshold)
    print(f"Saved result to {output_path}")
    for result in results:
        print(f"{result.name}: similarity={result.similarity:.3f}, confidence={result.confidence:.3f}")
    if not results:
        print("No faces detected.")
    return output_path
