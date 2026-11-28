from __future__ import annotations

import cv2

from src.config import DATASET_DIR, settings
from src.recognition.service import FaceRecognitionService


def train_model(min_size: int = 40) -> None:
    """Compatibility command: import dataset images as persisted embeddings."""
    service = FaceRecognitionService()
    rebuilt = 0
    if not DATASET_DIR.exists():
        raise RuntimeError("No dataset directory found.")

    for person_dir in sorted(path for path in DATASET_DIR.iterdir() if path.is_dir()):
        for image_path in sorted(person_dir.glob("*.jpg")):
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"Skipping unreadable image: {image_path}")
                continue
            detections = service.detector.detect(image)
            if detections:
                crop = detections[0].crop
                quality = detections[0].quality
            else:
                gray = service.detector.to_gray(image)
                crop = cv2.resize(gray, settings.face_size, interpolation=cv2.INTER_AREA)
                quality = service.detector.quality(crop)
            vector = service.extractor.embed(crop)
            try:
                service.repository.add_sample_with_embedding(
                    person_name=person_dir.name,
                    image_path=image_path,
                    embedding=vector,
                    quality=quality,
                    model=service.extractor.model_name,
                )
                rebuilt += 1
            except Exception as error:
                print(f"Skipping {image_path}: {error}")

    service.reload_cache()
    if rebuilt == 0:
        raise RuntimeError("No new embeddings could be imported from dataset images.")
    print(f"Imported {rebuilt} persisted embedding(s) from dataset images.")
