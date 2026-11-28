from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from src.config import DATASET_DIR, OUTPUTS_DIR, settings
from src.database import FaceRepository
from src.models.domain import RecognitionResult, StoredEmbedding
from src.recognition.detector import OpenCVFaceDetector
from src.recognition.embedding import OpenCVEmbeddingExtractor
from src.utils.names import clean_name

LOGGER = logging.getLogger(__name__)


class FaceRecognitionService:
    def __init__(
        self,
        repository: FaceRepository | None = None,
        detector: OpenCVFaceDetector | None = None,
        extractor: OpenCVEmbeddingExtractor | None = None,
    ) -> None:
        self.repository = repository or FaceRepository()
        self.detector = detector or OpenCVFaceDetector()
        self.extractor = extractor or OpenCVEmbeddingExtractor()
        self._embedding_cache: list[StoredEmbedding] | None = None

    def reload_cache(self) -> None:
        self._embedding_cache = self.repository.load_embeddings()

    @property
    def embeddings(self) -> list[StoredEmbedding]:
        if self._embedding_cache is None:
            self.reload_cache()
        return self._embedding_cache or []

    def register_frame(
        self,
        name: str,
        frame: np.ndarray,
        allow_duplicate: bool = False,
    ) -> dict:
        person_name = clean_name(name)
        detections = self.detector.detect(frame)
        if not detections:
            raise ValueError("No face detected.")
        if len(detections) > 1:
            LOGGER.warning("Multiple faces detected while registering %s; using largest", person_name)

        detection = detections[0]
        vector = self.extractor.embed(detection.crop)
        duplicate = self.find_duplicate(vector)
        if duplicate and duplicate.person_name != person_name and not allow_duplicate:
            raise ValueError(
                f"Face is already registered as {duplicate.person_name} "
                f"(similarity {duplicate.quality:.2f})."
            )

        person_dir = DATASET_DIR / person_name
        person_dir.mkdir(parents=True, exist_ok=True)
        output_path = self._next_sample_path(person_dir, person_name)
        if not cv2.imwrite(str(output_path), detection.crop):
            raise IOError(f"Could not write face sample to {output_path}")

        sample_id, embedding_id = self.repository.add_sample_with_embedding(
            person_name=person_name,
            image_path=output_path,
            embedding=vector,
            quality=detection.quality,
            model=self.extractor.model_name,
        )
        self.reload_cache()
        LOGGER.info(
            "Registration success name=%s sample=%s embedding=%s quality=%.3f",
            person_name,
            sample_id,
            embedding_id,
            detection.quality,
        )
        return {
            "name": person_name,
            "sample_id": sample_id,
            "embedding_id": embedding_id,
            "image_path": str(output_path),
            "quality": round(detection.quality, 3),
            "box": self.box_to_dict(detection.box),
            "sample_count": len(list(person_dir.glob("*.jpg"))),
        }

    def recognize_frame(
        self,
        frame: np.ndarray,
        threshold: float | None = None,
        source: str = "frame",
        log_event: bool = True,
        output_path: Path | None = None,
    ) -> list[RecognitionResult]:
        threshold = settings.recognition_threshold if threshold is None else threshold
        detections = self.detector.detect(frame)
        results = []
        for detection in detections:
            vector = self.extractor.embed(detection.crop)
            result = self.match_embedding(vector, detection.box, threshold)
            results.append(result)
            LOGGER.info(
                "Match source=%s name=%s similarity=%.3f threshold=%.3f",
                source,
                result.name,
                result.similarity,
                threshold,
            )
            if log_event:
                self.repository.log_recognition_event(
                    source=source,
                    person_id=result.person_id,
                    person_name=result.name,
                    similarity=result.similarity,
                    distance=result.distance,
                    threshold=threshold,
                    output_path=output_path,
                )
        return results

    def recognize_image(self, image_path: str, threshold: float | None = None) -> tuple[Path, list[RecognitionResult]]:
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        results = self.recognize_frame(image, threshold=threshold, source="image", log_event=False)
        for result in results:
            self.draw_result(image, result)
        output_path = OUTPUTS_DIR / f"{Path(image_path).stem}_recognized.jpg"
        if not cv2.imwrite(str(output_path), image):
            raise IOError(f"Could not write output image to {output_path}")
        for result in results:
            self.repository.log_recognition_event(
                source="image",
                person_id=result.person_id,
                person_name=result.name,
                similarity=result.similarity,
                distance=result.distance,
                threshold=threshold or settings.recognition_threshold,
                image_path=image_path,
                output_path=output_path,
            )
        return output_path, results

    def match_embedding(
        self,
        vector: np.ndarray,
        box: tuple[int, int, int, int],
        threshold: float,
    ) -> RecognitionResult:
        if not self.embeddings:
            return RecognitionResult("Unknown", None, 0.0, 0.0, 1.0, box, 0)

        by_person: dict[str, list[tuple[StoredEmbedding, float]]] = {}
        for stored in self.embeddings:
            similarity = self.extractor.similarity(vector, stored.vector)
            by_person.setdefault(stored.person_id, []).append((stored, similarity))

        best_person_id: str | None = None
        best_name = "Unknown"
        best_score = 0.0
        best_count = 0
        for person_id, scores in by_person.items():
            top_scores = sorted((score for _, score in scores), reverse=True)[:5]
            aggregate = float(np.mean(top_scores))
            if aggregate > best_score:
                best_score = aggregate
                best_person_id = person_id
                best_name = scores[0][0].person_name
                best_count = len(scores)

        if best_score < threshold:
            best_name = "Unknown"
            best_person_id = None
        distance = 1.0 - best_score
        confidence = max(0.0, min(1.0, (best_score - threshold) / max(1e-6, 1.0 - threshold)))
        return RecognitionResult(best_name, best_person_id, best_score, confidence, distance, box, best_count)

    def find_duplicate(self, vector: np.ndarray) -> StoredEmbedding | None:
        best: tuple[StoredEmbedding, float] | None = None
        for stored in self.embeddings:
            similarity = self.extractor.similarity(vector, stored.vector)
            if best is None or similarity > best[1]:
                best = (stored, similarity)
        if best and best[1] >= settings.duplicate_threshold:
            stored, similarity = best
            return StoredEmbedding(
                id=stored.id,
                person_id=stored.person_id,
                person_name=stored.person_name,
                vector=stored.vector,
                image_path=stored.image_path,
                quality=similarity,
                created_at=stored.created_at,
            )
        return None

    @staticmethod
    def draw_result(frame: np.ndarray, result: RecognitionResult) -> None:
        x, y, width, height = result.box
        color = (0, 180, 0) if result.name != "Unknown" else (0, 0, 255)
        label = f"{result.name} {result.similarity:.2f}"
        cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
        cv2.rectangle(frame, (x, max(0, y - 28)), (x + width, y), color, cv2.FILLED)
        cv2.putText(frame, label, (x + 6, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    @staticmethod
    def box_to_dict(box: tuple[int, int, int, int]) -> dict[str, int]:
        x, y, width, height = box
        return {"x": x, "y": y, "width": width, "height": height}

    @staticmethod
    def result_to_dict(result: RecognitionResult) -> dict:
        return {
            "name": result.name,
            "person_id": result.person_id,
            "similarity": round(result.similarity, 4),
            "confidence": round(result.confidence, 4),
            "distance": round(result.distance, 4),
            "matched_samples": result.matched_samples,
            "box": FaceRecognitionService.box_to_dict(result.box),
        }

    @staticmethod
    def _next_sample_path(person_dir: Path, person_name: str) -> Path:
        index = len(list(person_dir.glob("*.jpg"))) + 1
        output_path = person_dir / f"{person_name}_{index:04d}.jpg"
        while output_path.exists():
            index += 1
            output_path = person_dir / f"{person_name}_{index:04d}.jpg"
        return output_path
