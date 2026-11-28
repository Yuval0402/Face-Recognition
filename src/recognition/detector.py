from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from src.config import settings
from src.models.domain import FaceDetection

LOGGER = logging.getLogger(__name__)


class OpenCVFaceDetector:
    def __init__(self, min_size: int | None = None) -> None:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(str(cascade_path))
        if self.detector.empty():
            raise RuntimeError(f"Could not load Haar cascade from {cascade_path}")
        self.min_size = min_size or settings.min_face_size

    def detect(self, frame: np.ndarray) -> list[FaceDetection]:
        gray = self.to_gray(frame)
        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.08,
            minNeighbors=6,
            minSize=(self.min_size, self.min_size),
        )
        detections = []
        for raw_box in sorted(faces, key=lambda box: box[2] * box[3], reverse=True):
            box = tuple(int(value) for value in raw_box)
            crop = self.normalize(gray, box)
            quality = self.quality(crop)
            detections.append(FaceDetection(box=box, crop=crop, quality=quality))
        LOGGER.debug("Detected %s face(s)", len(detections))
        return detections

    @staticmethod
    def to_gray(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return frame
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def normalize(gray: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        x, y, width, height = box
        face = gray[y : y + height, x : x + width]
        face = cv2.resize(face, settings.face_size, interpolation=cv2.INTER_AREA)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(face)

    @staticmethod
    def quality(face: np.ndarray) -> float:
        contrast = float(face.std()) / 64.0
        sharpness = float(cv2.Laplacian(face, cv2.CV_64F).var()) / 1000.0
        brightness = 1.0 - abs(float(face.mean()) - 127.5) / 127.5
        return max(0.0, min(1.0, 0.35 * contrast + 0.45 * sharpness + 0.20 * brightness))
