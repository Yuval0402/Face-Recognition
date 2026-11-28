from __future__ import annotations

from src.utils.names import clean_name


def create_face_detector() -> OpenCVFaceDetector:
    from src.recognition.detector import OpenCVFaceDetector

    return OpenCVFaceDetector()


def detect_faces(gray_image, detector: OpenCVFaceDetector):
    return [detection.box for detection in detector.detect(gray_image)]


def normalize_face(gray_image, box):
    from src.recognition.detector import OpenCVFaceDetector

    return OpenCVFaceDetector.normalize(gray_image, box)


def draw_prediction(frame, box, name, confidence):
    from src.models.domain import RecognitionResult
    from src.recognition.service import FaceRecognitionService

    FaceRecognitionService.draw_result(
        frame,
        RecognitionResult(name, None, float(confidence), 0.0, 1.0 - float(confidence), box, 0),
    )


__all__ = [
    "clean_name",
    "create_face_detector",
    "detect_faces",
    "normalize_face",
    "draw_prediction",
]
