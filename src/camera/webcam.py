from __future__ import annotations

import logging
import time

import cv2

from src.config import WINDOW_NAME
from src.recognition.service import FaceRecognitionService

LOGGER = logging.getLogger(__name__)


def recognize_from_webcam(camera_index: int = 0, threshold: float | None = None) -> None:
    service = FaceRecognitionService()
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    LOGGER.info("Webcam recognition started camera=%s", camera_index)
    last_log_at = 0.0
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Could not read frame from camera.")

            log_event = time.time() - last_log_at >= 2.0
            results = service.recognize_frame(
                frame,
                threshold=threshold,
                source="webcam",
                log_event=log_event,
            )
            if log_event and results:
                last_log_at = time.time()
            for result in results:
                service.draw_result(frame, result)

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        LOGGER.info("Webcam recognition stopped")
