from __future__ import annotations

import time

import cv2

from src.config import WINDOW_NAME
from src.recognition.service import FaceRecognitionService


def collect_faces(name: str, samples: int = 20, camera_index: int = 0) -> None:
    service = FaceRecognitionService()
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    saved = 0
    last_save = 0.0
    print("Look at the camera. Move your head slightly for varied samples.")
    print("Press q to stop early.")

    try:
        while saved < samples:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Could not read frame from camera.")

            preview = frame.copy()
            detections = service.detector.detect(preview)
            if detections:
                x, y, width, height = detections[0].box
                cv2.rectangle(preview, (x, y), (x + width, y + height), (0, 180, 0), 2)
                if time.time() - last_save >= 0.25:
                    result = service.register_frame(name, frame, allow_duplicate=True)
                    saved += 1
                    last_save = time.time()
                    print(f"Saved sample {saved}/{samples}: {result['image_path']}")

            cv2.putText(
                preview,
                f"{name}: {saved}/{samples}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(WINDOW_NAME, preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"Saved {saved} sample(s). Embeddings are persisted in SQLite.")
