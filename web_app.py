from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

from src.config import OUTPUTS_DIR, ensure_directories
from src.database import FaceRepository
from src.recognition.service import FaceRecognitionService
from src.train import train_model
from src.utils.logging import configure_logging
from src.utils.names import clean_name

configure_logging()
app = Flask(__name__)
repository = FaceRepository()
service = FaceRecognitionService(repository=repository)


def decode_data_url(data_url: str) -> np.ndarray:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    image_array = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image.")
    return image


def row_to_dict(row) -> dict:
    return dict(row)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/people")
def api_people():
    return jsonify([person.__dict__ for person in repository.list_people()])


@app.get("/api/history")
def api_history():
    limit = request.args.get("limit", default=20, type=int)
    return jsonify([row_to_dict(row) for row in repository.recent_recognitions(limit)])


@app.post("/api/capture-sample")
def api_capture_sample():
    try:
        payload = request.get_json(force=True)
        result = service.register_frame(
            name=payload.get("name", ""),
            frame=decode_data_url(payload.get("image", "")),
            allow_duplicate=bool(payload.get("allow_duplicate", False)),
        )
        return jsonify({"ok": True, **result})
    except Exception as error:
        return jsonify({"ok": False, "error": str(error)}), 400


@app.post("/api/train")
def api_train():
    try:
        train_model()
        service.reload_cache()
    except Exception as error:
        return jsonify({"ok": False, "error": str(error)}), 400
    return jsonify({"ok": True, "message": "Embeddings rebuilt successfully."})


@app.post("/api/recognize")
def api_recognize():
    try:
        payload = request.get_json(force=True)
        threshold = float(payload.get("threshold", 0.74))
        frame = decode_data_url(payload.get("image", ""))
        results = service.recognize_frame(frame, threshold=threshold, source="web", log_event=False)
        for result in results:
            service.draw_result(frame, result)

        output_path: Path | None = None
        if results:
            output_path = OUTPUTS_DIR / f"web_recognition_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
            cv2.imwrite(str(output_path), frame)
            for result in results:
                repository.log_recognition_event(
                    source="web",
                    person_id=result.person_id,
                    person_name=result.name,
                    similarity=result.similarity,
                    distance=result.distance,
                    threshold=threshold,
                    output_path=output_path,
                )

        return jsonify(
            {
                "ok": True,
                "faces": [service.result_to_dict(result) for result in results],
                "output_path": str(output_path) if output_path else None,
            }
        )
    except Exception as error:
        return jsonify({"ok": False, "error": str(error)}), 400


@app.post("/api/people/<person_id>/rename")
def api_rename_person(person_id: str):
    try:
        payload = request.get_json(force=True)
        repository.rename_person(person_id, clean_name(payload.get("name", "")))
        service.reload_cache()
        return jsonify({"ok": True})
    except Exception as error:
        return jsonify({"ok": False, "error": str(error)}), 400


@app.delete("/api/people/<person_id>")
def api_delete_person(person_id: str):
    repository.delete_person(person_id)
    service.reload_cache()
    return jsonify({"ok": True})


@app.post("/api/backup")
def api_backup():
    return jsonify({"ok": True, "path": str(repository.backup())})


@app.post("/api/export")
def api_export():
    return jsonify({"ok": True, "path": str(repository.export_json())})


if __name__ == "__main__":
    ensure_directories()
    app.run(host="127.0.0.1", port=5000, debug=False)
