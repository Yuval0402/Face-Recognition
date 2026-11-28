from __future__ import annotations

import numpy as np

from src.database import FaceRepository
from src.recognition.service import FaceRecognitionService


def test_match_uses_persisted_embeddings_after_restart(tmp_path):
    db_path = tmp_path / "app.db"
    repo = FaceRepository(db_path)
    vector = np.zeros(16, dtype=np.float32)
    vector[0] = 1.0
    repo.add_sample_with_embedding("alice", tmp_path / "alice.jpg", vector, 0.9, "test")

    service = FaceRecognitionService(repository=FaceRepository(db_path))
    result = service.match_embedding(vector, (0, 0, 10, 10), threshold=0.74)

    assert result.name == "alice"
    assert result.similarity > 0.99


def test_unknown_when_similarity_is_below_threshold(tmp_path):
    repo = FaceRepository(tmp_path / "app.db")
    stored = np.zeros(16, dtype=np.float32)
    stored[0] = 1.0
    query = np.zeros(16, dtype=np.float32)
    query[1] = 1.0
    repo.add_sample_with_embedding("alice", tmp_path / "alice.jpg", stored, 0.9, "test")

    result = FaceRecognitionService(repository=repo).match_embedding(query, (0, 0, 10, 10), threshold=0.74)

    assert result.name == "Unknown"
