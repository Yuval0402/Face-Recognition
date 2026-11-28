from __future__ import annotations

import numpy as np

from src.database import FaceRepository


def test_embedding_persists_across_repository_instances(tmp_path):
    db_path = tmp_path / "app.db"
    repo = FaceRepository(db_path)
    vector = np.ones(32, dtype=np.float32)

    repo.add_sample_with_embedding("alice", tmp_path / "alice_0001.jpg", vector, 0.9, "test")

    reloaded = FaceRepository(db_path).load_embeddings()
    assert len(reloaded) == 1
    assert reloaded[0].person_name == "alice"
    assert np.allclose(reloaded[0].vector, vector)


def test_delete_person_removes_from_active_embedding_cache(tmp_path):
    repo = FaceRepository(tmp_path / "app.db")
    repo.add_sample_with_embedding("alice", tmp_path / "alice.jpg", np.ones(8, dtype=np.float32), 0.8, "test")
    person = repo.list_people()[0]

    repo.delete_person(person.id)

    assert repo.list_people() == []
    assert repo.load_embeddings() == []
