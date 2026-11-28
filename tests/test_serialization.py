from __future__ import annotations

import numpy as np

from src.database.serialization import blob_to_embedding, embedding_to_blob


def test_numpy_embedding_round_trip():
    vector = np.linspace(0, 1, 64, dtype=np.float32)
    restored = blob_to_embedding(embedding_to_blob(vector))
    assert restored.dtype == np.float32
    assert np.allclose(restored, vector)
