from __future__ import annotations

import io

import numpy as np


def embedding_to_blob(vector: np.ndarray) -> bytes:
    normalized = np.asarray(vector, dtype=np.float32)
    buffer = io.BytesIO()
    np.save(buffer, normalized, allow_pickle=False)
    return buffer.getvalue()


def blob_to_embedding(blob: bytes) -> np.ndarray:
    buffer = io.BytesIO(blob)
    vector = np.load(buffer, allow_pickle=False)
    return np.asarray(vector, dtype=np.float32)
