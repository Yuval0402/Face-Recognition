from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Person:
    id: str
    name: str
    created_at: str
    updated_at: str
    sample_count: int = 0


@dataclass(frozen=True)
class StoredEmbedding:
    id: str
    person_id: str
    person_name: str
    vector: np.ndarray
    image_path: Path | None
    quality: float
    created_at: str


@dataclass(frozen=True)
class FaceDetection:
    box: tuple[int, int, int, int]
    crop: np.ndarray
    quality: float


@dataclass(frozen=True)
class RecognitionResult:
    name: str
    person_id: str | None
    similarity: float
    confidence: float
    distance: float
    box: tuple[int, int, int, int]
    matched_samples: int
