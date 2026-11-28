from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path


def _root_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    root_dir: Path = _root_dir()
    data_dir: Path = Path(os.getenv("FACE_APP_DATA_DIR", _root_dir() / "data"))
    face_size: tuple[int, int] = (160, 160)
    duplicate_threshold: float = float(os.getenv("FACE_DUPLICATE_THRESHOLD", "0.88"))
    recognition_threshold: float = float(os.getenv("FACE_RECOGNITION_THRESHOLD", "0.74"))
    min_face_size: int = int(os.getenv("FACE_MIN_SIZE", "60"))
    window_name: str = "Facial Recognition System"
    log_level: str = os.getenv("FACE_LOG_LEVEL", "INFO")

    @property
    def dataset_dir(self) -> Path:
        return self.data_dir / "dataset"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"

    @property
    def backups_dir(self) -> Path:
        return self.data_dir / "backups"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "app.db"


settings = Settings()

DATA_DIR = settings.data_dir
DATASET_DIR = settings.dataset_dir
MODELS_DIR = settings.models_dir
OUTPUTS_DIR = settings.outputs_dir
DATABASE_PATH = settings.database_path
FACE_SIZE = settings.face_size
WINDOW_NAME = settings.window_name


def ensure_directories() -> None:
    for directory in (
        settings.data_dir,
        settings.dataset_dir,
        settings.models_dir,
        settings.outputs_dir,
        settings.backups_dir,
        settings.exports_dir,
        settings.logs_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
