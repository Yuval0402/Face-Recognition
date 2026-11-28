from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterator

import numpy as np

from src.config import ensure_directories, settings
from src.database.serialization import blob_to_embedding, embedding_to_blob
from src.models.domain import Person, StoredEmbedding

LOGGER = logging.getLogger(__name__)


SCHEMA = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS persons (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT
);

CREATE TABLE IF NOT EXISTS face_samples (
    id TEXT PRIMARY KEY,
    person_id TEXT NOT NULL,
    image_path TEXT NOT NULL UNIQUE,
    quality REAL NOT NULL DEFAULT 0,
    captured_at TEXT NOT NULL,
    FOREIGN KEY (person_id) REFERENCES persons(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS face_embeddings (
    id TEXT PRIMARY KEY,
    person_id TEXT NOT NULL,
    sample_id TEXT,
    embedding BLOB NOT NULL,
    dimension INTEGER NOT NULL,
    model TEXT NOT NULL,
    quality REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (person_id) REFERENCES persons(id) ON DELETE CASCADE,
    FOREIGN KEY (sample_id) REFERENCES face_samples(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS recognition_events (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    person_id TEXT,
    person_name TEXT NOT NULL,
    similarity REAL NOT NULL,
    distance REAL NOT NULL,
    threshold REAL NOT NULL,
    image_path TEXT,
    output_path TEXT,
    recognized_at TEXT NOT NULL,
    FOREIGN KEY (person_id) REFERENCES persons(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_face_embeddings_person_id ON face_embeddings(person_id);
CREATE INDEX IF NOT EXISTS idx_face_samples_person_id ON face_samples(person_id);
CREATE INDEX IF NOT EXISTS idx_recognition_events_time ON recognition_events(recognized_at);
"""


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class FaceRepository:
    def __init__(self, database_path: Path | None = None) -> None:
        self.database_path = database_path or settings.database_path
        fallback_path = settings.data_dir / "app_embeddings.db"
        if database_path is None and fallback_path.exists():
            self.database_path = fallback_path
        ensure_directories()
        self.init_database()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def init_database(self) -> Path:
        self._archive_legacy_database_if_needed()
        with self.connect() as connection:
            connection.executescript(SCHEMA)
        LOGGER.info("Database ready at %s", self.database_path)
        return self.database_path

    def _archive_legacy_database_if_needed(self) -> None:
        if not self.database_path.exists():
            return
        try:
            with sqlite3.connect(self.database_path) as connection:
                person_columns = connection.execute("PRAGMA table_info(persons)").fetchall()
                embedding_columns = connection.execute("PRAGMA table_info(face_embeddings)").fetchall()
        except sqlite3.DatabaseError:
            target = settings.backups_dir / f"corrupt_app_{datetime.now():%Y%m%d_%H%M%S}.db"
            shutil.copy2(self.database_path, target)
            self.database_path.unlink()
            LOGGER.warning("Archived unreadable database to %s", target)
            return

        if not person_columns:
            return
        id_type = next((column[2].upper() for column in person_columns if column[1] == "id"), "")
        column_names = {column[1] for column in person_columns}
        if id_type == "INTEGER" or "updated_at" not in column_names or not embedding_columns:
            target = settings.backups_dir / f"legacy_app_{datetime.now():%Y%m%d_%H%M%S}.db"
            shutil.copy2(self.database_path, target)
            try:
                self.database_path.unlink()
            except PermissionError:
                self.database_path = self.database_path.with_name("app_embeddings.db")
                LOGGER.warning(
                    "Legacy database is locked. Archived copy to %s and using %s",
                    target,
                    self.database_path,
                )
                return
            LOGGER.warning("Archived legacy database to %s before creating embedding schema", target)

    def get_or_create_person(self, name: str) -> Person:
        now = utc_now()
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO persons (id, name, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET deleted_at = NULL, updated_at = excluded.updated_at
                """,
                (str(uuid.uuid4()), name, now, now),
            )
            row = connection.execute(
                "SELECT * FROM persons WHERE name = ? AND deleted_at IS NULL",
                (name,),
            ).fetchone()
        return self._person_from_row(row)

    def rename_person(self, person_id: str, new_name: str) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE persons SET name = ?, updated_at = ? WHERE id = ? AND deleted_at IS NULL",
                (new_name, utc_now(), person_id),
            )
        LOGGER.info("Renamed person %s to %s", person_id, new_name)

    def delete_person(self, person_id: str) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE persons SET deleted_at = ?, updated_at = ? WHERE id = ?",
                (utc_now(), utc_now(), person_id),
            )
        LOGGER.info("Deleted person %s", person_id)

    def add_sample_with_embedding(
        self,
        person_name: str,
        image_path: Path,
        embedding: np.ndarray,
        quality: float,
        model: str,
    ) -> tuple[str, str]:
        person = self.get_or_create_person(person_name)
        sample_id = str(uuid.uuid4())
        embedding_id = str(uuid.uuid4())
        now = utc_now()
        vector = np.asarray(embedding, dtype=np.float32)

        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO face_samples (id, person_id, image_path, quality, captured_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (sample_id, person.id, str(image_path), float(quality), now),
            )
            connection.execute(
                """
                INSERT INTO face_embeddings
                    (id, person_id, sample_id, embedding, dimension, model, quality, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    embedding_id,
                    person.id,
                    sample_id,
                    embedding_to_blob(vector),
                    int(vector.size),
                    model,
                    float(quality),
                    now,
                ),
            )
        LOGGER.info("Saved sample and embedding for %s at %s", person_name, image_path)
        return sample_id, embedding_id

    def list_people(self) -> list[Person]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT p.id, p.name, p.created_at, p.updated_at, COUNT(e.id) AS sample_count
                FROM persons p
                LEFT JOIN face_embeddings e ON e.person_id = p.id
                WHERE p.deleted_at IS NULL
                GROUP BY p.id
                ORDER BY p.name
                """
            ).fetchall()
        return [self._person_from_row(row) for row in rows]

    def load_embeddings(self) -> list[StoredEmbedding]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT e.id, e.person_id, p.name AS person_name, e.embedding, s.image_path,
                       e.quality, e.created_at
                FROM face_embeddings e
                JOIN persons p ON p.id = e.person_id
                LEFT JOIN face_samples s ON s.id = e.sample_id
                WHERE p.deleted_at IS NULL
                ORDER BY e.created_at
                """
            ).fetchall()

        embeddings: list[StoredEmbedding] = []
        for row in rows:
            try:
                embeddings.append(
                    StoredEmbedding(
                        id=row["id"],
                        person_id=row["person_id"],
                        person_name=row["person_name"],
                        vector=blob_to_embedding(row["embedding"]),
                        image_path=Path(row["image_path"]) if row["image_path"] else None,
                        quality=float(row["quality"]),
                        created_at=row["created_at"],
                    )
                )
            except Exception as error:
                LOGGER.exception("Skipping corrupted embedding %s: %s", row["id"], error)
        LOGGER.info("Loaded %s embedding(s)", len(embeddings))
        return embeddings

    def log_recognition_event(
        self,
        source: str,
        person_id: str | None,
        person_name: str,
        similarity: float,
        distance: float,
        threshold: float,
        image_path: str | None = None,
        output_path: Path | None = None,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO recognition_events
                    (id, source, person_id, person_name, similarity, distance, threshold,
                     image_path, output_path, recognized_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    source,
                    person_id,
                    person_name,
                    float(similarity),
                    float(distance),
                    float(threshold),
                    image_path,
                    str(output_path) if output_path else None,
                    utc_now(),
                ),
            )

    def recent_recognitions(self, limit: int = 20) -> list[sqlite3.Row]:
        with self.connect() as connection:
            return list(
                connection.execute(
                    """
                    SELECT source, person_name, similarity, distance, threshold,
                           image_path, output_path, recognized_at
                    FROM recognition_events
                    ORDER BY recognized_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            )

    def backup(self) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = settings.backups_dir / f"app_{timestamp}.db"
        with sqlite3.connect(self.database_path) as source, sqlite3.connect(output_path) as target:
            source.backup(target)
        LOGGER.info("Database backup written to %s", output_path)
        return output_path

    def export_json(self, output_path: Path | None = None) -> Path:
        output_path = output_path or settings.exports_dir / f"faces_{datetime.now():%Y%m%d_%H%M%S}.json"
        payload = {
            "exported_at": utc_now(),
            "people": [person.__dict__ for person in self.list_people()],
            "embeddings": [
                {
                    "id": item.id,
                    "person_id": item.person_id,
                    "person_name": item.person_name,
                    "vector": item.vector.astype(float).tolist(),
                    "image_path": str(item.image_path) if item.image_path else None,
                    "quality": item.quality,
                    "created_at": item.created_at,
                }
                for item in self.load_embeddings()
            ],
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temp_path.replace(output_path)
        LOGGER.info("Exported database JSON to %s", output_path)
        return output_path

    def import_json(self, input_path: Path) -> None:
        backup_path = self.backup()
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        with self.connect() as connection:
            for person in payload.get("people", []):
                connection.execute(
                    """
                    INSERT OR IGNORE INTO persons (id, name, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        person["id"],
                        person["name"],
                        person.get("created_at", utc_now()),
                        person.get("updated_at", utc_now()),
                    ),
                )
            for item in payload.get("embeddings", []):
                vector = np.asarray(item["vector"], dtype=np.float32)
                connection.execute(
                    """
                    INSERT OR IGNORE INTO face_embeddings
                        (id, person_id, sample_id, embedding, dimension, model, quality, created_at)
                    VALUES (?, ?, NULL, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["id"],
                        item["person_id"],
                        embedding_to_blob(vector),
                        int(vector.size),
                        "opencv_lbp_hog_v1",
                        float(item.get("quality", 0)),
                        item.get("created_at", utc_now()),
                    ),
                )
        LOGGER.info("Imported %s after backup %s", input_path, backup_path)

    def replace_database(self, source_path: Path) -> None:
        backup_path = self.backup()
        shutil.copy2(source_path, self.database_path)
        LOGGER.info("Replaced database from %s after backup %s", source_path, backup_path)

    @staticmethod
    def _person_from_row(row: sqlite3.Row) -> Person:
        return Person(
            id=row["id"],
            name=row["name"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            sample_count=int(row["sample_count"]) if "sample_count" in row.keys() else 0,
        )
