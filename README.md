# Facial Recognition System

A restart-safe, transactional facial recognition, biometric template enrollment, and identity verification system implemented in Python using OpenCV, Flask, NumPy, and SQLite.

## Table of Contents

- [1. Executive Overview](#1-executive-overview)
- [2. System Architecture](#2-system-architecture)
  - [2.1 High-Level Architecture Diagram](#21-high-level-architecture-diagram)
  - [2.2 Repository Directory Structure](#22-repository-directory-structure)
  - [2.3 Component Responsibilities](#23-component-responsibilities)
- [3. Biometric Recognition Pipeline](#3-biometric-recognition-pipeline)
  - [3.1 Face Detection and Normalization](#31-face-detection-and-normalization)
  - [3.2 Quality Scoring Heuristics](#32-quality-scoring-heuristics)
  - [3.3 Feature Extraction (LBP, HOG, Intensity Projections)](#33-feature-extraction-lbp-hog-intensity-projections)
  - [3.4 Metric Matching and Aggregate Scoring](#34-metric-matching-and-aggregate-scoring)
  - [3.5 Duplicate Face Prevention](#35-duplicate-face-prevention)
  - [3.6 Operational Threshold Guidelines](#36-operational-threshold-guidelines)
- [4. Data Architecture and Persistence Layer](#4-data-architecture-and-persistence-layer)
  - [4.1 Database Engine and Concurrency Mode](#41-database-engine-and-concurrency-mode)
  - [4.2 Relational Schema Definition](#42-relational-schema-definition)
  - [4.3 Binary Serialization Design](#43-binary-serialization-design)
  - [4.4 Legacy Database Migration and Recovery](#44-legacy-database-migration-and-recovery)
- [5. Installation and Environment Setup](#5-installation-and-environment-setup)
  - [5.1 System Prerequisites](#51-system-prerequisites)
  - [5.2 Setup on Windows (PowerShell)](#52-setup-on-windows-powershell)
  - [5.3 Setup on Linux and macOS (Bash)](#53-setup-on-linux-and-macos-bash)
  - [5.4 Environment Variables Configuration](#54-environment-variables-configuration)
- [6. Command-Line Interface (CLI)](#6-command-line-interface-cli)
  - [6.1 Interactive Terminal Mode](#61-interactive-terminal-mode)
  - [6.2 Non-Interactive Subcommand Reference](#62-non-interactive-subcommand-reference)
  - [6.3 Windows Automation Batch Scripts](#63-windows-automation-batch-scripts)
  - [6.4 Standalone Executable Compilation](#64-standalone-executable-compilation)
- [7. Web Application and REST API Reference](#7-web-application-and-rest-api-reference)
  - [7.1 Web Interface Features](#71-web-interface-features)
  - [7.2 API Endpoint Specifications](#72-api-endpoint-specifications)
- [8. Backup, Disaster Recovery, and Data Portability](#8-backup-disaster-recovery-and-data-portability)
  - [8.1 Live Database Snapshots](#81-live-database-snapshots)
  - [8.2 Portable JSON Export and Import](#82-portable-json-export-and-import)
  - [8.3 Database Restoration Procedure](#83-database-restoration-procedure)
- [9. Logging and Observability](#9-logging-and-observability)
- [10. Testing and Verification](#10-testing-and-verification)
- [11. Security, Biometric Privacy, and Regulatory Compliance](#11-security-biometric-privacy-and-regulatory-compliance)
- [12. Production Deployment and Scaling Roadmap](#12-production-deployment-and-scaling-roadmap)
- [13. License and Legal Notices](#13-license-and-legal-notices)

---

## 1. Executive Overview

Traditional computer vision prototypes frequently suffer from state-synchronization drift: identity records reside in flat text files or loose directories, biometric models require batch re-training upon each modification, and in-memory caches vanish when processes terminate.

This project provides an ACID-compliant, restart-safe facial recognition platform. By establishing a relational SQLite database configured with Write-Ahead Logging (WAL) as the single source of truth, the system guarantees that all identities, face samples, multi-dimensional feature vectors (embeddings), and recognition audit events persist reliably across application restarts, system reboots, and multi-process invocations.

### Key Capabilities

- Atomic Persistence: Person records and corresponding high-dimensional vectors are committed inside atomic transactions.
- Zero Re-Training Downtime: Newly enrolled faces are instantly indexed into the active recognition service through in-memory cache synchronization, without requiring slow batch model training.
- Safe Deserialization: Feature vectors are stored as float32 binary blobs using NumPy native formats without Python pickle, eliminating remote code execution vulnerabilities.
- Dual-Interface Architecture: Features a command-line interface (CLI) for headless automation and a Flask-driven responsive web application with real-time browser canvas overlay rendering.
- Duplicate Identity Prevention: Rejects enrollment attempts when an incoming face matches an existing identity above the duplicate similarity threshold.
- Comprehensive Audit Trail: Logs all verification events with confidence metrics, similarity scores, distance values, decision thresholds, and captured image artifacts.
- Disaster Recovery: Built-in commands for atomic SQLite live backups, JSON data interchange export/import, and automatic archival of legacy schemas.

---

## 2. System Architecture

The application adopts a modular, layered architecture separating core computer vision algorithms, persistence logic, presentation layers, and runtime configuration.

### 2.1 High-Level Architecture Diagram

```text
+-----------------------------------------------------------------------+
|                            Client Layer                               |
|   +--------------------------+         +--------------------------+   |
|   |   Web Browser Client     |         |   Terminal / CLI User    |   |
|   |  (HTML5 / Canvas / JS)   |         |   (Interactive / Args)   |   |
+---+-------------+------------+---------+-------------+------------+---+
                  |                                    |
                  | HTTP / JSON                        | Python Runtime Calls
                  v                                    v
+-----------------+------------+         +-------------+------------+---+
|      Web Presentation        |         |      Application Layer       |
|        (web_app.py)          |         |          (main.py)           |
+-----------------+------------+---------+-------------+------------+---+
                  |                                    |
                  +-----------------+------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                    Face Recognition Service                           |
|                 (src.recognition.service)                             |
|                                                                       |
|   +------------------------+        +-----------------------------+   |
|   |   OpenCVFaceDetector   |        |  OpenCVEmbeddingExtractor   |   |
|   |   - Haar Cascades      |        |  - LBP Histogram (32 bins)  |   |
|   |   - Grayscale & CLAHE  |        |  - HOG Descriptor (9 bins)  |   |
|   |   - Quality Assessment |        |  - Intensity Projection     |   |
|   +-----------+------------+        +--------------+--------------+   |
|               |                                    |                  |
|               +-----------------+------------------+                  |
|                                 |                                     |
|                                 v                                     |
|              Cosine Metric Matching & Top-K Scorer                    |
+---------------------------------+-------------------------------------+
                                  |
                                  v
+-----------------------------------------------------------------------+
|                      Persistence & Storage Layer                      |
|                      (src.database.repository)                        |
|                                                                       |
|   +---------------------------------------------------------------+   |
|   | SQLite Database (WAL Mode, Foreign Keys Enforced)             |   |
|   | - Table: persons                                              |   |
|   | - Table: face_samples                                         |   |
|   | - Table: face_embeddings (NumPy float32 BLOBs)                |   |
|   | - Table: recognition_events                                   |   |
|   +---------------------------------------------------------------+   |
|                                                                       |
|   +------------------------+        +-----------------------------+   |
|   | Filesystem Image Store |        | Backup & Export Subsystem   |   |
|   | (data/dataset, outputs)|        | (data/backups, exports)     |   |
|   +------------------------+        +-----------------------------+   |
+-----------------------------------------------------------------------+
```

### 2.2 Repository Directory Structure

```text
FaceRecognition/
|-- FaceRecognitionSystem.spec  # PyInstaller single-file build specification
|-- LICENSE                     # GNU Affero General Public License v3.0 (AGPL-3.0)
|-- README.md                   # Enterprise technical documentation
|-- build_exe.bat               # Windows batch script to compile standalone executable
|-- main.py                     # CLI entrypoint supporting subcommands and interactive menu
|-- requirements-dev.txt        # Development dependencies (PyInstaller, pytest)
|-- requirements.txt            # Production runtime dependencies (OpenCV, NumPy, Flask)
|-- run.bat                     # Windows launcher for the CLI application
|-- run_web.bat                 # Windows launcher for the web application
|-- web_app.py                  # Flask web server and REST API implementation
|-- data/                       # Application runtime data directory
|   |-- app.db                  # Primary SQLite transactional database
|   |-- backups/                # SQLite online binary snapshot archives
|   |-- dataset/                # Extracted face sample images organized by identity
|   |-- exports/                # Serialized JSON interchange export files
|   |-- logs/                   # Rotating execution log files
|   `-- outputs/                # Recognition output frames and audit captures
|-- src/                        # Core application package
|   |-- __init__.py             # Package marker
|   |-- config.py               # Central settings dataclass and environment variable resolution
|   |-- dataset.py              # Camera-based face sample collection pipeline
|   |-- recognize.py            # High-level recognition orchestrators for webcam and static images
|   |-- train.py                # Dataset synchronization and embedding rebuilding utility
|   |-- camera/
|   |   |-- __init__.py
|   |   `-- webcam.py           # Real-time OpenCV video capture loop and display
|   |-- database/
|   |   |-- __init__.py         # Database exports
|   |   |-- repository.py       # SQLite connection manager, queries, transactions, and migrations
|   |   `-- serialization.py    # NumPy vector to SQLite BLOB serializer and deserializer
|   |-- models/
|   |   |-- __init__.py
|   |   `-- domain.py           # Data transfer objects (Person, FaceDetection, StoredEmbedding, RecognitionResult)
|   |-- recognition/
|   |   |-- __init__.py
|   |   |-- detector.py         # Haar cascade face detection and CLAHE normalization
|   |   |-- embedding.py        # Deterministic LBP, HOG, and intensity feature extractor
|   |   `-- service.py          # Identity registration, duplicate checking, and matching service
|   `-- utils/
|       |-- __init__.py
|       |-- logging.py          # Console and file logger configuration
|       `-- names.py            # Sanitization helper for identity names
|-- static/                     # Web application static assets
|   |-- app.css                 # Vanilla CSS stylesheets for responsive user interface
|   `-- app.js                  # Frontend JavaScript for camera stream, canvas rendering, and REST calls
|-- templates/                  # Flask Jinja2 server-rendered templates
|   `-- index.html              # Main dashboard interface
`-- tests/                      # Automated test suite
    |-- __init__.py
    |-- test_recognition.py     # Verification tests for vector matching and threshold filtering
    |-- test_repository.py      # Persistence tests for SQLite schema, transactions, and soft deletes
    `-- test_serialization.py   # Unit tests for binary vector BLOB encoding and decoding
```

### 2.3 Component Responsibilities

1. Application Layer (`main.py`): Parses command-line arguments via `argparse`, orchestrates interactive menu prompts, and delegates tasks to domain services.
2. Web Presentation Layer (`web_app.py`): Hosts the Flask HTTP daemon, provides static asset delivery, decodes base64 DataURL images, and dispatches JSON API responses.
3. Recognition Service (`src/recognition/service.py`): Coordinates the lifecycle of face enrollment and verification. Maintains an in-memory cache of reference vectors, enforces duplicate constraints, executes cosine vector comparisons, and logs recognition events.
4. Computer Vision Engines (`src/recognition/detector.py`, `src/recognition/embedding.py`): Encapsulates image processing steps including Haar-based bounding box localization, CLAHE illumination normalization, LBP texture extraction, HOG gradient profiling, and vector normalization.
5. Persistence Layer (`src/database/repository.py`): Manages thread-safe SQLite connection contexts, applies relational schemas, handles transactions with automatic rollback on error, and executes database backup and export operations.

---

## 3. Biometric Recognition Pipeline

The recognition pipeline processes images through standardized transformation stages, converting unstructured pixel arrays into normalized, unit-norm biometric feature vectors.

### 3.1 Face Detection and Normalization

1. Grayscale Conversion: Color video frames (BGR format) are converted to single-channel 8-bit grayscale.
2. Multi-Scale Detection: Face candidates are located using an OpenCV Haar Cascade Classifier (`haarcascade_frontalface_default.xml`). The detector applies:
   - Scale factor: `1.08`
   - Minimum neighbors: `6`
   - Minimum face bounding box: `60x60` pixels (configurable via `FACE_MIN_SIZE`).
3. Spatial Normalization: Detected face regions are cropped and resized to a canonical dimension of `160x160` pixels via area-based interpolation (`cv2.INTER_AREA`).
4. Illumination Normalization: Contrast Limited Adaptive Histogram Equalization (CLAHE) is applied with a clip limit of `2.0` and an `8x8` contextual grid tile size to mitigate inconsistent ambient lighting.

### 3.2 Quality Scoring Heuristics

Every detected face is evaluated using a composite quality metric yielding a normalized floating-point score between `0.0` and `1.0`:

- Sharpness (Laplacian Variance): Evaluates image focus using the variance of the second-order derivative:
  `sharpness = Laplacian(crop).var() / 1000.0`
- Contrast (Standard Deviation): Evaluates distribution of pixel intensities:
  `contrast = crop.std() / 64.0`
- Brightness Balance: Measures deviation from the ideal median luminance of `127.5`:
  `brightness = 1.0 - abs(crop.mean() - 127.5) / 127.5`
- Composite Score:
  `quality = clip(0.35 * contrast + 0.45 * sharpness + 0.20 * brightness, 0.0, 1.0)`

Low-quality samples can be filtered to ensure high-fidelity template enrollment.

### 3.3 Feature Extraction (LBP, HOG, Intensity Projections)

The default descriptor (`OpenCVEmbeddingExtractor`, model designation `opencv_lbp_hog_v1`) provides deterministic, lightweight feature extraction requiring zero external neural network runtime dependencies:

1. Local Binary Patterns (LBP):
   - Computes 8-neighbor circular binary comparison codes across the central image pixels.
   - Divides the normalized face into an array of `40x40` pixel spatial cells.
   - Computes a 32-bin normalized frequency histogram for each cell.
2. Histogram of Oriented Gradients (HOG):
   - Computes first-order horizontal and vertical image gradients using Sobel kernels.
   - Converts gradients into polar coordinates (magnitude and direction).
   - Groups pixels into `40x40` cells and bins gradient directions into 9 angular sectors across `[0, 180]` degrees, weighted by gradient magnitude.
   - Applies L2 normalization across the resultant concatenation.
3. Intensity Projection:
   - Subsamples the normalized face to a `16x16` pixel representation.
   - Flattened and scaled to floating-point values in `[0.0, 1.0]`.
4. Vector Synthesis and L2 Normalization:
   - The concatenated vector is compiled into a single contiguous 1D NumPy array of type `float32`.
   - The vector is normalized onto the unit hypersphere:
     `v_norm = v / ||v||_2`

### 3.4 Metric Matching and Aggregate Scoring

Given a query embedding vector `q` and a set of enrolled vectors `{s_i}`:

1. Vector Similarity: Computes the cosine similarity:
   `cos_sim(q, s_i) = (q . s_i) / (||q||_2 * ||s_i||_2)`
   Because all vectors are pre-normalized to unit norm, this simplifies to the dot product:
   `cos_sim(q, s_i) = dot(q, s_i)`
2. Per-Identity Top-K Aggregation:
   - Enrolled embeddings are partitioned by identity (`person_id`).
   - For each identity, candidate similarities are sorted in descending order.
   - An aggregate similarity score is computed by taking the arithmetic mean of the top `min(len(samples), 5)` highest sample matches:
     `aggregate_score = mean(top_5(similarities))`
   - This multi-sample aggregation prevents a single degraded enrollment image from skewing recognition results.
3. Decision Boundary:
   - The candidate identity with the highest aggregate score is selected.
   - If `highest_aggregate_score >= threshold`, the match is accepted.
   - If `highest_aggregate_score < threshold`, the classification evaluates to `"Unknown"`.
4. Confidence and Distance Metrics:
   - `distance = 1.0 - aggregate_score`
   - `confidence = max(0.0, min(1.0, (aggregate_score - threshold) / (1.0 - threshold)))`

### 3.5 Duplicate Face Prevention

During identity enrollment, the system checks whether the submitted face vector matches an existing registered identity:

- If `similarity >= duplicate_threshold` (default: `0.88`) and the matched identity differs from the target identity, registration aborts with a validation error:
  `Face is already registered as <existing_name> (similarity <score>)`
- Batch capture flows or manual overrides can bypass this check using the `allow_duplicate=True` flag when accumulating varied samples for the same person.

### 3.6 Operational Threshold Guidelines

| Threshold Range | Sensitivity Level | Recommended Operating Context | False Positive Rate | False Negative Rate |
| :--- | :--- | :--- | :--- | :--- |
| 0.80 - 0.88 | Strict | High-security physical access, sensitive systems | Minimal | Moderate |
| 0.70 - 0.78 | Balanced | Office attendance, standard desktop login, controlled indoor lighting | Low | Low |
| 0.60 - 0.69 | Permissive | Unconstrained surveillance, challenging lighting conditions | Moderate | Minimal |

The application defaults to `0.74` for recognition and `0.88` for duplicate detection.

---

## 4. Data Architecture and Persistence Layer

### 4.1 Database Engine and Concurrency Mode

The data layer uses an embedded SQLite database (`data/app.db`) configured for high durability and concurrent performance:

- Foreign Keys: `PRAGMA foreign_keys = ON;` guarantees referential integrity across cascading deletions.
- Write-Ahead Logging: `PRAGMA journal_mode = WAL;` allows non-blocking concurrent reads while write transactions are committed.
- Thread Context Safety: Database connections are initialized per operation within Python context managers (`@contextmanager def connect()`), executing explicit commits on success and rollbacks on exceptions.

### 4.2 Relational Schema Definition

The schema consists of four core tables:

```sql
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
```

#### Field Specifications

- `persons`: Maintains the identity master record. The `deleted_at` field implements soft deletion; querying active users filters on `deleted_at IS NULL`.
- `face_samples`: Stores references to captured cropped image files in `data/dataset/<name>/` along with computed quality scores.
- `face_embeddings`: Stores binary serialized feature vectors linked to a person and sample. `model` tracks the feature extraction version (`opencv_lbp_hog_v1`).
- `recognition_events`: Audit log capturing all recognition transactions from web and webcam sources, noting match similarity, decision thresholds, and output render paths.

### 4.3 Binary Serialization Design

To store NumPy floating-point arrays within SQLite BLOB columns securely and portably:

- Serialization (`embedding_to_blob`):
  Uses `io.BytesIO` and `np.save(buffer, array, allow_pickle=False)`.
  This outputs standard binary `.npy` format containing shape, datatype, and byte-order metadata.
- Deserialization (`blob_to_embedding`):
  Reads from bytes using `np.load(buffer, allow_pickle=False)`.
  Prohibiting Python pickle prevents arbitrary code execution when loading untrusted database records.

### 4.4 Legacy Database Migration and Recovery

When the application initializes, `FaceRepository.init_database()` checks the existing database structure:

- If legacy schema indicators are found (for example, integer primary keys or missing `face_embeddings` tables), the legacy file is safely backed up to `data/backups/legacy_app_<timestamp>.db`.
- If Windows file locks prevent deleting the legacy database file, the application gracefully initializes and attaches to `data/app_embeddings.db`, avoiding application crashes.
- Corrupted database files are archived to `data/backups/corrupt_app_<timestamp>.db`.

---

## 5. Installation and Environment Setup

### 5.1 System Prerequisites

- Python 3.10, 3.11, 3.12, or 3.13 (64-bit recommended)
- Video Capture Hardware: USB Webcam or integrated camera device
- Operating System: Microsoft Windows 10/11, Ubuntu 20.04/22.04 LTS, Debian 11/12, or macOS 12+

### 5.2 Setup on Windows (PowerShell)

1. Clone or open the repository folder:
   ```powershell
   cd c:\Users\chaud\Programming\FaceRecognition
   ```

2. Initialize a Python virtual environment:
   ```powershell
   python -m venv .venv
   ```

3. Configure execution policy (if PowerShell script execution is restricted):
   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   ```

4. Activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

5. Install dependencies:
   ```powershell
   pip install --upgrade pip
   pip install -r requirements.txt
   pip install -r requirements-dev.txt
   ```

6. Initialize database schema:
   ```powershell
   python main.py init-db
   ```

### 5.3 Setup on Linux and macOS (Bash)

1. Navigate to the project root:
   ```bash
   cd /path/to/FaceRecognition
   ```

2. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Upgrade packaging tools and install requirements:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   pip install -r requirements-dev.txt
   ```

4. Initialize database:
   ```bash
   python3 main.py init-db
   ```

### 5.4 Environment Variables Configuration

The application supports configuration via environment variables:

| Variable Name | Type | Default Value | Description |
| :--- | :--- | :--- | :--- |
| `FACE_APP_DATA_DIR` | String (Path) | `<project_root>/data` | Root path for database, logs, datasets, backups, and exports |
| `FACE_DUPLICATE_THRESHOLD` | Float | `0.88` | Cosine similarity threshold above which duplicate face enrollment is rejected |
| `FACE_RECOGNITION_THRESHOLD`| Float | `0.74` | Minimum cosine similarity required to accept a positive recognition classification |
| `FACE_MIN_SIZE` | Integer | `60` | Minimum bounding box width and height (pixels) for face detection |
| `FACE_LOG_LEVEL` | String | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |

Example: Setting custom variables in PowerShell:
```powershell
$env:FACE_RECOGNITION_THRESHOLD = "0.78"
$env:FACE_LOG_LEVEL = "DEBUG"
python main.py recognize
```

---

## 6. Command-Line Interface (CLI)

The CLI supports both an interactive terminal menu and direct command invocation for scripted automation.

### 6.1 Interactive Terminal Mode

Running `main.py` without arguments launches the interactive numbered menu:

```powershell
python main.py
```

Output:
```text
Facial Recognition System
1. Collect face samples
2. Rebuild embeddings from dataset
3. Recognize from webcam
4. Recognize from image
5. List people
6. Recognition history
7. Backup database
8. Export database
9. Delete person
10. Exit
Choose an option:
```

### 6.2 Non-Interactive Subcommand Reference

#### `init-db`
Creates or upgrades the SQLite database schema and guarantees that directory structures exist.
```powershell
python main.py init-db
```

#### `collect`
Activates the webcam to capture a specified number of face samples for a target identity. Samples are normalized and stored as image files and database embeddings.
```powershell
python main.py collect --name alice --samples 25 --camera 0
```
- `--name` (Required): Unique identity name.
- `--samples` (Optional, Default: `20`): Target number of face crops to capture.
- `--camera` (Optional, Default: `0`): OpenCV video device index.

#### `train`
Scans `data/dataset/<name>/*.jpg` images, detects face crops, computes feature vectors, and inserts any missing records into the database.
```powershell
python main.py train --min-size 40
```
- `--min-size` (Optional, Default: `40`): Minimum face size threshold for detection during training.

#### `recognize`
Starts a real-time webcam video feed with on-screen bounding boxes, recognized identity labels, and similarity scores. Press `q` to terminate.
```powershell
python main.py recognize --camera 0 --threshold 0.74
```
- `--camera` (Optional, Default: `0`): Video capture device index.
- `--threshold` (Optional, Default: `0.74`): Decision threshold.

#### `recognize-image`
Runs face recognition on a static image file, prints matches to stdout, and writes an annotated copy to `data/outputs/`.
```powershell
python main.py recognize-image --image path\to\photo.jpg --threshold 0.74
```
- `--image` (Required): Path to the target image file.
- `--threshold` (Optional, Default: `0.74`): Similarity cutoff.

#### `list-people`
Displays a tabular list of registered identities, UUIDs, sample counts, and enrollment timestamps.
```powershell
python main.py list-people
```

#### `rename-person`
Updates the name of an existing identity by UUID.
```powershell
python main.py rename-person --id 3b86cbb2-1678-43e9-a312-3c8728b7e719 --name bob_smith
```

#### `delete-person`
Soft-deletes an identity record. Associated samples and embeddings are excluded from future matching cycles.
```powershell
python main.py delete-person --id 3b86cbb2-1678-43e9-a312-3c8728b7e719
```

#### `history`
Outputs the most recent recognition audit events recorded by the system.
```powershell
python main.py history --limit 25
```
- `--limit` (Optional, Default: `20`): Maximum rows to return.

#### `backup-db`
Creates an atomic, non-blocking binary snapshot of the database in `data/backups/`.
```powershell
python main.py backup-db
```

#### `export-db`
Exports all registered people and their float32 embedding vectors to an interchange JSON file.
```powershell
python main.py export-db --output data\exports\faces_backup.json
```
- `--output` (Optional): Target file path. Defaults to `data/exports/faces_<timestamp>.json`.

#### `import-db`
Restores identity records and embedding vectors from a previously generated JSON export. Creates a backup snapshot prior to executing the import.
```powershell
python main.py import-db --input data\exports\faces_backup.json
```
- `--input` (Required): Path to the source JSON file.

### 6.3 Windows Automation Batch Scripts

The root directory contains three batch scripts:

- `run.bat`: Checks for `.venv`, installs requirements, and runs `main.py`.
- `run_web.bat`: Verifies environment and launches `web_app.py` at `http://127.0.0.1:5000`.
- `build_exe.bat`: Compiles the CLI application into a standalone Windows binary via PyInstaller.

### 6.4 Standalone Executable Compilation

To compile a self-contained executable for Windows without requiring Python on the host system:

```powershell
.\build_exe.bat
```

Or manually:
```powershell
pyinstaller --noconfirm --onefile --name FaceRecognitionSystem main.py
```

The resulting binary is written to `dist\FaceRecognitionSystem.exe`.

---

## 7. Web Application and REST API Reference

The web application runs on Flask and exposes both an HTML5 administrative dashboard and a JSON REST API.

To start the web application:
```powershell
python web_app.py
```
Open a browser and navigate to `http://127.0.0.1:5000`.

### 7.1 Web Interface Features

- Live Browser Camera Feed: Streams local video through `navigator.mediaDevices.getUserMedia`.
- Canvas Overlay: Renders bounding boxes and label cards directly over detected faces.
- Single Sample Enrollment: Captures the current frame and registers it under the entered name.
- 25-Sample Burst Enrollment: Automatically captures 25 consecutive samples with intervals to build a robust multi-angle profile.
- On-Demand Verification: Captures the frame, passes it to the recognition service, and renders detection bounding boxes with similarity scores.
- Database Management: Trigger database backups and JSON exports directly from the dashboard toolbar.
- Live Administration Tables: Manage registered people with sample counts and view the live audit history log.

### 7.2 API Endpoint Specifications

#### `GET /api/people`
Returns a list of all active registered people.

Response (`200 OK`):
```json
[
  {
    "id": "7d9b9a67-93c6-4318-97f2-14eb58d929aa",
    "name": "alice",
    "created_at": "2026-10-02T03:30:00Z",
    "updated_at": "2026-10-02T03:30:00Z",
    "sample_count": 25
  }
]
```

#### `GET /api/history`
Returns recent recognition audit events.

Query Parameters:
- `limit` (Integer, Optional, Default: `20`): Maximum events to return.

Response (`200 OK`):
```json
[
  {
    "source": "web",
    "person_name": "alice",
    "similarity": 0.842,
    "distance": 0.158,
    "threshold": 0.74,
    "image_path": null,
    "output_path": "c:\\...\\data\\outputs\\web_recognition_20261002_033215_123456.jpg",
    "recognized_at": "2026-10-02T03:32:15Z"
  }
]
```

#### `POST /api/capture-sample`
Registers a face from a base64-encoded image data URL.

Request Payload:
```json
{
  "name": "alice",
  "image": "data:image/jpeg;base64,/9j/4AAQSkZJRg...",
  "allow_duplicate": false
}
```

Response (`200 OK`):
```json
{
  "ok": true,
  "name": "alice",
  "sample_id": "9cf3a562-1b1e-4501-a1e4-4cb62d294860",
  "embedding_id": "4b684cb3-0bfb-4ca9-a9a3-5c77e7e59d41",
  "image_path": "c:\\...\\data\\dataset\\alice\\alice_0001.jpg",
  "quality": 0.782,
  "box": {
    "x": 180,
    "y": 120,
    "width": 140,
    "height": 140
  },
  "sample_count": 1
}
```

Error Response (`400 Bad Request`):
```json
{
  "ok": false,
  "error": "Face is already registered as bob (similarity 0.91)."
}
```

#### `POST /api/recognize`
Runs face recognition against an uploaded frame.

Request Payload:
```json
{
  "image": "data:image/jpeg;base64,/9j/4AAQSkZJRg...",
  "threshold": 0.74
}
```

Response (`200 OK`):
```json
{
  "ok": true,
  "faces": [
    {
      "name": "alice",
      "person_id": "7d9b9a67-93c6-4318-97f2-14eb58d929aa",
      "similarity": 0.835,
      "confidence": 0.365,
      "distance": 0.165,
      "sample_count": 25,
      "box": {
        "x": 182,
        "y": 124,
        "width": 138,
        "height": 138
      }
    }
  ],
  "output_path": "c:\\...\\data\\outputs\\web_recognition_20261002_033501_654321.jpg"
}
```

#### `POST /api/train`
Re-indexes disk sample files into the database and refreshes the in-memory vector cache.

Response (`200 OK`):
```json
{
  "ok": true,
  "message": "Embeddings rebuilt successfully."
}
```

#### `POST /api/people/<person_id>/rename`
Renames an existing person record.

Request Payload:
```json
{
  "name": "alice_cooper"
}
```

Response (`200 OK`):
```json
{
  "ok": true
}
```

#### `DELETE /api/people/<person_id>`
Soft-deletes a registered identity.

Response (`200 OK`):
```json
{
  "ok": true
}
```

#### `POST /api/backup`
Triggers an immediate SQLite binary backup.

Response (`200 OK`):
```json
{
  "ok": true,
  "path": "c:\\...\\data\\backups\\app_20261002_033800.db"
}
```

#### `POST /api/export`
Exports database contents to JSON.

Response (`200 OK`):
```json
{
  "ok": true,
  "path": "c:\\...\\data\\exports\\faces_20261002_033815.json"
}
```

---

## 8. Backup, Disaster Recovery, and Data Portability

### 8.1 Live Database Snapshots

The repository utilizes the SQLite Online Backup API (`sqlite3.Connection.backup`):

- Lock-Free Copying: Performs incremental page-level copying from the source database connection to the target file.
- Non-Blocking: Does not freeze external reader processes or concurrent web requests.
- Consistent State: Guarantees that the resulting snapshot file (`data/backups/app_<timestamp>.db`) is a clean, uncorrupted replica.

Programmatic invocation:
```python
from src.database import FaceRepository
repo = FaceRepository()
backup_path = repo.backup()
print(f"Snapshot created: {backup_path}")
```

### 8.2 Portable JSON Export and Import

For cross-platform migrations, auditing, or disaster recovery, the application provides JSON data interchange:

- Export Format: Serializes all active identities along with uncompressed `float` array representations of every embedding vector.
- Atomic Writes: Writes out to a temporary file (`.json.tmp`) and performs an atomic rename/replace to prevent incomplete files during interruptions.
- Idempotent Import: Uses `INSERT OR IGNORE` clauses to safely merge JSON archives into existing databases without creating duplicate keys or overwriting newer records.

Example JSON Structure:
```json
{
  "exported_at": "2026-10-02T03:40:00Z",
  "people": [
    {
      "id": "7d9b9a67-93c6-4318-97f2-14eb58d929aa",
      "name": "alice",
      "created_at": "2026-10-02T03:30:00Z",
      "updated_at": "2026-10-02T03:30:00Z",
      "sample_count": 1
    }
  ],
  "embeddings": [
    {
      "id": "4b684cb3-0bfb-4ca9-a9a3-5c77e7e59d41",
      "person_id": "7d9b9a67-93c6-4318-97f2-14eb58d929aa",
      "person_name": "alice",
      "vector": [0.0341, -0.0125, 0.0891],
      "image_path": "c:\\...\\data\\dataset\\alice\\alice_0001.jpg",
      "quality": 0.782,
      "created_at": "2026-10-02T03:30:01Z"
    }
  ]
}
```

### 8.3 Database Restoration Procedure

To restore the system from a previous snapshot or file backup:

1. Terminate all active `web_app.py` and `main.py` processes.
2. Locate the desired backup file in `data/backups/app_<timestamp>.db`.
3. Overwrite `data/app.db` with the backup file:
   ```powershell
   Copy-Item -Path "data\backups\app_20261002_033800.db" -Destination "data\app.db" -Force
   ```
4. Verify database integrity and reload the embedding cache:
   ```powershell
   python main.py list-people
   ```

---

## 9. Logging and Observability

Execution events are written concurrently to the console and to a persistent log file:

```text
data/logs/app.log
```

Log messages adhere to a structured key-value pattern:

```text
2026-10-02 03:30:01 [INFO] src.database.repository: Database ready at c:\...\data\app.db
2026-10-02 03:30:05 [INFO] src.recognition.service: Registration success name=alice sample=9cf3a562 embedding=4b684cb3 quality=0.782
2026-10-02 03:32:15 [INFO] src.recognition.service: Match source=web name=alice similarity=0.835 threshold=0.740
2026-10-02 03:38:00 [INFO] src.database.repository: Database backup written to c:\...\data\backups\app_20261002_033800.db
```

Monitored events include:
- Database initialization and schema creation
- Legacy database archival and file lock mitigation
- Enrollment success, duplicate rejection, and image persistence
- Cache reloads and total vector count updates
- Verification matches, aggregate similarities, and threshold evaluations
- Hardware camera acquisition and stream termination

---

## 10. Testing and Verification

The repository includes automated unit and integration tests under the `tests/` directory:

- `test_serialization.py`: Validates binary encoding/decoding of NumPy arrays and ensures corrupted byte arrays fail gracefully.
- `test_repository.py`: Verifies SQLite table initialization, CRUD transactions, soft deletion rules, foreign key constraints, and restart persistence.
- `test_recognition.py`: Tests the recognition matching engine, cosine similarity aggregation, top-k scoring, and threshold rejection for unknown faces.

To execute the test suite:

```powershell
pytest -v
```

Expected output:
```text
============================= test session starts =============================
platform win32 -- Python 3.x.x, pytest-8.x.x
collected 3 items

tests/test_recognition.py .                                              [ 33%]
tests/test_repository.py .                                               [ 66%]
tests/test_serialization.py .                                            [100%]

============================== 3 passed in 0.45s ==============================
```

---

## 11. Security, Biometric Privacy, and Regulatory Compliance

Biometric identifiers represent sensitive personal data subject to stringent regulatory frameworks including GDPR (General Data Protection Regulation, Article 9), CCPA/CPRA, and BIPA (Illinois Biometric Information Privacy Act). Deployments must adhere to the following principles:

1. Secure Storage and Access Controls:
   - Restrict read and write permissions to the `data/` directory using operating system Access Control Lists (ACLs) or POSIX permissions (`chmod 700`).
   - For enterprise deployments, configure full-disk encryption (BitLocker, LUKS) or database-level encryption via SQLCipher.
2. In-Transit Encryption:
   - The default Flask development server does not provide TLS/HTTPS.
   - Do not expose `web_app.py` directly to public networks. Place the service behind a reverse proxy (Nginx, Caddy, or Apache) configured with TLS 1.3 certificates.
3. Deserialization Safety:
   - The system explicitly avoids Python `pickle`. Embeddings are stored and loaded via NumPy native binary format with `allow_pickle=False` to prevent arbitrary code execution attacks.
4. Liveness and Anti-Spoofing:
   - The default detector uses 2D Haar cascades and texture descriptors. It does not include active liveness detection (e.g., eye blink challenges, infrared structured light, or 3D depth sensing).
   - Do not use this baseline implementation as an unattended security gate without supplemental liveness verification.
5. Data Minimization and Retention:
   - Use the `delete-person` command or API endpoint to purge identity data when consent is withdrawn or retention periods expire.

---

## 12. Production Deployment and Scaling Roadmap

For enterprise deployments exceeding thousands of identities or requiring high-availability clustering:

1. Vector Index Acceleration:
   - SQLite linear scanning computes `O(N)` dot products across all enrolled samples.
   - For datasets exceeding 50,000 vectors, integrate an Approximate Nearest Neighbor (ANN) index such as FAISS (Facebook AI Similarity Search), HNSWlib, or dedicated vector databases like Qdrant, Milvus, or `pgvector` on PostgreSQL.
2. Deep Learning Embedding Backends:
   - Replace `OpenCVEmbeddingExtractor` with deep neural network backends such as InsightFace (ArcFace / MobileFaceNet) or DeepFace running on ONNX Runtime or TensorRT.
   - The `face_embeddings` table already stores the `model` identifier and supports arbitrary vector dimensions.
3. Application Server Hardening:
   - Replace the Flask development server with an ASGI/WSGI production server:
     ```bash
     gunicorn -w 4 -b 127.0.0.1:5000 web_app:app
     ```
4. Background Worker Queues:
   - Decouple camera capture from feature extraction by publishing image frames to a Redis or RabbitMQ queue, processing recognition asynchronously via Celery worker pools.

---

## 13. License and Legal Notices

This project is licensed under the **GNU Affero General Public License Version 3.0 (AGPL-3.0)**.

### Summary of Licensing Terms

- Freedom to Run and Modify: You are permitted to run, modify, study, and distribute this software.
- Copyleft Protection: Any derivative works or modifications based on this code must also be released under the AGPL-3.0 license with complete corresponding source code.
- Remote Network Interaction (Section 13): If you run a modified version of this software on a server and allow users to interact with it remotely over a network, you MUST provide an opportunity for all users to download the complete corresponding source code of your modified version, at no charge, through standard network protocols.
- No Commercial Restrictions: Commercial use is permitted provided the copyleft and source disclosure terms of the AGPL-3.0 are strictly maintained.
- Patent Grants: The license provides an explicit patent grant from all contributors to users of the software.
- Disclaimer of Warranty: The software is provided "AS IS", without warranty of any kind, express or implied.

For the full legal text, refer to the [LICENSE](LICENSE) file included in the root directory of this repository.

Copyright (C) 2026 ShubhXDev3200. All rights reserved.
