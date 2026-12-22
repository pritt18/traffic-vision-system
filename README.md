# Traffic Vision System

A modular Python computer vision system that processes traffic video, detects and classifies vehicles across four target classes (`car`, `motorcycle`, `bus`, `truck`), tracks unique vehicles across frames, optionally detects and reads vehicle number plates, exports structured CSV results, and includes a standalone evaluation script for unique-vehicle counting.

> **Status:** All core modules, the `python -m src` CLI, the CSV exporter, and the standalone evaluation script are implemented and verified by offline unit tests (`480 passed`). Real-video detection, tracking, and OCR accuracy have **not** yet been evaluated against manually annotated ground truth.

## Implemented Features

- **Video input & frame sampling** (`src/video/reader.py`) — Validates metadata, computes frame timestamps (`frame_index / fps`), and streams frames sequentially via OpenCV without loading entire videos into memory.
- **Vehicle detection & classification** (`src/detection/vehicle_detector.py`) — Lazy-loading Ultralytics YOLO detector (default `yolov8n.pt`) filtered strictly to COCO classes `car` (2), `motorcycle` (3), `bus` (5), and `truck` (7).
- **Multi-object vehicle tracking** (`src/tracking/vehicle_tracker.py`) — Consumes precomputed `Detection` objects via `supervision.ByteTrack` (`supervision==0.30.9`) with zero duplicate YOLO inference and strict metadata consistency verification.
- **Unique vehicle counting** (`src/processing/vehicle_pipeline.py`) — Maintains one record per unique `track_id`, preserving initial `vehicle_class` and earliest `first_seen_seconds`.
- **Optional license-plate detection & OCR** (`src/recognition/`) — Local YOLO plate detector (`license_plate_detector.py`) and lazy EasyOCR recognizer with preprocessing, polygon-area validation, deterministic reading-order sorting, and text normalization (`plate_ocr.py`). Disabled by default unless `TVS_PLATE_MODEL_PATH` points to a local plate detector weights file.
- **Spatial plate-to-vehicle matching** (`src/processing/vehicle_pipeline.py`) — Containment + plate-center check with ambiguity rejection so overlapping vehicles never receive guessed plates.
- **CSV export** (`src/processing/csv_exporter.py`) — Writes UTF-8 CSV with exact schema `vehicle_class,plate_text,first_seen_seconds`.
- **CLI execution** (`src/cli.py`, `src/__main__.py`) — Run via `python -m src` with validated arguments, logging, error handling, and summary output.
- **Reproducible evaluation** (`evaluation/evaluate.py`) — Standalone stdlib-only script comparing predicted CSVs against manually annotated ground truth using optimal deterministic 1D dynamic programming matching.

## Architecture

```mermaid
flowchart LR
    CLI["src/cli.py<br/>python -m src"] --> V["src/video/reader.py<br/>Metadata &amp; Frame Sampling"]
    V --> VD["src/detection/vehicle_detector.py<br/>YOLO Vehicle Detection"]
    VD --> T["src/tracking/vehicle_tracker.py<br/>Supervision ByteTrack"]
    T --> P["src/processing/vehicle_pipeline.py<br/>Per-Track Aggregation &amp; Spatial Matching"]
    PD["src/recognition/license_plate_detector.py<br/>Optional Plate Detection"] -.-> P
    OCR["src/recognition/plate_ocr.py<br/>Optional EasyOCR &amp; Normalization"] -.-> P
    P --> CSV["src/processing/csv_exporter.py<br/>UTF-8 CSV Export"]
    C["src/config.py"] -.-> CLI
    CSV --> OUT["outputs/results.csv"]
    OUT --> EVAL["evaluation/evaluate.py<br/>Counting Evaluation"]
```

## Repository Structure

```text
traffic-vision-system/
├── src/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── config.py
│   ├── video/
│   │   ├── __init__.py
│   │   └── reader.py
│   ├── detection/
│   │   ├── __init__.py
│   │   └── vehicle_detector.py
│   ├── tracking/
│   │   ├── __init__.py
│   │   └── vehicle_tracker.py
│   ├── recognition/
│   │   ├── __init__.py
│   │   ├── license_plate_detector.py
│   │   └── plate_ocr.py
│   ├── processing/
│   │   ├── __init__.py
│   │   ├── vehicle_pipeline.py
│   │   └── csv_exporter.py
│   └── utils/
│       └── __init__.py
├── tests/
│   ├── __init__.py
│   ├── test_cli.py
│   ├── test_config.py
│   ├── test_csv_exporter.py
│   ├── test_evaluation.py
│   ├── test_license_plate_detector.py
│   ├── test_plate_ocr.py
│   ├── test_vehicle_detector.py
│   ├── test_vehicle_pipeline.py
│   ├── test_vehicle_tracker.py
│   └── test_video_reader.py
├── evaluation/
│   ├── README.md
│   ├── evaluate.py
│   └── ground_truth_template.csv
├── data/
│   └── README.md
├── outputs/
├── report/
│   └── report.md
├── README.md
├── setup.md
├── requirements.txt
├── .gitignore
└── .env.example
```

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

See [setup.md](setup.md) for detailed Windows and Google Colab setup instructions, environment configuration, and troubleshooting.

## CLI Usage

```powershell
# Show CLI help
python -m src --help

# Process a video using the default output path (outputs/results.csv)
python -m src --video data/input.mp4

# Write to a custom CSV path
python -m src --video data/input.mp4 --output outputs/custom_results.csv

# Set the frame sampling interval in seconds (default: 1.0)
python -m src --video data/input.mp4 --sample-interval 0.5
```

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `--video` | Yes | — | Path to the input traffic video file |
| `--output` | No | `outputs/results.csv` (via `config.results_csv_path`) | Destination CSV file path |
| `--sample-interval` | No | `1.0` | Positive finite sampling interval in seconds |

> **Optional Plate Recognition:** Plate detection and OCR are **disabled** by default when `TVS_PLATE_MODEL_PATH` is unset. The CLI still detects, tracks, and counts vehicles and writes empty `plate_text` values. To enable plate recognition, set `TVS_PLATE_MODEL_PATH` to a local YOLO-compatible license-plate detector weights file. Real-footage plate recognition has **not** yet been validated.

## CSV Output Schema

The CLI writes one row per unique tracked vehicle to `outputs/results.csv` (or `--output` / `TVS_RESULTS_CSV_PATH`) using UTF-8 encoding and LF line endings:

| Column | Description |
| --- | --- |
| `vehicle_class` | One of `car`, `motorcycle`, `bus`, `truck` |
| `plate_text` | Normalized uppercase alphanumeric plate text, or empty if disabled/unreadable |
| `first_seen_seconds` | Earliest timestamp (in seconds) from the start of the video when the vehicle was observed |

## Evaluation

Compare pipeline output against manually annotated ground truth (`vehicle_class,first_seen_seconds`, starting from [evaluation/ground_truth_template.csv](evaluation/ground_truth_template.csv)):

```powershell
python evaluation/evaluate.py --predictions outputs/results.csv --ground-truth evaluation/ground_truth.csv --tolerance 2.0
```

- Matches predictions to ground truth one-to-one within the same class and timestamp tolerance using deterministic 1D dynamic programming (maximizing match count, then minimizing total absolute timestamp difference).
- Reports per-class and overall micro-averaged `TP`, `FP`, `FN`, `Precision`, `Recall`, and `F1` (`0.0` for zero denominators).
- Measures **unique-vehicle counting and timing only** — plate OCR accuracy is excluded.

See [evaluation/README.md](evaluation/README.md) for details.

## Running Tests

```powershell
pytest -q
```

Unit tests run offline using mocked detectors, trackers, OCR readers, and synthetic temporary videos/CSVs (no model downloads or real footage required).

## Limitations & Known Constraints

- **No ground-truth accuracy figures yet:** Sample-run vehicle counts exist, but precision, recall, F1, and OCR accuracy require manually verified annotations.
- **Plate model not bundled:** No license-plate detection weights are included or auto-downloaded; real-world plate recognition remains unvalidated.
- **Sampling trade-off:** Sparser frame sampling speeds up processing but can miss brief appearances or cause tracker ID resets.
- **Single-class / single-OCR-reading per track:** Keeps the initial `vehicle_class` and highest-confidence single OCR result per track (no multi-frame voting).
- **Dependency notes:** `supervision==0.30.9` emits a `FutureWarning` noting `sv.ByteTrack` deprecation/removal in `0.31.0`. Both `opencv-python==4.11.0.86` and `opencv-python-headless==4.11.0.86` are pinned identically to satisfy upstream `ultralytics` and `easyocr==1.7.2` metadata.
- **Colab execution untested:** Setup instructions are provided for fresh T4 runtimes but have not been benchmarked end-to-end on Colab.

## Privacy & Data Handling

No raw traffic footage, model weights, credentials, API keys, or unblurred number-plate images are stored in this repository. Local videos and outputs are excluded via `.gitignore`. See [data/README.md](data/README.md) for provenance and privacy guidelines.
