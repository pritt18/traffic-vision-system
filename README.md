# Traffic Vision System

A modular Python computer vision system designed to analyze traffic video, count unique vehicles across four target classes (`car`, `motorcycle`, `bus`, `truck`), recognize vehicle number plates, and export structured results to CSV.

> **Current Status:** All core modules (configuration, video reading, vehicle detection, ByteTrack tracking, license-plate detection, EasyOCR text normalization, processing pipeline, CSV exporter, and CLI entry point) are implemented and covered by unit tests. End-to-end inference accuracy on real traffic video has **not** yet been evaluated.

## Usage

```powershell
# Show CLI options
python -m src --help

# Process a video using the default output path (outputs/results.csv)
python -m src --video data/input.mp4

# Specify a custom output CSV path
python -m src --video data/input.mp4 --output outputs/custom_results.csv

# Configure frame sampling interval in seconds (default: 1.0)
python -m src --video data/input.mp4 --sample-interval 1.0
```

> **Optional Plate Recognition:** Plate detection and OCR are **disabled** by default when `TVS_PLATE_MODEL_PATH` is unset; the CLI still counts and tracks vehicles and writes empty `plate_text` values. Set `TVS_PLATE_MODEL_PATH` to a local YOLO license-plate detector weights file to enable plate recognition.

## Running Tests

```powershell
pytest -q
```

## Output Contract

When implemented, the pipeline will write a single file (`results.csv`, defaulting to `outputs/results.csv`) with one row per unique vehicle and these columns:

| Column | Description |
| --- | --- |
| `vehicle_class` | One of `car`, `motorcycle`, `bus`, `truck` |
| `plate_text` | Recognized plate text, or empty if unreadable |
| `first_seen_seconds` | Time (in seconds) from the start of the video when the vehicle first appears |

## Planned Architecture

The system is organized into decoupled modules so each stage can be developed, tested, and swapped independently:

```mermaid
flowchart LR
    V["src/video<br/>Frame Ingestion"] --> D["src/detection<br/>Vehicle &amp; Plate Detection"]
    D --> T["src/tracking<br/>Unique Vehicle Tracking"]
    T --> R["src/recognition<br/>Plate OCR &amp; Cleanup"]
    R --> P["src/processing<br/>Aggregation &amp; CSV Export"]
    C["src/config.py"] -.-> P
    U["src/utils"] -.-> P
```

### Module Responsibilities

- `src/config.py` — Centralized, environment-driven runtime configuration.
- `src/video/` — Video loading, metadata inspection, and frame sampling.
- `src/detection/` — Vehicle detection and classification using Ultralytics YOLO.
- `src/tracking/` — Multi-object tracking using `supervision.ByteTrack`.
- `src/recognition/` — Optional local license-plate detection and EasyOCR text normalization.
- `src/processing/` — End-to-end orchestration, spatial plate matching, and `results.csv` export.
- `src/cli.py` / `src/__main__.py` — Command-line interface (`python -m src`).
- `src/utils/` — Reserved for shared helpers.

## Repository Structure

```text
traffic-vision-system/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── video/
│   ├── detection/
│   ├── tracking/
│   ├── recognition/
│   ├── processing/
│   └── utils/
├── tests/
├── evaluation/
├── data/
│   └── README.md
├── outputs/
├── README.md
├── setup.md
├── requirements.txt
├── .gitignore
└── .env.example
```

## Target Environments

- **Local development:** Windows (Python 3.10+ / tested baseline Python 3.11)
- **Evaluation / runtime:** Fresh Google Colab session (free T4 GPU, no Google Drive mounted, no API keys, under 20 minutes runtime)

See [setup.md](setup.md) for environment setup instructions.

## Privacy Notice

No raw traffic footage, model weights, or unblurred number-plate images are stored in this repository. See [data/README.md](data/README.md) for data handling rules.
