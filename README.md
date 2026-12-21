# Traffic Vision System

A modular Python computer vision system designed to analyze traffic video, count unique vehicles across four target classes (`car`, `motorcycle`, `bus`, `truck`), recognize vehicle number plates, and export structured results to CSV.

> **Current Status:** Project initialization complete (skeleton, configuration management, documentation, and dependency baseline only). Video ingestion, detection, tracking, OCR, and pipeline orchestration have **not** been implemented yet.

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

### Planned Module Responsibilities

- `src/config.py` — Centralized, environment-driven runtime configuration (implemented).
- `src/video/` — Video loading, metadata inspection, and frame sampling (planned).
- `src/detection/` — Vehicle detection/classification and license-plate localization (planned).
- `src/tracking/` — Multi-object tracking to maintain unique vehicle IDs across frames and record `first_seen_seconds` (planned).
- `src/recognition/` — License-plate cropping, OCR inference, and multi-frame text consensus/validation (planned).
- `src/processing/` — End-to-end orchestration, class voting, and `results.csv` generation (planned).
- `src/utils/` — Shared logging, geometry, and I/O helpers (planned).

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
