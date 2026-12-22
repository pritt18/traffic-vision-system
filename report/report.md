# Traffic Vision System — Project Report

## 1. Summary

This project implements a modular Python pipeline that reads traffic video, detects and classifies vehicles (`car`, `motorcycle`, `bus`, `truck`), tracks unique vehicles across sampled frames, optionally detects and reads vehicle number plates, exports one row per tracked vehicle to `results.csv`, and provides a standalone script for unique-vehicle counting evaluation.

All core components—configuration, OpenCV video reader, Ultralytics YOLO vehicle detector, `supervision.ByteTrack` tracker, optional local license-plate detector, optional EasyOCR reader with spatial matching and normalization, CSV exporter, `python -m src` CLI, and dynamic-programming evaluation script—are implemented and verified with **480 passing offline unit tests**. On a local 44-second 1920×1080 sample video with plate recognition disabled, the CLI produced valid CSV outputs containing **39** tracked vehicles at 1.0s sampling and **57** tracked vehicles at 0.5s sampling. Ground-truth accuracy metrics (precision, recall, F1, and OCR accuracy) have not yet been measured because manually verified annotations and license-plate detector weights are not yet available.

## 2. Data

- **Video input:** The pipeline accepts standard OpenCV-readable traffic videos (e.g., `.mp4`, `.avi`) supplied locally via `--video`. Raw video files are excluded from Git via `.gitignore`.
- **Local sample video used during execution checks:** Approximately 44 seconds long at 1920×1080 resolution. Its source URL, licence, and camera-mounting details have **not** yet been recorded in [data/README.md](../data/README.md), so no provenance or licence attribution is claimed here.
- **Annotation schema:** Unique-vehicle counting evaluation uses a manually annotated CSV (`vehicle_class,first_seen_seconds`). A header-only template is provided at [evaluation/ground_truth_template.csv](../evaluation/ground_truth_template.csv); it contains no real labels.
- **Privacy:** No raw traffic footage, unblurred license-plate images, faces, private recordings, or model weights are stored in this repository. Before using any dataset for formal evaluation, its source, licence, and camera characteristics must be documented in `data/README.md`.

## 3. Approach

The system separates each stage into an independent, testable module under `src/`:

1. **Configuration (`src/config.py`)** — Loads optional `.env` and `TVS_*` environment variables into an immutable `AppConfig`, resolving default paths relative to the repository root (`outputs/results.csv`, `TVS_PLATE_MODEL_PATH`).
2. **Video reading (`src/video/reader.py`)** — Validates video metadata via OpenCV (`get_video_metadata`) and streams sampled frames sequentially (`iter_video_frames`) using drift-free target timestamps (`frame_index / fps`). Captures are always released via context management.
3. **Vehicle detection (`src/detection/vehicle_detector.py`)** — Lazy-loading Ultralytics YOLO wrapper (default `yolov8n.pt`) restricted to COCO vehicle classes `car` (2), `motorcycle` (3), `bus` (5), and `truck` (7). Rejects malformed result lengths and invalid frames.
4. **Vehicle tracking (`src/tracking/vehicle_tracker.py`)** — Feeds precomputed `Detection` objects into `supervision.ByteTrack` (`supervision==0.30.9`) with no duplicate YOLO inference. Forwards empty detection frames to maintain ByteTrack's lost-track buffer lifecycle. Tracks are mapped back to original detections via unique `detection_index` metadata with bbox/confidence/class consistency checks; missing tracker IDs are never fabricated. The CLI caps tracker `frame_rate` to `max(1, round(min(source_fps, 1.0 / sample_interval)))`.
5. **Optional plate detection & OCR (`src/recognition/`)** — **Disabled in the default execution path** when `TVS_PLATE_MODEL_PATH` is unset. When configured with a local YOLO plate-detector weights file, `LicensePlateDetector` locates plates on frames with active vehicles and `PlateOCR` (EasyOCR `1.7.2`) preprocesses crops (grayscale, bilateral denoise, CLAHE, optional adaptive threshold), validates 4-point polygon area using the shoelace formula, sorts candidates into deterministic reading order, and normalizes text to uppercase ASCII alphanumeric characters without character substitutions (`O`/`0`, `I`/`1`).
6. **Aggregation & spatial matching (`src/processing/vehicle_pipeline.py`)** — Stores one internal state per unique `track_id` (keeping initial `vehicle_class` and earliest `first_seen_seconds`). Plates match a vehicle only when at least 70% of the plate lies inside the vehicle box, the plate center lies inside it, and the top candidate leads any runner-up by at least 0.15 containment; ambiguous overlaps remain unmatched. Plate text updates only on strictly higher OCR confidence.
7. **CSV export & CLI (`src/processing/csv_exporter.py`, `src/cli.py`)** — Validates all `VehicleRecord` objects before writing UTF-8 LF CSV (`vehicle_class,plate_text,first_seen_seconds`). Heavy ML packages are imported lazily so `python -m src --help` runs immediately.
8. **Evaluation (`evaluation/evaluate.py`)** — Standalone stdlib-only script comparing predictions to manually verified ground truth via deterministic 1D dynamic programming (maximizing match count within tolerance, then minimizing total absolute timestamp difference) to compute per-class and micro-averaged `TP`, `FP`, `FN`, `Precision`, `Recall`, and `F1` (`0.0` on zero denominators).

## 4. Results

### Headline Summary

| What was measured | Result | How many items | On which data |
| --- | --- | --- | --- |
| Offline unit test suite | 480 passed, 1 warning | 480 tests (10 test modules) | Mocked components & synthetic CSV/video |
| Sample run (1.0s interval) | 39 unique tracked vehicles (car: 6, motorcycle: 23, bus: 2, truck: 8) | 1 video (~44s, 1920×1080) | Local sample video (unannotated) |
| Sample run (0.5s interval) | 57 unique tracked vehicles (car: 13, motorcycle: 31, bus: 4, truck: 9) | 1 video (~44s, 1920×1080) | Local sample video (unannotated) |
| Plate recognition | Disabled (`TVS_PLATE_MODEL_PATH` unset) | 0 plates processed | Local sample video |
| Unique-vehicle counting accuracy (P / R / F1) | Not measured | — | No verified ground truth yet |
| Plate OCR accuracy | Not measured | — | No plate weights or plate ground truth |

> **Important:** The vehicle counts above are **sample-run observations**, not accuracy measurements or ground-truth validated results. In both runs, CSV export succeeded with one row per tracked vehicle and empty `plate_text` values.

### Sampling-Interval Observation

Reducing `--sample-interval` from `1.0`s to `0.5`s increased tracked vehicle count from **39** to **57** (+18): `car` 6→13, `motorcycle` 23→31, `bus` 2→4, `truck` 8→9. Without manual ground truth, this difference cannot yet be attributed purely to recovering missed short-lived vehicles versus introducing duplicate track IDs from ID switches.

### Google Colab T4 Validation (December 22, 2026)

A single end-to-end validation run was executed on a fresh Google Colab T4 runtime on December 22, 2026:

| Field | Observed Value |
| --- | --- |
| Environment / GPU | Google Colab — NVIDIA Tesla T4 (15 GB) |
| Runtime versions | Python `3.13.18`, PyTorch `2.14.1+cu130` (`CUDA available: True`) |
| Core CV/ML versions | NumPy `1.26.4`, OpenCV `4.11.0`, Ultralytics `8.4.253` |
| Input video | `traffic_sample.mp4` (`32,500,669` bytes, ~31.0 MB) |
| Execution time / exit code | `21.30` seconds (`0.35` minutes), exit code `0` |
| Output CSV | `outputs/results.csv` (`vehicle_class,plate_text,first_seen_seconds`) |
| Unique vehicles tracked | `39` (`motorcycle`: 23, `truck`: 8, `car`: 6, `bus`: 2) |
| Plate recognition | Disabled (no license-plate detector weights configured) |
| Automated test suite | `480 passed`, `1` existing ByteTrack deprecation warning |

**Qualifications:**
- This reflects **one sample-video run**, not a general performance or throughput benchmark.
- **Plate recognition was disabled** because no license-plate detector weights were configured; no plate detection or OCR success is claimed.
- **No ground truth was available**, so no precision, recall, F1, or accuracy metrics are reported.
- Running `pip check` on Colab reported conflicts involving preinstalled Colab packages and the project's `numpy<2.0` (`1.26.4`) constraint; the full Colab environment is **not** claimed to be conflict-free.

### Preliminary Partial Ground-Truth Evaluation (December 22, 2026)

`evaluation/evaluate.py` was run against a partial, manually annotated ground-truth file containing **3** vehicles compared to the **39** predictions from the sample run:

| Class | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| `car` | 1 | 5 | 0 | 0.1667 | 1.0000 | 0.2857 |
| `motorcycle` | 1 | 22 | 0 | 0.0435 | 1.0000 | 0.0833 |
| `bus` | 1 | 1 | 0 | 0.5000 | 1.0000 | 0.6667 |
| `truck` | 0 | 8 | 0 | 0.0000 | 0.0000 | 0.0000 |
| **Overall (micro)** | **3** | **36** | **0** | **0.0769** | **1.0000** | **0.1429** |

- **Predictions:** `39` | **Ground-truth annotations:** `3` | **Matches:** `3`
- **Important caveat:** Only **3** vehicles were manually annotated, so the ground truth is **incomplete**. These metrics must **not** be interpreted as representative full-video detection or counting performance: every unmatched prediction (`FP`) may be a valid vehicle that is simply absent from the partial annotation file.

## 5. Where It Fails

- **Sampling sensitivity and tracking ID switches:** Sparse sampling (e.g., 1.0s) can miss fast-moving or briefly visible vehicles, while occlusion, crossings, or detection flicker can split one physical vehicle into multiple `track_id` entries (inflating counts).
- **Detection and classification errors:** Pretrained `yolov8n.pt` trades accuracy for speed; distant vehicles, dense traffic, camera angle, low light, and motion blur can cause missed detections or class confusion (e.g., van/SUV vs. truck, scooter vs. motorcycle).
- **No validated plate recognition:** Real-world plate detection requires supplying and validating a compatible, appropriately licensed local YOLO weights file via `TVS_PLATE_MODEL_PATH`. Tiny, tilted, blurred, or occluded plates are common OCR failure points.
- **Absence of ground truth:** Without manually annotated timestamps and classes, precision, recall, F1, and optimal sampling/confidence thresholds cannot be objectively tuned or claimed.
- **Full-frame plate detection:** Detecting plates across the entire frame avoids duplicate detections on overlapping vehicles, but small distant plates may be missed compared to zoomed per-vehicle crops.
- **Single-frame selection heuristics:** Keeping the first-seen `vehicle_class` and highest-confidence single OCR string can lock in an early misclassification or a high-confidence misread.
- **Packaging constraints:** `supervision==0.30.9` emits a `FutureWarning` (`sv.ByteTrack` was removed in `0.31.0`), and `ultralytics` + `easyocr==1.7.2` require both `opencv-python` and `opencv-python-headless` in metadata (aligned to `4.11.0.86` in `requirements.txt`).

## 6. What We Cut

Based on the current repository state, the following items were intentionally excluded or deferred:

- **Bundled or auto-downloaded plate detector weights** (requires explicit local `TVS_PLATE_MODEL_PATH`).
- **Plate OCR accuracy evaluation** (excluded from `evaluation/evaluate.py` schema and metrics).
- **Multi-frame class voting and multi-frame OCR consensus** (pipeline keeps first-seen class and best single OCR confidence).
- **Per-vehicle zoomed plate cropping** (runs plate detection once per active frame).
- **Annotated video rendering / visualization overlays** and GUI or web interfaces.
- **Live camera / RTSP stream ingestion** (file inputs only).
- **Shared helper modules under `src/utils/`** (package remains an empty placeholder).
- **Multi-video Google Colab benchmarking** (only a single sample-video T4 validation run has been performed; no multi-clip benchmark or accuracy suite was run).
- **PDF report bundling** (no PDF generator exists in `requirements.txt`; Markdown report is kept directly without adding heavy reporting dependencies).

## 7. Reproduction

Full Windows and fresh Google Colab (T4 GPU, no Google Drive, no API keys) instructions live in [setup.md](../setup.md).

### Quick Setup & CLI Commands

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Offline unit test suite
pytest -q

# Run pipeline (default output: outputs/results.csv; plate recognition disabled by default)
python -m src --video data/input.mp4

# Custom output and sampling interval
python -m src --video data/input.mp4 --output outputs/custom_results.csv --sample-interval 0.5
```

### Preparing Ground Truth & Running Evaluation

1. Copy `evaluation/ground_truth_template.csv` to `evaluation/ground_truth.csv`.
2. Add one manually verified row per unique vehicle in the format `vehicle_class,first_seen_seconds` (allowed classes: `car`, `motorcycle`, `bus`, `truck`; non-negative finite timestamps).
3. Run the evaluation script:

```powershell
python evaluation/evaluate.py \
  --predictions outputs/results.csv \
  --ground-truth evaluation/ground_truth.csv \
  --tolerance 2.0
```

### Rendering This Report to PDF (Optional)

No PDF library is bundled in `requirements.txt`. To render `report/report.md` to PDF (ensuring ≤ 6 pages and ≤ 4 MB), use an external Markdown tool such as:

```bash
pandoc report/report.md -o report/report.pdf --pdf-engine=xelatex -V geometry:margin=0.8in
```

Or open `report/report.md` in VS Code / a Markdown viewer and export/print to PDF. Do not embed screenshots containing identifiable faces or unblurred number plates.
