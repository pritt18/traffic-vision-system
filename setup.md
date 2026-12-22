# Setup Guide

This guide covers setting up and running the Traffic Vision System on **Windows (local development)** and **Google Colab (fresh T4 GPU runtime, no Google Drive mount, no API keys)**.

> **Current Status:** All core modules, the `python -m src` CLI, CSV exporter, and `evaluation/evaluate.py` script are implemented and verified with offline unit tests (`480 passed`). Real-video accuracy and Google Colab execution have **not** yet been formally benchmarked.

## Requirements

- **Python:** 3.10 or newer (verified locally on Python 3.11.9)
- **Git:** 2.x
- **API keys / credentials:** None required

## Option 1: Windows (PowerShell)

```powershell
# 1. Enter the repository root
cd traffic-vision-system

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. (Optional) Copy the environment config template
Copy-Item .env.example .env
```

## Option 2: Google Colab (Fresh Runtime, Free T4 GPU)

No Google Drive mount or API keys are required. *(Note: this workflow is documented from project requirements and has not been benchmarked end-to-end on Colab yet.)*

1. Open a new Google Colab notebook.
2. Select a T4 GPU runtime via **Runtime → Change runtime type → T4 GPU**.
3. Clone the repository and install dependencies in a code cell:

```bash
!git clone https://github.com/pritt18/traffic-vision-system.git
%cd traffic-vision-system
!pip install -r requirements.txt
```

4. Upload a sample traffic video directly into the runtime using Colab's upload interface:

```python
from google.colab import files

uploaded = files.upload()
video_filename = next(iter(uploaded.keys()))
print("Uploaded:", video_filename)
```

5. Run the CLI against the uploaded video (vehicle detection/tracking; plate recognition stays disabled unless you also upload plate detector weights and set `TVS_PLATE_MODEL_PATH`):

```bash
!TVS_DEVICE=cuda python -m src --video "$video_filename" --output outputs/results.csv --sample-interval 1.0
```

6. Inspect the generated CSV:

```bash
!head -n 20 outputs/results.csv
```

7. Download the CSV output:

```python
from google.colab import files

files.download("outputs/results.csv")
```

> **Colab notes:**
> - On a fresh runtime, `yolov8n.pt` (vehicle detector) is downloaded automatically by Ultralytics on first inference.
> - If you enable optional plate recognition via `TVS_PLATE_MODEL_PATH`, EasyOCR will also download its English model files on first use (`~/.EasyOCR/model/`).
> - Runtime depends on video length, resolution, and `--sample-interval`; total execution time on Colab has not been measured or guaranteed.

## Configuration (`.env` / Environment Variables)

Runtime settings are managed in `src/config.py`. Copy `.env.example` to `.env` or set environment variables directly:

| Variable | Default | Description |
| --- | --- | --- |
| `TVS_DATA_DIR` | `data` | Directory for local input videos and annotations |
| `TVS_OUTPUTS_DIR` | `outputs` | Directory for generated artifacts |
| `TVS_RESULTS_CSV_PATH` | `outputs/results.csv` | Default destination path for `results.csv` |
| `TVS_DEVICE` | `auto` | Device preference: `auto`, `cpu`, or `cuda` |
| `TVS_LOG_LEVEL` | `INFO` | Log verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |
| `TVS_PLATE_MODEL_PATH` | *(unset)* | Optional local path to license-plate detection YOLO weights |

Relative paths in `.env` / environment variables resolve against the repository root.

## Running the Pipeline

```powershell
# Show CLI help
python -m src --help

# Process a video using the default output path (outputs/results.csv)
python -m src --video data/input.mp4

# Write results to a custom CSV path
python -m src --video data/input.mp4 --output outputs/custom_results.csv

# Set frame sampling interval in seconds (positive finite float, default: 1.0)
python -m src --video data/input.mp4 --sample-interval 0.5
```

- **Default output location:** `outputs/results.csv` (or `TVS_RESULTS_CSV_PATH`).
- **CSV schema:** `vehicle_class,plate_text,first_seen_seconds`.
- **Plate recognition toggle:** When `TVS_PLATE_MODEL_PATH` is unset, license-plate detection and OCR are **disabled** and `plate_text` values remain empty.
- **Validation status:** Real-video accuracy and runtime performance have not yet been formally evaluated.

## Optional License Plate Detection & OCR

### License Plate Detection Model

`src/recognition/license_plate_detector.py` requires a **separate local YOLO-compatible license-plate detection weights file**. General COCO vehicle models (`yolov8n.pt`) cannot detect license plates.

- Weights are **not** bundled with this repository and are **not** downloaded automatically.
- Configure the path via `TVS_PLATE_MODEL_PATH` in your environment or `.env` file:

```text
TVS_PLATE_MODEL_PATH=models/your_plate_detector.pt
```

- A compatible, appropriately licensed pretrained plate detector model must be supplied and validated before end-to-end plate detection or recognition can be claimed.

### Number Plate OCR (EasyOCR)

`src/recognition/plate_ocr.py` reads cropped plate regions using **EasyOCR** (`easyocr==1.7.2`), separate from plate localization:

- **Defaults:** English (`languages=("en",)`), `confidence_threshold=0.25`, denoising + CLAHE contrast enhancement enabled, adaptive thresholding disabled. The CLI sets `gpu=True` when `TVS_DEVICE=cuda` (or when `TVS_DEVICE=auto` and CUDA is available).
- **First-run downloads:** EasyOCR weights are not bundled; on first uncached use, EasyOCR downloads them to `~/.EasyOCR/model/`.
- **Offline limitation:** Strictly offline machines must pre-cache EasyOCR model files before running live OCR. Unit tests use mocked readers and require no downloads.
- **Accuracy status:** OCR accuracy on real plate crops has **not** yet been evaluated.

## Verifying the Setup & Running Evaluation

```powershell
# Verify configuration loads cleanly
python -c "from src.config import load_config; cfg = load_config(); print(cfg)"

# Inspect CLI and evaluation help
python -m src --help
python evaluation/evaluate.py --help

# Run the offline unit test suite
pytest -q
```

To evaluate unique-vehicle counting against manually annotated ground truth (`vehicle_class,first_seen_seconds`, copied from `evaluation/ground_truth_template.csv`):

```powershell
python evaluation/evaluate.py --predictions outputs/results.csv --ground-truth evaluation/ground_truth.csv --tolerance 2.0
```

See [evaluation/README.md](evaluation/README.md) for matching and metric definitions.

## Troubleshooting

- **`Input video file not found` / `not a file`:** Verify the `--video` path exists and points to a regular video file, not a directory.
- **`Configured license plate model weights not found`:** `TVS_PLATE_MODEL_PATH` is set to a missing file. Either place the weights at that path or unset `TVS_PLATE_MODEL_PATH` to run vehicle counting/tracking only.
- **`Invalid FPS` / `Unable to open video file`:** The file may be corrupted, empty, or encoded with an unsupported codec. Re-encode to standard H.264 `.mp4` and retry.
- **First-run download failure (`yolov8n.pt` or EasyOCR):** First live inference requires internet access to download pretrained weights unless cached locally.
- **Dual OpenCV packages (`opencv-python` + `opencv-python-headless`):** Installed metadata requires `opencv-python` for `ultralytics` and `opencv-python-headless` for `easyocr==1.7.2`. Both are pinned to `4.11.0.86` in `requirements.txt` to keep the shared `cv2` namespace aligned. Note that `cv2` reports `GUI: NONE` (headless build) with FFMPEG video I/O enabled; `cv2.imshow` is unavailable and unused.
- **`FutureWarning: The ByteTrack was deprecated since v0.28.0`:** Expected warning from `supervision==0.30.9` (pinned because `sv.ByteTrack` was removed in `supervision 0.31.0`).
- **CUDA unavailable on local Windows:** Keep `TVS_DEVICE=auto` (or set `TVS_DEVICE=cpu`) to run on CPU.
