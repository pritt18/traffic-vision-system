# Setup Guide

This guide covers environment setup for **Windows (local development)** and **Google Colab (free T4 GPU, no Google Drive mounted, no API keys)**.

> **Current Status:** Core modules and the `python -m src` CLI are implemented with offline unit tests. End-to-end execution and accuracy on real traffic video have **not** yet been evaluated.

## Requirements

- **Python:** 3.10 or newer (verified locally on Python 3.11.9)
- **Git:** 2.x
- **API keys / credentials:** None required

## Option 1: Windows (PowerShell)

```powershell
# 1. Navigate to the repository root
cd traffic-vision-system

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Upgrade pip and install initial dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. (Optional) Create a local config override file
Copy-Item .env.example .env
```

## Option 2: Google Colab (Fresh Session, T4 GPU)

No Google Drive mount or API keys are required.

```bash
# 1. Clone the repository and enter it
git clone <REPO_URL>
cd traffic-vision-system

# 2. (Optional) Check out the target commit
git checkout <COMMIT_ID>

# 3. Install dependencies
pip install -r requirements.txt
```

> **Note:** Check that Colab is using a T4 GPU via **Runtime → Change runtime type → T4 GPU** (used once GPU-backed modules are implemented).

## Configuration

Runtime settings are managed in `src/config.py` and can be overridden via environment variables or a local `.env` file (copied from `.env.example`):

| Variable | Default | Description |
| --- | --- | --- |
| `TVS_DATA_DIR` | `data` | Directory for local input videos and annotations |
| `TVS_OUTPUTS_DIR` | `outputs` | Directory for generated artifacts |
| `TVS_RESULTS_CSV_PATH` | `outputs/results.csv` | Exact destination path for `results.csv` |
| `TVS_DEVICE` | `auto` | Device preference: `auto`, `cpu`, or `cuda` |
| `TVS_LOG_LEVEL` | `INFO` | Log verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |
| `TVS_PLATE_MODEL_PATH` | *(unset)* | Optional local path to license-plate detection YOLO weights |

Relative paths are resolved against the repository root so no machine-specific paths need to be hardcoded.

## License Plate Detection Model

Running `src/recognition/license_plate_detector.py` against real footage requires a **separate local license-plate detection weights file** (YOLO-compatible). General COCO vehicle models such as `yolov8n.pt` cannot detect license plates.

- Model weights are **not** bundled with this repository and are **not** downloaded automatically.
- Configure the weights location using `TVS_PLATE_MODEL_PATH` in your environment or local `.env` file (relative paths resolve against the repository root; absolute paths are preserved):

```text
TVS_PLATE_MODEL_PATH=models/your_plate_detector.pt
```

- Leaving `TVS_PLATE_MODEL_PATH` unset does not affect importing the project or running unit tests.
- A compatible, appropriately licensed pretrained license-plate detection model must still be selected and validated before end-to-end plate detection or recognition can be claimed.

## Number Plate OCR (EasyOCR)

Plate **detection** (`src/recognition/license_plate_detector.py`) only locates plate bounding boxes within a frame. Plate **text recognition** (`src/recognition/plate_ocr.py`) runs separately on cropped plate images using **EasyOCR** (`easyocr==1.7.2`, installed via `requirements.txt`).

- **Configuration:** `PlateOCR` defaults to English (`languages=("en",)`), CPU (`gpu=False`, set `gpu=True` on CUDA-enabled environments such as Google Colab T4), and `confidence_threshold=0.25`.
- **First-run model downloads:** EasyOCR's detection and recognition weights are **not** bundled in this repository. The first time `easyocr.Reader(...)` runs on a machine without cached weights, EasyOCR automatically downloads the required language model files into the user cache directory (typically `~/.EasyOCR/model/`).
- **Offline usage limitation:** Strictly offline environments cannot initialize `PlateOCR` until the required EasyOCR model files have been pre-downloaded and cached locally. Unit tests avoid downloads completely via injected mock readers.
- **OpenCV packaging trade-off:** Installed wheel metadata shows `ultralytics` unconditionally requires `opencv-python` while `easyocr==1.7.2` unconditionally requires `opencv-python-headless`. To keep a standard single-command `pip install -r requirements.txt` reproducible on Windows and Google Colab (without `--no-deps` or uninstalling required metadata), `requirements.txt` pins both wheels to the exact same build (`4.11.0.86`). Both share the `cv2` namespace, so this alignment prevents version drift rather than eliminating the upstream dual-package overlap.
- **Accuracy status:** OCR accuracy on real traffic plate crops has **not** yet been evaluated.

## Output Location

Once the pipeline is implemented, `results.csv` will be written to:

```text
outputs/results.csv
```

(Or to the path specified by `TVS_RESULTS_CSV_PATH`.)

## Verifying the Setup

```bash
# Verify configuration loads cleanly
python -c "from src.config import load_config; cfg = load_config(); print(cfg)"

# Inspect CLI options
python -m src --help

# Run the offline unit test suite
pytest -q
```

## Running the Pipeline

```bash
# Process a video and write to the default output (outputs/results.csv)
python -m src --video data/input.mp4

# Write results to a custom CSV path
python -m src --video data/input.mp4 --output outputs/custom_results.csv

# Set frame sampling interval in seconds (positive finite float, default: 1.0)
python -m src --video data/input.mp4 --sample-interval 1.0
```

- **Default output path:** `outputs/results.csv` (or the value of `TVS_RESULTS_CSV_PATH`).
- **Plate recognition toggle:** When `TVS_PLATE_MODEL_PATH` is unset, license-plate detection and OCR are **disabled** and `plate_text` values remain empty. Set `TVS_PLATE_MODEL_PATH` in your environment or `.env` file to a local license-plate detector weights file to enable them.
- **Note:** Real-video end-to-end accuracy and runtime performance have not yet been validated.
