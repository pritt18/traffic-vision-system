# Setup Guide

This guide covers environment setup for **Windows (local development)** and **Google Colab (free T4 GPU, no Google Drive mounted, no API keys)**.

> **Current Status:** Only project initialization has been completed. No ML packages, pretrained weights, datasets, or runnable pipeline CLI exist yet. Run commands will be added here once the processing pipeline is implemented.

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

## Output Location

Once the pipeline is implemented, `results.csv` will be written to:

```text
outputs/results.csv
```

(Or to the path specified by `TVS_RESULTS_CSV_PATH`.)

## Verifying the Initial Setup

```bash
# Verify configuration loads cleanly
python -c "from src.config import load_config; cfg = load_config(); print(cfg)"

# Verify pytest is available (0 tests exist yet at initialization stage)
pytest
```

## Running the Pipeline

*Not yet available.* Video ingestion, vehicle detection, tracking, OCR, and CLI execution will be documented here after those modules are implemented.
