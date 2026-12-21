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

Relative paths are resolved against the repository root so no machine-specific paths need to be hardcoded.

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
