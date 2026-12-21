"""Central configuration management for the Traffic Vision System.

All default paths are resolved relative to the repository root so the project
runs cleanly across Windows and Google Colab without hardcoded local paths.
No credentials or API keys are used by this application.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Load a local .env file if python-dotenv is installed and a file is present.
try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional at bare bootstrap stage
    load_dotenv = None

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

VALID_VEHICLE_CLASSES: tuple[str, ...] = ("car", "motorcycle", "bus", "truck")
RESULTS_CSV_COLUMNS: tuple[str, ...] = (
    "vehicle_class",
    "plate_text",
    "first_seen_seconds",
)
VALID_DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")
VALID_LOG_LEVELS: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def _resolve_path(raw_value: Optional[str], default: Path) -> Path:
    """Resolve a path from an environment variable relative to PROJECT_ROOT."""
    if raw_value is None or not raw_value.strip():
        return default
    candidate = Path(raw_value.strip()).expanduser()
    if candidate.is_absolute():
        return candidate
    return (PROJECT_ROOT / candidate).resolve()


def _resolve_optional_path(raw_value: Optional[str]) -> Optional[Path]:
    """Resolve an optional path from an environment variable, or return None."""
    if raw_value is None or not raw_value.strip():
        return None
    candidate = Path(raw_value.strip()).expanduser()
    if candidate.is_absolute():
        return candidate
    return (PROJECT_ROOT / candidate).resolve()


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime configuration for the pipeline."""

    project_root: Path
    data_dir: Path
    outputs_dir: Path
    results_csv_path: Path
    device: str = "auto"
    log_level: str = "INFO"
    plate_model_path: Optional[Path] = None
    vehicle_classes: tuple[str, ...] = VALID_VEHICLE_CLASSES
    results_columns: tuple[str, ...] = RESULTS_CSV_COLUMNS

    def __post_init__(self) -> None:
        if self.device not in VALID_DEVICES:
            raise ValueError(
                f"Invalid TVS_DEVICE '{self.device}'. "
                f"Expected one of: {', '.join(VALID_DEVICES)}."
            )
        if self.log_level not in VALID_LOG_LEVELS:
            raise ValueError(
                f"Invalid TVS_LOG_LEVEL '{self.log_level}'. "
                f"Expected one of: {', '.join(VALID_LOG_LEVELS)}."
            )

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.results_csv_path.parent.mkdir(parents=True, exist_ok=True)


def load_config(env_file: Optional[Path] = None) -> AppConfig:
    """Load configuration from optional `.env` file and environment variables.

    Environment variables override `.env` values. Existing process environment
    variables are never overwritten.
    """
    if load_dotenv is not None:
        target_env = env_file if env_file is not None else PROJECT_ROOT / ".env"
        if target_env.is_file():
            load_dotenv(dotenv_path=target_env, override=False)

    data_dir = _resolve_path(
        os.getenv("TVS_DATA_DIR"),
        PROJECT_ROOT / "data",
    )
    outputs_dir = _resolve_path(
        os.getenv("TVS_OUTPUTS_DIR"),
        PROJECT_ROOT / "outputs",
    )
    results_csv_path = _resolve_path(
        os.getenv("TVS_RESULTS_CSV_PATH"),
        outputs_dir / "results.csv",
    )
    device = (os.getenv("TVS_DEVICE") or "auto").strip().lower()
    log_level = (os.getenv("TVS_LOG_LEVEL") or "INFO").strip().upper()
    plate_model_path = _resolve_optional_path(os.getenv("TVS_PLATE_MODEL_PATH"))

    return AppConfig(
        project_root=PROJECT_ROOT,
        data_dir=data_dir,
        outputs_dir=outputs_dir,
        results_csv_path=results_csv_path,
        device=device,
        log_level=log_level,
        plate_model_path=plate_model_path,
    )
