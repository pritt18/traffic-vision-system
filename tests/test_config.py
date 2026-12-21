"""Unit tests for src.config."""

from __future__ import annotations

import os
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from src.config import (
    PROJECT_ROOT,
    RESULTS_CSV_COLUMNS,
    VALID_DEVICES,
    VALID_LOG_LEVELS,
    VALID_VEHICLE_CLASSES,
    AppConfig,
    load_config,
)

TVS_ENV_VARS = (
    "TVS_DATA_DIR",
    "TVS_OUTPUTS_DIR",
    "TVS_RESULTS_CSV_PATH",
    "TVS_DEVICE",
    "TVS_LOG_LEVEL",
)


@pytest.fixture(autouse=True)
def isolated_tvs_env(monkeypatch: pytest.MonkeyPatch):
    """Ensure tests run with a clean TVS_* environment and leave no residue."""
    original = {key: os.environ[key] for key in TVS_ENV_VARS if key in os.environ}
    for key in TVS_ENV_VARS:
        monkeypatch.delenv(key, raising=False)
    try:
        yield
    finally:
        for key in TVS_ENV_VARS:
            os.environ.pop(key, None)
        os.environ.update(original)


def test_default_config_loading(tmp_path: Path) -> None:
    cfg = load_config(env_file=tmp_path / "missing.env")

    assert isinstance(cfg, AppConfig)
    assert cfg.project_root == PROJECT_ROOT
    assert cfg.data_dir == PROJECT_ROOT / "data"
    assert cfg.outputs_dir == PROJECT_ROOT / "outputs"
    assert cfg.results_csv_path == PROJECT_ROOT / "outputs" / "results.csv"
    assert cfg.device == "auto"
    assert cfg.log_level == "INFO"

    with pytest.raises(FrozenInstanceError):
        cfg.device = "cpu"  # type: ignore[misc]


def test_project_relative_path_resolution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("TVS_DATA_DIR", "custom_data/clips")
    monkeypatch.setenv("TVS_OUTPUTS_DIR", "custom_outputs")

    cfg = load_config(env_file=tmp_path / "missing.env")

    assert cfg.data_dir == (PROJECT_ROOT / "custom_data/clips").resolve()
    assert cfg.outputs_dir == (PROJECT_ROOT / "custom_outputs").resolve()
    assert cfg.results_csv_path == cfg.outputs_dir / "results.csv"


def test_absolute_path_and_blank_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    explicit_csv = tmp_path / "nested" / "custom_results.csv"
    monkeypatch.setenv("TVS_DATA_DIR", "   ")
    monkeypatch.setenv("TVS_OUTPUTS_DIR", "")
    monkeypatch.setenv("TVS_RESULTS_CSV_PATH", str(explicit_csv))

    cfg = load_config(env_file=tmp_path / "missing.env")

    assert cfg.data_dir == PROJECT_ROOT / "data"
    assert cfg.outputs_dir == PROJECT_ROOT / "outputs"
    assert cfg.results_csv_path == explicit_csv


def test_target_vehicle_classes(tmp_path: Path) -> None:
    cfg = load_config(env_file=tmp_path / "missing.env")

    assert isinstance(cfg.vehicle_classes, tuple)
    assert cfg.vehicle_classes == ("car", "motorcycle", "bus", "truck")
    assert cfg.vehicle_classes == VALID_VEHICLE_CLASSES


def test_expected_csv_output_columns(tmp_path: Path) -> None:
    cfg = load_config(env_file=tmp_path / "missing.env")

    assert isinstance(cfg.results_columns, tuple)
    assert cfg.results_columns == (
        "vehicle_class",
        "plate_text",
        "first_seen_seconds",
    )
    assert cfg.results_columns == RESULTS_CSV_COLUMNS


def test_environment_variable_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_dir = tmp_path / "data"
    outputs_dir = tmp_path / "out"
    csv_path = tmp_path / "out" / "custom.csv"

    monkeypatch.setenv("TVS_DATA_DIR", str(data_dir))
    monkeypatch.setenv("TVS_OUTPUTS_DIR", str(outputs_dir))
    monkeypatch.setenv("TVS_RESULTS_CSV_PATH", str(csv_path))
    monkeypatch.setenv("TVS_DEVICE", "  CUDA ")
    monkeypatch.setenv("TVS_LOG_LEVEL", " debug ")

    cfg = load_config(env_file=tmp_path / "missing.env")

    assert cfg.data_dir == data_dir
    assert cfg.outputs_dir == outputs_dir
    assert cfg.results_csv_path == csv_path
    assert cfg.device == "cuda"
    assert cfg.log_level == "DEBUG"


def test_env_file_loading_and_process_env_precedence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "TVS_DEVICE=cpu",
                "TVS_LOG_LEVEL=warning",
                "TVS_OUTPUTS_DIR=env_outputs",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("TVS_LOG_LEVEL", "ERROR")

    cfg = load_config(env_file=env_file)

    assert cfg.device == "cpu"
    assert cfg.log_level == "ERROR"
    assert cfg.outputs_dir == (PROJECT_ROOT / "env_outputs").resolve()
    assert cfg.results_csv_path == cfg.outputs_dir / "results.csv"


@pytest.mark.parametrize("device", VALID_DEVICES)
def test_valid_devices_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, device: str
) -> None:
    monkeypatch.setenv("TVS_DEVICE", device)
    cfg = load_config(env_file=tmp_path / "missing.env")
    assert cfg.device == device


@pytest.mark.parametrize("log_level", VALID_LOG_LEVELS)
def test_valid_log_levels_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, log_level: str
) -> None:
    monkeypatch.setenv("TVS_LOG_LEVEL", log_level)
    cfg = load_config(env_file=tmp_path / "missing.env")
    assert cfg.log_level == log_level


@pytest.mark.parametrize("bad_device", ["gpu", "tpu", "mps", "invalid"])
def test_invalid_device_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_device: str
) -> None:
    monkeypatch.setenv("TVS_DEVICE", bad_device)
    with pytest.raises(ValueError, match="Invalid TVS_DEVICE"):
        load_config(env_file=tmp_path / "missing.env")


@pytest.mark.parametrize("bad_level", ["TRACE", "VERBOSE", "WARN", "FATAL", "invalid"])
def test_invalid_log_level_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_level: str
) -> None:
    monkeypatch.setenv("TVS_LOG_LEVEL", bad_level)
    with pytest.raises(ValueError, match="Invalid TVS_LOG_LEVEL"):
        load_config(env_file=tmp_path / "missing.env")


def test_directories_created_only_when_requested(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_dir = tmp_path / "uncreated_data"
    outputs_dir = tmp_path / "uncreated_outputs"
    csv_parent = tmp_path / "separate_results_dir"
    csv_path = csv_parent / "results.csv"

    monkeypatch.setenv("TVS_DATA_DIR", str(data_dir))
    monkeypatch.setenv("TVS_OUTPUTS_DIR", str(outputs_dir))
    monkeypatch.setenv("TVS_RESULTS_CSV_PATH", str(csv_path))

    cfg = load_config(env_file=tmp_path / "missing.env")

    assert not data_dir.exists()
    assert not outputs_dir.exists()
    assert not csv_parent.exists()

    cfg.ensure_directories()

    assert outputs_dir.is_dir()
    assert csv_parent.is_dir()
    assert not data_dir.exists()
    assert not csv_path.exists()

    # Calling ensure_directories again should be safe and idempotent.
    cfg.ensure_directories()
    assert outputs_dir.is_dir()
    assert csv_parent.is_dir()
