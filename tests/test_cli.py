"""Unit tests for src.cli and python -m src."""

from __future__ import annotations

import csv
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src import cli
from src.config import AppConfig
from src.processing import VehicleRecord


def _make_config(
    tmp_path: Path,
    *,
    device: str = "cpu",
    log_level: str = "INFO",
    plate_model_path: Path | None = None,
) -> AppConfig:
    outputs_dir = tmp_path / "outputs"
    return AppConfig(
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        outputs_dir=outputs_dir,
        results_csv_path=outputs_dir / "results.csv",
        device=device,
        log_level=log_level,
        plate_model_path=plate_model_path,
    )


def _make_video(tmp_path: Path, name: str = "traffic.mp4") -> Path:
    video = tmp_path / name
    video.write_bytes(b"placeholder")
    return video


def _sample_records() -> list[VehicleRecord]:
    return [
        VehicleRecord(vehicle_class="car", plate_text="MH12AB1234", first_seen_seconds=0.0),
        VehicleRecord(vehicle_class="car", plate_text="", first_seen_seconds=1.0),
        VehicleRecord(vehicle_class="motorcycle", plate_text="DL01XY99", first_seen_seconds=1.5),
        VehicleRecord(vehicle_class="bus", plate_text="", first_seen_seconds=2.0),
        VehicleRecord(vehicle_class="truck", plate_text="KA05TR77", first_seen_seconds=3.0),
    ]


def test_help_exits_successfully(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--help"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "--video" in captured.out
    assert "--output" in captured.out
    assert "--sample-interval" in captured.out


def test_module_help_command_runs_without_heavy_imports() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [sys.executable, "-m", "src", "--help"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--video" in result.stdout


def test_missing_video_argument_rejected() -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main([])
    assert exc_info.value.code != 0


def test_nonexistent_video_rejected_before_model_init(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "load_config", lambda: _make_config(tmp_path))
    detector_called = False

    def fail_detector(device: str) -> Any:
        nonlocal detector_called
        detector_called = True
        raise AssertionError("Should not initialize detector for missing video")

    monkeypatch.setattr(cli, "_create_vehicle_detector", fail_detector)

    exit_code = cli.main(["--video", str(tmp_path / "missing.mp4")])

    assert exit_code != 0
    assert not detector_called
    assert "not found" in capsys.readouterr().err


def test_directory_as_video_rejected_before_model_init(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "load_config", lambda: _make_config(tmp_path))
    detector_called = False

    def fail_detector(device: str) -> Any:
        nonlocal detector_called
        detector_called = True
        raise AssertionError("Should not initialize detector for directory")

    monkeypatch.setattr(cli, "_create_vehicle_detector", fail_detector)

    exit_code = cli.main(["--video", str(tmp_path)])

    assert exit_code != 0
    assert not detector_called
    assert "not a file" in capsys.readouterr().err


@pytest.mark.parametrize("bad_interval", ["0", "-1.0", "nan", "inf", "-inf", "abc"])
def test_invalid_sample_interval_rejected(
    tmp_path: Path, bad_interval: str
) -> None:
    video = _make_video(tmp_path)
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--video", str(video), "--sample-interval", bad_interval])
    assert exc_info.value.code != 0


def test_default_output_and_disabled_plate_recognition(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = _make_config(tmp_path, device="cuda", plate_model_path=None)
    video = _make_video(tmp_path)
    captured_args: dict[str, Any] = {}
    records = _sample_records()

    metadata_calls: list[Path] = []

    def fake_read_metadata(path: Path) -> Any:
        metadata_calls.append(path)
        return SimpleNamespace(fps=30.0)

    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(cli, "_read_video_metadata", fake_read_metadata)
    monkeypatch.setattr(
        cli,
        "_create_vehicle_detector",
        lambda device: captured_args.setdefault("vehicle_device", device) and object(),
    )
    monkeypatch.setattr(
        cli,
        "_create_vehicle_tracker",
        lambda fps: captured_args.setdefault("tracker_fps", fps) and object(),
    )

    def should_not_create_plate(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Optional plate component must not initialize")

    monkeypatch.setattr(cli, "_create_plate_detector", should_not_create_plate)
    monkeypatch.setattr(cli, "_create_plate_ocr", should_not_create_plate)

    class FakePipeline:
        def run(self, video_path: Path) -> list[VehicleRecord]:
            captured_args["video_path"] = video_path
            return records

    def fake_create_pipeline(
        vehicle_detector: Any,
        vehicle_tracker: Any,
        plate_detector: Any,
        plate_ocr: Any,
        sample_interval_seconds: float,
    ) -> FakePipeline:
        captured_args["plate_detector"] = plate_detector
        captured_args["plate_ocr"] = plate_ocr
        captured_args["sample_interval"] = sample_interval_seconds
        return FakePipeline()

    monkeypatch.setattr(cli, "_create_pipeline", fake_create_pipeline)

    exit_code = cli.main(["--video", str(video), "--sample-interval", "0.5"])

    assert exit_code == 0
    assert metadata_calls == [video.resolve()]
    assert captured_args["vehicle_device"] == "cuda"
    assert captured_args["tracker_fps"] == 2
    assert captured_args["plate_detector"] is None
    assert captured_args["plate_ocr"] is None
    assert captured_args["sample_interval"] == pytest.approx(0.5)
    assert captured_args["video_path"] == video.resolve()

    assert cfg.results_csv_path.is_file()
    with cfg.results_csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) == 1 + len(records)
    assert rows[0] == ["vehicle_class", "plate_text", "first_seen_seconds"]

    out = capsys.readouterr().out
    assert "Plate recognition is disabled" in out
    assert "Plate recognition: disabled" in out
    assert "Total unique vehicles: 5" in out
    assert "car: 2" in out
    assert "motorcycle: 1" in out
    assert "bus: 1" in out
    assert "truck: 1" in out
    assert "Vehicles with recognized plate: 3" in out


def test_custom_output_and_enabled_plate_recognition(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    plate_weights = tmp_path / "models" / "plate.pt"
    plate_weights.parent.mkdir(parents=True)
    plate_weights.write_bytes(b"weights")

    cfg = _make_config(tmp_path, device="cpu", plate_model_path=plate_weights)
    video = _make_video(tmp_path)
    custom_output = tmp_path / "custom" / "out.csv"
    captured: dict[str, Any] = {}
    records = _sample_records()

    fake_plate_det = object()
    fake_ocr = object()

    metadata_calls: list[Path] = []

    def fake_read_metadata(path: Path) -> Any:
        metadata_calls.append(path)
        return SimpleNamespace(fps=30.0)

    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(cli, "_read_video_metadata", fake_read_metadata)
    monkeypatch.setattr(cli, "_create_vehicle_detector", lambda device: object())
    monkeypatch.setattr(cli, "_create_vehicle_tracker", lambda fps: object())
    monkeypatch.setattr(
        cli,
        "_create_plate_detector",
        lambda path, device: (captured.update({"plate_path": path, "plate_device": device}) or fake_plate_det),
    )
    monkeypatch.setattr(
        cli,
        "_create_plate_ocr",
        lambda device: (captured.update({"ocr_device": device}) or fake_ocr),
    )

    class FakePipeline:
        def run(self, video_path: Path) -> list[VehicleRecord]:
            return records

    def fake_create_pipeline(
        vehicle_detector: Any,
        vehicle_tracker: Any,
        plate_detector: Any,
        plate_ocr: Any,
        sample_interval_seconds: float,
    ) -> FakePipeline:
        captured["pipeline_plate_detector"] = plate_detector
        captured["pipeline_plate_ocr"] = plate_ocr
        return FakePipeline()

    monkeypatch.setattr(cli, "_create_pipeline", fake_create_pipeline)

    exit_code = cli.main(["--video", str(video), "--output", str(custom_output)])

    assert exit_code == 0
    assert captured["plate_path"] == plate_weights
    assert captured["plate_device"] == "cpu"
    assert captured["ocr_device"] == "cpu"
    assert captured["pipeline_plate_detector"] is fake_plate_det
    assert captured["pipeline_plate_ocr"] is fake_ocr
    assert custom_output.is_file()
    assert not cfg.results_csv_path.exists()

    out = capsys.readouterr().out
    assert "Plate recognition: enabled" in out
    assert str(custom_output.resolve()) in out
    assert "Vehicles with recognized plate: 3" in out


def test_missing_configured_plate_weights_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = _make_config(tmp_path, plate_model_path=tmp_path / "missing_plate.pt")
    video = _make_video(tmp_path)
    metadata_calls: list[Path] = []

    def fake_read_metadata(path: Path) -> Any:
        metadata_calls.append(path)
        return SimpleNamespace(fps=30.0)

    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(cli, "_read_video_metadata", fake_read_metadata)

    exit_code = cli.main(["--video", str(video)])

    assert exit_code != 0
    assert "plate model weights not found" in capsys.readouterr().err


def test_model_init_error_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = _make_config(tmp_path)
    video = _make_video(tmp_path)
    metadata_calls: list[Path] = []

    def fake_read_metadata(path: Path) -> Any:
        metadata_calls.append(path)
        return SimpleNamespace(fps=30.0)

    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(cli, "_read_video_metadata", fake_read_metadata)

    def broken_detector(device: str) -> Any:
        raise RuntimeError("vehicle model failed to load")

    monkeypatch.setattr(cli, "_create_vehicle_detector", broken_detector)

    exit_code = cli.main(["--video", str(video)])

    assert exit_code != 0
    assert "vehicle model failed to load" in capsys.readouterr().err


def test_processing_error_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = _make_config(tmp_path)
    video = _make_video(tmp_path)
    metadata_calls: list[Path] = []

    def fake_read_metadata(path: Path) -> Any:
        metadata_calls.append(path)
        return SimpleNamespace(fps=30.0)

    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(cli, "_read_video_metadata", fake_read_metadata)
    monkeypatch.setattr(cli, "_create_vehicle_detector", lambda device: object())
    monkeypatch.setattr(cli, "_create_vehicle_tracker", lambda fps: object())

    class FailingPipeline:
        def run(self, video_path: Path) -> list[VehicleRecord]:
            raise RuntimeError("video decode failed")

    monkeypatch.setattr(cli, "_create_pipeline", lambda **kwargs: FailingPipeline())

    exit_code = cli.main(["--video", str(video)])

    assert exit_code != 0
    assert "video decode failed" in capsys.readouterr().err


def test_csv_export_error_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = _make_config(tmp_path)
    video = _make_video(tmp_path)
    metadata_calls: list[Path] = []

    def fake_read_metadata(path: Path) -> Any:
        metadata_calls.append(path)
        return SimpleNamespace(fps=30.0)

    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(cli, "_read_video_metadata", fake_read_metadata)
    monkeypatch.setattr(cli, "_create_vehicle_detector", lambda device: object())
    monkeypatch.setattr(cli, "_create_vehicle_tracker", lambda fps: object())

    class OkPipeline:
        def run(self, video_path: Path) -> list[VehicleRecord]:
            return []

    monkeypatch.setattr(cli, "_create_pipeline", lambda **kwargs: OkPipeline())

    def fail_export(records: Any, output_path: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(cli, "_export_records", fail_export)

    exit_code = cli.main(["--video", str(video)])

    assert exit_code != 0
    assert "disk full" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("source_fps", "interval", "expected_fps"),
    [
        (25.0, 0.01, 25),
        (30.0, 0.5, 2),
        (25.0, 1.0, 1),
        (30.0, 2.0, 1),
        (30.0, 0.2, 5),
    ],
)
def test_compute_effective_frame_rate(
    source_fps: float, interval: float, expected_fps: int
) -> None:
    assert cli._compute_effective_frame_rate(source_fps, interval) == expected_fps


@pytest.mark.parametrize(
    "bad_source_fps",
    [0.0, -30.0, math.nan, math.inf, -math.inf, True, False, "25"],
)
def test_compute_effective_frame_rate_rejects_invalid_source_fps(
    bad_source_fps: Any,
) -> None:
    with pytest.raises(ValueError, match="Invalid source FPS"):
        cli._compute_effective_frame_rate(bad_source_fps, 1.0)


def test_invalid_video_metadata_fails_before_model_init(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = _make_config(tmp_path)
    video = _make_video(tmp_path)
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(
        cli,
        "_read_video_metadata",
        lambda path: (_ for _ in ()).throw(ValueError("Invalid FPS (0.0) for video")),
    )

    def should_not_init(device: str) -> Any:
        raise AssertionError("Should not initialize models when metadata fails")

    monkeypatch.setattr(cli, "_create_vehicle_detector", should_not_init)

    exit_code = cli.main(["--video", str(video)])

    assert exit_code != 0
    assert "Invalid FPS" in capsys.readouterr().err


def test_cli_caps_tracker_fps_and_preserves_sample_interval(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    video = _make_video(tmp_path)
    captured: dict[str, Any] = {}
    metadata_calls = 0

    def fake_metadata(path: Path) -> Any:
        nonlocal metadata_calls
        metadata_calls += 1
        return SimpleNamespace(fps=25.0)

    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(cli, "_read_video_metadata", fake_metadata)
    monkeypatch.setattr(cli, "_create_vehicle_detector", lambda device: object())
    monkeypatch.setattr(
        cli,
        "_create_vehicle_tracker",
        lambda fps: captured.setdefault("tracker_fps", fps) and object(),
    )

    class OkPipeline:
        def run(self, video_path: Path) -> list[VehicleRecord]:
            return []

    def fake_pipeline(**kwargs: Any) -> OkPipeline:
        captured["sample_interval_seconds"] = kwargs["sample_interval_seconds"]
        return OkPipeline()

    monkeypatch.setattr(cli, "_create_pipeline", fake_pipeline)

    exit_code = cli.main(["--video", str(video), "--sample-interval", "0.01"])

    assert exit_code == 0
    assert metadata_calls == 1
    assert captured["tracker_fps"] == 25
    assert captured["sample_interval_seconds"] == pytest.approx(0.01)


def test_resolve_ocr_gpu_explicit_devices() -> None:
    assert cli._resolve_ocr_gpu("cpu") is False
    assert cli._resolve_ocr_gpu("cuda") is True
