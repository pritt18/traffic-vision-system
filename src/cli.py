"""Command-line entry point for the Traffic Vision System."""

from __future__ import annotations

import argparse
import logging
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.config import AppConfig, VALID_VEHICLE_CLASSES, load_config

DEFAULT_SAMPLE_INTERVAL_SECONDS = 1.0


def _parse_sample_interval(raw_value: str) -> float:
    """Parse and validate ``--sample-interval`` as a positive finite float."""
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Sample interval must be a number, got {raw_value!r}."
        ) from exc
    if not math.isfinite(value) or value <= 0.0:
        raise argparse.ArgumentTypeError(
            f"Sample interval must be a positive finite number, got {raw_value!r}."
        )
    return value


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description=(
            "Process a traffic video, count unique vehicles per class, "
            "optionally recognize license plates, and export results to CSV."
        ),
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Path to the input traffic video file.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Optional path for the output CSV file. "
            "Defaults to the configured results_csv_path (outputs/results.csv)."
        ),
    )
    parser.add_argument(
        "--sample-interval",
        type=_parse_sample_interval,
        default=DEFAULT_SAMPLE_INTERVAL_SECONDS,
        help=(
            "Frame sampling interval in seconds "
            f"(positive finite number, default: {DEFAULT_SAMPLE_INTERVAL_SECONDS})."
        ),
    )
    return parser


def _read_video_metadata(video_path: Path) -> Any:
    """Lazily read validated metadata via the existing video reader API."""
    from src.video import get_video_metadata

    return get_video_metadata(video_path)


def _compute_effective_frame_rate(
    source_fps: float,
    sample_interval_seconds: float,
) -> int:
    """Calculate effective sampled FPS capped by the source video's FPS.

    Formula: ``max(1, round(min(source_fps, 1.0 / sample_interval_seconds)))``.
    """
    if (
        isinstance(source_fps, bool)
        or not isinstance(source_fps, (int, float))
        or not math.isfinite(source_fps)
        or source_fps <= 0.0
    ):
        raise ValueError(f"Invalid source FPS: {source_fps!r}.")
    if (
        isinstance(sample_interval_seconds, bool)
        or not isinstance(sample_interval_seconds, (int, float))
        or not math.isfinite(sample_interval_seconds)
        or sample_interval_seconds <= 0.0
    ):
        raise ValueError(
            f"Invalid sample_interval_seconds: {sample_interval_seconds!r}."
        )
    return max(1, int(round(min(float(source_fps), 1.0 / float(sample_interval_seconds)))))


def _resolve_ocr_gpu(device: str) -> bool:
    """Map configured device string to EasyOCR's boolean ``gpu`` flag."""
    if device == "cuda":
        return True
    if device == "cpu":
        return False
    # For "auto", check CUDA availability lazily only when OCR is enabled.
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _validate_video_path(raw_video_path: str) -> Path:
    """Validate that the supplied video path exists and is a regular file."""
    cleaned = raw_video_path.strip()
    if not cleaned:
        raise ValueError("Input video path must not be empty.")
    path = Path(cleaned).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Input video file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Input video path is not a file: {path}")
    return path.resolve()


def _resolve_output_path(raw_output: str | None, config: AppConfig) -> Path:
    """Resolve the destination CSV path without creating directories yet."""
    if raw_output is None:
        return config.results_csv_path.resolve()
    cleaned = raw_output.strip()
    if not cleaned:
        raise ValueError("Output CSV path must not be empty.")
    path = Path(cleaned).expanduser().resolve()
    if path.exists() and path.is_dir():
        raise ValueError(f"Output path must be a file path, not a directory: {path}")
    return path


def _validate_plate_model_path(plate_model_path: Path) -> Path:
    """Ensure a configured local plate-detector weights file exists."""
    if not plate_model_path.exists():
        raise FileNotFoundError(
            f"Configured license plate model weights not found: {plate_model_path}"
        )
    if not plate_model_path.is_file():
        raise ValueError(
            f"Configured license plate model path is not a file: {plate_model_path}"
        )
    return plate_model_path


def _create_vehicle_detector(device: str) -> Any:
    """Lazily construct the default vehicle detector."""
    from src.detection import VehicleDetector

    return VehicleDetector(device=device)


def _create_vehicle_tracker(frame_rate: int) -> Any:
    """Lazily construct the default ByteTrack vehicle tracker."""
    from src.tracking import VehicleTracker

    return VehicleTracker(frame_rate=frame_rate)


def _create_plate_detector(model_path: Path, device: str) -> Any:
    """Lazily construct the license plate detector for a local weights file."""
    from src.recognition import LicensePlateDetector

    return LicensePlateDetector(model_path=model_path, device=device)


def _create_plate_ocr(device: str) -> Any:
    """Lazily construct the EasyOCR plate text recognizer."""
    from src.recognition import PlateOCR

    return PlateOCR(gpu=_resolve_ocr_gpu(device))


def _create_pipeline(
    vehicle_detector: Any,
    vehicle_tracker: Any,
    plate_detector: Any | None,
    plate_ocr: Any | None,
    sample_interval_seconds: float,
) -> Any:
    """Lazily construct the processing pipeline."""
    from src.processing import VehicleProcessingPipeline

    return VehicleProcessingPipeline(
        vehicle_detector=vehicle_detector,
        vehicle_tracker=vehicle_tracker,
        plate_detector=plate_detector,
        plate_ocr=plate_ocr,
        sample_interval_seconds=sample_interval_seconds,
    )


def _export_records(records: Sequence[Any], output_path: Path) -> Path:
    """Export pipeline records to CSV using the existing exporter."""
    from src.processing import export_vehicle_records

    return export_vehicle_records(records, output_path)


def format_summary(
    video_path: Path,
    output_path: Path,
    records: Sequence[Any],
    *,
    plate_recognition_enabled: bool,
) -> str:
    """Format a concise human-readable summary of completed run results."""
    class_counts: dict[str, int] = {name: 0 for name in VALID_VEHICLE_CLASSES}
    recognized_plate_count = 0

    for record in records:
        if record.vehicle_class in class_counts:
            class_counts[record.vehicle_class] += 1
        if record.plate_text:
            recognized_plate_count += 1

    plate_status = "enabled" if plate_recognition_enabled else "disabled"
    lines = [
        "Processing complete.",
        f"Input video: {video_path}",
        f"Output CSV: {output_path}",
        f"Plate recognition: {plate_status}",
        f"Total unique vehicles: {len(records)}",
        "Vehicle counts:",
    ]
    for vehicle_class in VALID_VEHICLE_CLASSES:
        lines.append(f"  {vehicle_class}: {class_counts[vehicle_class]}")
    lines.append(f"Vehicles with recognized plate: {recognized_plate_count}")
    return "\n".join(lines)


def _configure_logging(log_level: str) -> None:
    """Configure root logging using the validated level from configuration."""
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(levelname)s: %(message)s",
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the Traffic Vision System CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_config()
        _configure_logging(config.log_level)

        video_path = _validate_video_path(args.video)
        output_path = _resolve_output_path(args.output, config)

        plate_recognition_enabled = config.plate_model_path is not None
        if plate_recognition_enabled and config.plate_model_path is not None:
            plate_model_path = _validate_plate_model_path(config.plate_model_path)
        else:
            plate_model_path = None
            print(
                "Info: Plate recognition is disabled because "
                "TVS_PLATE_MODEL_PATH is not configured."
            )

        metadata = _read_video_metadata(video_path)
        effective_fps = _compute_effective_frame_rate(
            metadata.fps,
            args.sample_interval,
        )
        vehicle_detector = _create_vehicle_detector(config.device)
        vehicle_tracker = _create_vehicle_tracker(effective_fps)

        if plate_model_path is not None:
            plate_detector = _create_plate_detector(plate_model_path, config.device)
            plate_ocr = _create_plate_ocr(config.device)
        else:
            plate_detector = None
            plate_ocr = None

        pipeline = _create_pipeline(
            vehicle_detector=vehicle_detector,
            vehicle_tracker=vehicle_tracker,
            plate_detector=plate_detector,
            plate_ocr=plate_ocr,
            sample_interval_seconds=args.sample_interval,
        )

        records = pipeline.run(video_path)
        written_path = _export_records(records, output_path)
    except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        format_summary(
            video_path=video_path,
            output_path=written_path,
            records=records,
            plate_recognition_enabled=plate_recognition_enabled,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
