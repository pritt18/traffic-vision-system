"""CSV exporter for structured vehicle processing results."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

from src.config import RESULTS_CSV_COLUMNS
from src.processing.vehicle_pipeline import VehicleRecord


def _validate_output_path(output_path: str | Path) -> Path:
    """Validate and resolve the destination CSV file path."""
    if not isinstance(output_path, (str, Path)):
        raise ValueError(
            f"output_path must be a string or Path, got {type(output_path).__name__}."
        )
    raw_path = str(output_path).strip()
    if not raw_path:
        raise ValueError("output_path must not be empty.")
    path = Path(raw_path).expanduser().resolve()
    if path.exists() and path.is_dir():
        raise ValueError(f"output_path must be a file path, not a directory: {path}")
    return path


def _validate_records(records: Iterable[VehicleRecord]) -> list[VehicleRecord]:
    """Materialize and validate all items as ``VehicleRecord`` instances."""
    if isinstance(records, (str, bytes, bytearray, dict)) or not isinstance(
        records, Iterable
    ):
        raise TypeError(
            "records must be an iterable of VehicleRecord instances, "
            f"got {type(records).__name__}."
        )

    validated: list[VehicleRecord] = []
    for index, record in enumerate(records):
        if not isinstance(record, VehicleRecord):
            raise TypeError(
                f"records[{index}] must be a VehicleRecord instance, "
                f"got {type(record).__name__}."
            )
        validated.append(record)
    return validated


def export_vehicle_records(
    records: Iterable[VehicleRecord],
    output_path: str | Path,
) -> Path:
    """Write vehicle records to a UTF-8 CSV file with the canonical schema.

    All arguments and records are validated before creating directories or
    writing to disk so invalid inputs never produce partial CSV files. Input
    record ordering is preserved exactly and neither the input collection nor
    its items are modified.

    Args:
        records: Iterable of ``VehicleRecord`` instances to export.
        output_path: Destination CSV file path. Parent directories are created
            automatically when needed.

    Returns:
        Resolved ``Path`` pointing to the written CSV file.

    Raises:
        ValueError: If ``output_path`` is empty, not a ``str``/``Path``, or
            points to an existing directory.
        TypeError: If ``records`` is not a valid iterable or contains an item
            that is not a ``VehicleRecord``.
    """
    path = _validate_output_path(output_path)
    validated_records = _validate_records(records)

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(mode="w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(RESULTS_CSV_COLUMNS)
        for record in validated_records:
            writer.writerow(
                (
                    record.vehicle_class,
                    record.plate_text,
                    str(record.first_seen_seconds),
                )
            )

    return path
