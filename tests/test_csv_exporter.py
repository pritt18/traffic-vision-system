"""Unit tests for src.processing.csv_exporter."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pytest

from src.config import RESULTS_CSV_COLUMNS
from src.processing import VehicleRecord, export_vehicle_records


def _read_csv_rows(path: Path) -> list[list[str]]:
    with path.open(mode="r", encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


def test_exports_exact_header_and_single_record(tmp_path: Path) -> None:
    out = tmp_path / "results.csv"
    record = VehicleRecord(
        vehicle_class="car",
        plate_text="MH12AB1234",
        first_seen_seconds=1.5,
    )

    returned = export_vehicle_records([record], out)

    assert returned == out.resolve()
    assert out.is_file()
    rows = _read_csv_rows(out)
    assert rows == [
        list(RESULTS_CSV_COLUMNS),
        ["car", "MH12AB1234", "1.5"],
    ]
    assert rows[0] == ["vehicle_class", "plate_text", "first_seen_seconds"]


def test_exports_multiple_records_all_classes_and_preserves_order(
    tmp_path: Path,
) -> None:
    out = tmp_path / "results.csv"
    records = [
        VehicleRecord(vehicle_class="truck", plate_text="TRK99", first_seen_seconds=5.0),
        VehicleRecord(vehicle_class="motorcycle", plate_text="", first_seen_seconds=1.25),
        VehicleRecord(vehicle_class="bus", plate_text="BUS101", first_seen_seconds=3.5),
        VehicleRecord(vehicle_class="car", plate_text="", first_seen_seconds=0.0),
    ]
    original_snapshot = list(records)

    export_vehicle_records(records, out)

    assert records == original_snapshot
    rows = _read_csv_rows(out)
    assert rows == [
        ["vehicle_class", "plate_text", "first_seen_seconds"],
        ["truck", "TRK99", "5.0"],
        ["motorcycle", "", "1.25"],
        ["bus", "BUS101", "3.5"],
        ["car", "", "0.0"],
    ]


def test_empty_records_writes_header_only(tmp_path: Path) -> None:
    out = tmp_path / "empty.csv"

    export_vehicle_records([], out)

    assert _read_csv_rows(out) == [["vehicle_class", "plate_text", "first_seen_seconds"]]
    assert out.read_text(encoding="utf-8") == "vehicle_class,plate_text,first_seen_seconds\n"


def test_empty_plate_text_cell_and_timestamp_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "timestamps.csv"
    timestamps = [0.0, 0.52, 1.0 / 3.0, 123.456789]
    records = [
        VehicleRecord(vehicle_class="car", plate_text="", first_seen_seconds=ts)
        for ts in timestamps
    ]

    export_vehicle_records((r for r in records), out)  # generator iterable

    rows = _read_csv_rows(out)
    assert len(rows) == 1 + len(timestamps)
    for row, expected_ts in zip(rows[1:], timestamps):
        assert row[1] == ""
        assert float(row[2]) == expected_ts


def test_creates_nested_parent_directories(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "dir" / "results.csv"
    assert not out.parent.exists()

    export_vehicle_records(
        [VehicleRecord(vehicle_class="car", plate_text="AB12", first_seen_seconds=2.0)],
        str(out),
    )

    assert out.is_file()
    assert _read_csv_rows(out)[1] == ["car", "AB12", "2.0"]


def test_overwrites_existing_csv_cleanly(tmp_path: Path) -> None:
    out = tmp_path / "results.csv"
    out.write_text("stale,content\n1,2\n", encoding="utf-8")

    export_vehicle_records(
        [VehicleRecord(vehicle_class="bus", plate_text="NEW1", first_seen_seconds=4.0)],
        out,
    )

    assert _read_csv_rows(out) == [
        ["vehicle_class", "plate_text", "first_seen_seconds"],
        ["bus", "NEW1", "4.0"],
    ]


@pytest.mark.parametrize("bad_path", ["", "   ", None, 123])
def test_invalid_output_path_raises_value_error(bad_path: Any) -> None:
    with pytest.raises(ValueError, match="output_path"):
        export_vehicle_records([], bad_path)


def test_directory_output_path_raises_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a directory"):
        export_vehicle_records([], tmp_path)


@pytest.mark.parametrize(
    "bad_records",
    [None, "car,AB12,0.0", b"bytes", {"vehicle_class": "car"}, 42],
)
def test_invalid_records_collection_raises_type_error(
    tmp_path: Path, bad_records: Any
) -> None:
    out = tmp_path / "should_not_exist" / "results.csv"

    with pytest.raises(TypeError, match="records must be an iterable"):
        export_vehicle_records(bad_records, out)

    assert not out.exists()
    assert not out.parent.exists()


def test_invalid_record_item_raises_without_writing_partial_file(
    tmp_path: Path,
) -> None:
    out = tmp_path / "should_not_exist" / "results.csv"
    records: list[Any] = [
        VehicleRecord(vehicle_class="car", plate_text="OK1", first_seen_seconds=0.0),
        {"vehicle_class": "bus", "plate_text": "BAD", "first_seen_seconds": 1.0},
    ]

    with pytest.raises(TypeError, match=r"records\[1\] must be a VehicleRecord"):
        export_vehicle_records(records, out)

    assert not out.exists()
    assert not out.parent.exists()
