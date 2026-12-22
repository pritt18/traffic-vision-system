"""Unit tests for evaluation/evaluate.py using synthetic temporary CSV files."""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from src.config import RESULTS_CSV_COLUMNS, VALID_VEHICLE_CLASSES

EVAL_SCRIPT = Path(__file__).resolve().parent.parent / "evaluation" / "evaluate.py"
_SPEC = importlib.util.spec_from_file_location("traffic_eval", EVAL_SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
eval_mod = importlib.util.module_from_spec(_SPEC)
sys.modules["traffic_eval"] = eval_mod
_SPEC.loader.exec_module(eval_mod)


def _write_csv(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_schema_constants_match_project_config() -> None:
    assert eval_mod.VEHICLE_CLASSES == VALID_VEHICLE_CLASSES
    assert eval_mod.PREDICTION_REQUIRED_COLUMNS == RESULTS_CSV_COLUMNS
    assert eval_mod.GROUND_TRUTH_REQUIRED_COLUMNS == ("vehicle_class", "first_seen_seconds")


def test_template_csv_is_header_only_and_valid() -> None:
    template = EVAL_SCRIPT.parent / "ground_truth_template.csv"
    entries = eval_mod.load_vehicle_csv(
        template,
        required_columns=eval_mod.GROUND_TRUTH_REQUIRED_COLUMNS,
        label="ground-truth",
    )
    assert entries == []


def test_exact_timestamp_matching(tmp_path: Path) -> None:
    preds = _write_csv(
        tmp_path / "preds.csv",
        "vehicle_class,plate_text,first_seen_seconds\n"
        "car,AB12,1.0\n"
        "motorcycle,,2.5\n"
        "bus,BUS1,4.0\n"
        "truck,TRK9,7.0\n",
    )
    gt = _write_csv(
        tmp_path / "gt.csv",
        "vehicle_class,first_seen_seconds\n"
        "car,1.0\n"
        "motorcycle,2.5\n"
        "bus,4.0\n"
        "truck,7.0\n",
    )

    report = eval_mod.evaluate_files(preds, gt, tolerance_seconds=0.0)

    assert report.total_predicted == 4
    assert report.total_ground_truth == 4
    assert report.total_matched == 4
    assert report.overall.tp == 4
    assert report.overall.fp == 0
    assert report.overall.fn == 0
    assert report.overall.precision == pytest.approx(1.0)
    assert report.overall.recall == pytest.approx(1.0)
    assert report.overall.f1 == pytest.approx(1.0)
    for cls in VALID_VEHICLE_CLASSES:
        assert report.per_class[cls].tp == 1


def test_matching_within_and_outside_tolerance() -> None:
    preds = [
        eval_mod.VehicleEntry("car", 1.8),  # within 1.0 of 1.0
        eval_mod.VehicleEntry("car", 6.1),  # outside 1.0 of 5.0
    ]
    gt = [
        eval_mod.VehicleEntry("car", 1.0),
        eval_mod.VehicleEntry("car", 5.0),
    ]

    report = eval_mod.evaluate_entries(preds, gt, tolerance_seconds=1.0)

    car = report.per_class["car"]
    assert car.tp == 1
    assert car.fp == 1
    assert car.fn == 1
    assert car.precision == pytest.approx(0.5)
    assert car.recall == pytest.approx(0.5)
    assert car.f1 == pytest.approx(0.5)


def test_different_vehicle_classes_never_match() -> None:
    preds = [eval_mod.VehicleEntry("car", 2.0)]
    gt = [eval_mod.VehicleEntry("truck", 2.0)]

    report = eval_mod.evaluate_entries(preds, gt, tolerance_seconds=5.0)

    assert report.total_matched == 0
    assert report.per_class["car"].fp == 1
    assert report.per_class["truck"].fn == 1


def test_duplicate_timestamps_and_one_to_one_matching() -> None:
    # Two identical GT cars, three identical predicted cars -> exactly 2 TP, 1 FP
    preds = [
        eval_mod.VehicleEntry("car", 3.0),
        eval_mod.VehicleEntry("car", 3.0),
        eval_mod.VehicleEntry("car", 3.0),
    ]
    gt = [
        eval_mod.VehicleEntry("car", 3.0),
        eval_mod.VehicleEntry("car", 3.0),
    ]

    report = eval_mod.evaluate_entries(preds, gt, tolerance_seconds=1.0)

    car = report.per_class["car"]
    assert car.tp == 2
    assert car.fp == 1
    assert car.fn == 0
    assert car.precision == pytest.approx(2.0 / 3.0)
    assert car.recall == pytest.approx(1.0)
    assert car.f1 == pytest.approx(0.8)


def test_optimal_matching_beats_greedy_on_overlapping_intervals() -> None:
    # Greedy closest-pair matches (2.0, 1.9) and leaves 1.0 and 2.1 unmatched (1 match).
    # Optimal DP matches (1.0, 1.9) and (2.0, 2.1) -> 2 matches with total diff 1.0.
    matches, total_diff = eval_mod._match_class_timestamps_optimal(
        [1.0, 2.0], [1.9, 2.1], tolerance_seconds=1.0
    )
    assert matches == 2
    assert total_diff == pytest.approx(1.0)
    assert eval_mod.match_class_timestamps([1.0, 2.0], [1.9, 2.1], 1.0) == 2

    # Three-vehicle cascading case where greedy closest-pair also under-matches.
    matches_3, diff_3 = eval_mod._match_class_timestamps_optimal(
        [0.0, 1.0, 2.0], [0.9, 1.9, 2.1], tolerance_seconds=1.0
    )
    assert matches_3 == 3
    assert diff_3 == pytest.approx(1.9)

    # Identical result regardless of input ordering across repeated runs.
    for _ in range(3):
        assert eval_mod._match_class_timestamps_optimal(
            [2.0, 1.0], [2.1, 1.9], tolerance_seconds=1.0
        ) == (2, pytest.approx(1.0))


def test_minimum_total_timestamp_difference_among_max_matches() -> None:
    # Single prediction with two valid GT candidates: picks closer GT (diff 0.2).
    matches, total_diff = eval_mod._match_class_timestamps_optimal(
        [1.0], [0.4, 1.2], tolerance_seconds=1.0
    )
    assert matches == 1
    assert total_diff == pytest.approx(0.2)

    # Two predictions with multiple 2-match options:
    # (1.0, 1.2) + (3.0, 2.8) = 0.4 beats (1.0, 1.2) + (3.0, 3.5) = 0.7.
    matches_2, total_diff_2 = eval_mod._match_class_timestamps_optimal(
        [1.0, 3.0], [1.2, 2.8, 3.5], tolerance_seconds=1.0
    )
    assert matches_2 == 2
    assert total_diff_2 == pytest.approx(0.4)


def test_exact_tolerance_boundary_and_empty_lists() -> None:
    assert eval_mod._match_class_timestamps_optimal([1.0], [2.0], 1.0) == (
        1,
        pytest.approx(1.0),
    )
    assert eval_mod._match_class_timestamps_optimal([1.0], [2.0001], 1.0) == (0, 0.0)
    assert eval_mod._match_class_timestamps_optimal([], [1.0, 2.0], 1.0) == (0, 0.0)
    assert eval_mod._match_class_timestamps_optimal([1.0, 2.0], [], 1.0) == (0, 0.0)
    assert eval_mod._match_class_timestamps_optimal([], [], 1.0) == (0, 0.0)


def test_empty_ground_truth_and_empty_predictions(tmp_path: Path) -> None:
    empty_preds = _write_csv(
        tmp_path / "empty_preds.csv",
        "vehicle_class,plate_text,first_seen_seconds\n",
    )
    empty_gt = _write_csv(
        tmp_path / "empty_gt.csv",
        "vehicle_class,first_seen_seconds\n",
    )
    one_pred = _write_csv(
        tmp_path / "one_pred.csv",
        "vehicle_class,plate_text,first_seen_seconds\ncar,,1.0\n",
    )
    one_gt = _write_csv(
        tmp_path / "one_gt.csv",
        "vehicle_class,first_seen_seconds\nbus,2.0\n",
    )

    # Both empty -> zero-denominator metrics default to 0.0
    both_empty = eval_mod.evaluate_files(empty_preds, empty_gt)
    assert both_empty.total_predicted == 0
    assert both_empty.total_ground_truth == 0
    assert both_empty.total_matched == 0
    assert both_empty.overall.precision == 0.0
    assert both_empty.overall.recall == 0.0
    assert both_empty.overall.f1 == 0.0

    # Empty GT, non-empty predictions -> FP=1, precision=0.0, recall=0.0, F1=0.0
    no_gt = eval_mod.evaluate_files(one_pred, empty_gt)
    assert no_gt.overall.fp == 1
    assert no_gt.overall.precision == 0.0
    assert no_gt.overall.recall == 0.0
    assert no_gt.overall.f1 == 0.0

    # Non-empty GT, empty predictions -> FN=1, precision=0.0, recall=0.0, F1=0.0
    no_preds = eval_mod.evaluate_files(empty_preds, one_gt)
    assert no_preds.overall.fn == 1
    assert no_preds.overall.precision == 0.0
    assert no_preds.overall.recall == 0.0
    assert no_preds.overall.f1 == 0.0


def test_missing_files_raise_file_not_found(tmp_path: Path) -> None:
    valid_gt = _write_csv(tmp_path / "gt.csv", "vehicle_class,first_seen_seconds\n")
    valid_preds = _write_csv(
        tmp_path / "preds.csv", "vehicle_class,plate_text,first_seen_seconds\n"
    )

    with pytest.raises(FileNotFoundError):
        eval_mod.evaluate_files(tmp_path / "missing.csv", valid_gt)

    with pytest.raises(FileNotFoundError):
        eval_mod.evaluate_files(valid_preds, tmp_path / "missing.csv")


@pytest.mark.parametrize(
    ("preds_content", "gt_content", "error_pattern"),
    [
        ("", "vehicle_class,first_seen_seconds\n", "empty"),
        ("vehicle_class,plate_text,first_seen_seconds\n", "", "empty"),
        ("vehicle_class,first_seen_seconds\n", "vehicle_class,first_seen_seconds\n", "missing required"),
        ("vehicle_class,plate_text,first_seen_seconds\n", "vehicle_class\n", "missing required"),
        (
            "vehicle_class,plate_text,first_seen_seconds\nbicycle,,1.0\n",
            "vehicle_class,first_seen_seconds\n",
            "Invalid vehicle_class",
        ),
        (
            "vehicle_class,plate_text,first_seen_seconds\n",
            "vehicle_class,first_seen_seconds\nvan,1.0\n",
            "Invalid vehicle_class",
        ),
        (
            "vehicle_class,plate_text,first_seen_seconds\ncar,,-1.0\n",
            "vehicle_class,first_seen_seconds\n",
            "Invalid first_seen_seconds",
        ),
        (
            "vehicle_class,plate_text,first_seen_seconds\ncar,,nan\n",
            "vehicle_class,first_seen_seconds\n",
            "Invalid first_seen_seconds",
        ),
        (
            "vehicle_class,plate_text,first_seen_seconds\ncar,,inf\n",
            "vehicle_class,first_seen_seconds\n",
            "Invalid first_seen_seconds",
        ),
        (
            "vehicle_class,plate_text,first_seen_seconds\ncar,,\n",
            "vehicle_class,first_seen_seconds\n",
            "Empty first_seen_seconds",
        ),
        (
            "vehicle_class,plate_text,first_seen_seconds\ncar,extra,col,1.0\n",
            "vehicle_class,first_seen_seconds\n",
            "Malformed row",
        ),
        (
            "vehicle_class,vehicle_class,first_seen_seconds\n",
            "vehicle_class,first_seen_seconds\n",
            "duplicate header",
        ),
    ],
)
def test_invalid_csv_inputs_rejected(
    tmp_path: Path,
    preds_content: str,
    gt_content: str,
    error_pattern: str,
) -> None:
    preds = _write_csv(tmp_path / "preds.csv", preds_content)
    gt = _write_csv(tmp_path / "gt.csv", gt_content)

    with pytest.raises(ValueError, match=error_pattern):
        eval_mod.evaluate_files(preds, gt)


@pytest.mark.parametrize(
    "bad_tolerance",
    [-0.1, math.nan, math.inf, -math.inf, True, False, "2.0"],
)
def test_invalid_tolerance_rejected(bad_tolerance: Any) -> None:
    with pytest.raises(ValueError, match="tolerance"):
        eval_mod.evaluate_entries([], [], tolerance_seconds=bad_tolerance)


def test_cli_summary_and_no_input_mutation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    preds_text = (
        "vehicle_class,plate_text,first_seen_seconds\n"
        "car,AB12,1.0\n"
        "bus,,4.0\n"
    )
    gt_text = "vehicle_class,first_seen_seconds\ncar,1.5\n"
    preds = _write_csv(tmp_path / "preds.csv", preds_text)
    gt = _write_csv(tmp_path / "gt.csv", gt_text)

    exit_code = eval_mod.main(
        ["--predictions", str(preds), "--ground-truth", str(gt), "--tolerance", "1.0"]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Timestamp tolerance: 1.000s" in out
    assert "Total predicted vehicles: 2" in out
    assert "Total ground-truth vehicles: 1" in out
    assert "Total matched vehicles: 1" in out
    assert "excludes OCR accuracy" in out
    assert preds.read_text(encoding="utf-8") == preds_text
    assert gt.read_text(encoding="utf-8") == gt_text


def test_cli_nonzero_exit_for_invalid_inputs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = eval_mod.main(
        [
            "--predictions",
            str(tmp_path / "missing.csv"),
            "--ground-truth",
            str(tmp_path / "gt.csv"),
        ]
    )
    assert exit_code != 0
    assert "not found" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_info:
        eval_mod.main(
            [
                "--predictions",
                str(tmp_path / "preds.csv"),
                "--ground-truth",
                str(tmp_path / "gt.csv"),
                "--tolerance",
                "-1",
            ]
        )
    assert exc_info.value.code != 0


def test_script_help_runs_standalone() -> None:
    repo_root = EVAL_SCRIPT.parent.parent
    result = subprocess.run(
        [sys.executable, str(EVAL_SCRIPT), "--help"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--predictions" in result.stdout
    assert "--ground-truth" in result.stdout
    assert "--tolerance" in result.stdout
