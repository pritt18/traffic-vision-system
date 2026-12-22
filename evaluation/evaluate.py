"""Reproducible unique-vehicle counting evaluation script.

Compares a pipeline prediction CSV (``vehicle_class,plate_text,first_seen_seconds``)
against a manually annotated ground-truth CSV (``vehicle_class,first_seen_seconds``)
using deterministic, one-to-one, same-class dynamic programming matching within a
configurable tolerance in seconds (maximizing match count first, then minimizing
total absolute timestamp difference).

Note:
    This script evaluates unique-vehicle counting and first-seen timing only.
    It does **not** evaluate license-plate OCR accuracy because plate text
    ground truth is not part of this annotation schema.

Usage:
    python evaluation/evaluate.py \\
        --predictions outputs/results.csv \\
        --ground-truth evaluation/ground_truth.csv \\
        --tolerance 2.0
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

VEHICLE_CLASSES: tuple[str, ...] = ("car", "motorcycle", "bus", "truck")
PREDICTION_REQUIRED_COLUMNS: tuple[str, ...] = (
    "vehicle_class",
    "plate_text",
    "first_seen_seconds",
)
GROUND_TRUTH_REQUIRED_COLUMNS: tuple[str, ...] = (
    "vehicle_class",
    "first_seen_seconds",
)
DEFAULT_TIME_TOLERANCE_SECONDS = 2.0


@dataclass(frozen=True)
class VehicleEntry:
    """One validated vehicle observation from a predictions or ground-truth CSV."""

    vehicle_class: str
    first_seen_seconds: float


@dataclass(frozen=True)
class ClassMetrics:
    """Detection/counting metrics for one class or micro-averaged overall."""

    label: str
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class EvaluationReport:
    """Complete evaluation summary comparing predictions against ground truth."""

    tolerance_seconds: float
    total_predicted: int
    total_ground_truth: int
    total_matched: int
    per_class: dict[str, ClassMetrics]
    overall: ClassMetrics


def _validate_tolerance(raw_tolerance: float) -> float:
    """Validate that timestamp tolerance is a finite non-negative number."""
    if isinstance(raw_tolerance, bool) or not isinstance(raw_tolerance, (int, float)):
        raise ValueError(
            f"tolerance must be a finite non-negative number, got {raw_tolerance!r}."
        )
    value = float(raw_tolerance)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            f"tolerance must be a finite non-negative number, got {raw_tolerance!r}."
        )
    return value


def _parse_tolerance_arg(raw_value: str) -> float:
    """Argparse type validator for ``--tolerance``."""
    try:
        parsed = float(raw_value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Tolerance must be a number, got {raw_value!r}."
        ) from exc
    try:
        return _validate_tolerance(parsed)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parse_timestamp(raw_value: str, label: str, line_number: int) -> float:
    """Parse and validate a finite non-negative timestamp string."""
    cleaned = raw_value.strip()
    if not cleaned:
        raise ValueError(
            f"Empty first_seen_seconds value at line {line_number} in {label} CSV."
        )
    try:
        timestamp = float(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Invalid first_seen_seconds {raw_value!r} at line {line_number} "
            f"in {label} CSV."
        ) from exc
    if not math.isfinite(timestamp) or timestamp < 0.0:
        raise ValueError(
            f"Invalid first_seen_seconds {raw_value!r} at line {line_number} "
            f"in {label} CSV: must be finite and non-negative."
        )
    return timestamp


def load_vehicle_csv(
    csv_path: str | Path,
    *,
    required_columns: Sequence[str],
    label: str,
) -> list[VehicleEntry]:
    """Load and strictly validate a predictions or ground-truth CSV file."""
    path = Path(csv_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"{label} CSV file not found: {path}")
    if not path.is_file():
        raise ValueError(f"{label} CSV path is not a file: {path}")

    try:
        with path.open(mode="r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            raw_rows = list(reader)
    except (csv.Error, UnicodeDecodeError, OSError) as exc:
        raise ValueError(f"Failed to read {label} CSV '{path}': {exc}") from exc

    if not raw_rows:
        raise ValueError(f"{label} CSV is empty: {path}")

    header = [column.strip() for column in raw_rows[0]]
    if len(set(header)) != len(header):
        raise ValueError(f"{label} CSV contains duplicate header columns: {header}")

    missing_columns = [col for col in required_columns if col not in header]
    if missing_columns:
        raise ValueError(
            f"{label} CSV is missing required column(s): {', '.join(missing_columns)}."
        )

    class_index = header.index("vehicle_class")
    timestamp_index = header.index("first_seen_seconds")
    expected_width = len(header)

    entries: list[VehicleEntry] = []
    for line_number, row in enumerate(raw_rows[1:], start=2):
        if len(row) != expected_width:
            raise ValueError(
                f"Malformed row at line {line_number} in {label} CSV: "
                f"expected {expected_width} columns, got {len(row)}."
            )

        vehicle_class = row[class_index].strip().lower()
        if vehicle_class not in VEHICLE_CLASSES:
            raise ValueError(
                f"Invalid vehicle_class {row[class_index]!r} at line {line_number} "
                f"in {label} CSV. Expected one of: {', '.join(VEHICLE_CLASSES)}."
            )

        timestamp = _parse_timestamp(row[timestamp_index], label, line_number)
        entries.append(
            VehicleEntry(
                vehicle_class=vehicle_class,
                first_seen_seconds=timestamp,
            )
        )

    return entries


def _compute_metrics(label: str, tp: int, fp: int, fn: int) -> ClassMetrics:
    """Compute precision, recall, and F1 using ``0.0`` for zero denominators."""
    precision_denom = tp + fp
    recall_denom = tp + fn
    precision = tp / precision_denom if precision_denom > 0 else 0.0
    recall = tp / recall_denom if recall_denom > 0 else 0.0
    f1_denom = precision + recall
    f1 = (2.0 * precision * recall) / f1_denom if f1_denom > 0 else 0.0
    return ClassMetrics(
        label=label,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def _match_class_timestamps_optimal(
    predicted_timestamps: Sequence[float],
    ground_truth_timestamps: Sequence[float],
    tolerance_seconds: float,
) -> tuple[int, float]:
    """Solve optimal 1D one-to-one timestamp matching via dynamic programming.

    Because both timestamp sequences are sorted in non-decreasing order and the
    absolute-difference cost is convex, there always exists a globally optimal
    non-crossing matching. Dynamic programming therefore finds the exact optimum:
      1. Maximize the number of valid pairs with ``|pred - gt| <= tolerance``.
      2. Among maximum-cardinality solutions, minimize total ``|pred - gt|``.

    Returns ``(match_count, min_total_abs_diff)``.
    """
    tolerance = _validate_tolerance(tolerance_seconds)
    if not predicted_timestamps or not ground_truth_timestamps:
        return (0, 0.0)

    pred_sorted = sorted(float(t) for t in predicted_timestamps)
    gt_sorted = sorted(float(t) for t in ground_truth_timestamps)

    num_gt = len(gt_sorted)
    # Each DP state stores (match_count, -total_abs_diff) so Python tuple
    # ordering maximizes matches first and minimizes total_abs_diff second.
    prev_row: list[tuple[int, float]] = [(0, 0.0)] * (num_gt + 1)

    for pred_time in pred_sorted:
        curr_row: list[tuple[int, float]] = [(0, 0.0)] * (num_gt + 1)
        for j, gt_time in enumerate(gt_sorted, start=1):
            # Start with the better skip option deterministically.
            best = prev_row[j] if prev_row[j] >= curr_row[j - 1] else curr_row[j - 1]

            diff = abs(pred_time - gt_time)
            if diff <= tolerance:
                prev_matches, prev_neg_cost = prev_row[j - 1]
                candidate = (prev_matches + 1, prev_neg_cost - diff)
                if candidate > best:
                    best = candidate

            curr_row[j] = best
        prev_row = curr_row

    matches, neg_cost = prev_row[num_gt]
    return (matches, -neg_cost if matches > 0 else 0.0)


def match_class_timestamps(
    predicted_timestamps: Sequence[float],
    ground_truth_timestamps: Sequence[float],
    tolerance_seconds: float,
) -> int:
    """Return the maximum number of valid one-to-one timestamp matches.

    Matches predictions and ground-truth timestamps within ``tolerance_seconds``
    using deterministic dynamic programming that maximizes match cardinality
    and minimizes total absolute timestamp difference among optimal solutions.
    """
    matches, _ = _match_class_timestamps_optimal(
        predicted_timestamps,
        ground_truth_timestamps,
        tolerance_seconds,
    )
    return matches


def evaluate_entries(
    predictions: Sequence[VehicleEntry],
    ground_truth: Sequence[VehicleEntry],
    tolerance_seconds: float = DEFAULT_TIME_TOLERANCE_SECONDS,
) -> EvaluationReport:
    """Compute per-class and micro-averaged unique-vehicle counting metrics."""
    tolerance = _validate_tolerance(tolerance_seconds)

    pred_by_class: dict[str, list[float]] = {cls: [] for cls in VEHICLE_CLASSES}
    gt_by_class: dict[str, list[float]] = {cls: [] for cls in VEHICLE_CLASSES}

    for entry in predictions:
        pred_by_class[entry.vehicle_class].append(entry.first_seen_seconds)
    for entry in ground_truth:
        gt_by_class[entry.vehicle_class].append(entry.first_seen_seconds)

    per_class: dict[str, ClassMetrics] = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for cls in VEHICLE_CLASSES:
        pred_times = pred_by_class[cls]
        gt_times = gt_by_class[cls]
        tp = match_class_timestamps(pred_times, gt_times, tolerance)
        fp = len(pred_times) - tp
        fn = len(gt_times) - tp
        per_class[cls] = _compute_metrics(cls, tp, fp, fn)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    overall = _compute_metrics("overall (micro)", total_tp, total_fp, total_fn)

    return EvaluationReport(
        tolerance_seconds=tolerance,
        total_predicted=len(predictions),
        total_ground_truth=len(ground_truth),
        total_matched=total_tp,
        per_class=per_class,
        overall=overall,
    )


def evaluate_files(
    predictions_path: str | Path,
    ground_truth_path: str | Path,
    tolerance_seconds: float = DEFAULT_TIME_TOLERANCE_SECONDS,
) -> EvaluationReport:
    """Load both CSV files strictly and compute the evaluation report."""
    tolerance = _validate_tolerance(tolerance_seconds)
    predictions = load_vehicle_csv(
        predictions_path,
        required_columns=PREDICTION_REQUIRED_COLUMNS,
        label="predictions",
    )
    ground_truth = load_vehicle_csv(
        ground_truth_path,
        required_columns=GROUND_TRUTH_REQUIRED_COLUMNS,
        label="ground-truth",
    )
    return evaluate_entries(predictions, ground_truth, tolerance_seconds=tolerance)


def format_report(report: EvaluationReport) -> str:
    """Format an ``EvaluationReport`` as a readable terminal table."""
    lines = [
        "Evaluation Summary (unique-vehicle counting; excludes OCR accuracy)",
        f"Timestamp tolerance: {report.tolerance_seconds:.3f}s",
        f"Total predicted vehicles: {report.total_predicted}",
        f"Total ground-truth vehicles: {report.total_ground_truth}",
        f"Total matched vehicles: {report.total_matched}",
        "",
        f"{'Class':<16} {'TP':>4} {'FP':>4} {'FN':>4} {'Precision':>10} {'Recall':>8} {'F1':>8}",
        "-" * 60,
    ]
    for cls in VEHICLE_CLASSES:
        m = report.per_class[cls]
        lines.append(
            f"{m.label:<16} {m.tp:>4} {m.fp:>4} {m.fn:>4} "
            f"{m.precision:>10.4f} {m.recall:>8.4f} {m.f1:>8.4f}"
        )
    overall = report.overall
    lines.append("-" * 60)
    lines.append(
        f"{overall.label:<16} {overall.tp:>4} {overall.fp:>4} {overall.fn:>4} "
        f"{overall.precision:>10.4f} {overall.recall:>8.4f} {overall.f1:>8.4f}"
    )
    lines.append("")
    lines.append("Note: Zero-denominator precision, recall, and F1 are reported as 0.0000.")
    lines.append("Note: Results are meaningful only when ground truth is manually verified.")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``evaluate.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate predicted unique-vehicle counts against manually "
            "annotated ground truth."
        )
    )
    parser.add_argument(
        "--predictions",
        required=True,
        help="Path to pipeline output CSV (vehicle_class,plate_text,first_seen_seconds).",
    )
    parser.add_argument(
        "--ground-truth",
        required=True,
        help="Path to ground-truth CSV (vehicle_class,first_seen_seconds).",
    )
    parser.add_argument(
        "--tolerance",
        type=_parse_tolerance_arg,
        default=DEFAULT_TIME_TOLERANCE_SECONDS,
        help=(
            "Maximum allowed absolute timestamp difference in seconds "
            f"for a match (non-negative finite float, default: {DEFAULT_TIME_TOLERANCE_SECONDS})."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 on success and 1 on input/evaluation errors."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        report = evaluate_files(
            predictions_path=args.predictions,
            ground_truth_path=args.ground_truth,
            tolerance_seconds=args.tolerance,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
