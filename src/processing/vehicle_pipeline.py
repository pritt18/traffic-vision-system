"""End-to-end vehicle processing pipeline combining detection, tracking, and OCR.

Architecture:
    For each sampled frame from ``iter_video_frames`` (or an injected reader):
      1. Detect vehicles via ``vehicle_detector.detect(frame)``.
      2. Associate detections across frames via ``vehicle_tracker.update(...)``.
      3. Maintain one internal state record per unique ``track_id`` (recording
         initial ``vehicle_class`` and earliest ``first_seen_seconds``).
      4. When both ``plate_detector`` and ``plate_ocr`` are configured and at
         least one vehicle is tracked in the frame, detect license plates on
         the frame, spatially match each plate to at most one tracked vehicle,
         crop the plate region safely, and run OCR.
      5. Replace a vehicle's accepted plate text only when a new non-empty OCR
         result has strictly higher confidence (or when none was previously
         stored with a confidence score).

Spatial plate-to-vehicle matching strategy:
    A plate box is eligible to match a tracked vehicle box only when:
      - At least ``min_containment`` (default ``0.7``) of the plate area lies
        inside the vehicle box, AND
      - The plate box center lies inside the vehicle box.
    If zero vehicles qualify, the plate is left unmatched. If multiple vehicles
    qualify and the containment lead of the top candidate over the runner-up is
    less than ``ambiguity_margin`` (default ``0.15``), the match is rejected as
    ambiguous so no plate is assigned to the wrong vehicle.

This module does not write CSV files and never loads ML models at import time.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.config import VALID_VEHICLE_CLASSES
from src.recognition.plate_ocr import PlateOCRResult

logger = logging.getLogger(__name__)

FrameReader = Callable[[str | Path, float], Iterable[Any]]


def _validate_non_negative_timestamp(value: Any) -> float:
    """Validate a finite non-negative timestamp in seconds."""
    if isinstance(value, (bool, np.bool_, str, bytes, bytearray)):
        raise ValueError(
            f"timestamp_seconds must be a finite non-negative number, got {value!r}."
        )
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"timestamp_seconds must be a finite non-negative number, got {value!r}."
        ) from exc
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(
            f"timestamp_seconds must be a finite non-negative number, got {numeric!r}."
        )
    return numeric


def _validate_bbox_coords(bbox: Any) -> tuple[float, float, float, float]:
    """Validate a 4-element finite (x1, y1, x2, y2) bounding box."""
    if isinstance(bbox, (str, bytes, bytearray)) or not isinstance(bbox, Sequence):
        raise ValueError(
            f"bbox must be a 4-element sequence of finite numbers, got {bbox!r}."
        )
    if len(bbox) != 4:
        raise ValueError(f"bbox must contain 4 coordinates, got {bbox!r}.")
    coords: list[float] = []
    for coord in bbox:
        if isinstance(coord, (bool, np.bool_, str, bytes, bytearray)):
            raise ValueError(f"bbox coordinates must be numeric, got {bbox!r}.")
        try:
            numeric = float(coord)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"bbox coordinates must be numeric, got {bbox!r}.") from exc
        if not math.isfinite(numeric):
            raise ValueError(f"bbox coordinates must be finite, got {bbox!r}.")
        coords.append(numeric)
    x1, y1, x2, y2 = coords
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"bbox must satisfy x2 > x1 and y2 > y1, got {bbox!r}.")
    return (x1, y1, x2, y2)


@dataclass(frozen=True)
class VehicleRecord:
    """Final output record representing one unique tracked vehicle."""

    vehicle_class: str
    plate_text: str
    first_seen_seconds: float

    def __post_init__(self) -> None:
        if not isinstance(self.vehicle_class, str):
            raise ValueError(
                f"vehicle_class must be a string, got {type(self.vehicle_class).__name__}."
            )
        normalized_class = self.vehicle_class.strip().lower()
        if normalized_class not in VALID_VEHICLE_CLASSES:
            raise ValueError(
                f"Invalid vehicle_class {self.vehicle_class!r}. "
                f"Expected one of: {', '.join(VALID_VEHICLE_CLASSES)}."
            )
        object.__setattr__(self, "vehicle_class", normalized_class)

        if not isinstance(self.plate_text, str):
            raise ValueError(
                f"plate_text must be a string, got {type(self.plate_text).__name__}."
            )

        object.__setattr__(
            self,
            "first_seen_seconds",
            _validate_non_negative_timestamp(self.first_seen_seconds),
        )


@dataclass
class _TrackedVehicleState:
    """Internal per-track state maintained during pipeline execution."""

    track_id: int
    vehicle_class: str
    first_seen_seconds: float
    plate_text: str = ""
    plate_confidence: float | None = None

    def to_record(self) -> VehicleRecord:
        return VehicleRecord(
            vehicle_class=self.vehicle_class,
            plate_text=self.plate_text,
            first_seen_seconds=self.first_seen_seconds,
        )


def _intersection_area(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Return the axis-aligned overlap area between two XYXY boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def crop_region(
    frame: np.ndarray,
    bbox: Sequence[float],
) -> np.ndarray | None:
    """Safely crop ``bbox`` from ``frame``, returning a copy or ``None``.

    Coordinates are clamped to image bounds using floor/ceil so edge pixels of
    tight plate boxes are preserved. Returns ``None`` if the clamped region has
    zero width or height. Never modifies ``frame``.
    """
    if not isinstance(frame, np.ndarray):
        raise TypeError(f"frame must be a numpy.ndarray, got {type(frame).__name__}.")
    if frame.size == 0 or frame.ndim not in (2, 3):
        raise ValueError(
            f"frame must be a non-empty 2D or 3D NumPy array, got shape {frame.shape!r}."
        )
    if frame.ndim == 3 and frame.shape[2] != 3:
        raise ValueError(
            f"3D frame must have 3 channels, got shape {frame.shape!r}."
        )

    x1, y1, x2, y2 = _validate_bbox_coords(bbox)
    height, width = frame.shape[:2]

    cx1 = max(0, min(width, math.floor(x1)))
    cy1 = max(0, min(height, math.floor(y1)))
    cx2 = max(0, min(width, math.ceil(x2)))
    cy2 = max(0, min(height, math.ceil(y2)))

    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return frame[cy1:cy2, cx1:cx2].copy()


def match_plate_to_vehicle(
    plate_bbox: Sequence[float],
    tracked_vehicles: Sequence[Any],
    *,
    min_containment: float = 0.7,
    ambiguity_margin: float = 0.15,
) -> Any | None:
    """Deterministically match a plate bbox to at most one tracked vehicle.

    Returns the matched tracked vehicle, or ``None`` if no vehicle sufficiently
    contains the plate or if the top two candidates are too close to distinguish
    reliably.
    """
    min_containment = _validate_float_range(
        "min_containment",
        min_containment,
        min_value=0.0,
        max_value=1.0,
        min_inclusive=False,
    )
    ambiguity_margin = _validate_float_range(
        "ambiguity_margin",
        ambiguity_margin,
        min_value=0.0,
        max_value=1.0,
        min_inclusive=True,
    )
    if not tracked_vehicles:
        return None

    px1, py1, px2, py2 = _validate_bbox_coords(plate_bbox)
    plate_area = (px2 - px1) * (py2 - py1)
    plate_cx = (px1 + px2) / 2.0
    plate_cy = (py1 + py2) / 2.0

    candidates: list[tuple[float, float, int, Any]] = []
    for vehicle in tracked_vehicles:
        vx1, vy1, vx2, vy2 = _validate_bbox_coords(vehicle.bbox)
        center_inside = (vx1 <= plate_cx <= vx2) and (vy1 <= plate_cy <= vy2)
        if not center_inside:
            continue

        containment = _intersection_area((px1, py1, px2, py2), (vx1, vy1, vx2, vy2)) / plate_area
        if containment < min_containment:
            continue

        vehicle_area = (vx2 - vx1) * (vy2 - vy1)
        candidates.append((containment, vehicle_area, int(vehicle.track_id), vehicle))

    if not candidates:
        return None

    # Prefer highest containment, then smallest enclosing vehicle, then lowest track_id.
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    if len(candidates) >= 2:
        lead = candidates[0][0] - candidates[1][0]
        if lead < ambiguity_margin:
            return None

    return candidates[0][3]


def _should_replace_plate(
    state: _TrackedVehicleState,
    ocr_result: PlateOCRResult,
) -> bool:
    """Return True if ``ocr_result`` improves upon the vehicle's current plate."""
    if not ocr_result.text:
        return False
    if not state.plate_text:
        return True
    if ocr_result.confidence is None:
        return False
    if state.plate_confidence is None:
        return True
    return ocr_result.confidence > state.plate_confidence


def _default_frame_reader(video_path: str | Path, sample_interval_seconds: float) -> Iterable[Any]:
    """Lazily import ``iter_video_frames`` so pipeline import stays lightweight."""
    from src.video.reader import iter_video_frames

    return iter_video_frames(video_path, sample_interval_seconds=sample_interval_seconds)


def _validate_component_method(component: Any, name: str, method_name: str) -> None:
    """Verify an injected pipeline dependency exposes the required callable."""
    if component is None or not callable(getattr(component, method_name, None)):
        raise ValueError(
            f"{name} must provide a callable '{method_name}' method."
        )


def _validate_float_range(
    name: str,
    value: Any,
    *,
    min_value: float,
    max_value: float,
    min_inclusive: bool = True,
) -> float:
    """Validate a finite numeric parameter within the specified bounds."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    numeric = float(value)
    lower_ok = numeric >= min_value if min_inclusive else numeric > min_value
    if not (lower_ok and numeric <= max_value):
        bracket = "[" if min_inclusive else "("
        raise ValueError(
            f"{name} must be in {bracket}{min_value}, {max_value}], got {numeric!r}."
        )
    return numeric


class VehicleProcessingPipeline:
    """Orchestrates video reading, vehicle detection/tracking, plate detection, and OCR."""

    def __init__(
        self,
        vehicle_detector: Any,
        vehicle_tracker: Any,
        plate_detector: Any | None = None,
        plate_ocr: Any | None = None,
        frame_reader: FrameReader | None = None,
        sample_interval_seconds: float = 1.0,
        min_plate_containment: float = 0.7,
        ambiguity_margin: float = 0.15,
    ) -> None:
        """Initialize the pipeline with injected component instances.

        Args:
            vehicle_detector: Component providing ``detect(frame) -> list[Detection]``.
            vehicle_tracker: Component providing ``update(frame, detections, timestamp_seconds=...)``.
            plate_detector: Optional component providing ``detect(frame) -> list[LicensePlateDetection]``.
            plate_ocr: Optional component providing ``read_plate(image) -> PlateOCRResult``.
            frame_reader: Optional callable ``(video_path, sample_interval_seconds) -> Iterable[VideoFrame]``.
            sample_interval_seconds: Positive frame sampling interval in seconds.
            min_plate_containment: Minimum fraction of plate bbox inside a vehicle bbox.
            ambiguity_margin: Minimum containment gap required over a second overlapping vehicle.
        """
        _validate_component_method(vehicle_detector, "vehicle_detector", "detect")
        _validate_component_method(vehicle_tracker, "vehicle_tracker", "update")
        if plate_detector is not None:
            _validate_component_method(plate_detector, "plate_detector", "detect")
        if plate_ocr is not None:
            _validate_component_method(plate_ocr, "plate_ocr", "read_plate")
        if frame_reader is not None and not callable(frame_reader):
            raise ValueError("frame_reader must be callable.")

        if (
            isinstance(sample_interval_seconds, (bool, np.bool_))
            or not isinstance(sample_interval_seconds, (int, float, np.integer, np.floating))
            or not math.isfinite(float(sample_interval_seconds))
            or float(sample_interval_seconds) <= 0.0
        ):
            raise ValueError(
                "sample_interval_seconds must be a positive finite number, "
                f"got {sample_interval_seconds!r}."
            )

        self.vehicle_detector = vehicle_detector
        self.vehicle_tracker = vehicle_tracker
        self.plate_detector = plate_detector
        self.plate_ocr = plate_ocr
        self._frame_reader: FrameReader = (
            frame_reader if frame_reader is not None else _default_frame_reader
        )
        self.sample_interval_seconds = float(sample_interval_seconds)
        self.min_plate_containment = _validate_float_range(
            "min_plate_containment",
            min_plate_containment,
            min_value=0.0,
            max_value=1.0,
            min_inclusive=False,
        )
        self.ambiguity_margin = _validate_float_range(
            "ambiguity_margin",
            ambiguity_margin,
            min_value=0.0,
            max_value=1.0,
            min_inclusive=True,
        )

    def _process_plates(
        self,
        frame: np.ndarray,
        tracked_vehicles: Sequence[Any],
        states: dict[int, _TrackedVehicleState],
        timestamp_seconds: float,
    ) -> None:
        """Detect plates on ``frame``, match them spatially, and update OCR state."""
        if not tracked_vehicles or self.plate_detector is None or self.plate_ocr is None:
            return

        plate_detections = self.plate_detector.detect(frame)
        if not plate_detections:
            return

        for plate in plate_detections:
            matched_vehicle = match_plate_to_vehicle(
                plate.bbox,
                tracked_vehicles,
                min_containment=self.min_plate_containment,
                ambiguity_margin=self.ambiguity_margin,
            )
            if matched_vehicle is None:
                continue

            crop = crop_region(frame, plate.bbox)
            if crop is None:
                continue

            try:
                ocr_result = self.plate_ocr.read_plate(crop)
            except RuntimeError as exc:
                logger.warning(
                    "OCR failed for track %s at %.2fs: %s",
                    matched_vehicle.track_id,
                    timestamp_seconds,
                    exc,
                )
                continue

            if not isinstance(ocr_result, PlateOCRResult):
                raise ValueError(
                    "plate_ocr.read_plate() must return a PlateOCRResult, "
                    f"got {type(ocr_result).__name__}."
                )

            state = states[int(matched_vehicle.track_id)]
            if _should_replace_plate(state, ocr_result):
                state.plate_text = ocr_result.text
                state.plate_confidence = ocr_result.confidence

    def run(self, video_path: str | Path) -> list[VehicleRecord]:
        """Process a traffic video and return one ``VehicleRecord`` per unique track.

        Records are ordered deterministically by ``(first_seen_seconds, track_id)``.
        """
        if not isinstance(video_path, (str, Path)) or not str(video_path).strip():
            raise ValueError("video_path must be a non-empty string or Path.")

        states: dict[int, _TrackedVehicleState] = {}

        for video_frame in self._frame_reader(video_path, self.sample_interval_seconds):
            frame = video_frame.frame
            timestamp = _validate_non_negative_timestamp(video_frame.timestamp_seconds)

            detections = self.vehicle_detector.detect(frame)
            tracked_vehicles = self.vehicle_tracker.update(
                frame,
                detections,
                timestamp_seconds=timestamp,
            )

            for vehicle in tracked_vehicles:
                track_id = int(vehicle.track_id)
                if track_id not in states:
                    states[track_id] = _TrackedVehicleState(
                        track_id=track_id,
                        vehicle_class=vehicle.vehicle_class,
                        first_seen_seconds=timestamp,
                    )
                elif timestamp < states[track_id].first_seen_seconds:
                    states[track_id].first_seen_seconds = timestamp

            self._process_plates(frame, tracked_vehicles, states, timestamp)

        ordered_states = sorted(
            states.values(),
            key=lambda item: (item.first_seen_seconds, item.track_id),
        )
        return [state.to_record() for state in ordered_states]
