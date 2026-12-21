"""Multi-object vehicle tracking backed by Supervision ByteTrack.

This module consumes precomputed ``Detection`` objects from
``src.detection.vehicle_detector`` and associates them across consecutive
frames using ``supervision.ByteTrack``. It never runs object detection or YOLO
inference on input frames.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.detection.vehicle_detector import (
    Detection,
    _to_numpy,
    _validate_frame,
)

DETECTION_INDEX_KEY = "detection_index"
TrackerFactory = Callable[[], Any]


def _validate_timestamp(timestamp_seconds: float | None) -> float | None:
    """Validate an optional frame timestamp in seconds."""
    if timestamp_seconds is None:
        return None
    if isinstance(timestamp_seconds, (bool, np.bool_, str, bytes, bytearray)):
        raise ValueError(
            "timestamp_seconds must be a finite non-negative number, "
            f"got {timestamp_seconds!r}."
        )
    try:
        value = float(timestamp_seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "timestamp_seconds must be a finite non-negative number, "
            f"got {timestamp_seconds!r}."
        ) from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            "timestamp_seconds must be a finite non-negative number, "
            f"got {value!r}."
        )
    return value


def _validate_detections(detections: Sequence[Detection]) -> tuple[Detection, ...]:
    """Validate caller-supplied detections without mutating the input sequence."""
    if isinstance(detections, (str, bytes, bytearray)) or not isinstance(
        detections, Sequence
    ):
        raise TypeError(
            "detections must be a sequence of Detection objects, "
            f"got {type(detections).__name__}."
        )
    validated: list[Detection] = []
    for index, item in enumerate(detections):
        if not isinstance(item, Detection):
            raise TypeError(
                f"detections[{index}] must be a Detection instance, "
                f"got {type(item).__name__}."
            )
        validated.append(item)
    return tuple(validated)


def _validate_unit_float(name: str, value: float) -> float:
    """Validate a finite float parameter in [0.0, 1.0]."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError(
            f"{name} must be a finite number in [0.0, 1.0], got {value!r}."
        )
    return float(value)


def _validate_positive_int(name: str, value: int) -> int:
    """Validate a strictly positive integer parameter."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


@dataclass(frozen=True)
class TrackedVehicle:
    """Immutable representation of a tracked vehicle observed in one frame."""

    track_id: int
    vehicle_class: str
    class_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    timestamp_seconds: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.track_id, (bool, np.bool_)) or not isinstance(
            self.track_id, (int, np.integer)
        ):
            raise ValueError(
                f"track_id must be a non-negative integer, got {self.track_id!r}."
            )
        track_id = int(self.track_id)
        if track_id < 0:
            raise ValueError(
                f"track_id must be a non-negative integer, got {track_id!r}."
            )
        object.__setattr__(self, "track_id", track_id)

        # Reuse Detection validation for class, bbox, and confidence constraints.
        validated = Detection(
            bbox=self.bbox,
            confidence=self.confidence,
            class_id=self.class_id,
            class_name=self.vehicle_class,
        )
        object.__setattr__(self, "bbox", validated.bbox)
        object.__setattr__(self, "confidence", validated.confidence)
        object.__setattr__(self, "class_id", validated.class_id)
        object.__setattr__(self, "vehicle_class", validated.class_name)

        object.__setattr__(
            self,
            "timestamp_seconds",
            _validate_timestamp(self.timestamp_seconds),
        )


def _parse_track_id(raw_value: Any) -> int | None:
    """Parse a tracker ID from backend output, or return None if missing/invalid."""
    if raw_value is None or isinstance(
        raw_value, (bool, np.bool_, str, bytes, bytearray)
    ):
        return None
    try:
        numeric = float(raw_value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or not numeric.is_integer():
        return None
    track_id = int(numeric)
    if track_id < 0:
        return None
    return track_id


def _parse_detection_index(raw_value: Any, num_detections: int) -> int:
    """Parse and bounds-check an original detection index carried in tracker data."""
    if raw_value is None or isinstance(
        raw_value, (bool, np.bool_, str, bytes, bytearray)
    ):
        raise ValueError(f"Invalid detection_index {raw_value!r} in tracker output.")
    try:
        numeric = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid detection_index {raw_value!r} in tracker output."
        ) from exc
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise ValueError(f"Invalid detection_index {raw_value!r} in tracker output.")
    det_index = int(numeric)
    if not 0 <= det_index < num_detections:
        raise ValueError(
            f"detection_index {det_index} is out of range for {num_detections} detections."
        )
    return det_index


def _to_supervision_detections(detections: Sequence[Detection]) -> Any:
    """Convert ``Detection`` objects into a ``supervision.Detections`` payload.

    Supervision is imported lazily so importing ``src.tracking`` remains light.
    """
    import supervision as sv

    if not detections:
        return sv.Detections.empty()

    xyxy = np.array([det.bbox for det in detections], dtype=np.float32)
    confidence = np.array([det.confidence for det in detections], dtype=np.float32)
    class_id = np.array([det.class_id for det in detections], dtype=np.int64)
    data = {
        DETECTION_INDEX_KEY: np.arange(len(detections), dtype=np.int64),
    }

    return sv.Detections(
        xyxy=xyxy,
        confidence=confidence,
        class_id=class_id,
        data=data,
    )


def _verify_detection_consistency(
    det_index: int,
    source: Detection,
    raw_box: Any,
    raw_confidence: Any,
    raw_class_id: Any,
) -> None:
    """Verify tracker output metadata matches the indexed original Detection."""
    try:
        box_values = np.asarray(raw_box, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Tracker output bbox for detection_index {det_index} is unreadable."
        ) from exc
    if box_values.size != 4 or not np.all(np.isfinite(box_values)):
        raise ValueError(
            f"Tracker output bbox for detection_index {det_index} is invalid: {raw_box!r}."
        )
    if not np.allclose(box_values, source.bbox, rtol=1e-5, atol=1e-4):
        raise ValueError(
            f"Tracker output bbox {tuple(float(v) for v in box_values)!r} does not "
            f"match detection[{det_index}].bbox {source.bbox!r}."
        )

    if raw_confidence is None or isinstance(
        raw_confidence, (bool, np.bool_, str, bytes, bytearray)
    ):
        raise ValueError(
            f"Tracker output confidence for detection_index {det_index} is invalid: "
            f"{raw_confidence!r}."
        )
    try:
        out_confidence = float(raw_confidence)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Tracker output confidence for detection_index {det_index} is invalid: "
            f"{raw_confidence!r}."
        ) from exc
    if not math.isfinite(out_confidence) or not math.isclose(
        out_confidence, source.confidence, rel_tol=1e-5, abs_tol=1e-5
    ):
        raise ValueError(
            f"Tracker output confidence {out_confidence!r} does not match "
            f"detection[{det_index}].confidence {source.confidence!r}."
        )

    if raw_class_id is None or isinstance(
        raw_class_id, (bool, np.bool_, str, bytes, bytearray)
    ):
        raise ValueError(
            f"Tracker output class_id for detection_index {det_index} is invalid: "
            f"{raw_class_id!r}."
        )
    try:
        out_class_num = float(raw_class_id)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Tracker output class_id for detection_index {det_index} is invalid: "
            f"{raw_class_id!r}."
        ) from exc
    if (
        not math.isfinite(out_class_num)
        or not out_class_num.is_integer()
        or int(out_class_num) != source.class_id
    ):
        raise ValueError(
            f"Tracker output class_id {raw_class_id!r} does not match "
            f"detection[{det_index}].class_id {source.class_id!r}."
        )


def _parse_tracker_output(
    tracked_detections: Any,
    original_detections: Sequence[Detection],
    timestamp_seconds: float | None,
) -> list[TrackedVehicle]:
    """Map ByteTrack output IDs back to validated ``TrackedVehicle`` objects."""
    if tracked_detections is None:
        raise ValueError("Tracker returned None instead of a detections object.")

    if not hasattr(tracked_detections, "xyxy") or not hasattr(
        tracked_detections, "tracker_id"
    ):
        raise ValueError(
            "Tracker output must expose 'xyxy' and 'tracker_id' attributes."
        )

    raw_xyxy = tracked_detections.xyxy
    raw_ids = tracked_detections.tracker_id
    raw_conf = getattr(tracked_detections, "confidence", None)
    raw_cls = getattr(tracked_detections, "class_id", None)
    raw_data = getattr(tracked_detections, "data", None)

    try:
        xyxy_array = _to_numpy(raw_xyxy)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Tracker output 'xyxy' is unreadable: {exc}") from exc

    if xyxy_array.ndim != 2 or xyxy_array.shape[1] != 4:
        raise ValueError(
            f"Tracker output 'xyxy' must have shape (N, 4), got {xyxy_array.shape!r}."
        )

    num_boxes = int(xyxy_array.shape[0])

    # Without tracker IDs we must never invent or guess vehicle identities.
    if raw_ids is None:
        return []

    try:
        id_array = _to_numpy(raw_ids).reshape(-1)
        conf_array = (
            _to_numpy(raw_conf).reshape(-1) if raw_conf is not None else None
        )
        cls_array = _to_numpy(raw_cls).reshape(-1) if raw_cls is not None else None
        det_index_raw = (
            raw_data.get(DETECTION_INDEX_KEY) if isinstance(raw_data, dict) else None
        )
        det_index_array = (
            _to_numpy(det_index_raw).reshape(-1)
            if det_index_raw is not None
            else None
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Tracker output arrays are unreadable: {exc}") from exc

    lengths: dict[str, int] = {"boxes": num_boxes, "tracker_id": int(id_array.shape[0])}
    if conf_array is not None:
        lengths["confidence"] = int(conf_array.shape[0])
    if cls_array is not None:
        lengths["class_id"] = int(cls_array.shape[0])
    if det_index_array is not None:
        lengths[DETECTION_INDEX_KEY] = int(det_index_array.shape[0])

    if len(set(lengths.values())) != 1:
        summary = ", ".join(f"{name}={count}" for name, count in lengths.items())
        raise ValueError(f"Inconsistent tracker output lengths: {summary}.")

    if num_boxes == 0:
        return []

    if not original_detections:
        raise ValueError(
            f"Tracker returned {num_boxes} tracks for an empty detection list."
        )

    if det_index_array is None:
        raise ValueError(
            f"Tracker output is missing required '{DETECTION_INDEX_KEY}' metadata "
            "for safe track-to-detection mapping."
        )

    if conf_array is None or cls_array is None:
        raise ValueError(
            "Tracker output is missing required 'confidence' or 'class_id' arrays "
            "for consistency verification."
        )

    seen_indices: set[int] = set()
    tracked: list[TrackedVehicle] = []
    for index in range(num_boxes):
        det_index = _parse_detection_index(
            det_index_array[index], len(original_detections)
        )
        if det_index in seen_indices:
            raise ValueError(
                f"Duplicate {DETECTION_INDEX_KEY} {det_index} in tracker output."
            )
        seen_indices.add(det_index)

        source = original_detections[det_index]
        _verify_detection_consistency(
            det_index=det_index,
            source=source,
            raw_box=xyxy_array[index],
            raw_confidence=conf_array[index],
            raw_class_id=cls_array[index],
        )

        track_id = _parse_track_id(id_array[index])
        if track_id is None:
            continue

        tracked.append(
            TrackedVehicle(
                track_id=track_id,
                vehicle_class=source.class_name,
                class_id=source.class_id,
                bbox=source.bbox,
                confidence=source.confidence,
                timestamp_seconds=timestamp_seconds,
            )
        )

    return tracked


class VehicleTracker:
    """Associates precomputed vehicle detections across frames via ByteTrack."""

    def __init__(
        self,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
        minimum_matching_threshold: float = 0.8,
        frame_rate: int = 30,
        minimum_consecutive_frames: int = 1,
        tracker: Any | None = None,
        tracker_factory: TrackerFactory | None = None,
    ) -> None:
        """Initialize tracker parameters without importing Supervision eagerly.

        Args:
            track_activation_threshold: Minimum detection confidence to start a
                new track (in ``[0.0, 1.0]``).
            lost_track_buffer: Number of frames to keep lost tracks alive.
            minimum_matching_threshold: Matching threshold for association
                (in ``[0.0, 1.0]``).
            frame_rate: Expected input frame rate used by ByteTrack buffer logic.
            minimum_consecutive_frames: Consecutive frames required before
                confirming a track.
            tracker: Optional pre-built tracker exposing
                ``update_with_detections(sv_detections)``.
            tracker_factory: Optional lazy callable returning a tracker instance.
        """
        self.track_activation_threshold = _validate_unit_float(
            "track_activation_threshold", track_activation_threshold
        )
        self.lost_track_buffer = _validate_positive_int(
            "lost_track_buffer", lost_track_buffer
        )
        self.minimum_matching_threshold = _validate_unit_float(
            "minimum_matching_threshold", minimum_matching_threshold
        )
        self.frame_rate = _validate_positive_int("frame_rate", frame_rate)
        self.minimum_consecutive_frames = _validate_positive_int(
            "minimum_consecutive_frames", minimum_consecutive_frames
        )

        self._tracker: Any | None = tracker
        self._tracker_factory: TrackerFactory = (
            tracker_factory
            if tracker_factory is not None
            else self._default_tracker_factory
        )

    def _default_tracker_factory(self) -> Any:
        """Lazily import Supervision and instantiate ByteTrack."""
        import supervision as sv

        return sv.ByteTrack(
            track_activation_threshold=self.track_activation_threshold,
            lost_track_buffer=self.lost_track_buffer,
            minimum_matching_threshold=self.minimum_matching_threshold,
            frame_rate=self.frame_rate,
            minimum_consecutive_frames=self.minimum_consecutive_frames,
        )

    @property
    def is_loaded(self) -> bool:
        """Return whether the underlying ByteTrack instance is initialized."""
        return self._tracker is not None

    def load_tracker(self) -> Any:
        """Initialize and cache the ByteTrack instance if not already loaded.

        Raises:
            RuntimeError: If tracker initialization fails.
        """
        if self._tracker is None:
            try:
                self._tracker = self._tracker_factory()
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to initialize ByteTrack tracker: {exc}"
                ) from exc
        return self._tracker

    def update(
        self,
        frame: np.ndarray,
        detections: Sequence[Detection],
        timestamp_seconds: float | None = None,
    ) -> list[TrackedVehicle]:
        """Update track associations using precomputed detections for one frame.

        Empty detection lists are still forwarded as ``sv.Detections.empty()``
        so ByteTrack advances its lost-track buffer lifecycle accurately.
        Neither ``frame`` nor ``detections`` is modified in place.

        Args:
            frame: Non-empty NumPy array with shape ``(height, width, 3)``.
            detections: Sequence of validated ``Detection`` objects for the frame.
            timestamp_seconds: Optional non-negative frame timestamp in seconds.

        Returns:
            List of validated ``TrackedVehicle`` objects with assigned track IDs.

        Raises:
            TypeError: If ``frame`` is not a NumPy array or ``detections`` is not
                a sequence of ``Detection`` instances.
            ValueError: If ``frame``, ``timestamp_seconds``, or tracker outputs
                are invalid or inconsistent.
            RuntimeError: If tracker initialization or update fails.
        """
        _validate_frame(frame)
        validated_detections = _validate_detections(detections)
        validated_timestamp = _validate_timestamp(timestamp_seconds)

        tracker = self.load_tracker()
        sv_detections = _to_supervision_detections(validated_detections)

        try:
            tracked_detections = tracker.update_with_detections(sv_detections)
        except Exception as exc:
            raise RuntimeError(f"Vehicle tracking update failed: {exc}") from exc

        return _parse_tracker_output(
            tracked_detections, validated_detections, validated_timestamp
        )
