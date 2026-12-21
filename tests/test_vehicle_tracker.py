"""Unit tests for src.tracking.vehicle_tracker (Supervision ByteTrack)."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.detection import Detection
from src.tracking import (
    DETECTION_INDEX_KEY,
    TrackedVehicle,
    VehicleTracker,
)


class FakeSupervisionDetections:
    """Minimal stand-in for supervision.Detections returned by fake trackers."""

    def __init__(
        self,
        xyxy: Any,
        tracker_id: Any,
        confidence: Any = None,
        class_id: Any = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        self.xyxy = xyxy
        self.tracker_id = tracker_id
        self.confidence = confidence
        self.class_id = class_id
        self.data = {} if data is None else data


class FakeByteTrack:
    """Mock ByteTrack implementing update_with_detections()."""

    def __init__(
        self,
        outputs: list[Any] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._outputs = list(outputs) if outputs is not None else []
        self._cursor = 0
        self.error = error
        self.received: list[Any] = []

    def update_with_detections(self, detections: Any) -> Any:
        self.received.append(detections)
        if self.error is not None:
            raise self.error
        if self._cursor >= len(self._outputs):
            return FakeSupervisionDetections(
                xyxy=np.empty((0, 4), dtype=np.float32),
                tracker_id=np.empty((0,), dtype=np.int64),
                confidence=np.empty((0,), dtype=np.float32),
                class_id=np.empty((0,), dtype=np.int64),
                data={DETECTION_INDEX_KEY: np.empty((0,), dtype=np.int64)},
            )
        output = self._outputs[self._cursor]
        self._cursor += 1
        return output


def _make_frame(height: int = 48, width: int = 64, fill: int = 0) -> np.ndarray:
    return np.full((height, width, 3), fill_value=fill, dtype=np.uint8)


def _det(
    class_id: int = 2,
    class_name: str = "car",
    bbox: tuple[float, float, float, float] = (10.0, 20.0, 80.0, 70.0),
    confidence: float = 0.9123456789,
) -> Detection:
    return Detection(
        bbox=bbox,
        confidence=confidence,
        class_id=class_id,
        class_name=class_name,
    )


def test_stable_ids_and_exact_detection_mapping_across_frames() -> None:
    d_car_1 = _det(2, "car", (10.123456789, 20.0, 80.0, 70.0), 0.9123456789)
    d_truck_1 = _det(7, "truck", (150.0, 30.0, 240.0, 110.0), 0.8123456789)
    d_car_2 = _det(2, "car", (16.0, 21.0, 86.0, 71.0), 0.93)
    d_truck_2 = _det(7, "truck", (158.0, 31.0, 248.0, 111.0), 0.84)

    # Frame 2 deliberately reverses output order to verify detection_index mapping.
    out_1 = FakeSupervisionDetections(
        xyxy=np.array([d_car_1.bbox, d_truck_1.bbox], dtype=np.float32),
        confidence=np.array([d_car_1.confidence, d_truck_1.confidence], dtype=np.float32),
        class_id=np.array([2, 7], dtype=np.int64),
        tracker_id=np.array([1, 2], dtype=np.int64),
        data={DETECTION_INDEX_KEY: np.array([0, 1], dtype=np.int64)},
    )
    out_2 = FakeSupervisionDetections(
        xyxy=np.array([d_truck_2.bbox, d_car_2.bbox], dtype=np.float32),
        confidence=np.array([d_truck_2.confidence, d_car_2.confidence], dtype=np.float32),
        class_id=np.array([7, 2], dtype=np.int64),
        tracker_id=np.array([2, 1], dtype=np.int64),
        data={DETECTION_INDEX_KEY: np.array([1, 0], dtype=np.int64)},
    )
    fake_tracker = FakeByteTrack(outputs=[out_1, out_2])
    tracker = VehicleTracker(tracker=fake_tracker)

    tracks_1 = tracker.update(_make_frame(fill=1), [d_car_1, d_truck_1], timestamp_seconds=0.0)
    tracks_2 = tracker.update(_make_frame(fill=2), [d_car_2, d_truck_2], timestamp_seconds=0.5)

    assert [t.track_id for t in tracks_1] == [1, 2]
    assert [t.vehicle_class for t in tracks_1] == ["car", "truck"]
    assert tracks_1[0].bbox == d_car_1.bbox
    assert tracks_1[0].confidence == d_car_1.confidence
    assert [t.timestamp_seconds for t in tracks_1] == [0.0, 0.0]

    assert [t.track_id for t in tracks_2] == [2, 1]
    assert [t.vehicle_class for t in tracks_2] == ["truck", "car"]
    assert tracks_2[0].bbox == d_truck_2.bbox
    assert tracks_2[1].bbox == d_car_2.bbox
    assert [t.timestamp_seconds for t in tracks_2] == [0.5, 0.5]
    assert all(isinstance(t, TrackedVehicle) for t in tracks_1)
    assert all(type(t.track_id) is int for t in tracks_1)

    with pytest.raises(FrozenInstanceError):
        tracks_1[0].track_id = 99  # type: ignore[misc]


def test_real_bytetrack_consumes_detections_and_keeps_ids_across_empty_frame() -> None:
    tracker = VehicleTracker(
        track_activation_threshold=0.25,
        lost_track_buffer=10,
        minimum_matching_threshold=0.8,
        frame_rate=30,
        minimum_consecutive_frames=1,
    )
    dets_frame_1 = [
        _det(2, "car", (10.0, 10.0, 60.0, 60.0), 0.90),
        _det(3, "motorcycle", (100.0, 20.0, 130.0, 70.0), 0.85),
        _det(5, "bus", (180.0, 10.0, 280.0, 90.0), 0.88),
        _det(7, "truck", (320.0, 15.0, 420.0, 95.0), 0.82),
    ]
    dets_frame_3 = [
        _det(2, "car", (14.0, 11.0, 64.0, 61.0), 0.91),
        _det(3, "motorcycle", (103.0, 21.0, 133.0, 71.0), 0.86),
        _det(5, "bus", (184.0, 11.0, 284.0, 91.0), 0.89),
        _det(7, "truck", (324.0, 16.0, 424.0, 96.0), 0.83),
    ]

    tracks_1 = tracker.update(_make_frame(fill=1), dets_frame_1, timestamp_seconds=0.0)
    tracks_empty = tracker.update(_make_frame(fill=2), [], timestamp_seconds=0.033)
    tracks_3 = tracker.update(_make_frame(fill=3), dets_frame_3, timestamp_seconds=0.066)

    assert len(tracks_1) == 4
    assert {t.vehicle_class for t in tracks_1} == {"car", "motorcycle", "bus", "truck"}
    assert len({t.track_id for t in tracks_1}) == 4
    assert tracks_empty == []
    assert {t.vehicle_class: t.track_id for t in tracks_3} == {
        t.vehicle_class: t.track_id for t in tracks_1
    }


def test_lazy_tracker_initialization_occurs_once() -> None:
    fake_tracker = FakeByteTrack()
    factory_calls: list[int] = []

    def factory() -> FakeByteTrack:
        factory_calls.append(1)
        return fake_tracker

    tracker = VehicleTracker(tracker_factory=factory)
    assert tracker.is_loaded is False
    assert factory_calls == []

    tracker.update(_make_frame(), [_det()])
    tracker.update(_make_frame(), [_det()])

    assert tracker.is_loaded is True
    assert len(factory_calls) == 1
    assert len(fake_tracker.received) == 2


def test_empty_detections_are_forwarded_to_maintain_lifecycle() -> None:
    fake_tracker = FakeByteTrack()
    tracker = VehicleTracker(tracker=fake_tracker)

    tracks = tracker.update(_make_frame(), [], timestamp_seconds=1.2)

    assert tracks == []
    assert len(fake_tracker.received) == 1
    assert len(fake_tracker.received[0]) == 0


def test_conversion_to_supervision_payload_has_xyxy_conf_cls_and_indices() -> None:
    fake_tracker = FakeByteTrack()
    tracker = VehicleTracker(tracker=fake_tracker)
    detections = [
        _det(2, "car", (1.0, 2.0, 30.0, 40.0), 0.9),
        _det(5, "bus", (50.0, 10.0, 150.0, 90.0), 0.75),
    ]

    tracker.update(_make_frame(), detections)

    payload = fake_tracker.received[0]
    assert np.allclose(payload.xyxy, [[1.0, 2.0, 30.0, 40.0], [50.0, 10.0, 150.0, 90.0]])
    assert np.allclose(payload.confidence, [0.9, 0.75])
    assert list(payload.class_id) == [2, 5]
    assert list(payload.data[DETECTION_INDEX_KEY]) == [0, 1]


def test_missing_detection_index_raises_value_error() -> None:
    out = FakeSupervisionDetections(
        xyxy=np.array([[10.0, 20.0, 80.0, 70.0]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([2], dtype=np.int64),
        tracker_id=np.array([12], dtype=np.int64),
        data={},
    )
    tracker = VehicleTracker(tracker=FakeByteTrack(outputs=[out]))

    with pytest.raises(ValueError, match="missing required 'detection_index'"):
        tracker.update(_make_frame(), [_det(2, "car", (10.0, 20.0, 80.0, 70.0), 0.9)])


def test_missing_confidence_or_class_id_raises_value_error() -> None:
    det = _det(2, "car", (10.0, 20.0, 80.0, 70.0), 0.9)
    for out in (
        FakeSupervisionDetections(
            xyxy=np.array([det.bbox], dtype=np.float32),
            confidence=None,
            class_id=np.array([2], dtype=np.int64),
            tracker_id=np.array([1], dtype=np.int64),
            data={DETECTION_INDEX_KEY: np.array([0], dtype=np.int64)},
        ),
        FakeSupervisionDetections(
            xyxy=np.array([det.bbox], dtype=np.float32),
            confidence=np.array([0.9], dtype=np.float32),
            class_id=None,
            tracker_id=np.array([1], dtype=np.int64),
            data={DETECTION_INDEX_KEY: np.array([0], dtype=np.int64)},
        ),
    ):
        tracker = VehicleTracker(tracker=FakeByteTrack(outputs=[out]))
        with pytest.raises(ValueError, match="missing required 'confidence' or 'class_id'"):
            tracker.update(_make_frame(), [det])


def test_missing_tracker_ids_never_fabricate_identities() -> None:
    out = FakeSupervisionDetections(
        xyxy=np.array([[10.0, 20.0, 50.0, 60.0]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([2], dtype=np.int64),
        tracker_id=None,
    )
    tracker = VehicleTracker(tracker=FakeByteTrack(outputs=[out]))

    assert tracker.update(_make_frame(), [_det()]) == []


def test_invalid_individual_track_ids_are_skipped() -> None:
    detections = [
        _det(2, "car", (float(i * 10), 0.0, float(i * 10 + 8), 10.0), 0.8 + i * 0.01)
        for i in range(6)
    ]
    out = FakeSupervisionDetections(
        xyxy=np.array([d.bbox for d in detections], dtype=np.float32),
        confidence=np.array([d.confidence for d in detections], dtype=np.float32),
        class_id=np.array([d.class_id for d in detections], dtype=np.int64),
        tracker_id=np.array([None, -1, math.nan, math.inf, 2.5, 9.0], dtype=object),
        data={DETECTION_INDEX_KEY: np.arange(6, dtype=np.int64)},
    )
    tracker = VehicleTracker(tracker=FakeByteTrack(outputs=[out]))

    tracks = tracker.update(_make_frame(), detections)

    assert [t.track_id for t in tracks] == [9]
    assert tracks[0].bbox == detections[5].bbox


def test_duplicate_detection_indices_raise_value_error() -> None:
    d0 = _det(2, "car", (10.0, 20.0, 80.0, 70.0), 0.9)
    d1 = _det(7, "truck", (100.0, 20.0, 200.0, 90.0), 0.8)
    out = FakeSupervisionDetections(
        xyxy=np.array([d0.bbox, d0.bbox], dtype=np.float32),
        confidence=np.array([d0.confidence, d0.confidence], dtype=np.float32),
        class_id=np.array([d0.class_id, d0.class_id], dtype=np.int64),
        tracker_id=np.array([1, 2], dtype=np.int64),
        data={DETECTION_INDEX_KEY: np.array([0, 0], dtype=np.int64)},
    )
    tracker = VehicleTracker(tracker=FakeByteTrack(outputs=[out]))

    with pytest.raises(ValueError, match="Duplicate detection_index"):
        tracker.update(_make_frame(), [d0, d1])


def test_mismatched_bbox_raises_value_error() -> None:
    det = _det(2, "car", (10.0, 20.0, 80.0, 70.0), 0.9)
    out = FakeSupervisionDetections(
        xyxy=np.array([[15.0, 20.0, 85.0, 70.0]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([2], dtype=np.int64),
        tracker_id=np.array([1], dtype=np.int64),
        data={DETECTION_INDEX_KEY: np.array([0], dtype=np.int64)},
    )
    tracker = VehicleTracker(tracker=FakeByteTrack(outputs=[out]))

    with pytest.raises(ValueError, match="bbox"):
        tracker.update(_make_frame(), [det])


def test_mismatched_confidence_raises_value_error() -> None:
    det = _det(2, "car", (10.0, 20.0, 80.0, 70.0), 0.9)
    out = FakeSupervisionDetections(
        xyxy=np.array([det.bbox], dtype=np.float32),
        confidence=np.array([0.5], dtype=np.float32),
        class_id=np.array([2], dtype=np.int64),
        tracker_id=np.array([1], dtype=np.int64),
        data={DETECTION_INDEX_KEY: np.array([0], dtype=np.int64)},
    )
    tracker = VehicleTracker(tracker=FakeByteTrack(outputs=[out]))

    with pytest.raises(ValueError, match="confidence"):
        tracker.update(_make_frame(), [det])


def test_mismatched_class_id_raises_value_error() -> None:
    det = _det(2, "car", (10.0, 20.0, 80.0, 70.0), 0.9)
    out = FakeSupervisionDetections(
        xyxy=np.array([det.bbox], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([7], dtype=np.int64),
        tracker_id=np.array([1], dtype=np.int64),
        data={DETECTION_INDEX_KEY: np.array([0], dtype=np.int64)},
    )
    tracker = VehicleTracker(tracker=FakeByteTrack(outputs=[out]))

    with pytest.raises(ValueError, match="class_id"):
        tracker.update(_make_frame(), [det])


def test_float32_rounding_tolerance_accepted() -> None:
    det = _det(2, "car", (1234.56789123, 234.56789123, 1890.12345678, 987.65432109), 0.9123456789)
    out = FakeSupervisionDetections(
        xyxy=np.array([det.bbox], dtype=np.float32),
        confidence=np.array([det.confidence], dtype=np.float32),
        class_id=np.array([det.class_id], dtype=np.int64),
        tracker_id=np.array([4], dtype=np.int64),
        data={DETECTION_INDEX_KEY: np.array([0], dtype=np.int64)},
    )
    tracker = VehicleTracker(tracker=FakeByteTrack(outputs=[out]))

    tracks = tracker.update(_make_frame(), [det])

    assert len(tracks) == 1
    assert tracks[0].track_id == 4
    assert tracks[0].bbox == det.bbox
    assert tracks[0].confidence == det.confidence


@pytest.mark.parametrize(
    "bad_output",
    [
        None,
        SimpleNamespace(xyxy=np.empty((0, 4))),
        SimpleNamespace(tracker_id=np.empty((0,))),
        FakeSupervisionDetections(
            xyxy=np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
            tracker_id=np.array([1], dtype=np.int64),
        ),
        FakeSupervisionDetections(
            xyxy=np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]], dtype=np.float32),
            tracker_id=np.array([1], dtype=np.int64),
        ),
        FakeSupervisionDetections(
            xyxy=np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32),
            tracker_id=np.array([1], dtype=np.int64),
            data={DETECTION_INDEX_KEY: np.array([5], dtype=np.int64)},
        ),
        FakeSupervisionDetections(
            xyxy=np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32),
            tracker_id=np.array([1], dtype=np.int64),
            data={DETECTION_INDEX_KEY: np.array([True], dtype=object)},
        ),
    ],
)
def test_invalid_tracker_outputs_raise_value_error(bad_output: Any) -> None:
    tracker = VehicleTracker(tracker=FakeByteTrack(outputs=[bad_output]))

    with pytest.raises(ValueError):
        tracker.update(_make_frame(), [_det()])


def test_non_empty_tracker_output_for_empty_detections_raises() -> None:
    unexpected = FakeSupervisionDetections(
        xyxy=np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32),
        tracker_id=np.array([1], dtype=np.int64),
    )
    tracker = VehicleTracker(tracker=FakeByteTrack(outputs=[unexpected]))

    with pytest.raises(ValueError, match="empty detection list"):
        tracker.update(_make_frame(), [])


@pytest.mark.parametrize(
    "bad_timestamp",
    [-0.01, -5, math.nan, math.inf, -math.inf, True, False, "1.0"],
)
def test_invalid_timestamp_rejected(bad_timestamp: Any) -> None:
    fake_tracker = FakeByteTrack()
    tracker = VehicleTracker(tracker=fake_tracker)

    with pytest.raises(ValueError, match="timestamp_seconds"):
        tracker.update(_make_frame(), [_det()], timestamp_seconds=bad_timestamp)
    assert fake_tracker.received == []


@pytest.mark.parametrize(
    ("bad_frame", "exc_type"),
    [
        (None, TypeError),
        ("frame", TypeError),
        (np.array([], dtype=np.uint8), ValueError),
        (np.zeros((10, 10), dtype=np.uint8), ValueError),
        (np.zeros((10, 10, 4), dtype=np.uint8), ValueError),
    ],
)
def test_invalid_frames_rejected(bad_frame: Any, exc_type: type[Exception]) -> None:
    fake_tracker = FakeByteTrack()
    tracker = VehicleTracker(tracker=fake_tracker)

    with pytest.raises(exc_type):
        tracker.update(bad_frame, [_det()])
    assert fake_tracker.received == []


@pytest.mark.parametrize(
    "bad_detections",
    [
        None,
        "detections",
        b"detections",
        123,
        [_det(), {"bbox": (0, 0, 1, 1)}],
        ["not-a-detection"],
    ],
)
def test_invalid_detections_rejected(bad_detections: Any) -> None:
    fake_tracker = FakeByteTrack()
    tracker = VehicleTracker(tracker=fake_tracker)

    with pytest.raises(TypeError):
        tracker.update(_make_frame(), bad_detections)
    assert fake_tracker.received == []


def test_frame_and_detections_are_not_mutated() -> None:
    detection = _det(confidence=0.9)
    fake_tracker = FakeByteTrack(
        outputs=[
            FakeSupervisionDetections(
                xyxy=np.array([detection.bbox], dtype=np.float32),
                confidence=np.array([detection.confidence], dtype=np.float32),
                class_id=np.array([detection.class_id], dtype=np.int64),
                tracker_id=np.array([3], dtype=np.int64),
                data={DETECTION_INDEX_KEY: np.array([0], dtype=np.int64)},
            )
        ]
    )
    tracker = VehicleTracker(tracker=fake_tracker)
    frame = _make_frame(fill=77)
    original_frame = frame.copy()
    detections = [detection]
    original_detections = list(detections)

    tracker.update(frame, detections, timestamp_seconds=1.0)

    assert np.array_equal(frame, original_frame)
    assert detections == original_detections


def test_tracker_initialization_and_runtime_errors_are_surfaced() -> None:
    def failing_factory() -> Any:
        raise RuntimeError("boom during init")

    init_fail = VehicleTracker(tracker_factory=failing_factory)
    with pytest.raises(RuntimeError, match="Failed to initialize ByteTrack tracker: boom during init"):
        init_fail.update(_make_frame(), [_det()])
    assert init_fail.is_loaded is False

    run_fail = VehicleTracker(tracker=FakeByteTrack(error=RuntimeError("update exploded")))
    with pytest.raises(RuntimeError, match="Vehicle tracking update failed: update exploded"):
        run_fail.update(_make_frame(), [_det()])


@pytest.mark.parametrize(
    "bad_track_id",
    [-1, True, False, np.bool_(True), 1.0, "1", None],
)
def test_tracked_vehicle_rejects_invalid_track_id(bad_track_id: Any) -> None:
    with pytest.raises(ValueError, match="track_id"):
        TrackedVehicle(
            track_id=bad_track_id,
            vehicle_class="car",
            class_id=2,
            bbox=(0.0, 0.0, 10.0, 10.0),
            confidence=0.9,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"track_activation_threshold": -0.1},
        {"track_activation_threshold": 1.1},
        {"track_activation_threshold": True},
        {"track_activation_threshold": math.nan},
        {"lost_track_buffer": 0},
        {"lost_track_buffer": -5},
        {"lost_track_buffer": True},
        {"lost_track_buffer": 30.0},
        {"minimum_matching_threshold": -0.1},
        {"minimum_matching_threshold": 1.2},
        {"minimum_matching_threshold": False},
        {"frame_rate": 0},
        {"frame_rate": 30.0},
        {"minimum_consecutive_frames": 0},
        {"minimum_consecutive_frames": True},
    ],
)
def test_invalid_tracker_configuration_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        VehicleTracker(**kwargs)
