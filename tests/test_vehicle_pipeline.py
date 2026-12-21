"""Unit tests for src.processing.vehicle_pipeline."""

from __future__ import annotations

import logging
import math
from dataclasses import FrozenInstanceError, fields
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.detection import Detection
from src.processing import (
    VehicleProcessingPipeline,
    VehicleRecord,
    crop_region,
    match_plate_to_vehicle,
)
from src.recognition import LicensePlateDetection, PlateOCRResult
from src.tracking import TrackedVehicle
from src.video import VideoFrame


def _make_frame(height: int = 200, width: int = 300, fill: int = 40) -> np.ndarray:
    return np.full((height, width, 3), fill_value=fill, dtype=np.uint8)


def _det(
    class_id: int = 2,
    class_name: str = "car",
    bbox: tuple[float, float, float, float] = (10.0, 20.0, 110.0, 120.0),
    confidence: float = 0.9,
) -> Detection:
    return Detection(
        bbox=bbox,
        confidence=confidence,
        class_id=class_id,
        class_name=class_name,
    )


def _track(
    track_id: int,
    vehicle_class: str = "car",
    class_id: int = 2,
    bbox: tuple[float, float, float, float] = (10.0, 20.0, 110.0, 120.0),
    confidence: float = 0.9,
    timestamp_seconds: float | None = 0.0,
) -> TrackedVehicle:
    return TrackedVehicle(
        track_id=track_id,
        vehicle_class=vehicle_class,
        class_id=class_id,
        bbox=bbox,
        confidence=confidence,
        timestamp_seconds=timestamp_seconds,
    )


class FakeVehicleDetector:
    def __init__(self, per_frame: list[list[Detection]]) -> None:
        self._per_frame = list(per_frame)
        self.calls = 0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        result = self._per_frame[self.calls] if self.calls < len(self._per_frame) else []
        self.calls += 1
        return result


class FakeVehicleTracker:
    def __init__(self, per_frame: list[list[TrackedVehicle]]) -> None:
        self._per_frame = list(per_frame)
        self.calls: list[tuple[list[Detection], float | None]] = []

    def update(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        timestamp_seconds: float | None = None,
    ) -> list[TrackedVehicle]:
        idx = len(self.calls)
        self.calls.append((list(detections), timestamp_seconds))
        return self._per_frame[idx] if idx < len(self._per_frame) else []


class FakePlateDetector:
    def __init__(self, per_frame: list[list[LicensePlateDetection]]) -> None:
        self._per_frame = list(per_frame)
        self.calls = 0

    def detect(self, frame: np.ndarray) -> list[LicensePlateDetection]:
        result = self._per_frame[self.calls] if self.calls < len(self._per_frame) else []
        self.calls += 1
        return result


class FakePlateOCR:
    def __init__(self, results: list[PlateOCRResult | Exception]) -> None:
        self._results = list(results)
        self.crops: list[np.ndarray] = []

    def read_plate(self, image: np.ndarray) -> Any:
        idx = len(self.crops)
        self.crops.append(image)
        item = self._results[idx]
        if isinstance(item, Exception):
            raise item
        return item


def _make_reader(frames: list[VideoFrame]):
    def reader(video_path: str | Path, sample_interval_seconds: float):
        return iter(frames)

    return reader


def test_empty_video_returns_empty_records() -> None:
    detector = FakeVehicleDetector([])
    tracker = FakeVehicleTracker([])
    plate_detector = FakePlateDetector([])
    ocr = FakePlateOCR([])

    pipeline = VehicleProcessingPipeline(
        vehicle_detector=detector,
        vehicle_tracker=tracker,
        plate_detector=plate_detector,
        plate_ocr=ocr,
        frame_reader=_make_reader([]),
    )

    records = pipeline.run("sample.mp4")

    assert records == []
    assert detector.calls == 0
    assert tracker.calls == []
    assert plate_detector.calls == 0
    assert ocr.crops == []


def test_no_vehicle_detections_skips_plate_detector() -> None:
    frames = [
        VideoFrame(frame_index=0, timestamp_seconds=0.0, frame=_make_frame()),
        VideoFrame(frame_index=30, timestamp_seconds=1.0, frame=_make_frame()),
    ]
    detector = FakeVehicleDetector([[], []])
    tracker = FakeVehicleTracker([[], []])
    plate_detector = FakePlateDetector([])
    ocr = FakePlateOCR([])

    pipeline = VehicleProcessingPipeline(
        vehicle_detector=detector,
        vehicle_tracker=tracker,
        plate_detector=plate_detector,
        plate_ocr=ocr,
        frame_reader=_make_reader(frames),
    )

    assert pipeline.run("sample.mp4") == []
    assert detector.calls == 2
    assert len(tracker.calls) == 2
    assert plate_detector.calls == 0
    assert ocr.crops == []


def test_single_vehicle_across_multiple_frames_counted_once() -> None:
    frames = [
        VideoFrame(frame_index=0, timestamp_seconds=1.5, frame=_make_frame()),
        VideoFrame(frame_index=30, timestamp_seconds=2.5, frame=_make_frame()),
        VideoFrame(frame_index=60, timestamp_seconds=3.5, frame=_make_frame()),
    ]
    detector = FakeVehicleDetector([[_det()], [_det()], [_det()]])
    tracker = FakeVehicleTracker(
        [
            [_track(10, "car", 2, timestamp_seconds=1.5)],
            [_track(10, "car", 2, timestamp_seconds=2.5)],
            [_track(10, "car", 2, timestamp_seconds=3.5)],
        ]
    )
    pipeline = VehicleProcessingPipeline(
        vehicle_detector=detector,
        vehicle_tracker=tracker,
        frame_reader=_make_reader(frames),
    )

    records = pipeline.run("sample.mp4")

    assert len(records) == 1
    record = records[0]
    assert isinstance(record, VehicleRecord)
    assert [f.name for f in fields(record)] == [
        "vehicle_class",
        "plate_text",
        "first_seen_seconds",
    ]
    assert record == VehicleRecord(
        vehicle_class="car",
        plate_text="",
        first_seen_seconds=1.5,
    )

    with pytest.raises(FrozenInstanceError):
        record.plate_text = "EDIT"  # type: ignore[misc]


def test_multiple_vehicles_distinct_ids_and_earliest_timestamp() -> None:
    frames = [
        VideoFrame(frame_index=0, timestamp_seconds=0.0, frame=_make_frame()),
        VideoFrame(frame_index=30, timestamp_seconds=1.0, frame=_make_frame()),
        VideoFrame(frame_index=60, timestamp_seconds=2.0, frame=_make_frame()),
    ]
    detector = FakeVehicleDetector([[_det()], [_det()], [_det()]])
    tracker = FakeVehicleTracker(
        [
            [
                _track(1, "car", 2, (0, 0, 80, 80), timestamp_seconds=0.0),
                _track(2, "motorcycle", 3, (100, 0, 140, 80), timestamp_seconds=0.0),
            ],
            [
                _track(3, "bus", 5, (150, 0, 260, 120), timestamp_seconds=1.0),
                _track(1, "car", 2, (5, 0, 85, 80), timestamp_seconds=1.0),
            ],
            [
                _track(4, "truck", 7, (180, 20, 290, 150), timestamp_seconds=2.0),
            ],
        ]
    )
    pipeline = VehicleProcessingPipeline(
        vehicle_detector=detector,
        vehicle_tracker=tracker,
        frame_reader=_make_reader(frames),
    )

    records = pipeline.run("sample.mp4")

    assert records == [
        VehicleRecord(vehicle_class="car", plate_text="", first_seen_seconds=0.0),
        VehicleRecord(vehicle_class="motorcycle", plate_text="", first_seen_seconds=0.0),
        VehicleRecord(vehicle_class="bus", plate_text="", first_seen_seconds=1.0),
        VehicleRecord(vehicle_class="truck", plate_text="", first_seen_seconds=2.0),
    ]


def test_crop_region_clamping_copy_and_out_of_bounds() -> None:
    frame = np.arange(50 * 80 * 3, dtype=np.uint8).reshape(50, 80, 3)
    original = frame.copy()

    # Partially outside top-left boundary -> clamped to [0:15, 0:20]
    crop = crop_region(frame, (-5.2, -3.7, 19.3, 14.1))
    assert crop is not None
    assert crop.shape == (15, 20, 3)
    crop[0, 0, 0] = 255
    assert np.array_equal(frame, original)

    # Completely outside image bounds -> None
    assert crop_region(frame, (100.0, 100.0, 150.0, 150.0)) is None
    assert crop_region(frame, (-50.0, -50.0, -10.0, -10.0)) is None

    with pytest.raises(TypeError):
        crop_region("not-an-array", (0, 0, 10, 10))  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        crop_region(np.zeros((10, 10, 4), dtype=np.uint8), (0, 0, 5, 5))

    with pytest.raises(ValueError):
        crop_region(frame, (10, 10, 10, 20))


def test_spatial_plate_to_vehicle_matching_and_ambiguity() -> None:
    car_left = _track(1, "car", 2, (10.0, 10.0, 110.0, 110.0))
    car_right = _track(2, "truck", 7, (160.0, 10.0, 280.0, 140.0))

    assert match_plate_to_vehicle((40.0, 70.0, 80.0, 90.0), [car_left, car_right]) is car_left
    assert match_plate_to_vehicle((200.0, 90.0, 250.0, 110.0), [car_left, car_right]) is car_right
    # Outside both vehicles -> None
    assert match_plate_to_vehicle((120.0, 70.0, 150.0, 90.0), [car_left, car_right]) is None
    # Below containment threshold -> None
    assert match_plate_to_vehicle((95.0, 70.0, 135.0, 90.0), [car_left]) is None

    # Heavily overlapping vehicles both containing plate -> ambiguous -> None
    overlap_a = _track(10, "car", 2, (0.0, 0.0, 200.0, 200.0))
    overlap_b = _track(11, "car", 2, (50.0, 0.0, 250.0, 200.0))
    assert match_plate_to_vehicle((100.0, 120.0, 140.0, 140.0), [overlap_a, overlap_b]) is None

    # Clear containment winner (1.0 vs 0.75, margin 0.25 >= 0.15) -> selects overlap_a
    assert (
        match_plate_to_vehicle(
            (40.0, 120.0, 80.0, 140.0),
            [overlap_a, overlap_b],
            min_containment=0.7,
            ambiguity_margin=0.15,
        )
        is overlap_a
    )


@pytest.mark.parametrize("min_containment", [1e-6, 0.5, 1.0])
@pytest.mark.parametrize("ambiguity_margin", [0.0, 0.5, 1.0])
def test_match_plate_to_vehicle_accepts_valid_boundary_values(
    min_containment: float,
    ambiguity_margin: float,
) -> None:
    car = _track(1, "car", 2, (10.0, 10.0, 110.0, 110.0))
    matched = match_plate_to_vehicle(
        (30.0, 60.0, 80.0, 80.0),
        [car],
        min_containment=min_containment,
        ambiguity_margin=ambiguity_margin,
    )
    assert matched is car


@pytest.mark.parametrize(
    "bad_value",
    [0.0, -0.1, 1.01, math.nan, math.inf, -math.inf, True, False, np.bool_(True), "0.7", None],
)
def test_match_plate_to_vehicle_rejects_invalid_min_containment(bad_value: Any) -> None:
    car = _track(1, "car", 2, (10.0, 10.0, 110.0, 110.0))
    with pytest.raises(ValueError, match="min_containment"):
        match_plate_to_vehicle((30.0, 60.0, 80.0, 80.0), [car], min_containment=bad_value)
    # Also rejected eagerly when tracked_vehicles is empty.
    with pytest.raises(ValueError, match="min_containment"):
        match_plate_to_vehicle((30.0, 60.0, 80.0, 80.0), [], min_containment=bad_value)


@pytest.mark.parametrize(
    "bad_value",
    [-0.01, -1.0, 1.01, math.nan, math.inf, -math.inf, True, False, np.bool_(False), "0.15", None],
)
def test_match_plate_to_vehicle_rejects_invalid_ambiguity_margin(bad_value: Any) -> None:
    car = _track(1, "car", 2, (10.0, 10.0, 110.0, 110.0))
    with pytest.raises(ValueError, match="ambiguity_margin"):
        match_plate_to_vehicle((30.0, 60.0, 80.0, 80.0), [car], ambiguity_margin=bad_value)
    with pytest.raises(ValueError, match="ambiguity_margin"):
        match_plate_to_vehicle((30.0, 60.0, 80.0, 80.0), [], ambiguity_margin=bad_value)


def test_plate_ocr_association_with_multiple_vehicles_and_unmatched_plate() -> None:
    frame = _make_frame()
    car = _track(1, "car", 2, (10.0, 20.0, 110.0, 120.0))
    bus = _track(2, "bus", 5, (150.0, 20.0, 280.0, 160.0))
    plates = [
        LicensePlateDetection(bbox=(190.0, 110.0, 240.0, 130.0), confidence=0.9),  # bus
        LicensePlateDetection(bbox=(115.0, 50.0, 145.0, 70.0), confidence=0.95),  # unmatched
        LicensePlateDetection(bbox=(35.0, 85.0, 85.0, 105.0), confidence=0.88),  # car
    ]
    ocr = FakePlateOCR(
        [
            PlateOCRResult(text="BUS9999", confidence=0.87, raw_text="BUS-9999"),
            PlateOCRResult(text="CAR1234", confidence=0.92, raw_text="CAR 1234"),
        ]
    )
    pipeline = VehicleProcessingPipeline(
        vehicle_detector=FakeVehicleDetector([[_det()]]),
        vehicle_tracker=FakeVehicleTracker([[car, bus]]),
        plate_detector=FakePlateDetector([plates]),
        plate_ocr=ocr,
        frame_reader=_make_reader([VideoFrame(0, 0.5, frame)]),
    )

    records = pipeline.run("sample.mp4")

    assert records == [
        VehicleRecord(vehicle_class="car", plate_text="CAR1234", first_seen_seconds=0.5),
        VehicleRecord(vehicle_class="bus", plate_text="BUS9999", first_seen_seconds=0.5),
    ]
    assert len(ocr.crops) == 2


def test_plate_update_keeps_highest_confidence_and_ignores_weak_or_empty() -> None:
    frames = [
        VideoFrame(i, float(i), _make_frame()) for i in range(5)
    ]
    car_box = (10.0, 20.0, 120.0, 120.0)
    plate_box = (40.0, 80.0, 90.0, 100.0)
    ocr_sequence: list[PlateOCRResult | Exception] = [
        PlateOCRResult(text="WEAK11", confidence=0.50, raw_text="WEAK11"),
        PlateOCRResult(text="", confidence=None, raw_text=""),  # unreadable
        PlateOCRResult(text="BEST99", confidence=0.92, raw_text="BEST99"),  # replaces
        PlateOCRResult(text="LOW222", confidence=0.80, raw_text="LOW222"),  # ignored
        PlateOCRResult(text="NOCONF", confidence=None, raw_text="NOCONF"),  # ignored
    ]
    pipeline = VehicleProcessingPipeline(
        vehicle_detector=FakeVehicleDetector([[_det()]] * 5),
        vehicle_tracker=FakeVehicleTracker([[_track(1, "car", 2, car_box)]] * 5),
        plate_detector=FakePlateDetector(
            [[LicensePlateDetection(bbox=plate_box, confidence=0.9)]] * 5
        ),
        plate_ocr=FakePlateOCR(ocr_sequence),
        frame_reader=_make_reader(frames),
    )

    records = pipeline.run("sample.mp4")

    assert records == [
        VehicleRecord(vehicle_class="car", plate_text="BEST99", first_seen_seconds=0.0)
    ]


def test_ocr_runtime_error_is_logged_and_does_not_abort_pipeline(
    caplog: pytest.LogCaptureFixture,
) -> None:
    frames = [
        VideoFrame(0, 0.0, _make_frame()),
        VideoFrame(30, 1.0, _make_frame()),
    ]
    car_box = (10.0, 20.0, 120.0, 120.0)
    plate_box = (40.0, 80.0, 90.0, 100.0)
    pipeline = VehicleProcessingPipeline(
        vehicle_detector=FakeVehicleDetector([[_det()], [_det()]]),
        vehicle_tracker=FakeVehicleTracker([[_track(1, "car", 2, car_box)]] * 2),
        plate_detector=FakePlateDetector(
            [[LicensePlateDetection(bbox=plate_box, confidence=0.9)]] * 2
        ),
        plate_ocr=FakePlateOCR(
            [
                RuntimeError("temporary OCR failure"),
                PlateOCRResult(text="MH12AB1234", confidence=0.88, raw_text="MH12AB1234"),
            ]
        ),
        frame_reader=_make_reader(frames),
    )

    with caplog.at_level(logging.WARNING):
        records = pipeline.run("sample.mp4")

    assert records == [
        VehicleRecord(vehicle_class="car", plate_text="MH12AB1234", first_seen_seconds=0.0)
    ]
    assert "temporary OCR failure" in caplog.text


def test_invalid_ocr_return_type_propagates() -> None:
    pipeline = VehicleProcessingPipeline(
        vehicle_detector=FakeVehicleDetector([[_det()]]),
        vehicle_tracker=FakeVehicleTracker([[_track(1, "car", 2, (10, 20, 120, 120))]]),
        plate_detector=FakePlateDetector(
            [[LicensePlateDetection(bbox=(40, 80, 90, 100), confidence=0.9)]]
        ),
        plate_ocr=FakePlateOCR(["not-a-result"]),  # type: ignore[list-item]
        frame_reader=_make_reader([VideoFrame(0, 0.0, _make_frame())]),
    )

    with pytest.raises(ValueError, match="PlateOCRResult"):
        pipeline.run("sample.mp4")


def test_input_frame_and_detections_are_not_mutated() -> None:
    frame = _make_frame(fill=66)
    frame_copy = frame.copy()
    detection = _det(bbox=(10.0, 20.0, 120.0, 120.0))
    detections_list = [detection]
    detections_copy = list(detections_list)

    pipeline = VehicleProcessingPipeline(
        vehicle_detector=FakeVehicleDetector([detections_list]),
        vehicle_tracker=FakeVehicleTracker([[_track(1, "car", 2, detection.bbox)]]),
        plate_detector=FakePlateDetector(
            [[LicensePlateDetection(bbox=(40.0, 80.0, 90.0, 100.0), confidence=0.9)]]
        ),
        plate_ocr=FakePlateOCR([PlateOCRResult(text="AB12", confidence=0.9, raw_text="AB12")]),
        frame_reader=_make_reader([VideoFrame(0, 0.0, frame)]),
    )

    pipeline.run("sample.mp4")

    assert np.array_equal(frame, frame_copy)
    assert detections_list == detections_copy


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vehicle_detector": object(), "vehicle_tracker": FakeVehicleTracker([])},
        {"vehicle_detector": FakeVehicleDetector([]), "vehicle_tracker": object()},
        {
            "vehicle_detector": FakeVehicleDetector([]),
            "vehicle_tracker": FakeVehicleTracker([]),
            "plate_detector": object(),
        },
        {
            "vehicle_detector": FakeVehicleDetector([]),
            "vehicle_tracker": FakeVehicleTracker([]),
            "plate_ocr": object(),
        },
        {
            "vehicle_detector": FakeVehicleDetector([]),
            "vehicle_tracker": FakeVehicleTracker([]),
            "frame_reader": "not-callable",
        },
        {
            "vehicle_detector": FakeVehicleDetector([]),
            "vehicle_tracker": FakeVehicleTracker([]),
            "sample_interval_seconds": 0.0,
        },
        {
            "vehicle_detector": FakeVehicleDetector([]),
            "vehicle_tracker": FakeVehicleTracker([]),
            "sample_interval_seconds": True,
        },
        {
            "vehicle_detector": FakeVehicleDetector([]),
            "vehicle_tracker": FakeVehicleTracker([]),
            "min_plate_containment": 0.0,
        },
        {
            "vehicle_detector": FakeVehicleDetector([]),
            "vehicle_tracker": FakeVehicleTracker([]),
            "min_plate_containment": 1.1,
        },
        {
            "vehicle_detector": FakeVehicleDetector([]),
            "vehicle_tracker": FakeVehicleTracker([]),
            "ambiguity_margin": -0.1,
        },
        {
            "vehicle_detector": FakeVehicleDetector([]),
            "vehicle_tracker": FakeVehicleTracker([]),
            "ambiguity_margin": math.nan,
        },
    ],
)
def test_invalid_pipeline_configuration_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        VehicleProcessingPipeline(**kwargs)


def test_invalid_video_path_and_vehicle_record_rejected() -> None:
    pipeline = VehicleProcessingPipeline(
        vehicle_detector=FakeVehicleDetector([]),
        vehicle_tracker=FakeVehicleTracker([]),
        frame_reader=_make_reader([]),
    )
    with pytest.raises(ValueError, match="video_path"):
        pipeline.run("   ")

    with pytest.raises(ValueError, match="vehicle_class"):
        VehicleRecord(vehicle_class="bicycle", plate_text="", first_seen_seconds=0.0)

    with pytest.raises(ValueError, match="plate_text"):
        VehicleRecord(vehicle_class="car", plate_text=None, first_seen_seconds=0.0)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="timestamp_seconds"):
        VehicleRecord(vehicle_class="car", plate_text="", first_seen_seconds=-1.0)
