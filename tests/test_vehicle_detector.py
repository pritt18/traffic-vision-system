"""Unit tests for src.detection.vehicle_detector."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pytest

from src.detection import (
    COCO_VEHICLE_CLASSES,
    DEFAULT_MODEL_PATH,
    VEHICLE_CLASS_IDS,
    Detection,
    VehicleDetector,
)


class FakeTensor:
    """Minimal stand-in for a PyTorch tensor exposing detach/cpu/numpy."""

    def __init__(self, data: Any) -> None:
        self._array = np.asarray(data)

    def detach(self) -> FakeTensor:
        return self

    def cpu(self) -> FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._array


class FakeBoxes:
    """Minimal stand-in for Ultralytics Results.boxes."""

    def __init__(self, xyxy: Any, conf: Any, cls: Any) -> None:
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls


class FakeResult:
    """Minimal stand-in for an Ultralytics Result object."""

    def __init__(
        self,
        boxes: FakeBoxes | None,
        names: dict[int, str] | None = None,
    ) -> None:
        self.boxes = boxes
        self.names = names


class FakeYOLOModel:
    """Mock YOLO model recording predict() calls and returning canned results."""

    def __init__(
        self,
        results: Any = None,
        error: Exception | None = None,
    ) -> None:
        self.results = [] if results is None else results
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def predict(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.results


def _make_frame(height: int = 48, width: int = 64) -> np.ndarray:
    return np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)


def test_coco_vehicle_class_constants() -> None:
    assert COCO_VEHICLE_CLASSES == {
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck",
    }
    assert VEHICLE_CLASS_IDS == (2, 3, 5, 7)
    assert DEFAULT_MODEL_PATH == "yolov8n.pt"


def test_maps_all_four_vehicle_classes_and_normalizes_names() -> None:
    result = FakeResult(
        boxes=FakeBoxes(
            xyxy=FakeTensor(
                [
                    [10.0, 20.0, 100.0, 80.0],
                    [5.5, 10.5, 40.5, 60.5],
                    [120.0, 15.0, 300.0, 180.0],
                    [200.0, 50.0, 400.0, 220.0],
                ]
            ),
            conf=FakeTensor([0.91, 0.77, 0.85, 0.64]),
            cls=FakeTensor([2, 3, 5, 7]),
        ),
        names={2: "CAR", 3: "Motorcycle", 5: "BUS", 7: "Truck"},
    )
    model = FakeYOLOModel(results=[result])
    detector = VehicleDetector(model=model)

    detections = detector.detect(_make_frame())

    assert len(detections) == 4
    assert [d.class_id for d in detections] == [2, 3, 5, 7]
    assert [d.class_name for d in detections] == ["car", "motorcycle", "bus", "truck"]
    assert detections[0].bbox == (10.0, 20.0, 100.0, 80.0)
    assert detections[1].bbox == (5.5, 10.5, 40.5, 60.5)
    assert [d.confidence for d in detections] == pytest.approx([0.91, 0.77, 0.85, 0.64])
    assert all(isinstance(d, Detection) for d in detections)

    with pytest.raises(FrozenInstanceError):
        detections[0].confidence = 0.5  # type: ignore[misc]


def test_filters_out_unsupported_and_mismatched_classes() -> None:
    result = FakeResult(
        boxes=FakeBoxes(
            xyxy=FakeTensor(
                [
                    [1.0, 1.0, 10.0, 10.0],  # person (0) -> filtered
                    [2.0, 2.0, 20.0, 20.0],  # bicycle (1) -> filtered
                    [3.0, 3.0, 30.0, 30.0],  # car (2) -> kept
                    [4.0, 4.0, 40.0, 40.0],  # truck (7) with mismatched label -> filtered
                    [5.0, 5.0, 50.0, 50.0],  # traffic light (9) -> filtered
                    [6.0, 6.0, 60.0, 60.0],  # bus (5) -> kept
                ]
            ),
            conf=FakeTensor([0.9, 0.8, 0.7, 0.6, 0.95, 0.88]),
            cls=FakeTensor([0, 1, 2, 7, 9, 5]),
        ),
        names={0: "person", 1: "bicycle", 2: "car", 7: "airplane", 9: "traffic light", 5: "bus"},
    )
    detector = VehicleDetector(model=FakeYOLOModel(results=[result]))

    detections = detector.detect(_make_frame())

    assert [d.class_id for d in detections] == [2, 5]
    assert [d.class_name for d in detections] == ["car", "bus"]


def test_empty_detections_return_empty_list() -> None:
    empty_boxes = FakeResult(
        boxes=FakeBoxes(
            xyxy=FakeTensor(np.empty((0, 4), dtype=float)),
            conf=FakeTensor(np.empty((0,), dtype=float)),
            cls=FakeTensor(np.empty((0,), dtype=float)),
        )
    )
    for results in ([], [FakeResult(boxes=None)], [empty_boxes]):
        detector = VehicleDetector(model=FakeYOLOModel(results=results))
        assert detector.detect(_make_frame()) == []


@pytest.mark.parametrize(
    ("bad_frame", "exc_type"),
    [
        (None, TypeError),
        ("not-an-image", TypeError),
        ([[1, 2], [3, 4]], TypeError),
        (np.array([], dtype=np.uint8), ValueError),
        (np.zeros((0, 10, 3), dtype=np.uint8), ValueError),
        (np.zeros((10, 0, 3), dtype=np.uint8), ValueError),
        (np.zeros((10, 10), dtype=np.uint8), ValueError),
        (np.zeros((10, 10, 4), dtype=np.uint8), ValueError),
    ],
)
def test_invalid_or_empty_frames_rejected(
    bad_frame: Any, exc_type: type[Exception]
) -> None:
    model = FakeYOLOModel()
    detector = VehicleDetector(model=model)

    with pytest.raises(exc_type):
        detector.detect(bad_frame)
    assert model.calls == []


def test_lazy_model_initialization_occurs_once() -> None:
    model = FakeYOLOModel(results=[])
    load_calls: list[str] = []

    def fake_loader(path: str) -> FakeYOLOModel:
        load_calls.append(path)
        return model

    detector = VehicleDetector(model_path="custom.pt", model_loader=fake_loader)
    assert detector.is_loaded is False
    assert load_calls == []

    detector.detect(_make_frame())
    assert detector.is_loaded is True
    assert load_calls == ["custom.pt"]

    detector.detect(_make_frame())
    assert load_calls == ["custom.pt"]
    assert len(model.calls) == 2


def test_prediction_parameters_passed_through() -> None:
    model = FakeYOLOModel(results=[])
    frame = _make_frame()
    detector = VehicleDetector(
        confidence_threshold=0.45,
        image_size=960,
        device="cuda",
        model=model,
    )

    detector.detect(frame)

    assert len(model.calls) == 1
    call = model.calls[0]
    assert call["source"] is frame
    assert call["conf"] == pytest.approx(0.45)
    assert call["imgsz"] == 960
    assert call["device"] == "cuda"
    assert call["classes"] == [2, 3, 5, 7]
    assert call["verbose"] is False


def test_auto_device_maps_to_none_for_ultralytics() -> None:
    model = FakeYOLOModel(results=[])
    detector = VehicleDetector(device="auto", model=model)

    detector.detect(_make_frame())

    assert model.calls[0]["device"] is None


def test_malformed_bounding_boxes_are_skipped_safely() -> None:
    result = FakeResult(
        boxes=FakeBoxes(
            xyxy=[
                [10.0, 10.0, 10.0, 30.0],  # zero width
                [10.0, 30.0, 40.0, 20.0],  # inverted y
                [math.nan, 10.0, 40.0, 30.0],  # NaN coordinate
                [10.0, 10.0, math.inf, 30.0],  # infinite coordinate
                [5.0, 5.0, 25.0, 25.0],  # valid
            ],
            conf=[0.8, 0.8, 0.8, 0.8, 0.82],
            cls=[2, 2, 2, 2, 2],
        )
    )
    detector = VehicleDetector(model=FakeYOLOModel(results=[result]))

    detections = detector.detect(_make_frame())

    assert len(detections) == 1
    assert detections[0].bbox == (5.0, 5.0, 25.0, 25.0)
    assert detections[0].confidence == pytest.approx(0.82)


def test_invalid_box_shape_returns_empty_list() -> None:
    result = FakeResult(
        boxes=FakeBoxes(
            xyxy=np.array([[1.0, 2.0, 3.0]]),  # 3 coords instead of 4
            conf=np.array([0.9]),
            cls=np.array([2]),
        )
    )
    detector = VehicleDetector(model=FakeYOLOModel(results=[result]))

    assert detector.detect(_make_frame()) == []


def test_invalid_confidence_values_are_skipped_safely() -> None:
    result = FakeResult(
        boxes=FakeBoxes(
            xyxy=[
                [0.0, 0.0, 10.0, 10.0],
                [0.0, 0.0, 10.0, 10.0],
                [0.0, 0.0, 10.0, 10.0],
                [0.0, 0.0, 10.0, 10.0],
                [1.0, 2.0, 11.0, 12.0],
            ],
            conf=[-0.1, 1.2, math.nan, math.inf, 0.75],
            cls=[2, 2, 2, 2, 3],
        )
    )
    detector = VehicleDetector(model=FakeYOLOModel(results=[result]))

    detections = detector.detect(_make_frame())

    assert len(detections) == 1
    assert detections[0].class_name == "motorcycle"
    assert detections[0].confidence == pytest.approx(0.75)


def test_input_frame_is_not_modified() -> None:
    result = FakeResult(
        boxes=FakeBoxes(
            xyxy=FakeTensor([[2.0, 4.0, 30.0, 40.0]]),
            conf=FakeTensor([0.9]),
            cls=FakeTensor([2]),
        )
    )
    detector = VehicleDetector(model=FakeYOLOModel(results=[result]))
    frame = _make_frame()
    original = frame.copy()

    detector.detect(frame)

    assert np.array_equal(frame, original)


def test_model_loading_error_is_surfaced() -> None:
    def failing_loader(path: str) -> Any:
        raise OSError(f"weights missing at {path}")

    detector = VehicleDetector(model_path="missing.pt", model_loader=failing_loader)

    with pytest.raises(RuntimeError, match="Failed to load YOLO model from 'missing.pt'"):
        detector.detect(_make_frame())
    assert detector.is_loaded is False


def test_inference_error_is_surfaced() -> None:
    model = FakeYOLOModel(error=RuntimeError("CUDA out of memory"))
    detector = VehicleDetector(model=model)

    with pytest.raises(RuntimeError, match="Vehicle detection inference failed: CUDA out of memory"):
        detector.detect(_make_frame())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_path": "   "},
        {"confidence_threshold": -0.1},
        {"confidence_threshold": 1.1},
        {"confidence_threshold": math.nan},
        {"confidence_threshold": True},
        {"image_size": 0},
        {"image_size": -640},
        {"image_size": 640.0},
        {"image_size": True},
        {"device": "tpu"},
    ],
)
def test_invalid_detector_configuration_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        VehicleDetector(**kwargs)


@pytest.mark.parametrize(
    ("xyxy", "conf", "cls"),
    [
        (
            [[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]],
            [0.9],
            [2, 3],
        ),
        (
            [[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]],
            [0.9, 0.8],
            [2],
        ),
        (
            [[0.0, 0.0, 10.0, 10.0]],
            [0.9, 0.8],
            [2, 3],
        ),
        (
            [[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]],
            [],
            [2, 3],
        ),
        (
            np.empty((0, 4), dtype=float),
            [0.9],
            [2],
        ),
    ],
)
def test_mismatched_yolo_result_lengths_raise_value_error(
    xyxy: Any, conf: Any, cls: Any
) -> None:
    result = FakeResult(boxes=FakeBoxes(xyxy=xyxy, conf=conf, cls=cls))
    detector = VehicleDetector(model=FakeYOLOModel(results=[result]))

    with pytest.raises(ValueError, match="Inconsistent YOLO result lengths"):
        detector.detect(_make_frame())


def test_detection_normalizes_valid_inputs() -> None:
    detection = Detection(
        bbox=[1, 2, 30, 40],  # type: ignore[arg-type]
        confidence=0.85,
        class_id=np.int64(2),  # type: ignore[arg-type]
        class_name="  Car  ",
    )

    assert detection.bbox == (1.0, 2.0, 30.0, 40.0)
    assert detection.confidence == pytest.approx(0.85)
    assert type(detection.class_id) is int
    assert detection.class_id == 2
    assert detection.class_name == "car"


@pytest.mark.parametrize(
    "bad_confidence",
    [True, False, np.bool_(True), "0.8", b"0.8", None, complex(0.5, 0.1), -0.01, 1.01, math.nan, math.inf],
)
def test_detection_rejects_invalid_confidence(bad_confidence: Any) -> None:
    with pytest.raises(ValueError, match="confidence"):
        Detection(
            bbox=(0.0, 0.0, 10.0, 10.0),
            confidence=bad_confidence,
            class_id=2,
            class_name="car",
        )


@pytest.mark.parametrize(
    "bad_class_id",
    [True, False, np.bool_(False), 2.0, 3.5, np.float64(2.0), "2", None, 99, -1],
)
def test_detection_rejects_invalid_class_id(bad_class_id: Any) -> None:
    with pytest.raises(ValueError, match="class_id"):
        Detection(
            bbox=(0.0, 0.0, 10.0, 10.0),
            confidence=0.8,
            class_id=bad_class_id,
            class_name="car",
        )


@pytest.mark.parametrize(
    "bad_class_name",
    [None, 123, ["car"], b"car", "", "   ", "truck"],
)
def test_detection_rejects_invalid_class_name(bad_class_name: Any) -> None:
    with pytest.raises(ValueError, match="class_name"):
        Detection(
            bbox=(0.0, 0.0, 10.0, 10.0),
            confidence=0.8,
            class_id=2,
            class_name=bad_class_name,
        )


@pytest.mark.parametrize(
    "bad_bbox",
    [
        None,
        123,
        "1234",
        b"1234",
        (1.0, 2.0, 3.0),
        (1.0, 2.0, 3.0, 4.0, 5.0),
        (True, 2.0, 3.0, 4.0),
        (np.bool_(False), 2.0, 3.0, 4.0),
        ("1.0", 2.0, 3.0, 4.0),
        (None, 2.0, 3.0, 4.0),
        (math.nan, 0.0, 10.0, 10.0),
        (0.0, 0.0, math.inf, 10.0),
        (10.0, 0.0, 10.0, 10.0),
        (0.0, 10.0, 10.0, 5.0),
    ],
)
def test_detection_rejects_invalid_bbox(bad_bbox: Any) -> None:
    with pytest.raises(ValueError, match="bbox"):
        Detection(
            bbox=bad_bbox,
            confidence=0.8,
            class_id=2,
            class_name="car",
        )
