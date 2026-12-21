"""Unit tests for src.recognition.license_plate_detector."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError, fields
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.config import PROJECT_ROOT, load_config
from src.recognition import LicensePlateDetection, LicensePlateDetector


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


class FakePlateBoxes:
    """Minimal stand-in for Ultralytics Results.boxes."""

    def __init__(self, xyxy: Any, conf: Any) -> None:
        self.xyxy = xyxy
        self.conf = conf


class FakeResult:
    """Minimal stand-in for an Ultralytics Result object."""

    def __init__(self, boxes: FakePlateBoxes | None) -> None:
        self.boxes = boxes


class FakePlateModel:
    """Mock YOLO model recording predict() calls without network access."""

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


def test_single_valid_plate_detection_and_no_frame_stored() -> None:
    result = FakeResult(
        boxes=FakePlateBoxes(
            xyxy=FakeTensor([[12.5, 24.0, 88.5, 42.0]]),
            conf=FakeTensor([0.92]),
        )
    )
    detector = LicensePlateDetector(
        model_path="models/plate.pt",
        model=FakePlateModel(results=[result]),
    )

    detections = detector.detect(_make_frame())

    assert len(detections) == 1
    plate = detections[0]
    assert isinstance(plate, LicensePlateDetection)
    assert plate.bbox == (12.5, 24.0, 88.5, 42.0)
    assert plate.confidence == pytest.approx(0.92)
    assert [f.name for f in fields(plate)] == ["bbox", "confidence"]

    with pytest.raises(FrozenInstanceError):
        plate.confidence = 0.5  # type: ignore[misc]


def test_multiple_plate_detections_in_one_frame() -> None:
    result = FakeResult(
        boxes=FakePlateBoxes(
            xyxy=FakeTensor(
                [
                    [10.0, 15.0, 60.0, 30.0],
                    [100.0, 40.0, 175.0, 65.0],
                    [200.0, 80.0, 260.0, 100.0],
                ]
            ),
            conf=FakeTensor([0.95, 0.78, 0.61]),
        )
    )
    detector = LicensePlateDetector(
        model_path="models/plate.pt",
        model=FakePlateModel(results=[result]),
    )

    detections = detector.detect(_make_frame())

    assert len(detections) == 3
    assert [d.bbox for d in detections] == [
        (10.0, 15.0, 60.0, 30.0),
        (100.0, 40.0, 175.0, 65.0),
        (200.0, 80.0, 260.0, 100.0),
    ]
    assert [d.confidence for d in detections] == pytest.approx([0.95, 0.78, 0.61])


def test_empty_detections_return_empty_list() -> None:
    empty_boxes = FakeResult(
        boxes=FakePlateBoxes(
            xyxy=FakeTensor(np.empty((0, 4), dtype=float)),
            conf=FakeTensor(np.empty((0,), dtype=float)),
        )
    )
    missing_both = FakeResult(boxes=FakePlateBoxes(xyxy=None, conf=None))
    for results in ([], [FakeResult(boxes=None)], [missing_both], [empty_boxes]):
        detector = LicensePlateDetector(
            model_path="models/plate.pt",
            model=FakePlateModel(results=results),
        )
        assert detector.detect(_make_frame()) == []


def test_inference_parameters_forwarded() -> None:
    model = FakePlateModel(results=[])
    frame = _make_frame()
    detector = LicensePlateDetector(
        model_path="models/plate.pt",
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
    assert call["verbose"] is False
    assert "classes" not in call


def test_auto_and_cpu_device_forwarding() -> None:
    auto_model = FakePlateModel(results=[])
    LicensePlateDetector(
        model_path="models/plate.pt",
        device="auto",
        model=auto_model,
    ).detect(_make_frame())
    assert auto_model.calls[0]["device"] is None

    cpu_model = FakePlateModel(results=[])
    LicensePlateDetector(
        model_path="models/plate.pt",
        device="cpu",
        model=cpu_model,
    ).detect(_make_frame())
    assert cpu_model.calls[0]["device"] == "cpu"


def test_lazy_model_loading_via_injected_loader() -> None:
    model = FakePlateModel(results=[])
    load_calls: list[str] = []

    def loader(path: str) -> FakePlateModel:
        load_calls.append(path)
        return model

    detector = LicensePlateDetector(
        model_path="models/custom_plate.pt",
        model_loader=loader,
    )
    assert detector.is_loaded is False
    assert load_calls == []

    detector.detect(_make_frame())
    assert detector.is_loaded is True
    assert len(load_calls) == 1
    assert Path(load_calls[0]) == Path("models/custom_plate.pt")

    detector.detect(_make_frame())
    assert len(load_calls) == 1
    assert len(model.calls) == 2


def test_default_loader_rejects_missing_or_directory_model_path(tmp_path: Path) -> None:
    missing = tmp_path / "missing_plate.pt"
    detector_missing = LicensePlateDetector(model_path=missing)
    with pytest.raises(FileNotFoundError, match="weights not found"):
        detector_missing.detect(_make_frame())
    assert detector_missing.is_loaded is False

    detector_dir = LicensePlateDetector(model_path=tmp_path)
    with pytest.raises(ValueError, match="not a file"):
        detector_dir.detect(_make_frame())
    assert detector_dir.is_loaded is False


@pytest.mark.parametrize(
    ("bad_frame", "exc_type"),
    [
        (None, TypeError),
        ("not-an-image", TypeError),
        ([[1, 2], [3, 4]], TypeError),
        (np.array([], dtype=np.uint8), ValueError),
        (np.zeros((0, 10, 3), dtype=np.uint8), ValueError),
        (np.zeros((10, 10), dtype=np.uint8), ValueError),
        (np.zeros((10, 10, 4), dtype=np.uint8), ValueError),
    ],
)
def test_invalid_frame_types_and_shapes_rejected(
    bad_frame: Any, exc_type: type[Exception]
) -> None:
    model = FakePlateModel()
    detector = LicensePlateDetector(model_path="models/plate.pt", model=model)

    with pytest.raises(exc_type):
        detector.detect(bad_frame)
    assert model.calls == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_path": ""},
        {"model_path": "   "},
        {"model_path": None},
        {"model_path": 123},
        {"model_path": "models/plate.pt", "confidence_threshold": -0.1},
        {"model_path": "models/plate.pt", "confidence_threshold": 1.1},
        {"model_path": "models/plate.pt", "confidence_threshold": math.nan},
        {"model_path": "models/plate.pt", "confidence_threshold": True},
        {"model_path": "models/plate.pt", "image_size": 0},
        {"model_path": "models/plate.pt", "image_size": -640},
        {"model_path": "models/plate.pt", "image_size": 640.0},
        {"model_path": "models/plate.pt", "image_size": True},
        {"model_path": "models/plate.pt", "device": "tpu"},
    ],
)
def test_invalid_detector_parameters_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        LicensePlateDetector(**kwargs)


def test_model_path_is_required() -> None:
    with pytest.raises(TypeError):
        LicensePlateDetector()  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "boxes",
    [
        FakePlateBoxes(xyxy=np.empty((0, 4)), conf=None),
        FakePlateBoxes(xyxy=None, conf=np.empty((0,))),
        FakePlateBoxes(xyxy=np.array([[1.0, 2.0, 3.0]]), conf=np.array([0.9])),
        FakePlateBoxes(xyxy=np.array([1.0, 2.0, 3.0, 4.0]), conf=np.array([0.9])),
        FakePlateBoxes(
            xyxy=np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]]),
            conf=np.array([[0.9, 0.8]]),
        ),
        FakePlateBoxes(
            xyxy=np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]]),
            conf=np.array([0.9]),
        ),
        FakePlateBoxes(
            xyxy=np.empty((0, 4), dtype=float),
            conf=np.array([0.9]),
        ),
    ],
)
def test_malformed_outputs_and_mismatched_lengths_raise_value_error(
    boxes: FakePlateBoxes,
) -> None:
    detector = LicensePlateDetector(
        model_path="models/plate.pt",
        model=FakePlateModel(results=[FakeResult(boxes=boxes)]),
    )

    with pytest.raises(ValueError):
        detector.detect(_make_frame())


def test_degenerate_boxes_and_non_finite_confidences_skipped_in_results() -> None:
    result = FakeResult(
        boxes=FakePlateBoxes(
            xyxy=[
                [10.0, 10.0, 10.0, 30.0],  # zero width
                [10.0, 30.0, 40.0, 20.0],  # inverted y
                [math.nan, 10.0, 40.0, 30.0],  # NaN coord
                [0.0, 0.0, 10.0, 10.0],  # NaN conf
                [0.0, 0.0, 10.0, 10.0],  # inf conf
                [0.0, 0.0, 10.0, 10.0],  # out-of-range conf
                [4.0, 6.0, 44.0, 26.0],  # valid
            ],
            conf=[0.9, 0.9, 0.9, math.nan, math.inf, 1.5, 0.84],
        )
    )
    detector = LicensePlateDetector(
        model_path="models/plate.pt",
        model=FakePlateModel(results=[result]),
    )

    detections = detector.detect(_make_frame())

    assert len(detections) == 1
    assert detections[0].bbox == (4.0, 6.0, 44.0, 26.0)
    assert detections[0].confidence == pytest.approx(0.84)


@pytest.mark.parametrize(
    "bad_bbox",
    [
        None,
        "1234",
        (1.0, 2.0, 3.0),
        (1.0, 2.0, 3.0, 4.0, 5.0),
        (True, 2.0, 3.0, 4.0),
        ("1", 2.0, 3.0, 4.0),
        (math.nan, 0.0, 10.0, 10.0),
        (0.0, 0.0, math.inf, 10.0),
        (10.0, 0.0, 10.0, 10.0),
        (0.0, 10.0, 10.0, 5.0),
    ],
)
def test_plate_detection_rejects_invalid_bbox(bad_bbox: Any) -> None:
    with pytest.raises(ValueError, match="bbox"):
        LicensePlateDetection(bbox=bad_bbox, confidence=0.8)


@pytest.mark.parametrize(
    "bad_confidence",
    [True, False, np.bool_(True), "0.8", None, -0.01, 1.01, math.nan, math.inf],
)
def test_plate_detection_rejects_invalid_confidence(bad_confidence: Any) -> None:
    with pytest.raises(ValueError, match="confidence"):
        LicensePlateDetection(bbox=(0.0, 0.0, 10.0, 10.0), confidence=bad_confidence)


def test_input_frame_is_not_modified() -> None:
    result = FakeResult(
        boxes=FakePlateBoxes(
            xyxy=FakeTensor([[2.0, 4.0, 30.0, 18.0]]),
            conf=FakeTensor([0.9]),
        )
    )
    detector = LicensePlateDetector(
        model_path="models/plate.pt",
        model=FakePlateModel(results=[result]),
    )
    frame = _make_frame()
    original = frame.copy()

    detector.detect(frame)

    assert np.array_equal(frame, original)


def test_loader_and_inference_errors_are_surfaced() -> None:
    def failing_loader(path: str) -> Any:
        raise OSError(f"cannot read {path}")

    load_fail = LicensePlateDetector(
        model_path="models/plate.pt",
        model_loader=failing_loader,
    )
    with pytest.raises(RuntimeError, match="Failed to load license plate model"):
        load_fail.detect(_make_frame())
    assert load_fail.is_loaded is False

    run_fail = LicensePlateDetector(
        model_path="models/plate.pt",
        model=FakePlateModel(error=RuntimeError("inference boom")),
    )
    with pytest.raises(RuntimeError, match="License plate detection inference failed: inference boom"):
        run_fail.detect(_make_frame())


def test_optional_plate_model_path_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("TVS_PLATE_MODEL_PATH", raising=False)
    cfg_unset = load_config(env_file=tmp_path / "missing.env")
    assert cfg_unset.plate_model_path is None

    monkeypatch.setenv("TVS_PLATE_MODEL_PATH", "   ")
    cfg_blank = load_config(env_file=tmp_path / "missing.env")
    assert cfg_blank.plate_model_path is None

    monkeypatch.setenv("TVS_PLATE_MODEL_PATH", "models/lp_detector.pt")
    cfg_rel = load_config(env_file=tmp_path / "missing.env")
    assert cfg_rel.plate_model_path == (PROJECT_ROOT / "models/lp_detector.pt").resolve()

    abs_weights = tmp_path / "weights" / "lp.pt"
    monkeypatch.setenv("TVS_PLATE_MODEL_PATH", str(abs_weights))
    cfg_abs = load_config(env_file=tmp_path / "missing.env")
    assert cfg_abs.plate_model_path == abs_weights
