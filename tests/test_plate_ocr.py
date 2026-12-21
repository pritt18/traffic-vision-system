"""Unit tests for src.recognition.plate_ocr."""

from __future__ import annotations

import itertools
import math
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.recognition import (
    DEFAULT_OCR_LANGUAGES,
    PlateOCR,
    PlateOCRResult,
    normalize_plate_text,
)


def _rect(x1: float, y1: float, x2: float, y2: float) -> list[list[float]]:
    """Build a 4-point quadrilateral matching EasyOCR bbox format."""
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


class FakeOCRReader:
    """Mock EasyOCR reader recording readtext() calls without downloads."""

    def __init__(
        self,
        results: Any = None,
        error: Exception | None = None,
    ) -> None:
        self.results = [] if results is None else results
        self.error = error
        self.received_images: list[np.ndarray] = []

    def readtext(self, image: np.ndarray) -> Any:
        self.received_images.append(image)
        if self.error is not None:
            raise self.error
        return self.results


def _make_bgr_crop(height: int = 32, width: int = 96) -> np.ndarray:
    return np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)


def _make_gray_crop(height: int = 32, width: int = 96) -> np.ndarray:
    return np.arange(height * width, dtype=np.uint8).reshape(height, width)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("mh12ab1234", "MH12AB1234"),
        ("Mh 12 - Ab 1234", "MH12AB1234"),
        ("dl-01.ca/1234!", "DL01CA1234"),
        ("  ab\t12\n34  ", "AB1234"),
        ("O0I1", "O0I1"),  # must not substitute O->0 or I->1
        ("X-99-SPECIAL", "X99SPECIAL"),
        ("B-123", "B123"),
        ("!!!---...", ""),
        ("   ", ""),
        ("", ""),
    ],
)
def test_normalize_plate_text(raw: str, expected: str) -> None:
    assert normalize_plate_text(raw) == expected


@pytest.mark.parametrize("bad_text", [None, 123, b"AB12", ["AB12"]])
def test_normalize_plate_text_rejects_non_string(bad_text: Any) -> None:
    with pytest.raises(ValueError, match="text must be a string"):
        normalize_plate_text(bad_text)


def test_read_plate_valid_bgr_image() -> None:
    reader = FakeOCRReader(results=[(_rect(0, 0, 80, 24), "ka-01 ab 1234", 0.91)])
    ocr = PlateOCR(reader=reader)

    result = ocr.read_plate(_make_bgr_crop())

    assert isinstance(result, PlateOCRResult)
    assert result.text == "KA01AB1234"
    assert result.raw_text == "ka-01 ab 1234"
    assert result.confidence == pytest.approx(0.91)
    assert len(reader.received_images) == 1
    assert reader.received_images[0].ndim == 2
    assert reader.received_images[0].dtype == np.uint8

    with pytest.raises(FrozenInstanceError):
        result.text = "OTHER"  # type: ignore[misc]


def test_read_plate_valid_grayscale_image() -> None:
    reader = FakeOCRReader(results=[(_rect(2, 2, 60, 22), "o0-i1", 0.88)])
    ocr = PlateOCR(reader=reader, apply_threshold=True)

    result = ocr.read_plate(_make_gray_crop())

    assert result.text == "O0I1"
    assert result.raw_text == "o0-i1"
    assert result.confidence == pytest.approx(0.88)
    processed = reader.received_images[0]
    assert processed.ndim == 2
    assert set(np.unique(processed)).issubset({0, 255})


def test_preprocessing_can_be_disabled() -> None:
    reader = FakeOCRReader(results=[])
    gray = _make_gray_crop()
    ocr = PlateOCR(
        reader=reader,
        denoise=False,
        enhance_contrast=False,
        apply_threshold=False,
    )

    ocr.read_plate(gray)

    processed = reader.received_images[0]
    assert np.array_equal(processed, gray)
    assert processed is not gray


def test_empty_and_unreadable_ocr_results() -> None:
    for raw_results in (None, [], [(_rect(0, 0, 20, 10), "  --!!  ", 0.95)]):
        ocr = PlateOCR(reader=FakeOCRReader(results=raw_results))
        result = ocr.read_plate(_make_bgr_crop())
        assert result == PlateOCRResult(text="", confidence=None, raw_text="")


def test_same_line_candidates_ordered_left_to_right_deterministically() -> None:
    candidates = [
        (_rect(70, 6, 110, 26), "1234", 0.90),  # slight vertical tilt
        (_rect(0, 2, 28, 22), "MH", 0.80),
        (_rect(32, 4, 64, 24), "12AB", 0.85),
    ]
    for permutation in itertools.permutations(candidates):
        ocr = PlateOCR(reader=FakeOCRReader(results=list(permutation)), confidence_threshold=0.5)
        result = ocr.read_plate(_make_bgr_crop())
        assert result.text == "MH12AB1234"
        assert result.raw_text == "MH 12AB 1234"
        assert result.confidence == pytest.approx(0.85)


def test_multiline_candidates_ordered_top_to_bottom_then_left_to_right() -> None:
    candidates = [
        (_rect(42, 28, 86, 48), "1234", 0.92),  # bottom right
        (_rect(38, 2, 68, 22), "12", 0.84),  # top right
        (_rect(2, 28, 36, 48), "AB", 0.88),  # bottom left
        (_rect(4, 2, 32, 22), "MH", 0.80),  # top left
    ]
    ocr = PlateOCR(reader=FakeOCRReader(results=candidates), confidence_threshold=0.5)

    result = ocr.read_plate(_make_bgr_crop())

    assert result.text == "MH12AB1234"
    assert result.raw_text == "MH 12 AB 1234"
    assert result.confidence == pytest.approx(0.86)


def test_touching_multiline_candidates_do_not_merge_onto_one_line() -> None:
    # Line 1: y=[0, 20] (center 10), Line 2: y=[18, 38] (center 28); delta=18 > 0.5*20
    candidates = [
        (_rect(0, 18, 60, 38), "5678", 0.90),
        (_rect(20, 0, 80, 20), "DL01", 0.80),
    ]
    ocr = PlateOCR(reader=FakeOCRReader(results=candidates), confidence_threshold=0.5)

    result = ocr.read_plate(_make_bgr_crop())

    assert result.text == "DL015678"
    assert result.raw_text == "DL01 5678"


def test_confidence_filtering_and_irrelevant_detections_ignored() -> None:
    reader = FakeOCRReader(
        results=[
            (_rect(0, 0, 12, 12), "NOISE", 0.15),  # low confidence
            (_rect(15, 0, 25, 20), " - . ", 0.99),  # punctuation only
            (_rect(65, 0, 95, 20), "CD34", 0.80),  # right
            (_rect(30, 0, 60, 20), "AB12", 0.60),  # left
        ]
    )
    ocr = PlateOCR(reader=reader, confidence_threshold=0.5)

    result = ocr.read_plate(_make_bgr_crop())

    assert result.text == "AB12CD34"
    assert result.raw_text == "AB12 CD34"
    assert result.confidence == pytest.approx(0.70)

    strict_ocr = PlateOCR(
        reader=FakeOCRReader(results=[(_rect(0, 0, 30, 15), "LOW", 0.49)]),
        confidence_threshold=0.5,
    )
    assert strict_ocr.read_plate(_make_bgr_crop()) == PlateOCRResult(
        text="", confidence=None, raw_text=""
    )


@pytest.mark.parametrize(
    "bad_bbox",
    [
        [],
        None,
        "bbox",
        [[0, 0], [10, 0], [10, 10]],  # 3 points
        [[0, 0], [10, 0], [10, 10], [0, 10], [5, 5]],  # 5 points
        [[0, 0], [10], [10, 10], [0, 10]],  # malformed point
        [[True, 0], [10, 0], [10, 10], [0, 10]],  # bool coord
        [["0", 0], [10, 0], [10, 10], [0, 10]],  # string coord
        [[math.nan, 0], [10, 0], [10, 10], [0, 10]],  # NaN coord
        [[0, 0], [math.inf, 0], [10, 10], [0, 10]],  # inf coord
        [[0, 0], [0, 0], [0, 10], [0, 10]],  # zero width
        [[0, 5], [10, 5], [10, 5], [0, 5]],  # zero height
        [[0, 0], [10, 10], [20, 20], [30, 30]],  # diagonal collinear points
        [[0.1, 0.1], [0.2, 0.2], [0.3, 0.3], [0.4, 0.4]],  # float collinear noise
    ],
)
def test_malformed_candidate_bbox_raises_value_error(bad_bbox: Any) -> None:
    ocr = PlateOCR(reader=FakeOCRReader(results=[(bad_bbox, "AB12", 0.9)]))

    with pytest.raises(ValueError, match=r"Malformed OCR bbox.*at index 0"):
        ocr.read_plate(_make_bgr_crop())


def test_rotated_quadrilateral_bbox_is_accepted() -> None:
    rotated = [[10.0, 20.0], [50.0, 10.0], [54.0, 28.0], [14.0, 38.0]]
    ocr = PlateOCR(reader=FakeOCRReader(results=[(rotated, "MH12", 0.91)]))

    result = ocr.read_plate(_make_bgr_crop())

    assert result.text == "MH12"
    assert result.raw_text == "MH12"
    assert result.confidence == pytest.approx(0.91)


@pytest.mark.parametrize(
    "bad_image_and_exc",
    [
        (None, TypeError),
        ("not-an-image", TypeError),
        ([[1, 2], [3, 4]], TypeError),
        (np.array([], dtype=np.uint8), ValueError),
        (np.zeros((0, 10), dtype=np.uint8), ValueError),
        (np.zeros((10, 0, 3), dtype=np.uint8), ValueError),
        (np.zeros((10, 10, 1), dtype=np.uint8), ValueError),
        (np.zeros((10, 10, 4), dtype=np.uint8), ValueError),
        (np.zeros((1, 10, 10, 3), dtype=np.uint8), ValueError),
        (np.zeros((10, 10, 3), dtype=np.float32), ValueError),
    ],
)
def test_invalid_images_rejected(bad_image_and_exc: tuple[Any, type[Exception]]) -> None:
    bad_image, exc_type = bad_image_and_exc
    reader = FakeOCRReader()
    ocr = PlateOCR(reader=reader)

    with pytest.raises(exc_type):
        ocr.read_plate(bad_image)
    assert reader.received_images == []


@pytest.mark.parametrize(
    "bad_results",
    [
        "not-a-list",
        ["bad-entry"],
        [(_rect(0, 0, 10, 10), "AB12")],
        [(_rect(0, 0, 10, 10), "AB12", 0.9, "extra")],
        [(_rect(0, 0, 10, 10), 1234, 0.9)],
        [(_rect(0, 0, 10, 10), "AB12", -0.1)],
        [(_rect(0, 0, 10, 10), "AB12", 1.2)],
        [(_rect(0, 0, 10, 10), "AB12", math.nan)],
        [(_rect(0, 0, 10, 10), "AB12", math.inf)],
        [(_rect(0, 0, 10, 10), "AB12", True)],
        [(_rect(0, 0, 10, 10), "AB12", "0.9")],
    ],
)
def test_malformed_ocr_outputs_and_invalid_confidences_raise_value_error(
    bad_results: Any,
) -> None:
    ocr = PlateOCR(reader=FakeOCRReader(results=bad_results))

    with pytest.raises(ValueError):
        ocr.read_plate(_make_bgr_crop())


@pytest.mark.parametrize(
    "bad_confidence",
    [-0.01, 1.01, math.nan, math.inf, True, False, np.bool_(True), "0.5"],
)
def test_plate_ocr_result_rejects_invalid_confidence(bad_confidence: Any) -> None:
    with pytest.raises(ValueError, match="confidence"):
        PlateOCRResult(text="AB12", confidence=bad_confidence, raw_text="AB12")


def test_plate_ocr_result_rejects_non_string_fields() -> None:
    with pytest.raises(ValueError, match="text must be a string"):
        PlateOCRResult(text=123, confidence=0.9, raw_text="")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="raw_text must be a string"):
        PlateOCRResult(text="AB", confidence=0.9, raw_text=None)  # type: ignore[arg-type]


def test_lazy_reader_initialization_occurs_once() -> None:
    reader = FakeOCRReader(results=[])
    factory_calls: list[int] = []

    def factory() -> FakeOCRReader:
        factory_calls.append(1)
        return reader

    ocr = PlateOCR(reader_factory=factory)
    assert ocr.languages == DEFAULT_OCR_LANGUAGES == ("en",)
    assert ocr.gpu is False
    assert ocr.is_loaded is False
    assert factory_calls == []

    ocr.read_plate(_make_bgr_crop())
    assert ocr.is_loaded is True
    assert len(factory_calls) == 1

    ocr.read_plate(_make_gray_crop())
    assert len(factory_calls) == 1
    assert len(reader.received_images) == 2


def test_constructor_validates_reader_and_reader_factory() -> None:
    with pytest.raises(ValueError, match="not both"):
        PlateOCR(reader=FakeOCRReader(), reader_factory=FakeOCRReader)

    with pytest.raises(ValueError, match="callable 'readtext'"):
        PlateOCR(reader=object())

    with pytest.raises(ValueError, match="callable 'readtext'"):
        PlateOCR(reader=SimpleNamespace(readtext="not-callable"))

    with pytest.raises(ValueError, match="reader_factory must be callable"):
        PlateOCR(reader_factory="not-callable")  # type: ignore[arg-type]


def test_reader_init_and_runtime_errors_are_surfaced() -> None:
    def failing_factory() -> Any:
        raise OSError("model cache unavailable")

    init_fail = PlateOCR(reader_factory=failing_factory)
    with pytest.raises(RuntimeError, match="Failed to initialize EasyOCR reader"):
        init_fail.read_plate(_make_bgr_crop())
    assert init_fail.is_loaded is False

    run_fail = PlateOCR(reader=FakeOCRReader(error=RuntimeError("ocr engine crash")))
    with pytest.raises(RuntimeError, match="License plate OCR failed: ocr engine crash"):
        run_fail.read_plate(_make_bgr_crop())


def test_input_images_are_not_modified() -> None:
    bgr = _make_bgr_crop()
    bgr_copy = bgr.copy()
    gray = _make_gray_crop()
    gray_copy = gray.copy()

    ocr = PlateOCR(
        reader=FakeOCRReader(results=[(_rect(0, 0, 40, 20), "AB12", 0.9)]),
        denoise=True,
        enhance_contrast=True,
        apply_threshold=True,
    )
    ocr.read_plate(bgr)
    ocr.read_plate(gray)

    assert np.array_equal(bgr, bgr_copy)
    assert np.array_equal(gray, gray_copy)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"languages": "en"},
        {"languages": []},
        {"languages": [" "]},
        {"languages": [123]},
        {"gpu": "yes"},
        {"denoise": 1},
        {"enhance_contrast": 0},
        {"apply_threshold": "true"},
        {"confidence_threshold": -0.1},
        {"confidence_threshold": 1.1},
        {"confidence_threshold": math.nan},
        {"confidence_threshold": True},
    ],
)
def test_invalid_ocr_configuration_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        PlateOCR(**kwargs)
