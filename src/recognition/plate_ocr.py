"""Number-plate OCR and text normalization backed by EasyOCR.

Note on separation of concerns:
    ``LicensePlateDetector`` localizes plate regions inside a traffic frame,
    while ``PlateOCR`` reads text from an already-cropped plate image.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_OCR_LANGUAGES: tuple[str, ...] = ("en",)
_NON_ALNUM_PATTERN = re.compile(r"[^A-Z0-9]")
_LINE_VERTICAL_TOLERANCE = 0.5
_MIN_POLYGON_AREA = 1e-6

ReaderFactory = Callable[[], Any]


@dataclass(frozen=True)
class _OCRCandidate:
    """Internal validated OCR candidate with axis-aligned bbox bounds."""

    raw_text: str
    normalized_text: str
    confidence: float
    min_x: float
    min_y: float
    max_x: float
    max_y: float

    @property
    def center_y(self) -> float:
        return (self.min_y + self.max_y) / 2.0

    @property
    def height(self) -> float:
        return self.max_y - self.min_y


def _parse_candidate_bbox(
    raw_bbox: Any, index: int
) -> tuple[float, float, float, float]:
    """Validate an EasyOCR 4-point polygon bbox and return its axis-aligned bounds."""
    if isinstance(raw_bbox, (str, bytes, bytearray)) or not isinstance(
        raw_bbox, Sequence
    ):
        raise ValueError(
            f"Malformed OCR bbox at index {index}: expected 4-point sequence."
        )
    if len(raw_bbox) != 4:
        raise ValueError(
            f"Malformed OCR bbox at index {index}: expected 4 corner points, "
            f"got {len(raw_bbox)}."
        )

    xs: list[float] = []
    ys: list[float] = []
    for point_index, point in enumerate(raw_bbox):
        if isinstance(point, (str, bytes, bytearray)) or not isinstance(point, Sequence):
            raise ValueError(
                f"Malformed OCR bbox point {point_index} at index {index}: "
                "expected (x, y) pair."
            )
        if len(point) != 2:
            raise ValueError(
                f"Malformed OCR bbox point {point_index} at index {index}: "
                f"expected 2 coordinates, got {len(point)}."
            )
        raw_x, raw_y = point
        for coord_name, raw_coord in (("x", raw_x), ("y", raw_y)):
            if isinstance(raw_coord, (bool, np.bool_, str, bytes, bytearray)):
                raise ValueError(
                    f"Malformed OCR bbox {coord_name} coordinate at index {index}: "
                    f"{raw_coord!r}."
                )
        try:
            x_val = float(raw_x)
            y_val = float(raw_y)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Malformed OCR bbox coordinates at index {index}: {point!r}."
            ) from exc
        if not (math.isfinite(x_val) and math.isfinite(y_val)):
            raise ValueError(
                f"Malformed OCR bbox coordinates at index {index}: non-finite value."
            )
        xs.append(x_val)
        ys.append(y_val)

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if max_x <= min_x or max_y <= min_y:
        raise ValueError(
            f"Malformed OCR bbox at index {index}: degenerate zero-area polygon."
        )
    area = (
        abs(sum(xs[i] * ys[(i + 1) % 4] - xs[(i + 1) % 4] * ys[i] for i in range(4)))
        / 2.0
    )
    if not math.isfinite(area) or area <= _MIN_POLYGON_AREA:
        raise ValueError(
            f"Malformed OCR bbox at index {index}: degenerate zero-area polygon."
        )
    return (min_x, min_y, max_x, max_y)


def _order_candidates(candidates: Sequence[_OCRCandidate]) -> list[_OCRCandidate]:
    """Sort OCR candidates deterministically in reading order (top-to-bottom, left-to-right).

    Candidates are grouped onto the same text line when their vertical center
    lies within ``0.5 * max(line_mean_height, candidate.height)`` of the
    current line's mean vertical center. Within each line, candidates are sorted
    left-to-right by ``min_x``; lines are sorted top-to-bottom by mean
    ``center_y``.
    """
    initial = sorted(
        candidates,
        key=lambda c: (c.center_y, c.min_x, c.normalized_text, c.raw_text),
    )

    lines: list[list[_OCRCandidate]] = []
    for candidate in initial:
        if not lines:
            lines.append([candidate])
            continue

        current_line = lines[-1]
        line_center_y = sum(item.center_y for item in current_line) / len(current_line)
        line_height = sum(item.height for item in current_line) / len(current_line)
        tolerance = _LINE_VERTICAL_TOLERANCE * max(line_height, candidate.height)

        if abs(candidate.center_y - line_center_y) <= tolerance:
            current_line.append(candidate)
        else:
            lines.append([candidate])

    for line in lines:
        line.sort(key=lambda c: (c.min_x, c.center_y, c.normalized_text, c.raw_text))

    lines.sort(
        key=lambda line: (
            sum(item.center_y for item in line) / len(line),
            line[0].min_x,
        )
    )

    return [candidate for line in lines for candidate in line]


def normalize_plate_text(text: str) -> str:
    """Normalize raw OCR text into uppercase ASCII letters and digits.

    - Converts characters to uppercase.
    - Removes whitespace, common separators (spaces, hyphens, dots, slashes),
      and unsupported punctuation.
    - Preserves ASCII letters (A-Z) and digits (0-9) without character
      substitutions (e.g., never rewrites ``O`` to ``0`` or ``I`` to ``1``).
    - Does not enforce a region-specific registration pattern.

    Returns an empty string when no alphanumeric characters remain.
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}.")
    return _NON_ALNUM_PATTERN.sub("", text.upper())


def _validate_confidence(confidence: Any) -> float:
    """Validate a finite confidence value in [0.0, 1.0]."""
    if isinstance(confidence, (bool, np.bool_, str, bytes, bytearray)):
        raise ValueError(
            f"confidence must be a finite number in [0.0, 1.0], got {confidence!r}."
        )
    try:
        numeric = float(confidence)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"confidence must be a finite number in [0.0, 1.0], got {confidence!r}."
        ) from exc
    if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
        raise ValueError(
            f"confidence must be a finite number in [0.0, 1.0], got {numeric!r}."
        )
    return numeric


def _validate_plate_image(image: np.ndarray) -> None:
    """Validate that input is a non-empty uint8 grayscale or BGR NumPy image."""
    if not isinstance(image, np.ndarray):
        raise TypeError(f"image must be a numpy.ndarray, got {type(image).__name__}.")
    if image.size == 0:
        raise ValueError("image must not be empty.")
    if image.dtype != np.uint8:
        raise ValueError(f"image dtype must be uint8, got {image.dtype}.")
    if image.ndim == 2:
        if image.shape[0] <= 0 or image.shape[1] <= 0:
            raise ValueError(
                f"image height and width must be positive, got {image.shape!r}."
            )
        return
    if image.ndim == 3 and image.shape[2] == 3:
        if image.shape[0] <= 0 or image.shape[1] <= 0:
            raise ValueError(
                f"image height and width must be positive, got {image.shape!r}."
            )
        return
    raise ValueError(
        "image must have shape (height, width) or (height, width, 3), "
        f"got {image.shape!r}."
    )


def _preprocess_plate_image(
    image: np.ndarray,
    *,
    denoise: bool,
    enhance_contrast: bool,
    apply_threshold: bool,
) -> np.ndarray:
    """Preprocess a validated plate crop without modifying the input array.

    OpenCV is imported lazily so importing ``src.recognition`` remains light.
    """
    import cv2

    if image.ndim == 3:
        processed = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        processed = image.copy()

    if denoise:
        processed = cv2.bilateralFilter(processed, d=5, sigmaColor=50, sigmaSpace=50)

    if enhance_contrast:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        processed = clahe.apply(processed)

    if apply_threshold:
        processed = cv2.adaptiveThreshold(
            processed,
            maxValue=255,
            adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            thresholdType=cv2.THRESH_BINARY,
            blockSize=11,
            C=2,
        )

    return processed


@dataclass(frozen=True)
class PlateOCRResult:
    """Immutable result produced by license-plate OCR."""

    text: str
    confidence: float | None = None
    raw_text: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise ValueError(f"text must be a string, got {type(self.text).__name__}.")
        if not isinstance(self.raw_text, str):
            raise ValueError(
                f"raw_text must be a string, got {type(self.raw_text).__name__}."
            )
        if self.confidence is not None:
            object.__setattr__(
                self, "confidence", _validate_confidence(self.confidence)
            )


def _parse_ocr_results(
    raw_results: Any, confidence_threshold: float
) -> PlateOCRResult:
    """Filter, validate, combine, and normalize EasyOCR ``readtext`` outputs."""
    if raw_results is None:
        return PlateOCRResult(text="", confidence=None, raw_text="")

    if isinstance(raw_results, (str, bytes, bytearray)) or not isinstance(
        raw_results, Sequence
    ):
        raise ValueError(
            "Malformed OCR output: expected a sequence of (bbox, text, confidence) "
            f"entries, got {type(raw_results).__name__}."
        )

    if len(raw_results) == 0:
        return PlateOCRResult(text="", confidence=None, raw_text="")

    candidates: list[_OCRCandidate] = []

    for index, entry in enumerate(raw_results):
        if isinstance(entry, (str, bytes, bytearray)) or not isinstance(entry, Sequence):
            raise ValueError(
                f"Malformed OCR entry at index {index}: expected 3-element sequence."
            )
        if len(entry) != 3:
            raise ValueError(
                f"Malformed OCR entry at index {index}: expected 3 elements, "
                f"got {len(entry)}."
            )
        raw_bbox, candidate_text, candidate_conf = entry
        min_x, min_y, max_x, max_y = _parse_candidate_bbox(raw_bbox, index)
        if not isinstance(candidate_text, str):
            raise ValueError(
                f"Malformed OCR text at index {index}: expected str, "
                f"got {type(candidate_text).__name__}."
            )
        confidence = _validate_confidence(candidate_conf)

        if confidence < confidence_threshold:
            continue

        normalized_candidate = normalize_plate_text(candidate_text)
        if not normalized_candidate:
            continue

        candidates.append(
            _OCRCandidate(
                raw_text=candidate_text,
                normalized_text=normalized_candidate,
                confidence=confidence,
                min_x=min_x,
                min_y=min_y,
                max_x=max_x,
                max_y=max_y,
            )
        )

    if not candidates:
        return PlateOCRResult(text="", confidence=None, raw_text="")

    ordered = _order_candidates(candidates)
    combined_raw = " ".join(item.raw_text for item in ordered)
    combined_normalized = normalize_plate_text(combined_raw)
    mean_confidence = sum(item.confidence for item in ordered) / len(ordered)

    return PlateOCRResult(
        text=combined_normalized,
        confidence=mean_confidence,
        raw_text=combined_raw,
    )


class PlateOCR:
    """Lazy-loading EasyOCR wrapper for cropped license-plate images."""

    def __init__(
        self,
        languages: Sequence[str] = DEFAULT_OCR_LANGUAGES,
        gpu: bool = False,
        confidence_threshold: float = 0.25,
        denoise: bool = True,
        enhance_contrast: bool = True,
        apply_threshold: bool = False,
        reader: Any | None = None,
        reader_factory: ReaderFactory | None = None,
    ) -> None:
        """Initialize OCR configuration without loading EasyOCR eagerly.

        Args:
            languages: Non-empty sequence of EasyOCR language codes
                (default: ``("en",)``).
            gpu: Whether EasyOCR should attempt GPU execution.
            confidence_threshold: Minimum candidate confidence in ``[0.0, 1.0]``.
            denoise: Apply bilateral filtering to reduce noise.
            enhance_contrast: Apply CLAHE local contrast enhancement.
            apply_threshold: Apply adaptive Gaussian thresholding.
            reader: Optional pre-built OCR reader exposing a callable
                ``readtext(image)`` method. Mutually exclusive with
                ``reader_factory``.
            reader_factory: Optional lazy callable returning an OCR reader.
                Mutually exclusive with ``reader``.
        """
        if isinstance(languages, (str, bytes, bytearray)) or not isinstance(
            languages, Sequence
        ):
            raise ValueError(
                "languages must be a non-empty sequence of language codes, "
                f"got {type(languages).__name__}."
            )
        cleaned_languages: list[str] = []
        for lang in languages:
            if not isinstance(lang, str) or not lang.strip():
                raise ValueError(
                    f"Each language code must be a non-empty string, got {lang!r}."
                )
            cleaned_languages.append(lang.strip())
        if not cleaned_languages:
            raise ValueError("languages must not be empty.")

        for flag_name, flag_value in (
            ("gpu", gpu),
            ("denoise", denoise),
            ("enhance_contrast", enhance_contrast),
            ("apply_threshold", apply_threshold),
        ):
            if not isinstance(flag_value, bool):
                raise ValueError(
                    f"{flag_name} must be a bool, got {type(flag_value).__name__}."
                )

        if reader is not None and reader_factory is not None:
            raise ValueError(
                "Provide either 'reader' or 'reader_factory', not both."
            )
        if reader is not None and not callable(getattr(reader, "readtext", None)):
            raise ValueError(
                "reader must provide a callable 'readtext' method."
            )
        if reader_factory is not None and not callable(reader_factory):
            raise ValueError("reader_factory must be callable.")

        self.languages = tuple(cleaned_languages)
        self.gpu = gpu
        self.confidence_threshold = _validate_confidence(confidence_threshold)
        self.denoise = denoise
        self.enhance_contrast = enhance_contrast
        self.apply_threshold = apply_threshold
        self._reader: Any | None = reader
        self._reader_factory: ReaderFactory = (
            reader_factory
            if reader_factory is not None
            else self._default_reader_factory
        )

    def _default_reader_factory(self) -> Any:
        """Lazily import EasyOCR and initialize the reader."""
        import easyocr

        return easyocr.Reader(list(self.languages), gpu=self.gpu)

    @property
    def is_loaded(self) -> bool:
        """Return whether the underlying OCR reader has been initialized."""
        return self._reader is not None

    def load_reader(self) -> Any:
        """Initialize and cache the OCR reader if not yet loaded.

        Raises:
            RuntimeError: If OCR reader initialization fails.
        """
        if self._reader is None:
            try:
                self._reader = self._reader_factory()
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to initialize EasyOCR reader: {exc}"
                ) from exc
        return self._reader

    def read_plate(self, image: np.ndarray) -> PlateOCRResult:
        """Preprocess a cropped plate image and recognize its text.

        The input image is never modified in place.

        Args:
            image: Non-empty ``uint8`` NumPy array with shape
                ``(height, width)`` (grayscale) or ``(height, width, 3)`` (BGR).

        Returns:
            A frozen ``PlateOCRResult`` containing normalized ``text``,
            optional mean ``confidence``, and ``raw_text``. Returns empty
            strings and ``confidence=None`` when no readable text meets the
            configured threshold.

        Raises:
            TypeError: If ``image`` is not a NumPy array.
            ValueError: If ``image`` is invalid/empty or OCR output is malformed.
            RuntimeError: If OCR reader loading or inference fails.
        """
        _validate_plate_image(image)
        processed = _preprocess_plate_image(
            image,
            denoise=self.denoise,
            enhance_contrast=self.enhance_contrast,
            apply_threshold=self.apply_threshold,
        )
        reader = self.load_reader()

        try:
            raw_results = reader.readtext(processed)
        except Exception as exc:
            raise RuntimeError(f"License plate OCR failed: {exc}") from exc

        return _parse_ocr_results(raw_results, self.confidence_threshold)
