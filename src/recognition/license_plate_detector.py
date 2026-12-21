"""License plate detection module backed by Ultralytics YOLO.

Requires an explicit local license-plate detection weights file. General COCO
vehicle models (such as ``yolov8n.pt``) are not suitable for license plate
detection, and no default weights path is bundled or downloaded automatically.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.config import VALID_DEVICES
from src.detection.vehicle_detector import (
    ModelLoader,
    _default_model_loader,
    _parse_bbox,
    _parse_confidence,
    _to_numpy,
    _validate_frame,
)


def _validate_bbox(bbox: Any) -> tuple[float, float, float, float]:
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
            numeric_coord = float(coord)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"bbox coordinates must be numeric, got {bbox!r}."
            ) from exc
        if not math.isfinite(numeric_coord):
            raise ValueError(f"bbox coordinates must be finite, got {bbox!r}.")
        coords.append(numeric_coord)

    x1, y1, x2, y2 = coords
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"bbox must satisfy x2 > x1 and y2 > y1, got {bbox!r}.")
    return (x1, y1, x2, y2)


def _validate_confidence(confidence: Any) -> float:
    """Validate a finite confidence value in [0.0, 1.0]."""
    if isinstance(confidence, (bool, np.bool_, str, bytes, bytearray)):
        raise ValueError(
            f"confidence must be a finite number, got {confidence!r}."
        )
    try:
        numeric = float(confidence)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"confidence must be a finite number, got {confidence!r}."
        ) from exc
    if not math.isfinite(numeric):
        raise ValueError(
            f"confidence must be a finite number, got {confidence!r}."
        )
    if not 0.0 <= numeric <= 1.0:
        raise ValueError(
            f"confidence must be between 0.0 and 1.0, got {numeric!r}."
        )
    return numeric


@dataclass(frozen=True)
class LicensePlateDetection:
    """Immutable representation of a detected license plate region."""

    bbox: tuple[float, float, float, float]
    confidence: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "bbox", _validate_bbox(self.bbox))
        object.__setattr__(self, "confidence", _validate_confidence(self.confidence))


def _parse_plate_results(results: Any) -> list[LicensePlateDetection]:
    """Convert raw Ultralytics results into validated LicensePlateDetection items."""
    if not results:
        return []

    first_result = results[0]
    boxes = getattr(first_result, "boxes", None)
    if boxes is None:
        return []

    raw_xyxy = getattr(boxes, "xyxy", None)
    raw_conf = getattr(boxes, "conf", None)
    if raw_xyxy is None and raw_conf is None:
        return []
    if raw_xyxy is None or raw_conf is None:
        raise ValueError(
            "Malformed license plate model output: 'xyxy' and 'conf' must both be present."
        )

    try:
        xyxy_array = _to_numpy(raw_xyxy)
        conf_array = _to_numpy(raw_conf)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Malformed license plate model output arrays: {exc}"
        ) from exc

    if xyxy_array.ndim != 2 or xyxy_array.shape[1] != 4:
        raise ValueError(
            "License plate output 'xyxy' must have shape (N, 4), "
            f"got {xyxy_array.shape!r}."
        )
    if conf_array.ndim != 1:
        raise ValueError(
            "License plate output 'conf' must be 1-dimensional, "
            f"got shape {conf_array.shape!r}."
        )

    num_boxes = int(xyxy_array.shape[0])
    num_conf = int(conf_array.shape[0])
    if num_boxes != num_conf:
        raise ValueError(
            "Inconsistent license plate result lengths: "
            f"boxes={num_boxes}, conf={num_conf}."
        )
    if num_boxes == 0:
        return []

    detections: list[LicensePlateDetection] = []
    for raw_box, raw_confidence in zip(xyxy_array, conf_array):
        confidence = _parse_confidence(raw_confidence)
        if confidence is None:
            continue

        bbox = _parse_bbox(raw_box)
        if bbox is None:
            continue

        detections.append(LicensePlateDetection(bbox=bbox, confidence=confidence))

    return detections


class LicensePlateDetector:
    """Lazy-loading license plate detector backed by Ultralytics YOLO."""

    def __init__(
        self,
        model_path: str | Path,
        confidence_threshold: float = 0.25,
        image_size: int = 640,
        device: str = "auto",
        model: Any | None = None,
        model_loader: ModelLoader | None = None,
    ) -> None:
        """Initialize plate detector settings without loading model weights.

        Args:
            model_path: Explicit local path to license-plate YOLO weights.
                No default weights path is provided.
            confidence_threshold: Minimum confidence score in ``[0.0, 1.0]``.
            image_size: Square inference image size passed to Ultralytics.
            device: Target execution device (``auto``, ``cpu``, or ``cuda``).
            model: Optional pre-initialized YOLO-compatible model object.
            model_loader: Optional lazy loader accepting ``str(model_path)``.
        """
        if not isinstance(model_path, (str, Path)):
            raise ValueError(
                f"model_path must be a string or Path, got {type(model_path).__name__}."
            )
        raw_path = str(model_path).strip()
        if not raw_path:
            raise ValueError("model_path must not be empty.")

        if (
            isinstance(confidence_threshold, (bool, np.bool_))
            or not isinstance(confidence_threshold, (int, float, np.integer, np.floating))
            or not math.isfinite(float(confidence_threshold))
            or not 0.0 <= float(confidence_threshold) <= 1.0
        ):
            raise ValueError(
                "confidence_threshold must be a finite number in [0.0, 1.0], "
                f"got {confidence_threshold!r}."
            )

        if (
            isinstance(image_size, (bool, np.bool_))
            or not isinstance(image_size, int)
            or image_size <= 0
        ):
            raise ValueError(
                f"image_size must be a positive integer, got {image_size!r}."
            )

        normalized_device = device.strip().lower() if isinstance(device, str) else ""
        if normalized_device not in VALID_DEVICES:
            raise ValueError(
                f"Invalid device {device!r}. "
                f"Expected one of: {', '.join(VALID_DEVICES)}."
            )

        self.model_path = Path(raw_path).expanduser()
        self.confidence_threshold = float(confidence_threshold)
        self.image_size = image_size
        self.device = normalized_device
        self._model: Any | None = model
        self._uses_default_loader = model_loader is None
        self._model_loader: ModelLoader = (
            model_loader if model_loader is not None else _default_model_loader
        )

    @property
    def is_loaded(self) -> bool:
        """Return whether the underlying model has been initialized."""
        return self._model is not None

    def _resolve_device(self) -> str | None:
        """Map project device setting to the argument expected by Ultralytics."""
        if self.device == "auto":
            return None
        return self.device

    def load_model(self) -> Any:
        """Load and cache the license plate YOLO model if not yet initialized.

        When using the default Ultralytics loader, verifies that ``model_path``
        exists locally as a regular file before loading so no unintended remote
        model download is attempted.

        Raises:
            FileNotFoundError: If ``model_path`` does not exist when using the
                default loader.
            ValueError: If ``model_path`` is not a regular file when using the
                default loader.
            RuntimeError: If model loading fails.
        """
        if self._model is None:
            if self._uses_default_loader:
                if not self.model_path.exists():
                    raise FileNotFoundError(
                        f"License plate model weights not found: {self.model_path}"
                    )
                if not self.model_path.is_file():
                    raise ValueError(
                        f"License plate model path is not a file: {self.model_path}"
                    )
            try:
                self._model = self._model_loader(str(self.model_path))
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load license plate model from '{self.model_path}': {exc}"
                ) from exc
        return self._model

    def detect(self, frame: np.ndarray) -> list[LicensePlateDetection]:
        """Detect license plate regions in a single OpenCV BGR frame.

        The input frame is never modified in place, and no frame data is stored
        on the returned detections.

        Args:
            frame: Non-empty NumPy array with shape ``(height, width, 3)``.

        Returns:
            List of validated ``LicensePlateDetection`` objects.

        Raises:
            TypeError: If ``frame`` is not a NumPy array.
            ValueError: If ``frame`` is empty/invalid or model outputs are
                structurally malformed.
            FileNotFoundError: If default loader is used and weights are missing.
            RuntimeError: If model loading or inference fails.
        """
        _validate_frame(frame)
        model = self.load_model()

        try:
            results = model.predict(
                source=frame,
                conf=self.confidence_threshold,
                imgsz=self.image_size,
                device=self._resolve_device(),
                verbose=False,
            )
        except Exception as exc:
            raise RuntimeError(
                f"License plate detection inference failed: {exc}"
            ) from exc

        return _parse_plate_results(results)
