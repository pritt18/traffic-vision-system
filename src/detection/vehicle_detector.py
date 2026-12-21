"""Vehicle detection module backed by Ultralytics YOLO."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.config import VALID_DEVICES, VALID_VEHICLE_CLASSES

DEFAULT_MODEL_PATH = "yolov8n.pt"

COCO_VEHICLE_CLASSES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
VEHICLE_CLASS_IDS: tuple[int, ...] = tuple(COCO_VEHICLE_CLASSES.keys())

ModelLoader = Callable[[str], Any]


@dataclass(frozen=True)
class Detection:
    """Immutable representation of a single detected vehicle."""

    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str

    def __post_init__(self) -> None:
        if isinstance(self.bbox, (str, bytes, bytearray)) or not isinstance(
            self.bbox, Sequence
        ):
            raise ValueError(
                f"bbox must be a 4-element sequence of finite numbers, got {self.bbox!r}."
            )
        if len(self.bbox) != 4:
            raise ValueError(f"bbox must contain 4 coordinates, got {self.bbox!r}.")

        coords: list[float] = []
        for coord in self.bbox:
            if isinstance(coord, (bool, np.bool_, str, bytes, bytearray)):
                raise ValueError(
                    f"bbox coordinates must be numeric, got {self.bbox!r}."
                )
            try:
                numeric_coord = float(coord)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"bbox coordinates must be numeric, got {self.bbox!r}."
                ) from exc
            if not math.isfinite(numeric_coord):
                raise ValueError(
                    f"bbox coordinates must be finite, got {self.bbox!r}."
                )
            coords.append(numeric_coord)

        x1, y1, x2, y2 = coords
        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                f"bbox must satisfy x2 > x1 and y2 > y1, got {self.bbox!r}."
            )
        object.__setattr__(self, "bbox", (x1, y1, x2, y2))

        if isinstance(self.confidence, (bool, np.bool_, str, bytes, bytearray)):
            raise ValueError(
                f"confidence must be a finite number, got {self.confidence!r}."
            )
        try:
            confidence = float(self.confidence)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"confidence must be a finite number, got {self.confidence!r}."
            ) from exc
        if not math.isfinite(confidence):
            raise ValueError(
                f"confidence must be a finite number, got {self.confidence!r}."
            )
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                f"confidence must be between 0.0 and 1.0, got {confidence!r}."
            )
        object.__setattr__(self, "confidence", confidence)

        if isinstance(self.class_id, (bool, np.bool_)) or not isinstance(
            self.class_id, (int, np.integer)
        ):
            raise ValueError(
                f"class_id must be an integer, got {self.class_id!r}."
            )
        class_id = int(self.class_id)
        if class_id not in COCO_VEHICLE_CLASSES:
            raise ValueError(
                f"Unsupported vehicle class_id {class_id!r}. "
                f"Expected one of: {', '.join(str(k) for k in VEHICLE_CLASS_IDS)}."
            )
        object.__setattr__(self, "class_id", class_id)

        if not isinstance(self.class_name, str):
            raise ValueError(
                f"class_name must be a string, got {self.class_name!r}."
            )
        normalized_name = self.class_name.strip().lower()
        expected_name = COCO_VEHICLE_CLASSES[class_id]
        if normalized_name not in VALID_VEHICLE_CLASSES or normalized_name != expected_name:
            raise ValueError(
                f"class_name {self.class_name!r} does not match class_id "
                f"{class_id} ({expected_name!r})."
            )
        object.__setattr__(self, "class_name", normalized_name)


def _validate_frame(frame: np.ndarray) -> None:
    """Ensure input is a non-empty 3-channel BGR NumPy image."""
    if not isinstance(frame, np.ndarray):
        raise TypeError(f"frame must be a numpy.ndarray, got {type(frame).__name__}.")
    if frame.size == 0:
        raise ValueError("frame must not be empty.")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(
            f"frame must have shape (height, width, 3), got {frame.shape!r}."
        )
    if frame.shape[0] <= 0 or frame.shape[1] <= 0:
        raise ValueError(
            f"frame height and width must be positive, got {frame.shape!r}."
        )


def _to_numpy(value: Any) -> np.ndarray:
    """Convert a tensor-like or array-like object to a NumPy array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _default_model_loader(model_path: str) -> Any:
    """Lazily import Ultralytics and instantiate a YOLO model."""
    from ultralytics import YOLO

    return YOLO(model_path)


def _parse_class_id(raw_value: Any) -> int | None:
    """Return a supported COCO vehicle class ID, or None if invalid/unsupported."""
    if isinstance(raw_value, (bool, np.bool_)):
        return None
    try:
        numeric = float(raw_value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or not numeric.is_integer():
        return None
    class_id = int(numeric)
    if class_id not in COCO_VEHICLE_CLASSES:
        return None
    return class_id


def _parse_confidence(raw_value: Any) -> float | None:
    """Return a valid confidence value in [0.0, 1.0], or None if invalid."""
    if isinstance(raw_value, (bool, np.bool_)):
        return None
    try:
        confidence = float(raw_value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        return None
    return confidence


def _parse_bbox(raw_box: Any) -> tuple[float, float, float, float] | None:
    """Return a valid (x1, y1, x2, y2) tuple, or None if malformed."""
    try:
        values = np.asarray(raw_box, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if values.size != 4:
        return None
    x1, y1, x2, y2 = (float(v) for v in values)
    if not all(math.isfinite(coord) for coord in (x1, y1, x2, y2)):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _parse_results(results: Any) -> list[Detection]:
    """Convert raw Ultralytics prediction results into validated Detection items."""
    if not results:
        return []

    first_result = results[0]
    boxes = getattr(first_result, "boxes", None)
    if boxes is None:
        return []

    raw_xyxy = getattr(boxes, "xyxy", None)
    raw_conf = getattr(boxes, "conf", None)
    raw_cls = getattr(boxes, "cls", None)
    if raw_xyxy is None or raw_conf is None or raw_cls is None:
        return []

    try:
        xyxy_array = _to_numpy(raw_xyxy)
        conf_array = _to_numpy(raw_conf).reshape(-1)
        cls_array = _to_numpy(raw_cls).reshape(-1)
    except (TypeError, ValueError):
        return []

    if xyxy_array.ndim != 2 or xyxy_array.shape[1] != 4:
        return []

    num_boxes = int(xyxy_array.shape[0])
    num_conf = int(conf_array.shape[0])
    num_cls = int(cls_array.shape[0])
    if not (num_boxes == num_conf == num_cls):
        raise ValueError(
            "Inconsistent YOLO result lengths: "
            f"boxes={num_boxes}, conf={num_conf}, cls={num_cls}."
        )
    if num_boxes == 0:
        return []

    names_map = getattr(first_result, "names", None)
    detections: list[Detection] = []

    for raw_box, raw_confidence, raw_class_id in zip(xyxy_array, conf_array, cls_array):
        class_id = _parse_class_id(raw_class_id)
        if class_id is None:
            continue

        confidence = _parse_confidence(raw_confidence)
        if confidence is None:
            continue

        bbox = _parse_bbox(raw_box)
        if bbox is None:
            continue

        canonical_name = COCO_VEHICLE_CLASSES[class_id]
        if isinstance(names_map, dict) and class_id in names_map:
            candidate = str(names_map[class_id]).strip().lower()
            if candidate != canonical_name:
                continue
        class_name = canonical_name

        detections.append(
            Detection(
                bbox=bbox,
                confidence=confidence,
                class_id=class_id,
                class_name=class_name,
            )
        )

    return detections


class VehicleDetector:
    """Lazy-loading vehicle detector using Ultralytics YOLO models."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        confidence_threshold: float = 0.25,
        image_size: int = 640,
        device: str = "auto",
        model: Any | None = None,
        model_loader: ModelLoader | None = None,
    ) -> None:
        """Initialize detector configuration without loading model weights.

        Args:
            model_path: Model weights filename or path (default: ``yolov8n.pt``).
            confidence_threshold: Minimum confidence score in ``[0.0, 1.0]``.
            image_size: Square inference image size passed to Ultralytics.
            device: Target execution device (``auto``, ``cpu``, or ``cuda``).
            model: Optional pre-initialized model object (useful for testing).
            model_loader: Optional callable accepting ``str(model_path)`` and
                returning a YOLO-compatible model instance. Called lazily once.
        """
        raw_path = str(model_path).strip()
        if not raw_path:
            raise ValueError("model_path must not be empty.")

        if (
            isinstance(confidence_threshold, bool)
            or not isinstance(confidence_threshold, (int, float))
            or not math.isfinite(confidence_threshold)
            or not 0.0 <= float(confidence_threshold) <= 1.0
        ):
            raise ValueError(
                "confidence_threshold must be a finite number in [0.0, 1.0], "
                f"got {confidence_threshold!r}."
            )

        if (
            isinstance(image_size, bool)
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

        self.model_path = raw_path
        self.confidence_threshold = float(confidence_threshold)
        self.image_size = image_size
        self.device = normalized_device
        self._model: Any | None = model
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
        """Load and cache the YOLO model if it has not been initialized yet.

        Raises:
            RuntimeError: If model loading fails.
        """
        if self._model is None:
            try:
                self._model = self._model_loader(self.model_path)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load YOLO model from '{self.model_path}': {exc}"
                ) from exc
        return self._model

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect vehicles in a single OpenCV BGR frame.

        The input frame is never modified in place.

        Args:
            frame: Non-empty NumPy array with shape ``(height, width, 3)``.

        Returns:
            List of validated ``Detection`` objects for the four supported
            vehicle classes (``car``, ``motorcycle``, ``bus``, ``truck``).

        Raises:
            TypeError: If ``frame`` is not a NumPy array.
            ValueError: If ``frame`` is empty or has an invalid shape.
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
                classes=list(VEHICLE_CLASS_IDS),
                verbose=False,
            )
        except Exception as exc:
            raise RuntimeError(f"Vehicle detection inference failed: {exc}") from exc

        return _parse_results(results)
