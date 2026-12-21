"""Vehicle detection package."""

from src.detection.vehicle_detector import (
    COCO_VEHICLE_CLASSES,
    DEFAULT_MODEL_PATH,
    VEHICLE_CLASS_IDS,
    Detection,
    VehicleDetector,
)

__all__ = [
    "COCO_VEHICLE_CLASSES",
    "DEFAULT_MODEL_PATH",
    "Detection",
    "VEHICLE_CLASS_IDS",
    "VehicleDetector",
]
