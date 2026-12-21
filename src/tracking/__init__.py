"""Multi-object vehicle tracking package."""

from src.tracking.vehicle_tracker import (
    DETECTION_INDEX_KEY,
    TrackedVehicle,
    TrackerFactory,
    VehicleTracker,
)

__all__ = [
    "DETECTION_INDEX_KEY",
    "TrackedVehicle",
    "TrackerFactory",
    "VehicleTracker",
]
