"""End-to-end pipeline orchestration and result aggregation."""

from src.processing.vehicle_pipeline import (
    FrameReader,
    VehicleProcessingPipeline,
    VehicleRecord,
    crop_region,
    match_plate_to_vehicle,
)

__all__ = [
    "FrameReader",
    "VehicleProcessingPipeline",
    "VehicleRecord",
    "crop_region",
    "match_plate_to_vehicle",
]
