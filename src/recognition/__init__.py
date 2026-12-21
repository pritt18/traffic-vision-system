"""License plate detection and recognition package."""

from src.recognition.license_plate_detector import (
    LicensePlateDetection,
    LicensePlateDetector,
)
from src.recognition.plate_ocr import (
    DEFAULT_OCR_LANGUAGES,
    PlateOCR,
    PlateOCRResult,
    ReaderFactory,
    normalize_plate_text,
)

__all__ = [
    "DEFAULT_OCR_LANGUAGES",
    "LicensePlateDetection",
    "LicensePlateDetector",
    "PlateOCR",
    "PlateOCRResult",
    "ReaderFactory",
    "normalize_plate_text",
]
