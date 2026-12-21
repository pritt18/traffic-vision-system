"""Reusable OpenCV video metadata extraction and frame sampling utilities."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

_TIMESTAMP_EPSILON = 1e-9


@dataclass(frozen=True)
class VideoMetadata:
    """Validated metadata describing a video file."""

    video_path: Path
    fps: float
    total_frames: int
    duration_seconds: float
    width: int
    height: int


@dataclass(frozen=True)
class VideoFrame:
    """A single decoded video frame sampled from a stream."""

    frame_index: int
    timestamp_seconds: float
    frame: np.ndarray


def _validate_video_path(video_path: str | Path) -> Path:
    """Validate that the video path exists and points to a regular file."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Video path is not a file: {path}")
    return path.resolve()


def _validate_sample_interval(sample_interval_seconds: float) -> float:
    """Validate that the requested sampling interval is positive and finite."""
    if (
        isinstance(sample_interval_seconds, bool)
        or not isinstance(sample_interval_seconds, (int, float))
        or not math.isfinite(sample_interval_seconds)
        or sample_interval_seconds <= 0.0
    ):
        raise ValueError(
            "sample_interval_seconds must be a positive finite number, "
            f"got {sample_interval_seconds!r}."
        )
    return float(sample_interval_seconds)


@contextmanager
def _open_capture(video_path: Path) -> Iterator[cv2.VideoCapture]:
    """Open a cv2.VideoCapture resource and guarantee release on exit."""
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")
        yield capture
    finally:
        capture.release()


def _extract_metadata(capture: cv2.VideoCapture, video_path: Path) -> VideoMetadata:
    """Read and validate core video properties from an open capture."""
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    raw_frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    raw_width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    raw_height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"Invalid FPS ({fps}) for video: {video_path}")
    if not math.isfinite(raw_frames) or raw_frames < 0.0:
        raise ValueError(f"Invalid frame count ({raw_frames}) for video: {video_path}")
    if not math.isfinite(raw_width) or raw_width <= 0.0:
        raise ValueError(f"Invalid frame width ({raw_width}) for video: {video_path}")
    if not math.isfinite(raw_height) or raw_height <= 0.0:
        raise ValueError(f"Invalid frame height ({raw_height}) for video: {video_path}")

    total_frames = int(round(raw_frames))
    width = int(round(raw_width))
    height = int(round(raw_height))
    duration_seconds = total_frames / fps if total_frames > 0 else 0.0

    if not math.isfinite(duration_seconds):
        raise ValueError(
            f"Computed duration is not finite for video: {video_path}"
        )

    return VideoMetadata(
        video_path=video_path,
        fps=fps,
        total_frames=total_frames,
        duration_seconds=duration_seconds,
        width=width,
        height=height,
    )


def get_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Inspect a video file and return its validated metadata.

    Args:
        video_path: Path to the input video file.

    Returns:
        A frozen ``VideoMetadata`` instance.

    Raises:
        FileNotFoundError: If ``video_path`` does not exist.
        ValueError: If the path is not a file, cannot be opened, or has
            invalid/unusable metadata.
    """
    resolved_path = _validate_video_path(video_path)
    with _open_capture(resolved_path) as capture:
        return _extract_metadata(capture, resolved_path)


def _stream_frames(
    video_path: Path, sample_interval_seconds: float
) -> Iterator[VideoFrame]:
    """Sequentially decode and yield sampled frames from ``video_path``."""
    with _open_capture(video_path) as capture:
        metadata = _extract_metadata(capture, video_path)
        frame_index = 0
        sample_index = 0
        next_sample_time = 0.0

        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break

            timestamp_seconds = frame_index / metadata.fps
            if timestamp_seconds + _TIMESTAMP_EPSILON >= next_sample_time:
                yield VideoFrame(
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    frame=frame,
                )
                while next_sample_time <= timestamp_seconds + _TIMESTAMP_EPSILON:
                    sample_index += 1
                    next_sample_time = sample_index * sample_interval_seconds

            frame_index += 1


def iter_video_frames(
    video_path: str | Path,
    sample_interval_seconds: float = 1.0,
) -> Iterator[VideoFrame]:
    """Stream sampled frames sequentially without loading the whole video.

    Arguments are validated eagerly before returning the frame generator.
    The underlying ``cv2.VideoCapture`` is released automatically when
    iteration finishes, stops early, or encounters an error.

    Args:
        video_path: Path to the input video file.
        sample_interval_seconds: Minimum interval in seconds between yielded
            frames. Defaults to ``1.0``.

    Returns:
        An iterator yielding ``VideoFrame`` objects with ``frame_index``,
        ``timestamp_seconds`` (``frame_index / fps``), and ``frame`` (NumPy
        array).

    Raises:
        FileNotFoundError: If ``video_path`` does not exist.
        ValueError: If the path is not a file, ``sample_interval_seconds`` is
            invalid, the video cannot be opened, or video metadata is invalid.
    """
    interval = _validate_sample_interval(sample_interval_seconds)
    resolved_path = _validate_video_path(video_path)
    return _stream_frames(resolved_path, interval)
