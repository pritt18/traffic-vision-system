"""Unit and integration tests for src.video.reader."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from src.video import (
    VideoFrame,
    VideoMetadata,
    get_video_metadata,
    iter_video_frames,
)


class FakeVideoCapture:
    """Minimal mock of cv2.VideoCapture for codec-independent testing."""

    def __init__(
        self,
        *,
        opened: bool = True,
        fps: float = 30.0,
        frame_count: float = 90.0,
        width: float = 1280.0,
        height: float = 720.0,
        frames: list[np.ndarray] | None = None,
        read_error: Exception | None = None,
    ) -> None:
        self._opened = opened
        self._props: dict[int, float] = {
            cv2.CAP_PROP_FPS: fps,
            cv2.CAP_PROP_FRAME_COUNT: frame_count,
            cv2.CAP_PROP_FRAME_WIDTH: width,
            cv2.CAP_PROP_FRAME_HEIGHT: height,
        }
        self._frames = list(frames) if frames is not None else []
        self._cursor = 0
        self._read_error = read_error
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def get(self, prop_id: int) -> float:
        return self._props.get(prop_id, 0.0)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._read_error is not None:
            raise self._read_error
        if self._cursor >= len(self._frames):
            return False, None
        frame = self._frames[self._cursor]
        self._cursor += 1
        return True, frame

    def release(self) -> None:
        self.released = True


def _make_dummy_video_file(tmp_path: Path, name: str = "sample.mp4") -> Path:
    path = tmp_path / name
    path.write_bytes(b"placeholder")
    return path


def _make_frames(count: int, height: int = 8, width: int = 12) -> list[np.ndarray]:
    return [np.full((height, width, 3), fill_value=i % 256, dtype=np.uint8) for i in range(count)]


def test_get_video_metadata_valid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video_path = _make_dummy_video_file(tmp_path)
    capture = FakeVideoCapture(fps=25.0, frame_count=125.0, width=1920.0, height=1080.0)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)

    metadata = get_video_metadata(video_path)

    assert isinstance(metadata, VideoMetadata)
    assert metadata.video_path == video_path.resolve()
    assert metadata.fps == 25.0
    assert metadata.total_frames == 125
    assert metadata.duration_seconds == pytest.approx(5.0)
    assert metadata.width == 1920
    assert metadata.height == 1080
    assert capture.released is True

    with pytest.raises(FrozenInstanceError):
        metadata.fps = 60.0  # type: ignore[misc]


def test_missing_video_file_raises(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.mp4"

    with pytest.raises(FileNotFoundError, match="Video file not found"):
        get_video_metadata(missing)

    with pytest.raises(FileNotFoundError, match="Video file not found"):
        iter_video_frames(missing)


def test_directory_path_raises_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a file"):
        get_video_metadata(tmp_path)

    with pytest.raises(ValueError, match="not a file"):
        iter_video_frames(tmp_path)


def test_unreadable_video_raises_and_releases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video_path = _make_dummy_video_file(tmp_path, "corrupt.mp4")
    capture = FakeVideoCapture(opened=False)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)

    with pytest.raises(ValueError, match="Unable to open video file"):
        get_video_metadata(video_path)
    assert capture.released is True

    capture2 = FakeVideoCapture(opened=False)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture2)
    with pytest.raises(ValueError, match="Unable to open video file"):
        next(iter_video_frames(video_path))
    assert capture2.released is True


@pytest.mark.parametrize(
    "bad_fps",
    [0.0, -30.0, math.nan, math.inf, -math.inf],
)
def test_invalid_fps_raises_and_releases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_fps: float
) -> None:
    video_path = _make_dummy_video_file(tmp_path)
    capture = FakeVideoCapture(fps=bad_fps)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)

    with pytest.raises(ValueError, match="Invalid FPS"):
        get_video_metadata(video_path)
    assert capture.released is True


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"frame_count": -1.0}, "Invalid frame count"),
        ({"frame_count": math.nan}, "Invalid frame count"),
        ({"width": 0.0}, "Invalid frame width"),
        ({"width": -640.0}, "Invalid frame width"),
        ({"width": math.inf}, "Invalid frame width"),
        ({"height": 0.0}, "Invalid frame height"),
        ({"height": -480.0}, "Invalid frame height"),
        ({"height": math.nan}, "Invalid frame height"),
    ],
)
def test_invalid_metadata_raises_and_releases(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    kwargs: dict[str, float],
    message: str,
) -> None:
    video_path = _make_dummy_video_file(tmp_path)
    capture = FakeVideoCapture(**kwargs)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)

    with pytest.raises(ValueError, match=message):
        get_video_metadata(video_path)
    assert capture.released is True


def test_iter_video_frames_timestamps_and_interval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video_path = _make_dummy_video_file(tmp_path)
    frames = _make_frames(100)
    capture = FakeVideoCapture(fps=25.0, frame_count=100.0, width=12.0, height=8.0, frames=frames)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)

    sampled = list(iter_video_frames(video_path, sample_interval_seconds=1.0))

    assert [item.frame_index for item in sampled] == [0, 25, 50, 75]
    assert [item.timestamp_seconds for item in sampled] == pytest.approx(
        [0.0, 1.0, 2.0, 3.0]
    )
    assert all(isinstance(item, VideoFrame) for item in sampled)
    assert all(isinstance(item.frame, np.ndarray) for item in sampled)
    assert [int(item.frame[0, 0, 0]) for item in sampled] == [0, 25, 50, 75]
    assert capture.released is True


def test_iter_video_frames_fractional_interval_no_drift(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video_path = _make_dummy_video_file(tmp_path)
    # 25 fps with 0.5 s interval => targets: 0.0, 0.5, 1.0, 1.5
    # First frames meeting each target: 0 (0.00), 13 (0.52), 25 (1.00), 38 (1.52)
    frames = _make_frames(45)
    capture = FakeVideoCapture(fps=25.0, frame_count=45.0, width=12.0, height=8.0, frames=frames)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)

    sampled = list(iter_video_frames(video_path, sample_interval_seconds=0.5))

    assert [item.frame_index for item in sampled] == [0, 13, 25, 38]
    assert [item.timestamp_seconds for item in sampled] == pytest.approx(
        [0 / 25, 13 / 25, 25 / 25, 38 / 25]
    )
    assert capture.released is True


def test_iter_video_frames_interval_smaller_than_frame_period(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video_path = _make_dummy_video_file(tmp_path)
    frames = _make_frames(5)
    capture = FakeVideoCapture(fps=10.0, frame_count=5.0, width=12.0, height=8.0, frames=frames)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)

    sampled = list(iter_video_frames(video_path, sample_interval_seconds=0.01))

    assert [item.frame_index for item in sampled] == [0, 1, 2, 3, 4]
    assert capture.released is True


@pytest.mark.parametrize(
    "bad_interval",
    [0, 0.0, -0.5, math.nan, math.inf, -math.inf, True, False, "1.0"],
)
def test_invalid_sampling_interval_raises_eagerly(
    tmp_path: Path, bad_interval: Any
) -> None:
    video_path = _make_dummy_video_file(tmp_path)

    with pytest.raises(ValueError, match="sample_interval_seconds"):
        iter_video_frames(video_path, sample_interval_seconds=bad_interval)


def test_empty_video_handling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video_path = _make_dummy_video_file(tmp_path, "empty.mp4")

    meta_capture = FakeVideoCapture(fps=30.0, frame_count=0.0, width=640.0, height=480.0, frames=[])
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: meta_capture)
    metadata = get_video_metadata(video_path)
    assert metadata.total_frames == 0
    assert metadata.duration_seconds == 0.0
    assert meta_capture.released is True

    stream_capture = FakeVideoCapture(fps=30.0, frame_count=0.0, width=640.0, height=480.0, frames=[])
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: stream_capture)
    assert list(iter_video_frames(video_path, sample_interval_seconds=1.0)) == []
    assert stream_capture.released is True


def test_early_termination_releases_capture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video_path = _make_dummy_video_file(tmp_path)
    frames = _make_frames(120)
    capture = FakeVideoCapture(fps=30.0, frame_count=120.0, width=12.0, height=8.0, frames=frames)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)

    gen = iter_video_frames(video_path, sample_interval_seconds=1.0)
    first = next(gen)
    assert first.frame_index == 0
    assert capture.released is False

    gen.close()
    assert capture.released is True


def test_unexpected_read_error_propagates_and_releases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video_path = _make_dummy_video_file(tmp_path)
    capture = FakeVideoCapture(
        fps=30.0,
        frame_count=10.0,
        width=12.0,
        height=8.0,
        read_error=RuntimeError("decoder failure"),
    )
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)

    with pytest.raises(RuntimeError, match="decoder failure"):
        list(iter_video_frames(video_path))
    assert capture.released is True


def test_synthetic_video_integration(tmp_path: Path) -> None:
    video_path = tmp_path / "synthetic.avi"
    width, height, fps, total_frames = 64, 48, 10.0, 25
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG VideoWriter backend is unavailable in this environment.")

    try:
        for i in range(total_frames):
            frame = np.full((height, width, 3), fill_value=i * 10, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()

    metadata = get_video_metadata(video_path)
    assert metadata.width == width
    assert metadata.height == height
    assert metadata.fps == pytest.approx(fps)
    assert metadata.total_frames == total_frames
    assert metadata.duration_seconds == pytest.approx(total_frames / fps)

    sampled = list(iter_video_frames(video_path, sample_interval_seconds=1.0))
    assert [item.frame_index for item in sampled] == [0, 10, 20]
    assert [item.timestamp_seconds for item in sampled] == pytest.approx([0.0, 1.0, 2.0])
    assert all(item.frame.shape == (height, width, 3) for item in sampled)
