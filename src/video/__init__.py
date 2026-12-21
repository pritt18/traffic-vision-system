"""Video ingestion and frame sampling package."""

from src.video.reader import (
    VideoFrame,
    VideoMetadata,
    get_video_metadata,
    iter_video_frames,
)

__all__ = [
    "VideoFrame",
    "VideoMetadata",
    "get_video_metadata",
    "iter_video_frames",
]
