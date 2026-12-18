from __future__ import annotations

from pathlib import Path
from typing import Optional
from mimetypes import guess_type
from datetime import datetime, timezone

import cv2
from google import genai
from scenedetect import SceneManager, open_video
from scenedetect.detectors import AdaptiveDetector

from .ffmpeg_utils import temporary_silent_video
from .gemini_client import (
    create_gemini_client,
    get_uploaded_file_name,
    get_uploaded_video_url,
    upload_video_file,
    wait_for_uploaded_file_active,
)
from .models import Cut, FullVideoAssetResult, LocalPreprocessingResult, PreprocessingResult, VideoMetadata, WarningItem


def extract_video_metadata(video_path: Path) -> VideoMetadata:
    """Extract core video metadata (fps, frame count, resolution, duration).

    All later preprocessing steps (cut ranges, boundary checks) depend on these values,
    so failures raise immediately to reject invalid input early.
    """
    resolved_path = video_path.expanduser().resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Video file not found: {resolved_path}")

    capture = cv2.VideoCapture(str(resolved_path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {resolved_path}")

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        capture.release()

    if fps <= 0.0 or frame_count <= 0:
        raise RuntimeError(f"Invalid video metadata for: {resolved_path}")

    return VideoMetadata(
        video_path=str(resolved_path),
        fps=fps,
        frame_count=frame_count,
        duration_seconds=frame_count / fps,
        width=width,
        height=height,
    )


def _build_cuts_from_boundaries(*, boundaries: list[float], duration_seconds: float) -> list[Cut]:
    """Convert scene-start boundaries into contiguous cut intervals.

    - Only boundaries inside the video (0 < t < duration) are kept.
    - 0 s and the video end are added so the cuts cover the whole video.
    - No snapping to a timestamp grid; values are rounded to 3 decimals to remove float noise.
    """
    clean_boundaries = sorted(
        {
            round(boundary, 3)
            for boundary in boundaries
            if 0.0 < boundary < duration_seconds
        }
    )
    segment_edges = [0.0, *clean_boundaries, round(duration_seconds, 3)]
    cuts: list[Cut] = []

    for index, (start_time, end_time) in enumerate(zip(segment_edges, segment_edges[1:]), start=1):
        start_time = round(start_time, 3)
        end_time = round(end_time, 3)
        if end_time <= start_time:
            continue
        cuts.append(Cut(id=f"CUT_{index:03d}", start_time=start_time, end_time=end_time))

    if not cuts:
        return [Cut(id="CUT_001", start_time=0.0, end_time=round(duration_seconds, 3))]
    return cuts


def _detect_cuts_with_metadata(
    *,
    video_path: Path,
    metadata: VideoMetadata,
    adaptive_threshold: float,
    min_scene_len: int,
    window_width: int,
    min_content_val: float,
) -> list[Cut]:
    """Run AdaptiveDetector and return the authoritative cut boundaries."""
    video = open_video(str(video_path.expanduser().resolve()))
    scene_manager = SceneManager()
    scene_manager.add_detector(
        AdaptiveDetector(
            adaptive_threshold=adaptive_threshold,
            min_scene_len=min_scene_len,
            window_width=window_width,
            min_content_val=min_content_val,
        )
    )
    scene_manager.detect_scenes(video=video, show_progress=False)

    # start_in_scene=True returns every scene, including the first one starting at 0.0 s.
    # Boundaries are the start times of the following scenes, so the first element is dropped.
    scene_list = scene_manager.get_scene_list(start_in_scene=True)
    boundaries = [start_time.get_seconds() for start_time, _ in scene_list[1:]]
    return _build_cuts_from_boundaries(boundaries=boundaries, duration_seconds=metadata.duration_seconds)


def detect_cuts(
    video_path: Path,
    *,
    adaptive_threshold: float = 4.0,
    min_scene_len: int = 30,
    window_width: int = 2,
    min_content_val: float = 15.0,
) -> list[Cut]:
    """Detect cut boundaries in a video and return `Cut[]`.

    Default AdaptiveDetector parameters: 4.0 / 30 / 2 / 15.0.
    """
    metadata = extract_video_metadata(video_path)
    return _detect_cuts_with_metadata(
        video_path=video_path,
        metadata=metadata,
        adaptive_threshold=adaptive_threshold,
        min_scene_len=min_scene_len,
        window_width=window_width,
        min_content_val=min_content_val,
    )


def run_preprocessing(
    video_path: Path,
    *,
    adaptive_threshold: float = 4.0,
    min_scene_len: int = 30,
    window_width: int = 2,
    min_content_val: float = 15.0,
    client: Optional[genai.Client] = None,
    ffmpeg_bin: str = "ffmpeg",
    strip_audio: bool = True,
) -> PreprocessingResult:
    """Preprocessing entry point.

    Reuses `run_local_preprocessing` and adds the upload step.
    """
    local = run_local_preprocessing(
        video_path=video_path,
        adaptive_threshold=adaptive_threshold,
        min_scene_len=min_scene_len,
        window_width=window_width,
        min_content_val=min_content_val,
    )
    full_video_asset = prepare_full_video_asset(
        local=local,
        client=client,
        ffmpeg_bin=ffmpeg_bin,
        strip_audio=strip_audio,
    )
    return PreprocessingResult(
        video_metadata=local.video_metadata,
        cuts=local.cuts,
        video_url=full_video_asset.video_url,
        video_mime_type=local.video_mime_type,
    )


def run_local_preprocessing(
    video_path: Path,
    *,
    adaptive_threshold: float = 4.0,
    min_scene_len: int = 30,
    window_width: int = 2,
    min_content_val: float = 15.0,
) -> LocalPreprocessingResult:
    """Run local preprocessing only (metadata + cut detection)."""
    resolved_path = video_path.expanduser().resolve()
    metadata = extract_video_metadata(video_path)
    cuts = _detect_cuts_with_metadata(
        video_path=video_path,
        metadata=metadata,
        adaptive_threshold=adaptive_threshold,
        min_scene_len=min_scene_len,
        window_width=window_width,
        min_content_val=min_content_val,
    )
    mime_type, _ = guess_type(str(resolved_path))
    return LocalPreprocessingResult(
        video_metadata=metadata,
        cuts=cuts,
        video_path=str(resolved_path),
        video_mime_type=mime_type or "application/octet-stream",
    )


def prepare_full_video_asset(
    local: LocalPreprocessingResult,
    *,
    client: Optional[genai.Client] = None,
    ffmpeg_bin: str = "ffmpeg",
    strip_audio: bool = True,
) -> FullVideoAssetResult:
    """Upload the full video and return the canonical Stage 02 result."""
    runtime_client = client or create_gemini_client()
    video_path = Path(local.video_path)
    if strip_audio:
        with temporary_silent_video(video_path, ffmpeg_bin=ffmpeg_bin) as silent_video_path:
            uploaded_file = upload_video_file(runtime_client, silent_video_path)
            uploaded_file = wait_for_uploaded_file_active(runtime_client, uploaded_file)
    else:
        uploaded_file = upload_video_file(runtime_client, video_path)
        uploaded_file = wait_for_uploaded_file_active(runtime_client, uploaded_file)
    video_url = get_uploaded_video_url(uploaded_file)
    gemini_file_name = get_uploaded_file_name(uploaded_file)
    upload_timestamp_utc = (
        datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )
    return FullVideoAssetResult(
        local=local,
        video_url=video_url,
        gemini_file_name=gemini_file_name,
        upload_timestamp_utc=upload_timestamp_utc,
    )


def collect_local_preprocessing_warnings(
    result: LocalPreprocessingResult,
    *,
    tolerance_seconds: float = 0.01,
) -> list[WarningItem]:
    """Collect cut-integrity anomalies as warnings."""
    warnings: list[WarningItem] = []
    cuts = result.cuts
    duration = result.video_metadata.duration_seconds

    if not cuts:
        return warnings

    if cuts[0].start_time > tolerance_seconds:
        warnings.append(
            WarningItem(
                code="CUT_STARTS_AFTER_ZERO",
                severity="warning",
                message="The first cut starts after 0.0 seconds.",
                context={
                    "cut_id": cuts[0].id,
                    "first_cut_start_time": cuts[0].start_time,
                },
            )
        )

    if abs(cuts[-1].end_time - duration) > tolerance_seconds:
        warnings.append(
            WarningItem(
                code="CUT_ENDS_BEFORE_VIDEO_DURATION",
                severity="warning",
                message="The last cut does not align with the full video duration.",
                context={
                    "cut_id": cuts[-1].id,
                    "last_cut_end_time": cuts[-1].end_time,
                    "video_duration_seconds": duration,
                },
            )
        )

    for previous, current in zip(cuts, cuts[1:]):
        gap = current.start_time - previous.end_time
        if gap > tolerance_seconds:
            warnings.append(
                WarningItem(
                    code="CUT_GAP_DETECTED",
                    severity="warning",
                    message="A gap was detected between adjacent cuts.",
                    context={
                        "previous_cut_id": previous.id,
                        "next_cut_id": current.id,
                        "gap_seconds": round(gap, 6),
                    },
                )
            )
        elif gap < -tolerance_seconds:
            warnings.append(
                WarningItem(
                    code="CUT_OVERLAP_DETECTED",
                    severity="warning",
                    message="An overlap was detected between adjacent cuts.",
                    context={
                        "previous_cut_id": previous.id,
                        "next_cut_id": current.id,
                        "overlap_seconds": round(abs(gap), 6),
                    },
                )
            )

    return warnings
