"""Media inspection utilities for ad images (.jpg) and videos (.mp4)."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
from PIL import Image

from config import MEDIA_DIR


@dataclass
class ExtractedVisual:
    """A single visual frame extracted for Gemini multimodal inspection."""

    ad_id: str
    label: str
    timestamp_label: str | None
    jpeg_bytes: bytes


def _resolve_media_path(media_path: str, media_dir: Path = MEDIA_DIR) -> Path | None:
    if not media_path:
        return None
    cleaned = media_path.strip().lstrip("./")
    if cleaned.startswith("dataset/media/"):
        cleaned = cleaned[len("dataset/media/") :]
    elif cleaned.startswith("media/"):
        cleaned = cleaned[len("media/") :]
    candidate = media_dir / cleaned
    if candidate.exists():
        return candidate
    # Fallback: search by filename
    name = Path(cleaned).name
    matches = list(media_dir.rglob(name))
    return matches[0] if matches else None


def _encode_pil_jpeg(img: Image.Image, max_dim: int = 768) -> bytes:
    img = img.convert("RGB")
    img.thumbnail((max_dim, max_dim))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def _format_ms(ms: int) -> str:
    sec = ms / 1000.0
    mins = int(sec // 60)
    rem = sec - mins * 60
    if abs(rem - round(rem)) < 0.05:
        return f"{mins:02d}:{int(round(rem)):02d}"
    return f"{mins:02d}:{rem:04.1f}"


def extract_ad_visuals(
    ad: dict[str, Any],
    video_segments: list[dict[str, Any]] | None = None,
    media_dir: Path = MEDIA_DIR,
) -> list[ExtractedVisual]:
    """Extract representative JPEG frames from an ad's image or video asset."""
    ad_id = ad["ad_id"]
    resolved = _resolve_media_path(ad.get("media_path") or "", media_dir)
    if resolved is None:
        return []

    suffix = resolved.suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp"}:
        with Image.open(resolved) as img:
            return [
                ExtractedVisual(
                    ad_id=ad_id,
                    label=f"{ad_id} still image ({resolved.name})",
                    timestamp_label=None,
                    jpeg_bytes=_encode_pil_jpeg(img),
                )
            ]

    if suffix in {".mp4", ".mov", ".avi"}:
        cap = cv2.VideoCapture(str(resolved))
        if not cap.isOpened():
            return []
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            duration_ms = int((frame_count / fps) * 1000) if fps > 0 else 0

            # Always sample opening (1s) + any segment midpoints from video_segment_metrics
            targets_ms: list[tuple[int, str]] = [(500, "00:00-00:01 (opening)")]
            if video_segments:
                for seg in video_segments[:3]:
                    s_ms = int(seg["segment_start_ms"])
                    e_ms = int(seg["segment_end_ms"])
                    mid_ms = (s_ms + e_ms) // 2
                    label = f"{_format_ms(s_ms)}-{_format_ms(e_ms)}"
                    targets_ms.append((mid_ms, label))
            elif duration_ms > 4000:
                targets_ms.append((duration_ms // 2, f"{_format_ms(duration_ms // 2)} (mid)"))

            visuals: list[ExtractedVisual] = []
            seen_sec: set[int] = set()
            for t_ms, ts_label in targets_ms:
                sec_bucket = t_ms // 1000
                if sec_bucket in seen_sec:
                    continue
                seen_sec.add(sec_bucket)
                cap.set(cv2.CAP_PROP_POS_MSEC, float(t_ms))
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                visuals.append(
                    ExtractedVisual(
                        ad_id=ad_id,
                        label=f"{ad_id} video frame @ {ts_label}",
                        timestamp_label=ts_label,
                        jpeg_bytes=_encode_pil_jpeg(pil_img),
                    )
                )
            return visuals
        finally:
            cap.release()

    return []
