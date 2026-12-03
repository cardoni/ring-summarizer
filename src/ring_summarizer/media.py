"""Video-only frame extraction (`ffmpeg -an`) and privacy-zone masking (§4.2B.2, §4.2B.5, §5.1)."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from ring_summarizer.models import PrivacyZone

FORBIDDEN_AUDIO_EXTS: frozenset[str] = frozenset(
    {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma"}
)


def build_video_only_ffmpeg_cmd(
    input_source: str,
    output_pattern: Path,
    *,
    max_seconds: int = 5,
    max_frames: int = 3,
) -> list[str]:
    if output_pattern.suffix.lower() in FORBIDDEN_AUDIO_EXTS:
        raise ValueError(
            f"Guardrail violation: audio output extension {output_pattern.suffix!r} is forbidden."
        )
    if output_pattern.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("Frame extraction output must be .jpg or .png still images.")
    if max_frames < 1 or max_frames > 5:
        raise ValueError("max_frames must be between 1 and 5.")
    if max_seconds < 1 or max_seconds > 10:
        raise ValueError("max_seconds must be between 1 and 10.")

    fps_expr = f"{max_frames}/{max_seconds}"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-t",
        str(max_seconds),
        "-i",
        input_source,
        "-an",
        "-sn",
        "-dn",
        "-vf",
        f"fps={fps_expr}",
        "-frames:v",
        str(max_frames),
        "-q:v",
        "3",
        str(output_pattern),
    ]
    assert "-an" in cmd, "Audio-stripping flag -an must always be present"
    return cmd


def extract_silent_frames_from_clip(
    input_source: str,
    dest_dir: Path,
    event_id: str,
    *,
    max_seconds: int = 5,
    max_frames: int = 3,
    timeout_seconds: int = 25,
) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(ch for ch in event_id if ch.isalnum() or ch in {"-", "_"})
    pattern = dest_dir / f"{safe_id}_frame_%02d.jpg"
    cmd = build_video_only_ffmpeg_cmd(
        input_source,
        pattern,
        max_seconds=max_seconds,
        max_frames=max_frames,
    )
    subprocess.run(cmd, check=True, capture_output=True, timeout=timeout_seconds)
    return sorted(dest_dir.glob(f"{safe_id}_frame_*.jpg"))


def apply_privacy_zones_to_jpeg(
    image_bytes: bytes,
    privacy_zones: list[PrivacyZone],
) -> bytes:
    if not privacy_zones:
        return image_bytes

    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        width, height = rgb.size
        draw = ImageDraw.Draw(rgb)
        for zone in privacy_zones:
            x0 = max(0, min(width, int(zone.x_min * width)))
            y0 = max(0, min(height, int(zone.y_min * height)))
            x1 = max(x0, min(width, int(zone.x_max * width)))
            y1 = max(y0, min(height, int(zone.y_max * height)))
            draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 0))
        out = io.BytesIO()
        rgb.save(out, format="JPEG", quality=88)
        return out.getvalue()
