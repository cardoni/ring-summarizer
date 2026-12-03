"""Automated tests asserting every non-negotiable §5 guardrail and §6.5 drill."""

from __future__ import annotations

import io
import logging
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from ring_summarizer.config import Settings
from ring_summarizer.logging_guard import RedactingFilter, configure_redacted_logging
from ring_summarizer.media import apply_privacy_zones_to_jpeg, build_video_only_ffmpeg_cmd
from ring_summarizer.models import EventRecord, PrivacyZone, normalize_structured_detection
from ring_summarizer.vision import (
    VISION_SYSTEM_PROMPT,
    OpenAICompatibleVisionDescriber,
    VisionGuardrailRejectedError,
    sanitize_vision_sentence,
)


class GuardrailTests(unittest.TestCase):
    def test_ffmpeg_command_strictly_strips_audio_and_forbids_audio_outputs(self) -> None:
        tmp_root = Path(tempfile.gettempdir())
        cmd = build_video_only_ffmpeg_cmd(
            "https://example.invalid/clip.mp4",
            tmp_root / "ev_frame_%02d.jpg",
            max_seconds=5,
            max_frames=3,
        )
        self.assertIn("-an", cmd)
        self.assertIn("-sn", cmd)
        self.assertIn("-dn", cmd)

        for forbidden_ext in (".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac"):
            with self.assertRaises(ValueError):
                build_video_only_ffmpeg_cmd(
                    "https://example.invalid/clip.mp4",
                    tmp_root / f"extracted{forbidden_ext}",
                )

    def test_vision_prompt_and_sanitizer_forbid_facial_id_and_motive_speculation(self) -> None:
        self.assertIn("Never name or identify any person", VISION_SYSTEM_PROMPT)
        self.assertIn("never describe facial features", VISION_SYSTEM_PROMPT)

        clean = sanitize_vision_sentence(
            "A person is carrying a brown parcel up the steps. Extra trailing sentence."
        )
        self.assertEqual(clean, "A person is carrying a brown parcel up the steps.")

        for violation in (
            "A person identified as John is at the door.",
            "Someone suspiciously casing the house near the driveway.",
            "Face recognition matched a known visitor.",
        ):
            with self.assertRaises(VisionGuardrailRejectedError):
                sanitize_vision_sentence(violation)

    def test_cloud_vision_requires_explicit_opt_in(self) -> None:
        with self.assertRaises(ValueError):
            Settings(
                data_dir=Path(tempfile.gettempdir()) / "ring-test",
                vision_provider="openai_compatible",
                allow_cloud_vision=False,
            )
        with self.assertRaises(PermissionError):
            OpenAICompatibleVisionDescriber(
                base_url="https://api.example.invalid/v1",
                api_key="sk-test",
                model="test-vlm",
                allow_cloud_vision=False,
            )

    def test_structured_detection_never_infers_from_prose(self) -> None:
        self.assertEqual(normalize_structured_detection("other_motion", "motion"), "other")
        self.assertEqual(normalize_structured_detection("package_delivery", "motion"), "package")
        self.assertEqual(normalize_structured_detection(None, "ding"), "ding")

    def test_descriptions_and_tokens_redacted_from_repr_str_and_logs(self) -> None:
        secret_sentence = "SYNTHETIC_SECRET_SENTENCE_DO_NOT_LOG_9912"  # noqa: S105
        secret_token = "rt_super_secret_rotating_token_8841"  # noqa: S105
        rec = EventRecord(
            event_id="ev-redact-1",
            device_id="cam-1",
            device_name="Front Door",
            created_at=datetime(2026, 12, 2, 15, 0, tzinfo=UTC),
            kind="motion",
            detection_type="person",
            ring_description=secret_sentence,
            own_description=secret_sentence,
        )
        self.assertNotIn(secret_sentence, repr(rec))
        self.assertNotIn(secret_sentence, str(rec))

        stream = io.StringIO()
        logger = logging.getLogger("ring_summarizer.test_redaction")
        logger.handlers.clear()
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(stream)
        handler.addFilter(RedactingFilter())
        logger.addHandler(handler)
        configure_redacted_logging()

        logger.info(
            'Payload ring_description="%s" refresh_token=%s event=%r',
            secret_sentence,
            secret_token,
            rec,
        )
        logged_output = stream.getvalue()
        self.assertNotIn(secret_sentence, logged_output)
        self.assertNotIn(secret_token, logged_output)
        self.assertIn("[REDACTED]", logged_output)

    def test_privacy_zone_masks_pixels_to_black(self) -> None:
        img = Image.new("RGB", (100, 100), color=(255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95)
        masked_bytes = apply_privacy_zones_to_jpeg(
            buf.getvalue(),
            [PrivacyZone("neighbor_window", 0.0, 0.0, 0.5, 0.5)],
        )
        with Image.open(io.BytesIO(masked_bytes)) as out_img:
            rgb = out_img.convert("RGB")
            r, g, b = rgb.getpixel((15, 15))
            self.assertLess(r + g + b, 15)
            rw, gw, bw = rgb.getpixel((80, 80))
            self.assertGreater(rw + gw + bw, 700)

    def test_static_repo_scan_has_no_audio_or_face_recognition_imports(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        src_dir = repo_root / "src"
        banned_tokens = (
            "import whisper",
            "faster_whisper",
            "speech_recognition",
            "import face_recognition",
            "import deepface",
            "import insightface",
        )
        for py_file in src_dir.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            for banned in banned_tokens:
                self.assertNotIn(banned, content, f"Banned import {banned} in {py_file}")


if __name__ == "__main__":
    unittest.main()
