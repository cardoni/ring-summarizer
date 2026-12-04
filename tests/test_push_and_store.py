"""Tests for PR #573 push parsing, two-push `is_update` dedupe, missed-push drill, and retention."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ring_summarizer.config import Settings
from ring_summarizer.ingest import IngestCoordinator
from ring_summarizer.push_parser import parse_fcm_push_payload
from ring_summarizer.retention import run_retention_cleanup
from ring_summarizer.ring_adapter import HistoryEventItem, SyntheticDemoRingAdapter
from ring_summarizer.store import EventStore
from ring_summarizer.vision import SyntheticDemoVisionDescriber
from tests.synthetic_fixtures import make_synthetic_fcm_push


class PushAndStoreTests(unittest.TestCase):
    def test_push_parser_accepts_body_only_when_provider_is_llm(self) -> None:
        generic_payload = make_synthetic_fcm_push(
            description_provider="template",
            body="There is motion at your Front Door.",
        )
        parsed_generic = parse_fcm_push_payload(generic_payload)
        self.assertIsNotNone(parsed_generic)
        assert parsed_generic is not None
        self.assertIsNone(parsed_generic.ring_description)
        self.assertEqual(parsed_generic.detection_type, "person")

        llm_payload = make_synthetic_fcm_push(
            description_provider="llm",
            body="SYNTHETIC_FIXTURE: A person is stepping onto the porch mat.",
        )
        parsed_llm = parse_fcm_push_payload(llm_payload)
        self.assertIsNotNone(parsed_llm)
        assert parsed_llm is not None
        self.assertEqual(
            parsed_llm.ring_description,
            "SYNTHETIC_FIXTURE: A person is stepping onto the porch mat.",
        )

    def test_two_push_generic_then_llm_is_update_dedupes_in_place(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = EventStore(Path(tmp) / "events.db")
            t0 = "2026-12-02T16:14:05+00:00"

            p1 = parse_fcm_push_payload(
                make_synthetic_fcm_push(
                    ding_id="ding-two-push",
                    description_provider="template",
                    body="There is motion at your Front Door.",
                    is_update=False,
                    created_at=t0,
                )
            )
            assert p1 is not None
            r1 = store.upsert_from_push(p1)
            self.assertIsNone(r1.ring_description)
            self.assertEqual(r1.push_count, 1)

            p2 = parse_fcm_push_payload(
                make_synthetic_fcm_push(
                    ding_id="ding-two-push",
                    description_provider="llm",
                    body="SYNTHETIC_FIXTURE: A person is walking a dog past the steps.",
                    is_update=True,
                    created_at=t0,
                )
            )
            assert p2 is not None
            r2 = store.upsert_from_push(p2)
            self.assertEqual(
                r2.ring_description,
                "SYNTHETIC_FIXTURE: A person is walking a dog past the steps.",
            )
            self.assertEqual(r2.effective_source, "ring-native")
            self.assertEqual(r2.push_count, 2)

            day_events = store.list_events_for_local_date("2026-12-02")
            self.assertEqual(len(day_events), 1)

    def test_missed_push_drill_recovers_via_history_poll_and_vision_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            settings = Settings(
                data_dir=data_dir,
                native_push_mode="enabled",
                vision_provider="mock_synthetic",
                vision_grace_seconds=900,
            )
            store = EventStore(settings.db_path)
            t_event = datetime(2026, 12, 2, 18, 0, tzinfo=UTC)
            adapter = SyntheticDemoRingAdapter(
                history_events=[
                    HistoryEventItem(
                        event_id="missed-push-ev-1",
                        device_id="cam-front-door",
                        device_name="Front Door",
                        created_at=t_event,
                        kind="motion",
                        detection_type="package",
                    )
                ]
            )
            coord = IngestCoordinator(
                settings=settings,
                store=store,
                ring_adapter=adapter,
                vision_describer=SyntheticDemoVisionDescriber(),
            )

            polled = coord.poll_history_once(now=t_event + timedelta(hours=1))
            self.assertEqual(polled, 1)

            described = coord.run_vision_fallback_once(now=t_event + timedelta(hours=1))
            self.assertEqual(described, 1)

            recovered = store.get_event("missed-push-ev-1")
            self.assertIsNotNone(recovered)
            assert recovered is not None
            self.assertIsNone(recovered.ring_description)
            self.assertIsNotNone(recovered.own_description)
            self.assertEqual(recovered.effective_source, "own-vision")

    def test_retention_purges_30d_events_and_7d_media(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            store = EventStore(base / "events.db")
            media_dir = base / "media"
            reports_dir = base / "reports"
            media_dir.mkdir()
            reports_dir.mkdir()

            now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
            store.upsert_from_history(
                event_id="old-ev",
                device_id="cam-1",
                device_name="Front Door",
                created_at=now - timedelta(days=35),
                kind="motion",
                detection_type="person",
            )
            store.upsert_from_history(
                event_id="recent-ev",
                device_id="cam-1",
                device_name="Front Door",
                created_at=now - timedelta(days=2),
                kind="motion",
                detection_type="person",
            )

            old_frame = media_dir / "old_snap.jpg"
            old_frame.write_bytes(b"jpeg")
            old_mtime = (now - timedelta(days=9)).timestamp()
            os.utime(old_frame, (old_mtime, old_mtime))

            fresh_frame = media_dir / "fresh_snap.jpg"
            fresh_frame.write_bytes(b"jpeg")

            old_report = reports_dir / "2026-10-15.md"
            old_report.write_text("# old", encoding="utf-8")
            fresh_report = reports_dir / "2026-12-02.md"
            fresh_report.write_text("# fresh", encoding="utf-8")

            summary = run_retention_cleanup(
                store=store,
                media_dir=media_dir,
                reports_dir=reports_dir,
                retention_days_events=30,
                retention_days_media=7,
                now=now,
            )
            self.assertEqual(summary.events_purged, 1)
            self.assertEqual(summary.media_files_deleted, 1)
            self.assertEqual(summary.report_files_deleted, 1)
            self.assertIsNone(store.get_event("old-ev"))
            self.assertIsNotNone(store.get_event("recent-ev"))
            self.assertFalse(old_frame.exists())
            self.assertTrue(fresh_frame.exists())

    def test_ring_auth_cli_token_envelope_and_raw_fcm_notification_extraction(self) -> None:
        import json

        from ring_summarizer.ring_adapter import (
            decode_ring_refresh_token_envelope,
            encode_ring_refresh_token_envelope,
            extract_fcm_notification_payload,
            extract_video_devices,
        )

        wrapped = encode_ring_refresh_token_envelope("raw-oauth-rt-123", "hw-uuid-999")
        rt, hid = decode_ring_refresh_token_envelope(wrapped)
        self.assertEqual(rt, "raw-oauth-rt-123")
        self.assertEqual(hid, "hw-uuid-999")

        raw_rt, raw_hid = decode_ring_refresh_token_envelope("plain-refresh-token")
        self.assertEqual(raw_rt, "plain-refresh-token")
        self.assertIsNone(raw_hid)

        fcm_notification = {
            "data": {
                "data": json.dumps(
                    {
                        "device": {"id": 4242, "name": "Driveway Cam", "kind": "stickup_cam"},
                        "event": {
                            "ding": {
                                "id": "evt-fcm-raw-1",
                                "subtype": "human",
                                "created_at": "2026-12-03T18:00:00Z",
                            },
                            "description_provider": "llm",
                        },
                    }
                ),
                "android_config": json.dumps(
                    {
                        "category": "com.ring.push.MOTION_DETECTION",
                        "body": "A person walked down the driveway carrying a box.",
                    }
                ),
            }
        }
        extracted = extract_fcm_notification_payload(fcm_notification)
        assert extracted is not None
        parsed = parse_fcm_push_payload(extracted, allow_native_description=True)
        assert parsed is not None
        self.assertEqual(parsed.event_id, "evt-fcm-raw-1")
        self.assertEqual(parsed.device_id, "4242")
        self.assertEqual(parsed.device_name, "Driveway Cam")
        self.assertEqual(parsed.kind, "motion")
        self.assertEqual(parsed.detection_type, "person")
        self.assertEqual(parsed.description_provider, "llm")
        self.assertEqual(
            parsed.ring_description,
            "A person walked down the driveway carrying a box.",
        )

        class _FakeCam:
            def __init__(self, dev_id: int) -> None:
                self.id = dev_id

        class _FakeRingDevices:
            video_devices = [_FakeCam(1), _FakeCam(2), _FakeCam(1)]

        extracted_devs = extract_video_devices(_FakeRingDevices())
        self.assertEqual([d.id for d in extracted_devs], [1, 2])

    def test_fcm_metadata_summary_redacts_prose_and_credentials_persist(self) -> None:
        from ring_summarizer.ring_adapter import (
            _extract_webpush_param,
            _pad_b64url,
            extract_fcm_notification_payload,
            load_fcm_credentials,
            save_fcm_credentials,
            summarize_fcm_notification_metadata,
        )

        # Unpadded 87-char P-256 dh key and 22-char salt get exact '=' padding,
        # including when extra `;`/`,` WebPush params follow or precede dh=/salt=.
        self.assertEqual(len(_pad_b64url("A" * 87)) % 4, 0)
        self.assertTrue(_pad_b64url("A" * 87).endswith("="))
        self.assertEqual(len(_pad_b64url("B" * 22)) % 4, 0)
        self.assertTrue(_pad_b64url("B" * 22).endswith("=="))
        self.assertEqual(_extract_webpush_param("A" * 87 + ";p256ecdsa=XYZ", "dh"), "A" * 87 + "=")
        self.assertEqual(_extract_webpush_param("6ecdsa=XYZ;dh=" + "A" * 87, "dh"), "A" * 87 + "=")
        self.assertEqual(_extract_webpush_param("B" * 22 + ";rs=4096", "salt"), "B" * 22 + "==")

        notif = {
            "data": {
                "data": {"event": {"ding": {"id": "e-1"}, "description_provider": "llm"}},
            },
            "notification": {"body": "SECRET_PROSE_MUST_NOT_APPEAR"},
        }
        extracted = extract_fcm_notification_payload(notif)
        assert extracted is not None
        summary = summarize_fcm_notification_metadata(notif, extracted)
        self.assertIn("description_provider='llm'", summary)
        self.assertIn("has_body=True", summary)
        self.assertNotIn("SECRET_PROSE_MUST_NOT_APPEAR", summary)

        with tempfile.TemporaryDirectory() as tmp:
            cred_path = Path(tmp) / "fcm_credentials.json"
            self.assertIsNone(load_fcm_credentials(cred_path))
            save_fcm_credentials(cred_path, {"gcm": {"android_id": "123"}})
            self.assertEqual(load_fcm_credentials(cred_path), {"gcm": {"android_id": "123"}})
            self.assertEqual(cred_path.stat().st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()
