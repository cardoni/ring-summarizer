"""End-to-end synthetic day test verifying §4.2 report format, counts, and FastAPI routes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from ring_summarizer.app import create_app
from ring_summarizer.config import Settings
from ring_summarizer.demo_seed import seed_synthetic_household_day
from ring_summarizer.ingest import IngestCoordinator
from ring_summarizer.report import build_daily_report
from ring_summarizer.ring_adapter import SyntheticDemoRingAdapter
from ring_summarizer.store import EventStore
from ring_summarizer.vision import SyntheticDemoVisionDescriber


class EndToEndReportTests(unittest.TestCase):
    def test_synthetic_day_e2e_report_shape_provenance_and_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(
                data_dir=Path(tmp),
                timezone_name="America/Los_Angeles",
                native_push_mode="auto",
                vision_provider="mock_synthetic",
                demo_mode=True,
            )
            store = EventStore(settings.db_path)
            adapter = SyntheticDemoRingAdapter()
            coordinator = IngestCoordinator(
                settings=settings,
                store=store,
                ring_adapter=adapter,
                vision_describer=SyntheticDemoVisionDescriber(),
            )

            seeded_count = seed_synthetic_household_day(
                coordinator=coordinator,
                adapter=adapter,
                store=store,
                date_str="2026-12-02",
                timezone_name="America/Los_Angeles",
            )
            self.assertEqual(seeded_count, 7)

            events = store.list_events_for_local_date(
                "2026-12-02", timezone_name="America/Los_Angeles"
            )
            report = build_daily_report(
                events,
                date_str="2026-12-02",
                timezone_name="America/Los_Angeles",
            )

            self.assertEqual(report.total_raw_events, 7)
            self.assertEqual(report.total_timeline_entries, 6)

            md = report.markdown
            self.assertIn("# Daily activity — 2026-12-02", md)
            self.assertIn("## Front Door (4 events: 2 person, 1 package, 1 ding)", md)
            self.assertIn(
                "- 08:14 — [Ring] A person is walking up the front steps with a leashed "
                "black dog. *(collapsed 2 events, 08:14–08:15)*",
                md,
            )
            self.assertIn("- 09:02 — [Own vision]", md)
            self.assertIn(
                "- 11:47 — Motion (other) — no description available (no_media_available).",
                md,
            )
            self.assertIn("## Overnight & notable (heuristic inferences)", md)
            self.assertIn("[Heuristic inference: overnight_0000_0500]", md)
            self.assertIn("## Totals across cameras: 7 raw events", md)

    def test_fastapi_web_ui_markdown_and_household_auth_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(
                data_dir=Path(tmp),
                timezone_name="America/Los_Angeles",
                demo_mode=True,
                household_auth_token="household-secret-123",  # noqa: S106
            )
            app = create_app(settings)
            with TestClient(app) as client:
                health_resp = client.get("/api/health")
                self.assertEqual(health_resp.status_code, 200)
                self.assertEqual(health_resp.json()["spike_gate_status"], "GO")

                unauth = client.get("/reports/2026-12-02")
                self.assertEqual(unauth.status_code, 401)

                html_resp = client.get(
                    "/reports/2026-12-02",
                    headers={"Authorization": "Bearer household-secret-123"},
                )
                self.assertEqual(html_resp.status_code, 200)
                self.assertIn("ring-summarizer", html_resp.text)

                md_resp = client.get("/reports/2026-12-02.md?token=household-secret-123")
                self.assertEqual(md_resp.status_code, 200)
                self.assertIn("# Daily activity — 2026-12-02", md_resp.text)

    def test_dashboard_hides_vision_disabled_and_no_ring_llm_push_entries(self) -> None:
        from datetime import UTC, datetime

        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(
                data_dir=Path(tmp),
                timezone_name="America/Los_Angeles",
                demo_mode=False,
                vision_provider="disabled",
            )
            store = EventStore(settings.db_path)
            store.upsert_from_history(
                event_id="ev-hidden-1",
                device_id="cam-quiet",
                device_name="Quiet Side Yard",
                created_at=datetime(2026, 12, 3, 18, 0, tzinfo=UTC),
                kind="motion",
                detection_type="other",
            )
            store.set_null_reason("ev-hidden-1", "vision_disabled_and_no_ring_llm_push")

            store.upsert_from_history(
                event_id="ev-visible-1",
                device_id="cam-front",
                device_name="Front Door",
                created_at=datetime(2026, 12, 3, 18, 5, tzinfo=UTC),
                kind="motion",
                detection_type="person",
            )
            store.set_null_reason("ev-visible-1", "no_media_available")

            store.upsert_from_history(
                event_id="ev-history-only-1",
                device_id="cam-side",
                device_name="Side Gate",
                created_at=datetime(2026, 12, 3, 18, 2, tzinfo=UTC),
                kind="motion",
                detection_type="other",
            )

            store.upsert_from_history(
                event_id="ev-old-hidden-1",
                device_id="cam-quiet",
                device_name="Quiet Side Yard",
                created_at=datetime(2026, 11, 20, 18, 0, tzinfo=UTC),
                kind="motion",
                detection_type="other",
            )
            store.set_null_reason("ev-old-hidden-1", "vision_disabled_and_no_ring_llm_push")

            app = create_app(settings)
            with TestClient(app) as client:
                resp = client.get("/reports/2026-12-03")
                self.assertEqual(resp.status_code, 200)
                self.assertNotIn("vision_disabled_and_no_ring_llm_push", resp.text)
                self.assertNotIn("history_poll_no_push", resp.text)
                self.assertNotIn("Quiet Side Yard", resp.text)
                self.assertNotIn("Side Gate", resp.text)
                self.assertNotIn("2026-11-20", resp.text)
                self.assertIn("Front Door", resp.text)
                self.assertIn("no_media_available", resp.text)


if __name__ == "__main__":
    unittest.main()
