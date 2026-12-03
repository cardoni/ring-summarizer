"""Command-line entrypoint for `ring-summarizer`."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from ring_summarizer.config import Settings
from ring_summarizer.demo_seed import seed_synthetic_household_day
from ring_summarizer.ingest import IngestCoordinator
from ring_summarizer.report import build_daily_report, write_daily_report_file
from ring_summarizer.retention import run_retention_cleanup
from ring_summarizer.ring_adapter import (
    LivePythonRingAdapter,
    ReadOnlyRingAdapter,
    SyntheticDemoRingAdapter,
)
from ring_summarizer.spike import (
    SpikeSampleObservation,
    evaluate_spike_samples,
    save_spike_result,
)
from ring_summarizer.store import EventStore
from ring_summarizer.token_store import EncryptedTokenStore
from ring_summarizer.vision import (
    DisabledVisionDescriber,
    OllamaVisionDescriber,
    OpenAICompatibleVisionDescriber,
    SyntheticDemoVisionDescriber,
    VisionDescriber,
)


def build_vision_describer(settings: Settings) -> VisionDescriber:
    if settings.demo_mode or settings.vision_provider == "mock_synthetic":
        return SyntheticDemoVisionDescriber()
    if settings.vision_provider == "disabled":
        return DisabledVisionDescriber()
    if settings.vision_provider == "ollama":
        return OllamaVisionDescriber(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
        )
    if settings.vision_provider == "openai_compatible":
        return OpenAICompatibleVisionDescriber(
            base_url=settings.cloud_vlm_base_url,
            api_key=settings.cloud_vlm_api_key,
            model=settings.cloud_vlm_model,
            allow_cloud_vision=settings.allow_cloud_vision,
        )
    return DisabledVisionDescriber()


def build_ring_adapter(settings: Settings) -> ReadOnlyRingAdapter:
    if settings.demo_mode:
        return SyntheticDemoRingAdapter()
    if settings.token_encryption_key and settings.token_path.is_file():
        token_store = EncryptedTokenStore(settings.token_path, settings.token_encryption_key)
        return LivePythonRingAdapter(token_store=token_store)
    return SyntheticDemoRingAdapter()


def _default_yesterday(timezone_name: str) -> str:
    now_local = datetime.now(tz=ZoneInfo(timezone_name))
    return (now_local - timedelta(days=1)).strftime("%Y-%m-%d")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ring-summarizer",
        description="Standalone daily activity digest from Ring AI Video Descriptions.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_auth = sub.add_parser(
        "auth-bootstrap",
        help="Encrypt and persist an initial Ring refresh token from ring-auth-cli.",
    )
    p_auth.add_argument("--token", required=True, help="Refresh token obtained via 2FA.")

    p_spike = sub.add_parser(
        "spike-evaluate",
        help="Evaluate >=5 redacted Phase 1 push observations and record GO/NO_GO gate.",
    )
    p_spike.add_argument(
        "--results-json",
        required=True,
        help="Path to JSON list of redacted boolean match observations.",
    )

    p_seed = sub.add_parser(
        "seed-demo",
        help="Seed synthetic single-household events for offline PoC verification.",
    )
    p_seed.add_argument("--date", default="2026-12-02", help="Target local date YYYY-MM-DD.")

    p_rep = sub.add_parser(
        "generate-report",
        help="Generate deterministic §4.2 daily Markdown digest for a given date.",
    )
    p_rep.add_argument("--date", default=None, help="Target local date YYYY-MM-DD.")

    sub.add_parser(
        "run-retention",
        help="Purge expired SQLite events (>30d) and temporary frame files (>7d).",
    )
    sub.add_parser("health", help="Print current health and spike-gate status as JSON.")

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    settings.ensure_dirs()
    store = EventStore(settings.db_path)

    if args.command == "auth-bootstrap":
        token_store = EncryptedTokenStore(settings.token_path, settings.token_encryption_key)
        meta = token_store.save_token(args.token, is_rotation=False)
        print(
            json.dumps(
                {
                    "status": "saved",
                    "token_file": str(settings.token_path),
                    "updated_at": meta.updated_at,
                    "rotation_count": meta.rotation_count,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "spike-evaluate":
        raw_items = json.loads(Path(args.results_json).read_text(encoding="utf-8"))
        observations = [
            SpikeSampleObservation(
                sample_index=int(item.get("sample_index", idx + 1)),
                description_provider_is_llm=bool(item["description_provider_is_llm"]),
                matches_ring_app_history=bool(item["matches_ring_app_history"]),
                observed_two_push_update=bool(item.get("observed_two_push_update", False)),
                second_push_delay_ms=item.get("second_push_delay_ms"),
                structured_detection_type=str(item.get("structured_detection_type", "other")),
            )
            for idx, item in enumerate(raw_items)
        ]
        result = evaluate_spike_samples(observations)
        save_spike_result(settings.spike_gate_path, result)
        print(json.dumps(dataclasses.asdict(result), indent=2))
        return 0

    if args.command == "seed-demo":
        demo_adapter = SyntheticDemoRingAdapter()
        demo_coord = IngestCoordinator(
            settings=settings,
            store=store,
            ring_adapter=demo_adapter,
            vision_describer=SyntheticDemoVisionDescriber(),
        )
        seeded = seed_synthetic_household_day(
            coordinator=demo_coord,
            adapter=demo_adapter,
            store=store,
            date_str=args.date,
            timezone_name=settings.timezone_name,
        )
        print(f"Seeded {seeded} synthetic events for {args.date}.")
        return 0

    adapter = build_ring_adapter(settings)
    coordinator = IngestCoordinator(
        settings=settings,
        store=store,
        ring_adapter=adapter,
        vision_describer=build_vision_describer(settings),
    )

    if args.command == "generate-report":
        target_date = args.date or _default_yesterday(settings.timezone_name)
        events = store.list_events_for_local_date(
            target_date, timezone_name=settings.timezone_name
        )
        report = build_daily_report(
            events,
            date_str=target_date,
            timezone_name=settings.timezone_name,
        )
        out_path = write_daily_report_file(report, settings.reports_dir)
        print(report.markdown)
        print(f"[Saved daily digest -> {out_path}]", file=sys.stderr)
        return 0

    if args.command == "run-retention":
        summary = run_retention_cleanup(
            store=store,
            media_dir=settings.media_dir,
            reports_dir=settings.reports_dir,
            retention_days_events=settings.retention_days_events,
            retention_days_media=settings.retention_days_media,
            now=datetime.now(tz=UTC),
        )
        print(json.dumps(dataclasses.asdict(summary), indent=2))
        return 0

    if args.command == "health":
        snap = coordinator.health_snapshot()
        print(json.dumps(dataclasses.asdict(snap), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
