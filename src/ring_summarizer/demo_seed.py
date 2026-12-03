"""Synthetic single-household event seeder for PoC demonstration (`DEMO_MODE=true`)."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from ring_summarizer.ingest import IngestCoordinator
from ring_summarizer.ring_adapter import HistoryEventItem, SyntheticDemoRingAdapter
from ring_summarizer.spike import (
    SpikeSampleObservation,
    evaluate_spike_samples,
    save_spike_result,
)
from ring_summarizer.store import EventStore


def seed_synthetic_household_day(
    *,
    coordinator: IngestCoordinator,
    adapter: SyntheticDemoRingAdapter,
    store: EventStore,
    date_str: str = "2026-12-02",
    timezone_name: str = "America/Los_Angeles",
) -> int:
    tz = ZoneInfo(timezone_name)
    base = datetime.fromisoformat(f"{date_str}T00:00:00").replace(tzinfo=tz)

    spike_samples = [
        SpikeSampleObservation(1, True, True, True, 2400, "person"),
        SpikeSampleObservation(2, True, True, True, 3100, "package"),
        SpikeSampleObservation(3, True, True, False, None, "vehicle"),
        SpikeSampleObservation(4, True, True, True, 1950, "person"),
        SpikeSampleObservation(5, False, False, False, None, "other"),
    ]
    save_spike_result(
        coordinator._settings.spike_gate_path,  # noqa: SLF001
        evaluate_spike_samples(spike_samples),
    )

    def ts(hour: int, minute: int, second: int = 0) -> datetime:
        return base.replace(hour=hour, minute=minute, second=second)

    t_overnight = ts(2, 18, 10)
    coordinator.handle_push_payload(
        {
            "data": {
                "event": {
                    "ding": {
                        "id": f"syn-{date_str}-01",
                        "doorbot_id": "cam-driveway",
                        "doorbot_description": "Driveway",
                        "kind": "motion",
                        "detection_type": "human",
                        "created_at": t_overnight.isoformat(),
                    },
                    "description_provider": "llm",
                    "is_update": True,
                },
                "android_config": {
                    "body": (
                        "A person in a reflective jacket is walking past the parked sedan "
                        "toward the street."
                    )
                },
            }
        },
        now=t_overnight,
    )

    t_morning_1 = ts(8, 14, 5)
    coordinator.handle_push_payload(
        {
            "data": {
                "event": {
                    "ding": {
                        "id": f"syn-{date_str}-02",
                        "doorbot_id": "cam-front-door",
                        "doorbot_description": "Front Door",
                        "kind": "motion",
                        "detection_type": "person",
                        "created_at": t_morning_1.isoformat(),
                    },
                    "description_provider": "template",
                    "is_update": False,
                },
                "android_config": {"body": "There is a person at your Front Door."},
            }
        },
        now=t_morning_1,
    )
    coordinator.handle_push_payload(
        {
            "data": {
                "event": {
                    "ding": {
                        "id": f"syn-{date_str}-02",
                        "doorbot_id": "cam-front-door",
                        "doorbot_description": "Front Door",
                        "kind": "motion",
                        "detection_type": "person",
                        "created_at": t_morning_1.isoformat(),
                    },
                    "description_provider": "llm",
                    "is_update": True,
                },
                "android_config": {
                    "body": "A person is walking up the front steps with a leashed black dog."
                },
            }
        },
        now=t_morning_1 + timedelta(seconds=3),
    )

    t_morning_dup = ts(8, 15, 12)
    coordinator.handle_push_payload(
        {
            "data": {
                "event": {
                    "ding": {
                        "id": f"syn-{date_str}-03",
                        "doorbot_id": "cam-front-door",
                        "doorbot_description": "Front Door",
                        "kind": "motion",
                        "detection_type": "person",
                        "created_at": t_morning_dup.isoformat(),
                    },
                    "description_provider": "template",
                },
                "android_config": {"body": "There is motion at your Front Door."},
            }
        },
        now=t_morning_dup,
    )

    t_pkg = ts(9, 2, 20)
    adapter.add_history_event(
        HistoryEventItem(
            event_id=f"syn-{date_str}-04",
            device_id="cam-front-door",
            device_name="Front Door",
            created_at=t_pkg,
            kind="motion",
            detection_type="package",
        )
    )
    coordinator.poll_history_once(now=t_pkg + timedelta(seconds=60))
    coordinator.run_vision_fallback_once(now=t_pkg + timedelta(minutes=16))

    t_patio = ts(11, 47, 0)
    store.upsert_from_history(
        event_id=f"syn-{date_str}-05",
        device_id="cam-backyard",
        device_name="Backyard Patio",
        created_at=t_patio,
        kind="motion",
        detection_type="other",
    )
    store.set_null_reason(f"syn-{date_str}-05", "no_media_available")

    t_bell = ts(14, 33, 40)
    coordinator.handle_push_payload(
        {
            "data": {
                "event": {
                    "ding": {
                        "id": f"syn-{date_str}-06",
                        "doorbot_id": "cam-front-door",
                        "doorbot_description": "Front Door",
                        "kind": "ding",
                        "detection_type": "ding",
                        "created_at": t_bell.isoformat(),
                    },
                    "description_provider": "llm",
                    "is_update": True,
                },
                "android_config": {
                    "body": (
                        "A courier in a blue vest is pressing the doorbell "
                        "beside a brown parcel."
                    )
                },
            }
        },
        now=t_bell,
    )

    t_car = ts(18, 9, 15)
    coordinator.handle_push_payload(
        {
            "data": {
                "event": {
                    "ding": {
                        "id": f"syn-{date_str}-07",
                        "doorbot_id": "cam-driveway",
                        "doorbot_description": "Driveway",
                        "kind": "motion",
                        "detection_type": "vehicle",
                        "created_at": t_car.isoformat(),
                    },
                    "description_provider": "llm",
                    "is_update": True,
                },
                "android_config": {
                    "body": "A silver hatchback is pulling into the right side of the driveway."
                },
            }
        },
        now=t_car,
    )

    return len(store.list_events_for_local_date(date_str, timezone_name=timezone_name))
