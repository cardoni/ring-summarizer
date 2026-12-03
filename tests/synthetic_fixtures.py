"""Strictly synthetic push and history payloads for unit/E2E tests (§5.5)."""

from __future__ import annotations

from typing import Any


def make_synthetic_fcm_push(
    *,
    ding_id: str = "syn-ding-100",
    device_id: str = "cam-front-door",
    device_name: str = "Front Door",
    kind: str = "motion",
    detection_type: str | None = "person",
    description_provider: str | None = "llm",
    body: str = "SYNTHETIC_FIXTURE: A person is stepping onto the porch mat.",
    is_update: bool = False,
    created_at: str = "2026-12-02T16:14:05+00:00",
    riid: str | None = "riid-syn-01",
) -> dict[str, Any]:
    return {
        "data": {
            "event": {
                "ding": {
                    "id": ding_id,
                    "doorbot_id": device_id,
                    "doorbot_description": device_name,
                    "kind": kind,
                    "detection_type": detection_type,
                    "created_at": created_at,
                },
                "description_provider": description_provider,
                "is_update": is_update,
                "riid": riid,
            },
            "android_config": {
                "body": body,
            },
        }
    }
