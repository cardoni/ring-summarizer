"""FCM push-notification parser implementing `python-ring-doorbell` PR #573 semantics."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from ring_summarizer.models import (
    DetectionType,
    EventKind,
    EventRecord,
    normalize_structured_detection,
)


@dataclass(slots=True)
class ParsedPushEvent:
    event_id: str
    device_id: str
    device_name: str
    created_at: datetime
    kind: EventKind
    detection_type: DetectionType
    riid: str | None = None
    description_provider: str | None = None
    ring_description: str | None = field(default=None, repr=False)
    is_update: bool = False


def _parse_timestamp(raw: Any) -> datetime:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo else raw.replace(tzinfo=UTC)
    if isinstance(raw, (int, float)):
        seconds = raw / 1000.0 if raw > 1e12 else float(raw)
        return datetime.fromtimestamp(seconds, tz=UTC)
    if isinstance(raw, str) and raw.strip():
        cleaned = raw.strip().replace("Z", "+00:00")
        parsed = datetime.fromisoformat(cleaned)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    return datetime.now(tz=UTC)


def _normalize_kind(raw_kind: str | None) -> EventKind:
    if not raw_kind:
        return "motion"
    lowered = raw_kind.strip().lower()
    if lowered in {"ding", "button_press"} or "ding" in lowered:
        return "ding"
    if (
        lowered in {"motion", "motion_detected", "human", "person", "vehicle", "package", "animal"}
        or "motion" in lowered
    ):
        return "motion"
    if lowered == "on_demand":
        return "on_demand"
    return "other"


def parse_fcm_push_payload(
    payload: dict[str, Any],
    *,
    allow_native_description: bool = True,
) -> ParsedPushEvent | None:
    raw_data = payload.get("data")
    envelope: dict[str, Any] = raw_data if isinstance(raw_data, dict) else payload

    raw_device = envelope.get("device")
    device_obj: dict[str, Any] = raw_device if isinstance(raw_device, dict) else {}

    raw_event = envelope.get("event")
    event_obj: dict[str, Any] = raw_event if isinstance(raw_event, dict) else envelope
    raw_ding = event_obj.get("ding")
    ding_obj: dict[str, Any] = raw_ding if isinstance(raw_ding, dict) else event_obj

    raw_id = ding_obj.get("id") or event_obj.get("id")
    if raw_id is None or str(raw_id).strip() == "":
        return None
    event_id = str(raw_id).strip()

    device_id = str(
        ding_obj.get("doorbot_id")
        or event_obj.get("doorbot_id")
        or ding_obj.get("device_id")
        or device_obj.get("id")
        or "unknown-device"
    )
    device_name = str(
        ding_obj.get("doorbot_description")
        or event_obj.get("doorbot_description")
        or ding_obj.get("device_name")
        or device_obj.get("name")
        or f"Camera {device_id}"
    )

    raw_android_cfg = envelope.get("android_config")
    if isinstance(raw_android_cfg, dict):
        android_cfg: dict[str, Any] = raw_android_cfg
    else:
        top_android_cfg = payload.get("android_config")
        android_cfg = top_android_cfg if isinstance(top_android_cfg, dict) else {}

    raw_kind = (
        ding_obj.get("kind")
        or event_obj.get("kind")
        or android_cfg.get("category")
        or ding_obj.get("subtype")
        or event_obj.get("subtype")
    )
    kind = _normalize_kind(str(raw_kind) if raw_kind is not None else None)

    cv_props = envelope.get("cv_properties")
    cv_detection = cv_props.get("detection_type") if isinstance(cv_props, dict) else None
    raw_detection = (
        ding_obj.get("detection_type")
        or event_obj.get("detection_type")
        or cv_detection
        or ding_obj.get("subtype")
        or event_obj.get("subtype")
    )
    detection_type = normalize_structured_detection(
        str(raw_detection) if raw_detection is not None else None,
        kind,
    )

    raw_provider = (
        event_obj.get("description_provider")
        or ding_obj.get("description_provider")
        or envelope.get("description_provider")
        or android_cfg.get("description_provider")
    )
    description_provider = (
        str(raw_provider).strip().lower() if raw_provider is not None else None
    )

    raw_body = android_cfg.get("body")
    ring_description: str | None = None
    if (
        allow_native_description
        and description_provider == "llm"
        and isinstance(raw_body, str)
        and raw_body.strip()
    ):
        ring_description = raw_body.strip()

    riid_raw = event_obj.get("riid") or ding_obj.get("riid") or envelope.get("riid")
    riid = str(riid_raw).strip() if riid_raw else None

    is_update_raw = (
        event_obj.get("is_update")
        if "is_update" in event_obj
        else ding_obj.get("is_update", envelope.get("is_update", False))
    )
    is_update = bool(is_update_raw)

    created_at = _parse_timestamp(
        ding_obj.get("created_at")
        or event_obj.get("created_at")
        or envelope.get("created_at")
    )

    return ParsedPushEvent(
        event_id=event_id,
        device_id=device_id,
        device_name=device_name,
        created_at=created_at,
        kind=kind,
        detection_type=detection_type,
        riid=riid,
        description_provider=description_provider,
        ring_description=ring_description,
        is_update=is_update,
    )


def should_prefer_incoming_push(existing: EventRecord, incoming: ParsedPushEvent) -> bool:
    if incoming.ring_description and not existing.ring_description:
        return True
    if incoming.is_update and (incoming.ring_description or not existing.ring_description):
        return True
    if incoming.created_at > existing.created_at and (
        incoming.ring_description is not None or existing.ring_description is None
    ):
        return True
    return False
