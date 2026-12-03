"""Domain models with strict redaction of description prose in repr/str."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

EventKind = Literal["motion", "ding", "on_demand", "other"]
DetectionType = Literal["person", "package", "vehicle", "animal", "other", "ding"]
DescriptionSource = Literal["ring-native", "own-vision", "none"]
SpikeStatus = Literal["PENDING_LIVE_VERIFICATION", "GO", "NO_GO"]

STRUCTURED_DETECTION_MAP: dict[str, DetectionType] = {
    "human": "person",
    "person": "person",
    "motion.human": "person",
    "package": "package",
    "package_delivery": "package",
    "motion.package": "package",
    "vehicle": "vehicle",
    "car": "vehicle",
    "motion.vehicle": "vehicle",
    "animal": "animal",
    "pet": "animal",
    "ding": "ding",
    "button_press": "ding",
    "other": "other",
    "other_motion": "other",
    "motion": "other",
}


def normalize_structured_detection(
    raw_detection_type: str | None,
    event_kind: str | None = None,
) -> DetectionType:
    """Normalize detection class STRICTLY from structured API fields (§5.3)."""
    if raw_detection_type:
        cleaned = raw_detection_type.strip().lower()
        if cleaned in STRUCTURED_DETECTION_MAP:
            return STRUCTURED_DETECTION_MAP[cleaned]
    if event_kind and event_kind.strip().lower() in {"ding", "button_press"}:
        return "ding"
    return "other"


@dataclass(slots=True)
class PrivacyZone:
    name: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float


@dataclass(slots=True)
class CameraDevice:
    device_id: str
    name: str
    battery_powered: bool = False
    e2ee_enabled: bool = False
    video_descriptions_enabled: bool = True
    privacy_zones: list[PrivacyZone] = field(default_factory=list)


@dataclass(slots=True)
class EventRecord:
    event_id: str
    device_id: str
    device_name: str
    created_at: datetime
    kind: EventKind
    detection_type: DetectionType
    riid: str | None = None
    description_provider: str | None = None
    ring_description: str | None = field(default=None, repr=False)
    own_description: str | None = field(default=None, repr=False)
    null_reason: str | None = None
    is_update: bool = False
    push_count: int = 0
    media_path: str | None = None

    @property
    def effective_source(self) -> DescriptionSource:
        if self.ring_description:
            return "ring-native"
        if self.own_description:
            return "own-vision"
        return "none"

    def __str__(self) -> str:
        return (
            f"EventRecord(event_id={self.event_id!r}, device={self.device_name!r}, "
            f"created_at={self.created_at.isoformat()}, kind={self.kind!r}, "
            f"detection_type={self.detection_type!r}, source={self.effective_source!r})"
        )


@dataclass(frozen=True, slots=True)
class HeuristicFinding:
    rule_id: str
    camera_name: str
    summary: str
    supporting_event_ids: tuple[str, ...]


@dataclass(slots=True)
class HealthSnapshot:
    status: Literal["ok", "degraded", "reauth_required"]
    reauth_required: bool
    reauth_message: str | None
    push_silence_warning: bool
    spike_gate_status: SpikeStatus
    native_push_active: bool
    pushes_total: int
    pushes_llm: int
    history_events_polled: int
    vision_fallbacks_run: int
    daily_media_fetches_used: int
    token_rotations: int
    last_push_at: str | None
    last_poll_at: str | None
