"""Ingest orchestrator combining FCM push capture, 60s history polling, and frame-only fallback."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ring_summarizer.config import Settings
from ring_summarizer.logging_guard import configure_redacted_logging
from ring_summarizer.media import apply_privacy_zones_to_jpeg, extract_silent_frames_from_clip
from ring_summarizer.models import CameraDevice, EventRecord, HealthSnapshot
from ring_summarizer.push_parser import parse_fcm_push_payload
from ring_summarizer.resilience import ResilienceTracker
from ring_summarizer.ring_adapter import (
    HistoryEventItem,
    LivePythonRingAdapter,
    ReadOnlyRingAdapter,
)
from ring_summarizer.spike import load_spike_status
from ring_summarizer.store import EventStore
from ring_summarizer.vision import VisionDescriber, VisionGuardrailRejectedError

logger = configure_redacted_logging()


class IngestCoordinator:
    def __init__(
        self,
        *,
        settings: Settings,
        store: EventStore,
        ring_adapter: ReadOnlyRingAdapter,
        vision_describer: VisionDescriber,
        resilience: ResilienceTracker | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._ring = ring_adapter
        self._vision = vision_describer
        self._resilience = resilience or ResilienceTracker(
            push_silence_hours=settings.push_silence_hours,
            max_daily_media_fetches=settings.max_daily_media_fetches,
        )

    @property
    def resilience(self) -> ResilienceTracker:
        return self._resilience

    def is_native_push_prose_enabled(self) -> bool:
        mode = self._settings.native_push_mode
        if mode == "enabled":
            return True
        if mode == "disabled":
            return False
        return load_spike_status(self._settings.spike_gate_path) == "GO"

    def handle_push_payload(
        self,
        payload: dict[str, Any],
        *,
        now: datetime | None = None,
    ) -> EventRecord | None:
        allow_native = self.is_native_push_prose_enabled()
        parsed = parse_fcm_push_payload(payload, allow_native_description=allow_native)
        if parsed is None:
            return None

        record = self._store.upsert_from_push(parsed)
        self._resilience.record_push(
            is_llm=bool(parsed.description_provider == "llm" and parsed.ring_description),
            now=now,
        )
        logger.info(
            "Processed push event_id=%s device=%s kind=%s detection=%s source=%s update=%s",
            record.event_id,
            record.device_name,
            record.kind,
            record.detection_type,
            record.effective_source,
            record.is_update,
        )
        return record

    def _ingest_history_items(
        self,
        items: list[HistoryEventItem],
        *,
        current: datetime,
    ) -> int:
        new_count = 0
        for item in items:
            _, created_new = self._store.upsert_from_history(
                event_id=item.event_id,
                device_id=item.device_id,
                device_name=item.device_name,
                created_at=item.created_at,
                kind=item.kind,
                detection_type=item.detection_type,
            )
            if created_new:
                new_count += 1

        self._resilience.record_request_success()
        self._resilience.record_poll(new_events=new_count, now=current)
        return new_count

    def poll_history_once(self, *, now: datetime | None = None) -> int:
        current = now or datetime.now(tz=UTC)
        if self._resilience.reauth_required or self._resilience.is_in_backoff(now=current):
            return 0

        items = self._ring.fetch_recent_history()
        return self._ingest_history_items(items, current=current)

    async def async_poll_history_once(self, *, now: datetime | None = None) -> int:
        current = now or datetime.now(tz=UTC)
        if self._resilience.reauth_required or self._resilience.is_in_backoff(now=current):
            return 0

        if isinstance(self._ring, LivePythonRingAdapter):
            items = await self._ring.async_fetch_recent_history()
        else:
            items = self._ring.fetch_recent_history()
        return self._ingest_history_items(items, current=current)

    async def async_run_vision_fallback_once(self, *, now: datetime | None = None) -> int:
        current = now or datetime.now(tz=UTC)
        if self._resilience.reauth_required:
            return 0
        if self._settings.vision_provider == "disabled":
            grace_cutoff = current - timedelta(seconds=self._settings.vision_grace_seconds)
            candidates = self._store.list_candidates_for_vision_fallback(
                older_than=grace_cutoff,
                limit=1000,
            )
            for event in candidates:
                self._store.set_null_reason(
                    event.event_id, "vision_disabled_and_no_ring_llm_push"
                )
            return 0
        return self.run_vision_fallback_once(now=current)

    def run_vision_fallback_once(self, *, now: datetime | None = None) -> int:
        current = now or datetime.now(tz=UTC)
        if self._resilience.reauth_required:
            return 0

        grace_cutoff = current - timedelta(seconds=self._settings.vision_grace_seconds)
        candidates = self._store.list_candidates_for_vision_fallback(older_than=grace_cutoff)
        if not candidates:
            return 0

        cameras_by_id: dict[str, CameraDevice] = {
            cam.device_id: cam for cam in self._ring.list_cameras()
        }
        described_count = 0

        for event in candidates:
            cam = cameras_by_id.get(event.device_id)
            if cam and cam.e2ee_enabled:
                self._store.set_null_reason(event.event_id, "e2ee_enabled")
                continue

            if self._settings.vision_provider == "disabled":
                self._store.set_null_reason(
                    event.event_id, "vision_disabled_and_no_ring_llm_push"
                )
                continue

            if not self._resilience.can_fetch_media(now=current):
                self._store.set_null_reason(event.event_id, "daily_media_budget_exhausted")
                continue

            frames: list[bytes] = []
            saved_media_ref: str | None = None

            can_snap = True
            if cam and cam.battery_powered:
                can_snap = self._resilience.can_request_battery_snapshot(
                    event.device_id,
                    min_interval_seconds=self._settings.min_battery_snapshot_interval_seconds,
                    now=current,
                )

            if can_snap:
                snap_bytes = self._ring.fetch_snapshot_jpeg(
                    event.device_id, event_id=event.event_id
                )
                if snap_bytes:
                    self._resilience.consume_media_budget(now=current)
                    if cam and cam.battery_powered:
                        self._resilience.mark_battery_snapshot(event.device_id, now=current)
                    masked = apply_privacy_zones_to_jpeg(
                        snap_bytes, cam.privacy_zones if cam else []
                    )
                    self._settings.media_dir.mkdir(parents=True, exist_ok=True)
                    snap_file = self._settings.media_dir / f"{event.event_id}_snap.jpg"
                    snap_file.write_bytes(masked)
                    frames = [masked]
                    saved_media_ref = str(snap_file)

            if not frames and self._resilience.can_fetch_media(now=current):
                clip_url = self._ring.fetch_recording_url(event.device_id, event.event_id)
                if clip_url:
                    self._resilience.consume_media_budget(now=current)
                    frame_paths: list[Path] = extract_silent_frames_from_clip(
                        clip_url,
                        self._settings.media_dir,
                        event.event_id,
                    )
                    for fp in frame_paths:
                        masked_frame = apply_privacy_zones_to_jpeg(
                            fp.read_bytes(), cam.privacy_zones if cam else []
                        )
                        fp.write_bytes(masked_frame)
                        frames.append(masked_frame)
                    if frame_paths:
                        saved_media_ref = str(frame_paths[0])

            if not frames:
                reason = (
                    "battery_snapshot_throttled"
                    if (cam and cam.battery_powered and not can_snap)
                    else "no_media_available"
                )
                self._store.set_null_reason(event.event_id, reason)
                continue

            try:
                sentence = self._vision.describe_frames(frames, camera_name=event.device_name)
            except VisionGuardrailRejectedError:
                self._store.set_null_reason(event.event_id, "vision_guardrail_rejected")
                continue
            except Exception:  # noqa: BLE001
                self._store.set_null_reason(event.event_id, "vision_provider_error")
                continue

            if sentence:
                self._store.save_own_vision_description(
                    event.event_id,
                    sentence,
                    media_path=saved_media_ref,
                )
                self._resilience.vision_fallbacks_run += 1
                described_count += 1
            else:
                self._store.set_null_reason(event.event_id, "vision_returned_empty")

        return described_count

    def health_snapshot(self, *, now: datetime | None = None) -> HealthSnapshot:
        current = now or datetime.now(tz=UTC)
        push_silent = self._resilience.is_push_silently_dead(now=current)
        spike_status = load_spike_status(self._settings.spike_gate_path)
        if self._resilience.reauth_required:
            overall = "reauth_required"
        elif push_silent:
            overall = "degraded"
        else:
            overall = "ok"

        token_rotations = self._resilience.token_rotations
        if isinstance(self._ring, LivePythonRingAdapter):
            token_rotations = max(token_rotations, self._ring.token_rotation_count)

        return HealthSnapshot(
            status=overall,  # type: ignore[arg-type]
            reauth_required=self._resilience.reauth_required,
            reauth_message=self._resilience.reauth_reason,
            push_silence_warning=push_silent,
            spike_gate_status=spike_status,
            native_push_active=self.is_native_push_prose_enabled(),
            pushes_total=self._resilience.pushes_total,
            pushes_llm=self._resilience.pushes_llm,
            history_events_polled=self._resilience.history_events_polled,
            vision_fallbacks_run=self._resilience.vision_fallbacks_run,
            daily_media_fetches_used=self._resilience.daily_media_fetches_used,
            token_rotations=token_rotations,
            last_push_at=(
                self._resilience.last_push_at.isoformat()
                if self._resilience.last_push_at
                else None
            ),
            last_poll_at=(
                self._resilience.last_poll_at.isoformat()
                if self._resilience.last_poll_at
                else None
            ),
        )
