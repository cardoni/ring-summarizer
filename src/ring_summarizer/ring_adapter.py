"""Read-only Ring client adapter protocol, live `python-ring-doorbell` bridge, and demo adapter (§5.7)."""

from __future__ import annotations

import asyncio
import io
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from PIL import Image, ImageDraw

from ring_summarizer.models import (
    CameraDevice,
    DetectionType,
    EventKind,
    PrivacyZone,
    normalize_structured_detection,
)
from ring_summarizer.token_store import EncryptedTokenStore


@dataclass(frozen=True, slots=True)
class HistoryEventItem:
    event_id: str
    device_id: str
    device_name: str
    created_at: datetime
    kind: EventKind
    detection_type: DetectionType


class ReadOnlyRingAdapter(Protocol):
    def list_cameras(self) -> list[CameraDevice]:
        ...

    def fetch_recent_history(self, *, limit_per_camera: int = 30) -> list[HistoryEventItem]:
        ...

    def fetch_snapshot_jpeg(self, device_id: str, *, event_id: str | None = None) -> bytes | None:
        ...

    def fetch_recording_url(self, device_id: str, event_id: str) -> str | None:
        ...


class LivePythonRingAdapter:
    """Live read-only adapter wrapping `python-ring-doorbell` (`ring_doorbell[listen]`)."""

    def __init__(
        self,
        *,
        token_store: EncryptedTokenStore,
        user_agent: str = "ring-summarizer/0.1.0",
    ) -> None:
        try:
            from ring_doorbell import Auth, Ring  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Live Ring mode requires `ring-doorbell[listen]`. "
                "Install with `pip install '.[ring]'` or set DEMO_MODE=true."
            ) from exc

        refresh_token = token_store.load_token()
        if not refresh_token:
            raise RuntimeError(
                "No encrypted refresh token found. Run `ring-auth-cli` once and pass the "
                "refresh token to `ring-summarizer auth-bootstrap --token <TOKEN>`."
            )

        self._token_store = token_store
        self._auth = Auth(
            user_agent,
            {"refresh_token": refresh_token},
            token_updater=self._handle_token_update,
        )
        self._ring = Ring(self._auth)
        self._listener: Any = None

    def _handle_token_update(self, token_dict: dict[str, Any]) -> None:
        new_rt = token_dict.get("refresh_token")
        if isinstance(new_rt, str) and new_rt.strip():
            self._token_store.on_refresh_token_updated(new_rt)

    def _run_sync(self, coro: Any) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result(timeout=30)

    def _all_doorbots(self) -> list[Any]:
        self._run_sync(self._ring.async_update_data())
        devs = self._ring.devices()
        return list(devs.get("authorized_doorbots", [])) + list(devs.get("doorbots", [])) + list(
            devs.get("stickup_cams", [])
        )

    def list_cameras(self) -> list[CameraDevice]:
        cameras: list[CameraDevice] = []
        for dev in self._all_doorbots():
            battery = bool(getattr(dev, "battery_life", None) is not None)
            cameras.append(
                CameraDevice(
                    device_id=str(getattr(dev, "id", getattr(dev, "device_id", ""))),
                    name=str(getattr(dev, "name", "Ring Camera")),
                    battery_powered=battery,
                    e2ee_enabled=False,
                    video_descriptions_enabled=True,
                )
            )
        return cameras

    def fetch_recent_history(self, *, limit_per_camera: int = 30) -> list[HistoryEventItem]:
        items: list[HistoryEventItem] = []
        for dev in self._all_doorbots():
            dev_id = str(getattr(dev, "id", getattr(dev, "device_id", "")))
            dev_name = str(getattr(dev, "name", "Ring Camera"))
            raw_events = self._run_sync(dev.async_history(limit=limit_per_camera))
            for raw in raw_events or []:
                if isinstance(raw, dict):
                    items.append(
                        map_raw_ring_history_dict(raw, device_id=dev_id, device_name=dev_name)
                    )
        return items

    def fetch_snapshot_jpeg(self, device_id: str, *, event_id: str | None = None) -> bytes | None:
        for dev in self._all_doorbots():
            if str(getattr(dev, "id", getattr(dev, "device_id", ""))) == device_id:
                snap = self._run_sync(dev.async_get_snapshot())
                return bytes(snap) if snap else None
        return None

    def fetch_recording_url(self, device_id: str, event_id: str) -> str | None:
        for dev in self._all_doorbots():
            if str(getattr(dev, "id", getattr(dev, "device_id", ""))) == device_id:
                url = self._run_sync(dev.async_recording_url(int(event_id)))
                return str(url) if url else None
        return None

    async def start_push_listener(
        self,
        on_push_payload: Callable[[dict[str, Any]], None],
    ) -> None:
        from ring_doorbell.listen import RingEventListener  # type: ignore[import-not-found]

        await self._ring.async_update_data()
        listener = RingEventListener(self._ring)

        def _callback(ring_event: Any) -> None:
            payload: dict[str, Any] = {
                "data": {
                    "event": {
                        "ding": {
                            "id": str(getattr(ring_event, "id", "")),
                            "doorbot_id": str(getattr(ring_event, "doorbot_id", "")),
                            "doorbot_description": str(getattr(ring_event, "device_name", "")),
                            "kind": str(getattr(ring_event, "kind", "motion")),
                            "detection_type": getattr(ring_event, "detection_type", None),
                            "created_at": getattr(ring_event, "now", None),
                        },
                        "description_provider": getattr(
                            ring_event, "description_provider", None
                        ),
                        "is_update": bool(getattr(ring_event, "is_update", False)),
                    },
                    "android_config": {
                        "body": getattr(ring_event, "description", None),
                    },
                }
            }
            on_push_payload(payload)

        await listener.start(_callback)
        self._listener = listener


class SyntheticDemoRingAdapter:
    def __init__(
        self,
        *,
        cameras: list[CameraDevice] | None = None,
        history_events: list[HistoryEventItem] | None = None,
        snapshots_available: bool = True,
    ) -> None:
        self._cameras = cameras or [
            CameraDevice(
                device_id="cam-front-door",
                name="Front Door",
                battery_powered=False,
                e2ee_enabled=False,
                video_descriptions_enabled=True,
                privacy_zones=[PrivacyZone("public_sidewalk", 0.0, 0.0, 1.0, 0.18)],
            ),
            CameraDevice(
                device_id="cam-driveway",
                name="Driveway",
                battery_powered=True,
                e2ee_enabled=False,
                video_descriptions_enabled=True,
            ),
            CameraDevice(
                device_id="cam-backyard",
                name="Backyard Patio",
                battery_powered=True,
                e2ee_enabled=False,
                video_descriptions_enabled=True,
            ),
        ]
        self._history = list(history_events or [])
        self._snapshots_available = snapshots_available

    def add_history_event(self, item: HistoryEventItem) -> None:
        self._history.append(item)

    def list_cameras(self) -> list[CameraDevice]:
        return list(self._cameras)

    def fetch_recent_history(self, *, limit_per_camera: int = 30) -> list[HistoryEventItem]:
        return list(self._history[-limit_per_camera * max(1, len(self._cameras)) :])

    def fetch_snapshot_jpeg(self, device_id: str, *, event_id: str | None = None) -> bytes | None:
        if not self._snapshots_available:
            return None
        img = Image.new("RGB", (320, 180), color=(34, 47, 62))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 60, 280, 155], outline=(200, 214, 229), width=2)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=82)
        return buf.getvalue()

    def fetch_recording_url(self, device_id: str, event_id: str) -> str | None:
        return None


def map_raw_ring_history_dict(
    raw: dict[str, object],
    *,
    device_id: str,
    device_name: str,
) -> HistoryEventItem:
    raw_id = str(raw.get("id", ""))
    raw_kind = str(raw.get("kind", "motion"))
    kind: EventKind = (
        "ding"
        if raw_kind == "ding"
        else ("on_demand" if raw_kind == "on_demand" else "motion")
    )
    cv_props = raw.get("cv_properties")
    cv_det = cv_props.get("detection_type") if isinstance(cv_props, dict) else None
    raw_det = raw.get("detection_type") or cv_det
    detection_type = normalize_structured_detection(
        str(raw_det) if raw_det is not None else None,
        kind,
    )
    created_raw = raw.get("created_at")
    if isinstance(created_raw, datetime):
        created_at = created_raw
    else:
        created_at = datetime.fromisoformat(str(created_raw).replace("Z", "+00:00"))
    return HistoryEventItem(
        event_id=raw_id,
        device_id=device_id,
        device_name=device_name,
        created_at=created_at,
        kind=kind,
        detection_type=detection_type,
    )
