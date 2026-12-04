"""Read-only Ring client adapter protocol, live `python-ring-doorbell` bridge, and demo adapter."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from PIL import Image, ImageDraw

from ring_summarizer.logging_guard import configure_redacted_logging
from ring_summarizer.models import (
    CameraDevice,
    DetectionType,
    EventKind,
    PrivacyZone,
    normalize_structured_detection,
)
from ring_summarizer.token_store import EncryptedTokenStore

logger = configure_redacted_logging()


def decode_ring_refresh_token_envelope(stored_token: str) -> tuple[str, str | None]:
    """Extract `(raw_refresh_token, hardware_id)` from raw or `ring-auth-cli` base64 JSON."""
    cleaned = stored_token.strip()
    if not cleaned:
        return "", None
    try:
        padded = cleaned + "=" * (-len(cleaned) % 4)
        decoded = base64.b64decode(padded.encode("ascii")).decode("utf-8")
        parsed = json.loads(decoded)
    except (ValueError, UnicodeDecodeError):
        return cleaned, None
    if isinstance(parsed, dict):
        rt = parsed.get("rt") or parsed.get("refresh_token")
        hid = parsed.get("hid") or parsed.get("hardware_id")
        if isinstance(rt, str) and rt.strip():
            return rt.strip(), (str(hid).strip() if hid else None)
    return cleaned, None


def encode_ring_refresh_token_envelope(refresh_token: str, hardware_id: str | None) -> str:
    """Preserve `hardware_id` alongside rotated refresh tokens so restarts reuse the same hid."""
    if not hardware_id:
        return refresh_token
    raw = json.dumps(
        {"rt": refresh_token, "hid": hardware_id},
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.b64encode(raw).decode("ascii")


def extract_video_devices(devices_obj: Any) -> list[Any]:
    """Extract unique camera/doorbell devices from either `RingDevices` or a legacy `dict`."""
    if isinstance(devices_obj, dict):
        combined = (
            list(devices_obj.get("authorized_doorbots", []))
            + list(devices_obj.get("doorbots", []))
            + list(devices_obj.get("stickup_cams", []))
        )
    elif hasattr(devices_obj, "video_devices"):
        combined = list(devices_obj.video_devices)
    else:
        combined = (
            list(getattr(devices_obj, "authorized_doorbots", []))
            + list(getattr(devices_obj, "doorbots", []))
            + list(getattr(devices_obj, "stickup_cams", []))
        )
    seen: set[str] = set()
    unique: list[Any] = []
    for dev in combined:
        dev_id = str(getattr(dev, "id", getattr(dev, "device_id", id(dev))))
        if dev_id not in seen:
            seen.add(dev_id)
            unique.append(dev)
    return unique


def _decode_json_object(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except ValueError:
            return None
        if isinstance(parsed, dict):
            return parsed
    return None


def extract_fcm_notification_payload(
    notification: dict[str, Any],
    *,
    is_update: bool = False,
) -> dict[str, Any] | None:
    """Decode raw FCM notification (`data` + `android_config`) preserving LLM prose."""
    msg_data = notification.get("data")
    if not isinstance(msg_data, dict):
        return None

    if "gcmData" in msg_data:
        gcm_obj = _decode_json_object(msg_data.get("gcmData"))
        if gcm_obj is None:
            return None
        return {"data": gcm_obj}

    parsed_data = _decode_json_object(msg_data.get("data"))
    if parsed_data is None:
        return None

    parsed_android = _decode_json_object(msg_data.get("android_config"))
    if parsed_android is None:
        fallback_notif = _decode_json_object(notification.get("notification"))
        parsed_android = fallback_notif or {}

    if is_update:
        event_obj = parsed_data.get("event")
        if isinstance(event_obj, dict):
            event_obj["is_update"] = True
        else:
            parsed_data["is_update"] = True
    return {
        "data": parsed_data,
        "android_config": parsed_android,
    }


def summarize_fcm_notification_metadata(
    notification: dict[str, Any],
    extracted: dict[str, Any] | None,
) -> str:
    """Return a strictly metadata-only summary of an FCM notification (never prose or tokens)."""
    top_keys = sorted(str(k) for k in notification.keys())
    msg_data = notification.get("data")
    msg_keys = sorted(str(k) for k in msg_data.keys()) if isinstance(msg_data, dict) else []
    if extracted is None:
        return f"extracted=None top_keys={top_keys} msg_data_keys={msg_keys}"

    data_obj = extracted.get("data")
    data_keys = sorted(str(k) for k in data_obj.keys()) if isinstance(data_obj, dict) else []
    ev_obj = data_obj.get("event") if isinstance(data_obj, dict) else None
    ev_keys = sorted(str(k) for k in ev_obj.keys()) if isinstance(ev_obj, dict) else []
    android_obj = extracted.get("android_config")
    android_keys = (
        sorted(str(k) for k in android_obj.keys()) if isinstance(android_obj, dict) else []
    )
    provider = (
        ev_obj.get("description_provider")
        if isinstance(ev_obj, dict)
        else (data_obj.get("description_provider") if isinstance(data_obj, dict) else None)
    )
    has_body = bool(
        isinstance(android_obj, dict)
        and isinstance(android_obj.get("body"), str)
        and android_obj["body"].strip()
    )
    return (
        f"top_keys={top_keys} msg_data_keys={msg_keys} data_keys={data_keys} "
        f"event_keys={ev_keys} android_keys={android_keys} "
        f"description_provider={provider!r} has_body={has_body}"
    )


def _pad_b64url(value: str) -> str:
    cleaned = value.strip().strip('"')
    return cleaned + "=" * (-len(cleaned) % 4)


def _extract_webpush_param(raw: str, key: str) -> str:
    """Extract a base64url WebPush param (`dh`/`salt`) even after naive slicing."""
    parts = [part.strip() for part in re.split(r"[;,]", raw) if part.strip()]
    prefix = f"{key}="
    for part in parts:
        if part.startswith(prefix):
            return _pad_b64url(part[len(prefix) :])
    first = parts[0] if parts else raw.strip()
    return _pad_b64url(first)


def install_fcm_b64_padding_patch() -> None:
    """Fix `firebase-messaging` 0.4.5 WebPush header slicing and base64url padding."""
    try:
        from firebase_messaging.fcmpushclient import (  # type: ignore[import-not-found]
            FcmPushClient,
        )
    except ImportError:
        return

    current = FcmPushClient._decrypt_raw_data
    if getattr(current, "_ring_summarizer_patched", False):
        return

    def _padded_decrypt_raw_data(
        credentials: dict[str, dict[str, str]],
        crypto_key_str: str,
        salt_str: str,
        raw_data: bytes,
    ) -> bytes:
        dh_val = _extract_webpush_param(crypto_key_str, "dh")
        salt_val = _extract_webpush_param(salt_str, "salt")
        try:
            return bytes(current(credentials, dh_val, salt_val, raw_data))
        except Exception as exc:
            logger.warning(
                "FCM decrypt failed (%s: %s) dh_len=%d salt_len=%d raw_key_has_sep=%s",
                type(exc).__name__,
                str(exc),
                len(dh_val),
                len(salt_val),
                any(ch in crypto_key_str for ch in ";,="),
            )
            raise

    _padded_decrypt_raw_data._ring_summarizer_patched = True  # type: ignore[attr-defined]
    FcmPushClient._decrypt_raw_data = staticmethod(_padded_decrypt_raw_data)


def load_fcm_credentials(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("Could not load persisted FCM credentials; registering fresh credentials.")
        return None
    return loaded if isinstance(loaded, dict) else None


def save_fcm_credentials(path: Path, creds: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(creds, separators=(",", ":"), sort_keys=True).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".fcm_creds_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.chmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        os.chmod(path, 0o600)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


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
        fcm_credentials_path: Path | None = None,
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

        raw_refresh_token, hardware_id = decode_ring_refresh_token_envelope(refresh_token)
        self._token_store = token_store
        self._fcm_credentials_path = fcm_credentials_path or (
            token_store.path.parent / "fcm_credentials.json"
        )
        self._hardware_id = hardware_id
        self._auth = Auth(
            user_agent,
            {"refresh_token": raw_refresh_token},
            token_updater=self._handle_token_update,
            hardware_id=hardware_id,
        )
        self._ring = Ring(self._auth)
        self._listener: Any = None
        self._seen_push_ids: set[str] = set()

    @property
    def token_rotation_count(self) -> int:
        meta = self._token_store.load_metadata()
        return meta.rotation_count if meta else 0

    @property
    def is_push_listener_running(self) -> bool:
        if self._listener is None:
            return False
        if not bool(getattr(self._listener, "started", False)):
            return False
        receiver = getattr(self._listener, "_receiver", None)
        if receiver is not None and not bool(getattr(receiver, "do_listen", True)):
            return False
        return True

    def _handle_token_update(self, token_dict: dict[str, Any]) -> None:
        new_rt = token_dict.get("refresh_token")
        if isinstance(new_rt, str) and new_rt.strip():
            persisted = encode_ring_refresh_token_envelope(new_rt.strip(), self._hardware_id)
            self._token_store.on_refresh_token_updated(persisted)

    async def ensure_authenticated(self) -> None:
        token_dict = getattr(self._auth, "_token", None)
        if not isinstance(token_dict, dict) or not token_dict.get("access_token"):
            await self._auth.async_refresh_tokens()

    def _run_sync(self, coro: Any) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result(timeout=30)

    async def _async_all_doorbots(self) -> list[Any]:
        await self.ensure_authenticated()
        await self._ring.async_update_data()
        return extract_video_devices(self._ring.devices())

    def _all_doorbots(self) -> list[Any]:
        return list(self._run_sync(self._async_all_doorbots()))

    async def async_list_cameras(self) -> list[CameraDevice]:
        cameras: list[CameraDevice] = []
        for dev in await self._async_all_doorbots():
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

    def list_cameras(self) -> list[CameraDevice]:
        return list(self._run_sync(self.async_list_cameras()))

    async def async_fetch_recent_history(
        self, *, limit_per_camera: int = 30
    ) -> list[HistoryEventItem]:
        items: list[HistoryEventItem] = []
        for dev in await self._async_all_doorbots():
            dev_id = str(getattr(dev, "id", getattr(dev, "device_id", "")))
            dev_name = str(getattr(dev, "name", "Ring Camera"))
            raw_events = await dev.async_history(limit=limit_per_camera)
            for raw in raw_events or []:
                if isinstance(raw, dict):
                    items.append(
                        map_raw_ring_history_dict(raw, device_id=dev_id, device_name=dev_name)
                    )
        return items

    def fetch_recent_history(self, *, limit_per_camera: int = 30) -> list[HistoryEventItem]:
        return list(
            self._run_sync(self.async_fetch_recent_history(limit_per_camera=limit_per_camera))
        )

    async def async_fetch_snapshot_jpeg(
        self, device_id: str, *, event_id: str | None = None
    ) -> bytes | None:
        for dev in await self._async_all_doorbots():
            if str(getattr(dev, "id", getattr(dev, "device_id", ""))) == device_id:
                snap = await dev.async_get_snapshot()
                return bytes(snap) if snap else None
        return None

    def fetch_snapshot_jpeg(self, device_id: str, *, event_id: str | None = None) -> bytes | None:
        result = self._run_sync(self.async_fetch_snapshot_jpeg(device_id, event_id=event_id))
        return bytes(result) if isinstance(result, (bytes, bytearray)) else None

    async def async_fetch_recording_url(self, device_id: str, event_id: str) -> str | None:
        for dev in await self._async_all_doorbots():
            if str(getattr(dev, "id", getattr(dev, "device_id", ""))) == device_id:
                url = await dev.async_recording_url(int(event_id))
                return str(url) if url else None
        return None

    def fetch_recording_url(self, device_id: str, event_id: str) -> str | None:
        result = self._run_sync(self.async_fetch_recording_url(device_id, event_id))
        return str(result) if result else None

    async def start_push_listener(
        self,
        on_push_payload: Callable[[dict[str, Any]], Any],
    ) -> bool:
        from ring_doorbell.listen import RingEventListener  # type: ignore[import-not-found]

        install_fcm_b64_padding_patch()
        await self.ensure_authenticated()
        await self._ring.async_update_data()

        seen_push_ids = self._seen_push_ids

        class _RawFcmCapturingListener(RingEventListener):  # type: ignore[misc]
            def _on_notification(
                self,
                notification: dict[str, Any],
                persistent_id: str,
                obj: Any | None = None,
            ) -> None:
                try:
                    raw_payload = extract_fcm_notification_payload(notification)
                    logger.info(
                        "FCM push notification received: %s",
                        summarize_fcm_notification_metadata(notification, raw_payload),
                    )
                    if raw_payload is not None:
                        event_id = str(
                            raw_payload.get("data", {})
                            .get("event", {})
                            .get("ding", {})
                            .get("id", "")
                        )
                        if event_id and event_id in seen_push_ids:
                            raw_payload["data"].setdefault("event", {})["is_update"] = True
                        elif event_id:
                            seen_push_ids.add(event_id)
                            if len(seen_push_ids) > 2000:
                                seen_push_ids.clear()
                        result = on_push_payload(raw_payload)
                        if result is None:
                            logger.warning(
                                "FCM push payload ignored by parser (%s).",
                                summarize_fcm_notification_metadata(notification, raw_payload),
                            )
                        return
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Error in raw FCM notification handler (%s: %s).",
                        type(exc).__name__,
                        str(exc),
                    )
                try:
                    super()._on_notification(notification, persistent_id, obj)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Error in RingEventListener._on_notification (%s: %s).",
                        type(exc).__name__,
                        str(exc),
                    )

        saved_creds = load_fcm_credentials(self._fcm_credentials_path)
        logger.info(
            "Starting Ring FCM listener (persisted_fcm_credentials=%s).",
            saved_creds is not None,
        )

        def _on_fcm_creds_updated(creds: dict[str, Any]) -> None:
            try:
                save_fcm_credentials(self._fcm_credentials_path, creds)
                logger.info("Persisted updated FCM credentials to %s.", self._fcm_credentials_path)
            except OSError as exc:
                logger.warning("Failed to persist FCM credentials (%s).", type(exc).__name__)

        listener = _RawFcmCapturingListener(
            self._ring,
            credentials=saved_creds,
            credentials_updated_callback=_on_fcm_creds_updated,
        )

        def _legacy_callback(ring_event: Any) -> None:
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

        listener.add_notification_callback(_legacy_callback)
        started = bool(await listener.start(timeout=30))
        self._listener = listener
        logger.info("Ring FCM push listener started=%s", started)
        return started

    async def async_close(self) -> None:
        if self._listener is not None:
            stop_fn = getattr(self._listener, "stop", None)
            if callable(stop_fn):
                res = stop_fn()
                if asyncio.iscoroutine(res):
                    await res
            self._listener = None
        close_fn = getattr(self._auth, "async_close", None)
        if callable(close_fn):
            await close_fn()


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
        created_at = created_raw if created_raw.tzinfo else created_raw.replace(tzinfo=UTC)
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
