"""Typed configuration with built-in privacy and cloud-vision guardrails."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

NativePushMode = Literal["auto", "enabled", "disabled"]
VisionProviderKind = Literal["disabled", "ollama", "openai_compatible", "mock_synthetic"]


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_email_allowlist(raw: str | None) -> tuple[str, ...]:
    if raw is None:
        return ()
    return tuple(
        item.strip().lower() for item in raw.split(",") if item.strip()
    )


@dataclass(frozen=True, slots=True)
class Settings:
    """Application settings loaded from environment variables."""

    data_dir: Path
    timezone_name: str = "America/Los_Angeles"
    report_cron_hour: int = 7
    report_cron_minute: int = 0
    native_push_mode: NativePushMode = "auto"
    history_poll_interval_seconds: int = 60
    vision_grace_seconds: int = 900
    push_silence_hours: float = 6.0
    max_daily_media_fetches: int = 120
    min_battery_snapshot_interval_seconds: int = 600
    vision_provider: VisionProviderKind = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5-vl:7b"
    allow_cloud_vision: bool = False
    cloud_vlm_base_url: str = ""
    cloud_vlm_api_key: str = ""
    cloud_vlm_model: str = ""
    retention_days_events: int = 30
    retention_days_media: int = 7
    token_encryption_key: str = ""
    initial_refresh_token: str = ""
    household_auth_token: str = ""
    google_client_id: str = ""
    google_client_secret: str = ""
    session_secret: str = ""
    allowed_emails: tuple[str, ...] = ()
    public_base_url: str = ""
    demo_mode: bool = False

    def __post_init__(self) -> None:
        if self.vision_provider == "openai_compatible" and not self.allow_cloud_vision:
            raise ValueError(
                "Guardrail violation: VISION_PROVIDER='openai_compatible' requires explicit "
                "ALLOW_CLOUD_VISION=true opt-in so camera frames never leave the household "
                "network unintentionally."
            )
        if self.min_battery_snapshot_interval_seconds < 600:
            raise ValueError(
                "Guardrail violation: MIN_BATTERY_SNAPSHOT_INTERVAL_SECONDS must be >= 600s "
                "(10 minutes) to honor avoidSnapshotBatteryDrain on battery cameras."
            )
        if self.retention_days_events < 1 or self.retention_days_media < 1:
            raise ValueError("Retention days must be >= 1.")
        if self.google_oauth_enabled:
            if not self.google_client_secret.strip():
                raise ValueError(
                    "GOOGLE_CLIENT_SECRET is required when GOOGLE_CLIENT_ID is set."
                )
            if len(self.session_secret.strip()) < 16:
                raise ValueError(
                    "SESSION_SECRET (>= 16 chars) is required when GOOGLE_CLIENT_ID is set."
                )
            if not self.allowed_emails:
                raise ValueError(
                    "ALLOWED_EMAILS must contain at least one authorized email when "
                    "GOOGLE_CLIENT_ID is set."
                )

    @property
    def google_oauth_enabled(self) -> bool:
        return bool(self.google_client_id.strip())

    @property
    def db_path(self) -> Path:
        return self.data_dir / "events.db"

    @property
    def token_path(self) -> Path:
        return self.data_dir / "ring_token.enc"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def spike_gate_path(self) -> Path:
        return self.data_dir / "spike_gate.json"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        src = env if env is not None else dict(os.environ)
        push_mode_raw = src.get("NATIVE_PUSH_MODE", "auto").strip().lower()
        if push_mode_raw not in {"auto", "enabled", "disabled"}:
            raise ValueError(f"Unsupported NATIVE_PUSH_MODE: {push_mode_raw}")
        vision_raw = src.get("VISION_PROVIDER", "ollama").strip().lower()
        if vision_raw not in {"disabled", "ollama", "openai_compatible", "mock_synthetic"}:
            raise ValueError(f"Unsupported VISION_PROVIDER: {vision_raw}")

        return cls(
            data_dir=Path(src.get("RING_DATA_DIR", "./data")),
            timezone_name=src.get("RING_TIMEZONE", "America/Los_Angeles"),
            report_cron_hour=int(src.get("REPORT_CRON_HOUR", "7")),
            report_cron_minute=int(src.get("REPORT_CRON_MINUTE", "0")),
            native_push_mode=push_mode_raw,  # type: ignore[arg-type]
            history_poll_interval_seconds=int(src.get("HISTORY_POLL_INTERVAL_SECONDS", "60")),
            vision_grace_seconds=int(src.get("VISION_GRACE_SECONDS", "900")),
            push_silence_hours=float(src.get("PUSH_SILENCE_HOURS", "6")),
            max_daily_media_fetches=int(src.get("MAX_DAILY_MEDIA_FETCHES", "120")),
            min_battery_snapshot_interval_seconds=int(
                src.get("MIN_BATTERY_SNAPSHOT_INTERVAL_SECONDS", "600")
            ),
            vision_provider=vision_raw,  # type: ignore[arg-type]
            ollama_base_url=src.get("OLLAMA_BASE_URL", "http://localhost:11434"),
            ollama_model=src.get("OLLAMA_MODEL", "qwen2.5-vl:7b"),
            allow_cloud_vision=_parse_bool(src.get("ALLOW_CLOUD_VISION"), default=False),
            cloud_vlm_base_url=src.get("CLOUD_VLM_BASE_URL", ""),
            cloud_vlm_api_key=src.get("CLOUD_VLM_API_KEY", ""),
            cloud_vlm_model=src.get("CLOUD_VLM_MODEL", ""),
            retention_days_events=int(src.get("RETENTION_DAYS_EVENTS", "30")),
            retention_days_media=int(src.get("RETENTION_DAYS_MEDIA", "7")),
            token_encryption_key=src.get("RING_TOKEN_ENCRYPTION_KEY", ""),
            initial_refresh_token=src.get("RING_INITIAL_REFRESH_TOKEN", ""),
            household_auth_token=src.get("HOUSEHOLD_AUTH_TOKEN", ""),
            google_client_id=src.get("GOOGLE_CLIENT_ID", ""),
            google_client_secret=src.get("GOOGLE_CLIENT_SECRET", ""),
            session_secret=src.get("SESSION_SECRET", ""),
            allowed_emails=_parse_email_allowlist(src.get("ALLOWED_EMAILS")),
            public_base_url=src.get("PUBLIC_BASE_URL", ""),
            demo_mode=_parse_bool(src.get("DEMO_MODE"), default=False),
        )
