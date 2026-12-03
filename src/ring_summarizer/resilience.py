"""Auth circuit breaker, rate-limit backoff, daily media budget, and push-silence monitor (§4.3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta


@dataclass(slots=True)
class ResilienceTracker:
    max_auth_failures: int = 3
    base_backoff_seconds: float = 5.0
    max_backoff_seconds: float = 900.0
    push_silence_hours: float = 6.0
    max_daily_media_fetches: int = 120

    consecutive_auth_failures: int = 0
    reauth_required: bool = False
    reauth_reason: str | None = None

    consecutive_transient_errors: int = 0
    backoff_until: datetime | None = None

    pushes_total: int = 0
    pushes_llm: int = 0
    history_events_polled: int = 0
    vision_fallbacks_run: int = 0
    token_rotations: int = 0

    last_push_at: datetime | None = None
    last_poll_at: datetime | None = None
    last_polled_new_event_at: datetime | None = None

    _media_budget_day: str = ""
    _media_fetches_today: int = 0
    _battery_last_snapshot: dict[str, datetime] = field(default_factory=dict)

    def record_auth_failure(self, status_code: int) -> None:
        self.consecutive_auth_failures += 1
        if self.consecutive_auth_failures >= self.max_auth_failures:
            self.reauth_required = True
            self.reauth_reason = (
                f"Ring returned HTTP {status_code} ({self.consecutive_auth_failures}x). "
                "Polling halted to prevent account lockout. Re-run `ring-auth-cli` and "
                "`ring-summarizer auth-bootstrap --token <NEW_TOKEN>`."
            )

    def record_auth_success(self) -> None:
        self.consecutive_auth_failures = 0
        self.reauth_required = False
        self.reauth_reason = None

    def record_transient_error(
        self,
        *,
        now: datetime | None = None,
        retry_after_seconds: float | None = None,
    ) -> float:
        current = now or datetime.now(tz=UTC)
        self.consecutive_transient_errors += 1
        computed = min(
            self.max_backoff_seconds,
            self.base_backoff_seconds * float(2 ** (self.consecutive_transient_errors - 1)),
        )
        delay = float(max(computed, retry_after_seconds or 0.0))
        self.backoff_until = current + timedelta(seconds=delay)
        return delay

    def record_request_success(self) -> None:
        self.consecutive_transient_errors = 0
        self.backoff_until = None

    def is_in_backoff(self, *, now: datetime | None = None) -> bool:
        if self.backoff_until is None:
            return False
        current = now or datetime.now(tz=UTC)
        return current < self.backoff_until

    def record_push(self, *, is_llm: bool, now: datetime | None = None) -> None:
        current = now or datetime.now(tz=UTC)
        self.pushes_total += 1
        if is_llm:
            self.pushes_llm += 1
        self.last_push_at = current

    def record_poll(self, *, new_events: int, now: datetime | None = None) -> None:
        current = now or datetime.now(tz=UTC)
        self.last_poll_at = current
        if new_events > 0:
            self.history_events_polled += new_events
            self.last_polled_new_event_at = current

    def is_push_silently_dead(self, *, now: datetime | None = None) -> bool:
        current = now or datetime.now(tz=UTC)
        if self.last_polled_new_event_at is None:
            return False
        threshold = timedelta(hours=self.push_silence_hours)
        if self.last_push_at is None:
            return (current - self.last_polled_new_event_at) >= threshold
        return (
            (current - self.last_push_at) >= threshold
            and self.last_polled_new_event_at > self.last_push_at
        )

    def can_fetch_media(self, *, now: datetime | None = None) -> bool:
        current = now or datetime.now(tz=UTC)
        day_key = current.strftime("%Y-%m-%d")
        if self._media_budget_day != day_key:
            self._media_budget_day = day_key
            self._media_fetches_today = 0
        return self._media_fetches_today < self.max_daily_media_fetches

    def consume_media_budget(self, *, now: datetime | None = None) -> bool:
        if not self.can_fetch_media(now=now):
            return False
        self._media_fetches_today += 1
        return True

    @property
    def daily_media_fetches_used(self) -> int:
        return self._media_fetches_today

    def can_request_battery_snapshot(
        self,
        device_id: str,
        *,
        min_interval_seconds: int = 600,
        now: datetime | None = None,
    ) -> bool:
        current = now or datetime.now(tz=UTC)
        previous = self._battery_last_snapshot.get(device_id)
        if previous is None:
            return True
        return (current - previous).total_seconds() >= min_interval_seconds

    def mark_battery_snapshot(self, device_id: str, *, now: datetime | None = None) -> None:
        self._battery_last_snapshot[device_id] = now or datetime.now(tz=UTC)
