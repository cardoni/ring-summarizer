"""SQLite event store with two-push upsert semantics and provenance separation (§3 & §4)."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from ring_summarizer.models import DetectionType, EventKind, EventRecord
from ring_summarizer.push_parser import ParsedPushEvent, should_prefer_incoming_push

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    device_id TEXT NOT NULL,
    device_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    created_epoch REAL NOT NULL,
    kind TEXT NOT NULL,
    detection_type TEXT NOT NULL,
    riid TEXT,
    description_provider TEXT,
    ring_description TEXT,
    own_description TEXT,
    null_reason TEXT,
    is_update INTEGER NOT NULL DEFAULT 0,
    push_count INTEGER NOT NULL DEFAULT 0,
    media_path TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_epoch ON events(created_epoch);
CREATE INDEX IF NOT EXISTS idx_events_device ON events(device_id, created_epoch);
"""


def _row_to_record(row: sqlite3.Row) -> EventRecord:
    created = datetime.fromisoformat(str(row["created_at"]))
    if created.tzinfo is None:
        created = created.replace(tzinfo=UTC)
    return EventRecord(
        event_id=str(row["event_id"]),
        device_id=str(row["device_id"]),
        device_name=str(row["device_name"]),
        created_at=created,
        kind=row["kind"],
        detection_type=row["detection_type"],
        riid=row["riid"],
        description_provider=row["description_provider"],
        ring_description=row["ring_description"],
        own_description=row["own_description"],
        null_reason=row["null_reason"],
        is_update=bool(row["is_update"]),
        push_count=int(row["push_count"]),
        media_path=row["media_path"],
    )


class EventStore:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def get_event(self, event_id: str) -> EventRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM events WHERE event_id = ?", (event_id,)
            ).fetchone()
        return _row_to_record(row) if row is not None else None

    def upsert_from_push(self, push: ParsedPushEvent) -> EventRecord:
        existing = self.get_event(push.event_id)
        ts_utc = push.created_at.astimezone(UTC)

        if existing is None:
            null_reason = (
                None
                if push.ring_description
                else f"push_provider_{push.description_provider or 'none'}"
            )
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO events (
                        event_id, device_id, device_name, created_at, created_epoch,
                        kind, detection_type, riid, description_provider,
                        ring_description, own_description, null_reason,
                        is_update, push_count, media_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, 1, NULL)
                    """,
                    (
                        push.event_id,
                        push.device_id,
                        push.device_name,
                        ts_utc.isoformat(),
                        ts_utc.timestamp(),
                        push.kind,
                        push.detection_type,
                        push.riid,
                        push.description_provider,
                        push.ring_description,
                        null_reason,
                        int(push.is_update),
                    ),
                )
            inserted = self.get_event(push.event_id)
            assert inserted is not None
            return inserted

        prefer_incoming = should_prefer_incoming_push(existing, push)
        new_ring_desc = (
            push.ring_description
            if (prefer_incoming and push.ring_description)
            else existing.ring_description
        )
        new_provider = (
            push.description_provider
            if (prefer_incoming and push.description_provider)
            else existing.description_provider
        )
        new_detection: DetectionType = (
            push.detection_type
            if existing.detection_type == "other" and push.detection_type != "other"
            else existing.detection_type
        )
        new_null_reason = (
            None if (new_ring_desc or existing.own_description) else existing.null_reason
        )

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE events
                   SET detection_type = ?,
                       riid = COALESCE(?, riid),
                       description_provider = ?,
                       ring_description = ?,
                       null_reason = ?,
                       is_update = ?,
                       push_count = push_count + 1
                 WHERE event_id = ?
                """,
                (
                    new_detection,
                    push.riid,
                    new_provider,
                    new_ring_desc,
                    new_null_reason,
                    int(push.is_update or existing.is_update),
                    push.event_id,
                ),
            )
        updated = self.get_event(push.event_id)
        assert updated is not None
        return updated

    def upsert_from_history(
        self,
        *,
        event_id: str,
        device_id: str,
        device_name: str,
        created_at: datetime,
        kind: EventKind,
        detection_type: DetectionType,
    ) -> tuple[EventRecord, bool]:
        existing = self.get_event(event_id)
        ts_utc = created_at.astimezone(UTC)
        if existing is None:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO events (
                        event_id, device_id, device_name, created_at, created_epoch,
                        kind, detection_type, null_reason, is_update, push_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'history_poll_no_push', 0, 0)
                    """,
                    (
                        event_id,
                        device_id,
                        device_name,
                        ts_utc.isoformat(),
                        ts_utc.timestamp(),
                        kind,
                        detection_type,
                    ),
                )
            record = self.get_event(event_id)
            assert record is not None
            return record, True

        if existing.detection_type == "other" and detection_type != "other":
            with self._connect() as conn:
                conn.execute(
                    "UPDATE events SET detection_type = ? WHERE event_id = ?",
                    (detection_type, event_id),
                )
            refreshed = self.get_event(event_id)
            assert refreshed is not None
            return refreshed, False
        return existing, False

    def save_own_vision_description(
        self,
        event_id: str,
        own_description: str,
        *,
        media_path: str | None = None,
    ) -> EventRecord:
        cleaned = own_description.strip()
        if not cleaned:
            raise ValueError("own_description must be non-empty.")
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE events
                   SET own_description = ?,
                       null_reason = NULL,
                       media_path = COALESCE(?, media_path)
                 WHERE event_id = ?
                """,
                (cleaned, media_path, event_id),
            )
        record = self.get_event(event_id)
        if record is None:
            raise KeyError(f"Unknown event_id: {event_id}")
        return record

    def set_null_reason(self, event_id: str, reason: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE events
                   SET null_reason = ?
                 WHERE event_id = ?
                   AND ring_description IS NULL
                   AND own_description IS NULL
                """,
                (reason, event_id),
            )

    def list_candidates_for_vision_fallback(
        self,
        *,
        older_than: datetime,
        limit: int = 25,
    ) -> list[EventRecord]:
        cutoff_epoch = older_than.astimezone(UTC).timestamp()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM events
                 WHERE ring_description IS NULL
                   AND own_description IS NULL
                   AND (
                       null_reason IS NULL
                       OR null_reason LIKE 'push_provider_%'
                       OR null_reason = 'history_poll_no_push'
                   )
                   AND created_epoch <= ?
                 ORDER BY created_epoch ASC
                 LIMIT ?
                """,
                (cutoff_epoch, limit),
            ).fetchall()
        return [_row_to_record(r) for r in rows]

    def list_events_for_local_date(
        self,
        date_str: str,
        *,
        timezone_name: str = "America/Los_Angeles",
    ) -> list[EventRecord]:
        tz = ZoneInfo(timezone_name)
        day_start_local = datetime.fromisoformat(f"{date_str}T00:00:00").replace(tzinfo=tz)
        day_end_local = day_start_local + timedelta(days=1)
        start_epoch = day_start_local.astimezone(UTC).timestamp()
        end_epoch = day_end_local.astimezone(UTC).timestamp()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM events
                 WHERE created_epoch >= ? AND created_epoch < ?
                 ORDER BY created_epoch ASC, event_id ASC
                """,
                (start_epoch, end_epoch),
            ).fetchall()
        return [_row_to_record(r) for r in rows]

    def list_available_dates(
        self,
        *,
        timezone_name: str = "America/Los_Angeles",
        exclude_null_reasons: frozenset[str] | None = None,
    ) -> list[str]:
        tz = ZoneInfo(timezone_name)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT created_at, ring_description, own_description, null_reason
                  FROM events
                 ORDER BY created_epoch DESC
                """
            ).fetchall()
        seen: dict[str, None] = {}
        for row in rows:
            if (
                exclude_null_reasons
                and not row["ring_description"]
                and not row["own_description"]
                and row["null_reason"] in exclude_null_reasons
            ):
                continue
            dt = datetime.fromisoformat(str(row["created_at"]))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            seen[dt.astimezone(tz).strftime("%Y-%m-%d")] = None
        return list(seen.keys())

    def purge_older_than(self, cutoff: datetime) -> int:
        cutoff_epoch = cutoff.astimezone(UTC).timestamp()
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM events WHERE created_epoch < ?",
                (cutoff_epoch,),
            )
            return int(cur.rowcount)
