"""Retention cleanup job enforcing 30-day event/report and 7-day media limits (§4.4.4)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ring_summarizer.store import EventStore


@dataclass(frozen=True, slots=True)
class RetentionSummary:
    events_purged: int
    media_files_deleted: int
    report_files_deleted: int


def run_retention_cleanup(
    *,
    store: EventStore,
    media_dir: Path,
    reports_dir: Path,
    retention_days_events: int = 30,
    retention_days_media: int = 7,
    now: datetime | None = None,
) -> RetentionSummary:
    current = now or datetime.now(tz=UTC)
    events_cutoff = current - timedelta(days=retention_days_events)
    media_cutoff_epoch = (current - timedelta(days=retention_days_media)).timestamp()
    reports_cutoff_date = events_cutoff.strftime("%Y-%m-%d")

    events_purged = store.purge_older_than(events_cutoff)

    media_deleted = 0
    if media_dir.is_dir():
        for file_path in media_dir.iterdir():
            if file_path.is_file() and file_path.stat().st_mtime < media_cutoff_epoch:
                file_path.unlink(missing_ok=True)
                media_deleted += 1

    reports_deleted = 0
    if reports_dir.is_dir():
        for report_file in reports_dir.glob("*.md"):
            stem = report_file.stem
            if len(stem) == 10 and stem < reports_cutoff_date:
                report_file.unlink(missing_ok=True)
                reports_deleted += 1

    return RetentionSummary(
        events_purged=events_purged,
        media_files_deleted=media_deleted,
        report_files_deleted=reports_deleted,
    )
