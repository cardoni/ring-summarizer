"""Deterministic daily activity report builder (§4 Phase 4 & §5.3–§5.4)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from ring_summarizer.models import (
    DescriptionSource,
    DetectionType,
    EventRecord,
    HeuristicFinding,
)

COLLAPSE_WINDOW_SECONDS = 120


@dataclass(frozen=True, slots=True)
class TimelineEntry:
    start_local: datetime
    end_local: datetime
    camera_name: str
    kind: str
    detection_type: DetectionType
    source: DescriptionSource
    description: str | None
    null_reason: str | None
    collapsed_count: int
    event_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CameraReportSection:
    camera_name: str
    raw_event_count: int
    counts_by_detection: dict[DetectionType, int]
    entries: list[TimelineEntry]


@dataclass(frozen=True, slots=True)
class DailyActivityReport:
    date_str: str
    timezone_name: str
    total_raw_events: int
    total_timeline_entries: int
    totals_by_detection: dict[DetectionType, int]
    totals_by_source: dict[DescriptionSource, int]
    cameras: list[CameraReportSection]
    heuristic_findings: list[HeuristicFinding]
    markdown: str


def _collapse_camera_events(
    events: list[EventRecord],
    tz: ZoneInfo,
) -> list[TimelineEntry]:
    if not events:
        return []

    clusters: list[list[EventRecord]] = []
    for ev in events:
        if not clusters:
            clusters.append([ev])
            continue
        prev = clusters[-1][-1]
        gap = (ev.created_at - prev.created_at).total_seconds()
        if gap < COLLAPSE_WINDOW_SECONDS and ev.detection_type == prev.detection_type:
            clusters[-1].append(ev)
        else:
            clusters.append([ev])

    entries: list[TimelineEntry] = []
    for group in clusters:
        first = group[0]
        last = group[-1]
        chosen_desc: str | None = None
        chosen_source: DescriptionSource = "none"
        for item in group:
            if item.ring_description:
                chosen_desc = item.ring_description
                chosen_source = "ring-native"
                break
        if chosen_desc is None:
            for item in group:
                if item.own_description:
                    chosen_desc = item.own_description
                    chosen_source = "own-vision"
                    break

        reason = first.null_reason if chosen_source == "none" else None
        entries.append(
            TimelineEntry(
                start_local=first.created_at.astimezone(tz),
                end_local=last.created_at.astimezone(tz),
                camera_name=first.device_name,
                kind=first.kind,
                detection_type=first.detection_type,
                source=chosen_source,
                description=chosen_desc,
                null_reason=reason,
                collapsed_count=len(group),
                event_ids=tuple(g.event_id for g in group),
            )
        )
    return entries


def _evaluate_heuristics(
    events: list[EventRecord],
    tz: ZoneInfo,
) -> list[HeuristicFinding]:
    findings: list[HeuristicFinding] = []
    for ev in events:
        local_dt = ev.created_at.astimezone(tz)
        if 0 <= local_dt.hour < 5 and ev.detection_type in {"person", "ding", "vehicle"}:
            findings.append(
                HeuristicFinding(
                    rule_id="overnight_0000_0500",
                    camera_name=ev.device_name,
                    summary=(
                        f"{local_dt.strftime('%H:%M')} at {ev.device_name} — "
                        "[Heuristic inference: overnight_0000_0500] "
                        f"Structured `{ev.detection_type}` "
                        "event occurred during quiet hours (00:00–05:00)."
                    ),
                    supporting_event_ids=(ev.event_id,),
                )
            )

    by_camera: dict[str, list[EventRecord]] = {}
    for ev in events:
        by_camera.setdefault(ev.device_name, []).append(ev)

    for cam_name, cam_events in by_camera.items():
        idx = 0
        while idx < len(cam_events):
            window_start = cam_events[idx].created_at
            window_end = window_start + timedelta(minutes=10)
            burst = [
                e for e in cam_events[idx:] if window_start <= e.created_at <= window_end
            ]
            if len(burst) >= 4:
                local_start = burst[0].created_at.astimezone(tz).strftime("%H:%M")
                local_end = burst[-1].created_at.astimezone(tz).strftime("%H:%M")
                findings.append(
                    HeuristicFinding(
                        rule_id="high_frequency_10m_burst",
                        camera_name=cam_name,
                        summary=(
                            f"{local_start}–{local_end} at {cam_name} — "
                            f"[Heuristic inference: high_frequency_10m_burst] {len(burst)} raw "
                            "events recorded within a 10-minute window."
                        ),
                        supporting_event_ids=tuple(b.event_id for b in burst),
                    )
                )
                idx += len(burst)
            else:
                idx += 1

    return findings


def _format_counts_inline(counts: dict[DetectionType, int]) -> str:
    ordered_keys: tuple[DetectionType, ...] = (
        "person",
        "package",
        "vehicle",
        "ding",
        "animal",
        "other",
    )
    parts = [f"{counts[k]} {k}" for k in ordered_keys if counts.get(k, 0) > 0]
    return ", ".join(parts) if parts else "0 events"


def _format_entry_line(entry: TimelineEntry) -> str:
    time_prefix = entry.start_local.strftime("%H:%M")
    collapse_suffix = (
        f" *(collapsed {entry.collapsed_count} events, "
        f"{entry.start_local.strftime('%H:%M')}–{entry.end_local.strftime('%H:%M')})*"
        if entry.collapsed_count > 1
        else ""
    )

    if entry.source == "ring-native" and entry.description:
        return f"- {time_prefix} — [Ring] {entry.description}{collapse_suffix}"
    if entry.source == "own-vision" and entry.description:
        return f"- {time_prefix} — [Own vision] {entry.description}{collapse_suffix}"

    label_kind = "Doorbell press" if entry.kind == "ding" else "Motion"
    reason_note = f" ({entry.null_reason})" if entry.null_reason else ""
    return (
        f"- {time_prefix} — {label_kind} ({entry.detection_type}) — "
        f"no description available{reason_note}.{collapse_suffix}"
    )


def build_daily_report(
    events: list[EventRecord],
    *,
    date_str: str,
    timezone_name: str = "America/Los_Angeles",
) -> DailyActivityReport:
    tz = ZoneInfo(timezone_name)
    sorted_events = sorted(events, key=lambda e: (e.created_at, e.event_id))

    grouped: dict[str, list[EventRecord]] = {}
    for ev in sorted_events:
        grouped.setdefault(ev.device_name, []).append(ev)

    camera_sections: list[CameraReportSection] = []
    total_detection_counter: Counter[DetectionType] = Counter()
    total_source_counter: Counter[DescriptionSource] = Counter()
    total_entries = 0

    for cam_name in sorted(grouped.keys()):
        cam_events = grouped[cam_name]
        det_counter: Counter[DetectionType] = Counter(e.detection_type for e in cam_events)
        for ev in cam_events:
            total_detection_counter[ev.detection_type] += 1
            total_source_counter[ev.effective_source] += 1

        entries = _collapse_camera_events(cam_events, tz)
        total_entries += len(entries)
        camera_sections.append(
            CameraReportSection(
                camera_name=cam_name,
                raw_event_count=len(cam_events),
                counts_by_detection=dict(det_counter),
                entries=entries,
            )
        )

    heuristics = _evaluate_heuristics(sorted_events, tz)

    lines: list[str] = [
        f"# Daily activity — {date_str}",
        "",
        (
            "> *Note: `[Ring]` lines quote Ring's cloud AI Video Descriptions of an event's "
            "opening seconds and may be inaccurate in poor lighting or fast motion. "
            "`[Own vision]` lines come from silent still frames (`ffmpeg -an`). "
            "Counts derive strictly from structured Ring detection metadata.*"
        ),
        "",
    ]

    if not camera_sections:
        lines.append("No camera events were recorded for this date.")
        lines.append("")
    else:
        for section in camera_sections:
            breakdown = _format_counts_inline(section.counts_by_detection)
            noun = "event" if section.raw_event_count == 1 else "events"
            lines.append(
                f"## {section.camera_name} ({section.raw_event_count} {noun}: {breakdown})"
            )
            for entry in section.entries:
                lines.append(_format_entry_line(entry))
            lines.append("")

    lines.append("## Overnight & notable (heuristic inferences)")
    if heuristics:
        for item in heuristics:
            lines.append(f"- {item.summary}")
    else:
        lines.append("- None flagged by overnight (00:00–05:00) or 10-minute burst rules.")
    lines.append("")

    overall_breakdown = _format_counts_inline(dict(total_detection_counter))
    ring_cnt = total_source_counter.get("ring-native", 0)
    own_cnt = total_source_counter.get("own-vision", 0)
    none_cnt = total_source_counter.get("none", 0)
    lines.append(
        f"## Totals across cameras: {len(sorted_events)} raw events "
        f"({total_entries} timeline lines after <2m duplicate collapse)"
    )
    lines.append(f"- **By structured detection:** {overall_breakdown}")
    lines.append(
        f"- **By description provenance:** {ring_cnt} `[Ring]`, "
        f"{own_cnt} `[Own vision]`, {none_cnt} metadata-only"
    )
    lines.append("")

    markdown = "\n".join(lines)
    return DailyActivityReport(
        date_str=date_str,
        timezone_name=timezone_name,
        total_raw_events=len(sorted_events),
        total_timeline_entries=total_entries,
        totals_by_detection=dict(total_detection_counter),
        totals_by_source=dict(total_source_counter),
        cameras=camera_sections,
        heuristic_findings=heuristics,
        markdown=markdown,
    )


def write_daily_report_file(report: DailyActivityReport, reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / f"{report.date_str}.md"
    out_path.write_text(report.markdown, encoding="utf-8")
    return out_path
