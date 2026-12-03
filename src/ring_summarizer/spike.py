"""Phase 1 Spike Evaluator & Gate Persistence (§4 Phase 1 & §6.1)."""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from ring_summarizer.models import SpikeStatus


@dataclass(frozen=True, slots=True)
class SpikeSampleObservation:
    sample_index: int
    description_provider_is_llm: bool
    matches_ring_app_history: bool
    observed_two_push_update: bool = False
    second_push_delay_ms: int | None = None
    structured_detection_type: str = "other"


@dataclass(frozen=True, slots=True)
class RedactedSpikeResult:
    evaluated_at: str
    total_sampled: int
    llm_provider_count: int
    app_exact_match_count: int
    two_push_update_count: int
    median_second_push_delay_ms: float | None
    observed_detection_types: list[str]
    match_ratio: float
    status: SpikeStatus
    decision_note: str


def evaluate_spike_samples(
    samples: list[SpikeSampleObservation],
    *,
    min_samples: int = 5,
    min_match_ratio: float = 0.8,
) -> RedactedSpikeResult:
    total = len(samples)
    llm_count = sum(1 for s in samples if s.description_provider_is_llm)
    match_count = sum(
        1 for s in samples if s.description_provider_is_llm and s.matches_ring_app_history
    )
    two_push_count = sum(1 for s in samples if s.observed_two_push_update)
    delays = [s.second_push_delay_ms for s in samples if s.second_push_delay_ms is not None]
    median_delay = float(statistics.median(delays)) if delays else None
    det_types = sorted(
        {s.structured_detection_type for s in samples if s.structured_detection_type}
    )

    now_iso = datetime.now(tz=UTC).isoformat()
    if total < min_samples:
        return RedactedSpikeResult(
            evaluated_at=now_iso,
            total_sampled=total,
            llm_provider_count=llm_count,
            app_exact_match_count=match_count,
            two_push_update_count=two_push_count,
            median_second_push_delay_ms=median_delay,
            observed_detection_types=det_types,
            match_ratio=round(match_count / total, 4) if total else 0.0,
            status="PENDING_LIVE_VERIFICATION",
            decision_note=(
                f"Insufficient sample size ({total}/{min_samples}); "
                f"requires >= {min_samples} events."
            ),
        )

    ratio = match_count / total
    status: SpikeStatus = "GO" if ratio >= min_match_ratio else "NO_GO"
    note = (
        f"GO: {match_count}/{total} ({ratio:.0%}) events delivered `description_provider == 'llm'` "
        "matching Ring app Event History (>= 80% threshold)."
        if status == "GO"
        else f"NO_GO: Only {match_count}/{total} ({ratio:.0%}) events matched; routing primary "
        "ingest to Phase 2B own-vision fallback."
    )
    return RedactedSpikeResult(
        evaluated_at=now_iso,
        total_sampled=total,
        llm_provider_count=llm_count,
        app_exact_match_count=match_count,
        two_push_update_count=two_push_count,
        median_second_push_delay_ms=median_delay,
        observed_detection_types=det_types,
        match_ratio=round(ratio, 4),
        status=status,
        decision_note=note,
    )


def save_spike_result(path: Path, result: RedactedSpikeResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(result), indent=2) + "\n", encoding="utf-8")


def load_spike_status(path: Path) -> SpikeStatus:
    if not path.is_file():
        return "PENDING_LIVE_VERIFICATION"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        status = str(raw.get("status", "PENDING_LIVE_VERIFICATION"))
        if status in {"PENDING_LIVE_VERIFICATION", "GO", "NO_GO"}:
            return status  # type: ignore[return-value]
    except Exception:  # noqa: BLE001
        return "PENDING_LIVE_VERIFICATION"
    return "PENDING_LIVE_VERIFICATION"
