"""Tests for encrypted refresh-token rotation across restarts, 401 circuit breaker, and Phase 1 spike gate."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from cryptography.fernet import Fernet

from ring_summarizer.resilience import ResilienceTracker
from ring_summarizer.spike import (
    SpikeSampleObservation,
    evaluate_spike_samples,
    load_spike_status,
    save_spike_result,
)
from ring_summarizer.token_store import EncryptedTokenStore


class ResilienceAndSpikeTests(unittest.TestCase):
    def test_encrypted_refresh_token_rotation_survives_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            token_path = Path(tmp) / "ring_token.enc"
            key = Fernet.generate_key().decode("utf-8")

            store_instance_1 = EncryptedTokenStore(token_path, key)
            store_instance_1.save_token("initial_bootstrap_token_v1", is_rotation=False)
            store_instance_1.on_refresh_token_updated("rotated_refresh_token_v2")

            raw_disk = token_path.read_bytes()
            self.assertNotIn(b"rotated_refresh_token_v2", raw_disk)
            self.assertEqual(token_path.stat().st_mode & 0o777, 0o600)

            store_after_restart = EncryptedTokenStore(token_path, key)
            self.assertEqual(store_after_restart.load_token(), "rotated_refresh_token_v2")
            meta = store_after_restart.load_metadata()
            assert meta is not None
            self.assertEqual(meta.rotation_count, 1)

    def test_repeated_401_trips_reauth_circuit_breaker_and_push_silence_alerts(self) -> None:
        tracker = ResilienceTracker(max_auth_failures=3, push_silence_hours=6.0)
        tracker.record_auth_failure(401)
        tracker.record_auth_failure(401)
        self.assertFalse(tracker.reauth_required)
        tracker.record_auth_failure(401)
        self.assertTrue(tracker.reauth_required)
        self.assertIn("ring-auth-cli", tracker.reauth_reason or "")

        t0 = datetime(2026, 12, 2, 10, 0, tzinfo=UTC)
        delay = tracker.record_transient_error(now=t0, retry_after_seconds=45.0)
        self.assertEqual(delay, 45.0)
        self.assertTrue(tracker.is_in_backoff(now=t0 + timedelta(seconds=20)))
        self.assertFalse(tracker.is_in_backoff(now=t0 + timedelta(seconds=46)))

        tracker.record_push(is_llm=True, now=t0)
        tracker.record_poll(new_events=2, now=t0 + timedelta(hours=7))
        self.assertTrue(tracker.is_push_silently_dead(now=t0 + timedelta(hours=7)))

    def test_phase1_spike_decision_gate_go_vs_nogo_and_zero_prose_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gate_path = Path(tmp) / "spike_gate.json"

            go_samples = [
                SpikeSampleObservation(1, True, True, True, 2100, "person"),
                SpikeSampleObservation(2, True, True, True, 2800, "package"),
                SpikeSampleObservation(3, True, True, False, None, "vehicle"),
                SpikeSampleObservation(4, True, True, True, 1900, "person"),
                SpikeSampleObservation(5, False, False, False, None, "other"),
            ]
            go_res = evaluate_spike_samples(go_samples)
            self.assertEqual(go_res.status, "GO")
            self.assertAlmostEqual(go_res.match_ratio, 0.8)
            save_spike_result(gate_path, go_res)
            self.assertEqual(load_spike_status(gate_path), "GO")

            saved_json = json.loads(gate_path.read_text(encoding="utf-8"))
            self.assertNotIn("body", saved_json)
            self.assertNotIn("description", saved_json)

            nogo_samples = [
                SpikeSampleObservation(1, True, True, False, None, "person"),
                SpikeSampleObservation(2, False, False, False, None, "person"),
                SpikeSampleObservation(3, False, False, False, None, "package"),
                SpikeSampleObservation(4, False, False, False, None, "vehicle"),
                SpikeSampleObservation(5, False, False, False, None, "other"),
            ]
            nogo_res = evaluate_spike_samples(nogo_samples)
            self.assertEqual(nogo_res.status, "NO_GO")


if __name__ == "__main__":
    unittest.main()
