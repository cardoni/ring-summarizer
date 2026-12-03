# ADR 0002: Phase 1 Push-Payload Spike Gate & Mandatory Own-Vision Fallback

- **Status:** Accepted
- **Date:** 2026-12-03

## Decisions

1. **Explicit Phase 1 Spike Gate (`spike.py` + `spike_gate.json`):**
   - Operators run `ring-summarizer spike-evaluate` across `>= 5` real events compared side-by-side with the Ring app Event History.
   - Only redacted aggregate counts (never raw description prose) are written to `spike_gate.json`.
   - `>= 80%` (`>= 4/5`) sets `status = "GO"`; lower sets `status = "NO_GO"` and cleanly disables native push prose capture in `NATIVE_PUSH_MODE=auto`.
2. **First-Class Frame-Only Fallback (`Phase 2B`):**
   - History polling runs every 60s regardless of spike outcome so event counts always reconcile with the Ring app.
   - When `ring_description` remains `NULL` after `VISION_GRACE_SECONDS` (default 15 minutes), fallback fetches a snapshot (respecting `MIN_BATTERY_SNAPSHOT_INTERVAL_SECONDS = 600`) or 3 silent frames (`ffmpeg -an -t 5`) and queries a configurable vision model (local Ollama `qwen2.5-vl:7b` default; cloud VLM strictly opt-in).
   - Fallback output is stored in `own_description` (`source = "own-vision"`) and never overwrites `ring_description`.
