# ADR 0001: Python 3.12 Stack & Fly.io Single-Instance Hosting for MVP

- **Status:** Accepted
- **Date:** 2026-12-03

## Decisions

### 1. Stack: Python (`uv` + FastAPI + SQLite + `python-ring-doorbell[listen]`)
- `python-ring-doorbell` PR #573 targets Python directly for capturing `description_provider == "llm"` push notifications (`android_config.body`) and two-push `is_update=True` tie-breaking.
- FastAPI + SQLite + `cryptography` (Fernet) + `httpx` keeps the ingest daemon, cron scheduler, encrypted rotating token store, and web UI in one lightweight container.

### 2. Cloud MVP Hosting: Fly.io (over Vercel)
- **Always-on FCM socket:** Ring offers no REST backfill for native AI descriptions. Fly Machines (`auto_stop_machines = "off"`, `min_machines_running = 1`) hold the 24/7 outbound FCM listener open; Vercel Functions cannot.
- **Persistent encrypted volume (`/data`):** Atomically stores `ring_token.enc` across every Ring OAuth refresh-token rotation alongside `events.db` (30d retention) and temporary frames (7d retention).
- **Native `ffmpeg -an` binary:** Installed cleanly in `Dockerfile` for video-only fallback frame extraction.
- **Fallback portability:** If cloud datacenter egress IPs draw Ring `406` WAF blocks during the Phase 1 spike, the same `Dockerfile` runs unchanged on a home mini-PC or NAS.
