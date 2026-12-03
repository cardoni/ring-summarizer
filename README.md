# ring-summarizer

Standalone, single-household daily activity digest for Ring cameras. `ring-summarizer` compresses a full day of doorbell and motion alerts into one readable morning report—combining Ring's AI **Video Descriptions** (captured from live FCM push notifications when available) with 60-second Event History metadata reconciliation and a privacy-preserving, **video-frame-only** (`ffmpeg -an`) vision fallback.

> **Standalone Project Notice:** `ring-summarizer` is a completely independent repository and application.

## Key Design Notes

- **Unofficial community integration:** Intended strictly for personal, single-household, read-only reporting. Ring's official Partner API does not expose AI Video Descriptions; native descriptions arrive transiently via FCM push (`android_config.body` when `description_provider == "llm"`) with no historical REST backfill.
- **Graceful fallback:** Missed pushes are recovered by 60-second history polling and described after a 15-minute grace window using silent still frames (`ffmpeg -an`) and a local Ollama vision model (`qwen2.5-vl:7b` default; cloud VLM strictly opt-in).
- **Privacy invariants:** Zero audio processing, zero facial recognition or identity inference, structured detection counts only, redacted logs, encrypted rotating refresh tokens (`ring_token.enc`), and automatic retention cleanup (30 days events/reports, 7 days frames).

## Quickstart & Deploy to Fly.io

```bash
# 1. Run test suite
uv run pytest -v

# 2. Deploy manually (or merge into main to auto-build & deploy via GitHub Actions)
flyctl deploy --remote-only
```
