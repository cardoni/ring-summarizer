# Contributing & Non-Negotiable Privacy Guardrails

`ring-summarizer` is a personal, single-household read-only reporting tool. Every commit, issue, pull request, and test fixture **must** uphold all nine guardrails defined in the product specification:

1. **Zero Audio Processing (`ffmpeg -an` strictly enforced):**
   - Never download, demux, extract, transcribe, or store audio tracks from any camera clip.
   - Any video frame sampling command MUST pass `-an` (and `-sn -dn`) and output discrete still frames only. Speech-to-text libraries (`whisper`, `faster-whisper`, `speech_recognition`, etc.) are prohibited.
2. **Zero Facial Recognition or Person Identification:**
   - Never introduce face detection/embedding libraries, named-person tagging, `Familiar Faces` scraping, or prompts that ask a vision model to identify, name, or infer demographic/biometric traits or intent.
3. **Structured Classification Only (Never Infer Class from Prose):**
   - Event counts and categories (`person`, `package`, `vehicle`, `ding`, `other`) must come exclusively from structured Ring fields (`detection_type` / `sub_type`), never by regexing or parsing AI prose.
4. **Observation != Inference:**
   - Observed descriptions (`[Ring]` or `[Own vision]`) must carry explicit source provenance and never be conflated.
   - Heuristic flags (e.g., overnight activity `00:00–05:00`) must be clearly labelled as heuristic inferences in a separate report section.
5. **Zero Real Customer Data in Code, Fixtures, Logs, or Issues:**
   - **Never** paste or commit real Ring push payloads, real AI event descriptions, device IDs, hardware IDs, snapshots, or refresh tokens into tests, fixtures, issues, PRs, or screenshots.
   - Use strictly synthetic fixtures (`tests/synthetic_fixtures.py`).
   - All `EventRecord` representations and loggers must redact `ring_description`, `own_description`, `android_config.body`, and `refresh_token`.
6. **Read-Only Discipline:**
   - Never add endpoints or client calls that arm/disarm, unlock doors, trigger sirens/lights, initiate live two-way talk, or modify device state.
