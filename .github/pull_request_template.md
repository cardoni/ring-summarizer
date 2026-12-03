## Summary

- 

## Privacy & Safety Guardrail Checklist (Required)

- [ ] **No audio:** Does not fetch, extract, decode, store, or transcribe audio (`ffmpeg -an` preserved).
- [ ] **No identification:** Does not add facial recognition, person naming, biometric traits, or motive inference.
- [ ] **No prose classification:** Event counts/classes derive strictly from structured `detection_type` / `kind` fields.
- [ ] **Provenance separation:** `[Ring]`, `[Own vision]`, `null` reasons, and `[Heuristic inference]` remain strictly distinct.
- [ ] **Redaction & synthetic-only fixtures:** Zero real customer descriptions, device IDs, snapshots, or tokens in fixtures, logs, or PR text.
- [ ] **Read-only:** Zero camera actuation, live-stream control, siren, light, or lock calls added.
