# Doorway attendance repair — 2026-12-01

## Findings and behavior

These are code-path findings, not a replay of the historical failed camera walk.

- `vision/door_crossing.py: DoorCrossingEngine.observe`: the old path expired after the configured gap (default 750 ms) and required an observed stable Transition sample. A fast crossing or slow inference could skip that sample. The new guarded segment interpolation accepts gaps up to 2.5 seconds only for the same verified employee, an established origin, an ordered route through the configured polygons, sufficient corridor coverage, and plausible displacement when body boxes are available. Tangential or out-of-corridor motion does not qualify. Interpolated timestamps are explicitly estimated with observation bounds; they are not exact physical crossing times.
- `verification_reason/verified`: the old doorway gate required three recent qualifying face samples, even after the identity manager had already locked that employee. A real face-lock employee ID and verification provenance now qualify without repeating doorway face inference. Unverified tracks still go through pending/review. Reliable current body geometry is still required.
- `preview.py: _seed/door_observations`: preserve doorway IDs across a short same-authoritative-track handoff, and propagate face-lock provenance and normalized body geometry. Cache lifetime uses displayed observation time so delayed inference does not invalidate it incorrectly.
- `door_service.py: persist/run/expire_pending`: the writer already existed and confirmed crossings already wrote a SourceEvent in the same transaction. It now validates camera/company/site/zone scope, retains failed queued events for retry, logs failures, exposes heartbeat/retries/errors/backlog, and continues other events. Expired unresolved crossings create an unknown SourceEvent for Identity review. The outbox remains in memory: process termination before commit can still lose queued work.
- `domain.py: attendance`: daily attendance is derived on each API request from immutable source events and review outcomes. There is no stale daily-rollup table to upsert. MIN confirmed ENTRY and MAX confirmed EXIT, closed/open trip intervals, live inside minutes, and anomaly flags are returned. Payroll closed-interval minutes remain unchanged.
- `App.tsx`: the old combined workspace poll could be blocked by an open dialog or another failed endpoint. Attendance/events now refresh independently every two seconds while visible, on focus, and when the doorway log feed observes a change. Errors are visible. This is polling latency, not a zero-latency push guarantee.

## Files modified for this request

Backend paths below are under `src/workledger/`:

| File | Functions / change |
| --- | --- |
| `vision/door_crossing.py` | config validation, Passage state, verification_reason, segment_regions, bridge, observe, verified; guarded interpolation and complete reverse-trip cooldown rearming |
| `vision/presentation.py` | attendance_proof; actual face-lock provenance |
| `vision/runtime.py` | complete/fallback preview attendance proof; metadata only |
| `vision/preview.py` | _seed, door_observations; doorway continuity and normalized body/provenance metadata |
| `vision/door_service.py` | status, persist, expire_pending, start, run, shutdown; transactional source events, review routing, retry diagnostics |
| `vision/door_routes.py` | crossings; IN/OUT, names, site-local timestamps/offset, estimated timing, effective human-review status |
| `vision/routes.py` | Identity review feed; doorway rejection reason |
| `domain.py` | attendance; daily MIN/MAX and trip/live-duration fields |
| `main.py` | daily endpoint; timezone, generation time, revision |

Frontend paths under `apps/web/src/`:

| File | Change |
| --- | --- |
| `App.tsx` | independent attendance polling, stale-response protection, error display, live duration/trips |
| `api.ts` | attendance response types |
| `DoorwayTimeLogs.tsx` | site timezone, estimated timestamps, attendance refresh signal |
| `DoorZoneEditor.tsx` | writer health/backlog/retries and path-reset diagnostics |

Tests: `tests/test_door_zones.py` updated skipped-Transition expectation; `tests/test_door_attendance_e2e.py` added lock acceptance, 2.5-second boundary, invalid trajectories, repeated reverse trips, real writer/API persistence and live rollup, retry isolation, Identity review assignment, MIN/MAX and open-duration tests.

No migration or hardcoded zones added. No changes in this request to detector preprocessing, landmark alignment, AdaFace embeddings, matching thresholds, providers, or identity locking. A diff against the prior working recognition baseline (9d5b65f) is empty for those core files. Existing rollback/display-filter changes from the previous task remain.

## Verification and live check

- Ruff: passed. TypeScript: passed. Vite production build: passed.
- Real model self-test: passed with AdaFace 512-D, body ReID 256-D, ONNX Runtime CPU. Blank-frame inference approximately 1345 ms on this host; this is a smoke test, not an accuracy/camera-capacity benchmark.
- Full pytest: **175 passed**, one existing Starlette/httpx deprecation warning, using a short `--basetemp`. The sandbox's long Windows temporary path caused three unrelated gallery-path failures on the first run (172 passed); the short-path rerun passed all tests.

Restart the API once to load code; refresh the frontend. Existing saved zones remain. Enable live anchors in the zone editor and verify the body foot/torso anchor traverses A, Transition, B, then reverses. Pause in A/B long enough for configured origin dwell/inertia. Check writer_running, pending_writes, and the per-track reason if a path is rejected. Confirm four separate rows for IN/OUT/IN/OUT; Attendance must retain the earliest IN, latest OUT, and both completed trips. Check the correct site/business date. Review records do not affect confirmed attendance until assigned. Historical failed traversals are not reconstructed automatically.
