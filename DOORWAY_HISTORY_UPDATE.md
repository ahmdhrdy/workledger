# Doorway history and face previews — 2026-12-01

## Findings

1. `door_routes.crossings` returned only the newest100 events by default (hard cap500), without navigation. It did not filter pending/review rows. Added cursor-based pagination with deterministic time/ID ordering, a total count and all statuses. Existing list consumers remain compatible; `page=true` returns items/next_cursor/total.
2. The table in the supplied screenshot is live trigger diagnostics, not completed event history. It displayed track suffixes as the primary label. Diagnostics are now collapsed into troubleshooting and show employee names when a genuinely associated identity exists; otherwise Unknown Person. Raw IDs are tooltip-only.
3. No face snapshot was attached to DoorCrossing. `PreviewTracker._seed` now creates a112x112 display crop from the same analysis source image, using the existing5-point alignment when geometry is usable and a bounded face-box crop otherwise. This is display evidence only: no detection, embedding, alignment-for-recognition or matching rules changed. The doorway service retains a recent same-track face for up to5 seconds, allowing a crossing without a visible face at the final observation to retain recent evidence. Capture time is available on hover.
4. `DoorZoneService.persist` stores JPEGs encrypted in the existing local evidence vault and retains preview metadata on pending-to-final updates. The image route checks login, admin/HR role, company, site, camera and crossing scope, and returns no-store JPEGs. Existing evidence retention applies. A missing/expired crop renders a placeholder; a failed image write logs a warning and never prevents an attendance record from committing.
5. `domain.attendance` already computes earliest confirmed ENTRY and latest confirmed EXIT regardless of shift-end time. No shift-end guard was removed because none exists. Tests verify09IN/10OUT/11IN/12OUT: first IN stays09, Last Out immediately becomes10, remains10 during re-entry, then becomes12. All four events/two trips remain. The frontend's separate event-feed failure could still discard a successful Attendance refresh through Promise.all; it now updates Attendance independently of that feed using settled results. Current status reads IN / At office or OUT / Away.

## Screenshot-specific crossing issue

The displayed observations say outside_zones, body_anchor_unreliable and identity_not_locked. For example, foot anchors near normalized y0.944 and0.998 are below the currently saved polygons. They are not evidence of a completed confirmed traversal. The UI warns when the selected anchor is outside the saved areas. Use Test anchors to draw around the actual foot path or select torso if feet are hidden. This update does not invent crossings or automatically change your geometry. A clean unknown-person traversal is recorded for review; an outside-zone observation is not a traversal. Historical events cannot gain a camera photo retroactively.

## Files changed for this request

| File | Change |
| --- | --- |
| `src/workledger/vision/preview.py` | _seed/door_observations: display-only face crops, capture metadata, employee name |
| `src/workledger/vision/runtime.py` | supply existing encrypted LocalStore to DoorZoneService |
| `src/workledger/vision/door_service.py` | observe/persist: short-lived same-track image cache, encrypted evidence, preserved metadata, nonfatal image errors; diagnostics names |
| `src/workledger/vision/door_routes.py` | crossings: keyset pagination, codes and preview links; crossing_face authenticated endpoint |
| `apps/web/src/DoorwayTimeLogs.tsx` | HR event history with Face/Person/Direction/Time/Camera/Status, private thumbnails, optional display flip, pagination and live polling |
| `apps/web/src/DoorwayMonitor.tsx` | collapsed named diagnostics and outside-anchor guidance |
| `apps/web/src/App.tsx` | independent Attendance result handling, readable current IN/OUT status |
| `apps/web/src/vision.css` | thumbnails, readable history and pagination controls |
| `tests/test_door_history.py` | new pagination113-row/tied-time regression, secure encrypted employee/unknown images, display crop, unknown-traversal capture, early exits/re-entry and failed image-store coverage |
| `tests/test_door_zones.py` | fixture uses a temporary file SQLite database so background reader/writer tests use separate connections, like deployment, avoiding shared in-memory-connection transaction races |
| `DOORWAY_HISTORY_UPDATE.md` | this change note |

No migration, hardcoded zones, model downloads or model-core modifications.

## Verification

- Full pytest:185 passed, one existing Starlette/httpx deprecation warning.
- After final capture-time metadata addition: all6 new doorway-history tests passed again.
- Ruff passed; frontend `pnpm --dir apps/web build` passed (TypeScript plus Vite).
- No live camera traversal or browser visual verification is claimed.

## Operator check

Restart the API once and hard-refresh the browser. Open Cameras > Time logs, select the correct camera. Completed crossings appear in Entry & exit history; use Older events/Newer/Latest to navigate every recorded event. Newly captured thumbnails appear only for crossings after this update when a face was actually seen recently. Troubleshooting is expandable. Verify the selected body anchor crosses all three saved areas and a recognized person's evidence reads verified_face_lock or verified. Then test IN/earlyOUT/IN/OUT and confirm Attendance's earliest IN, latest OUT and current status. Unknown records require identity review before affecting employee attendance.
