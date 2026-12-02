# Single-zone attendance, adaptive body anchors and people counts

Implemented December1,2026. No production geometry or attendance history is generated or backfilled.

## Why Attendance was empty

Attendance derives its daily values from confirmed immutable source movement events. The earlier UI diagnostics showed outside-zone foot coordinates and identities that were not locked. The previous trigger additionally required a completed A/Transition/B trajectory. A visible employee name or standing inside one area did not establish such a crossing, so no confirmed source events existed to roll up. There is no shift-end guard preventing early OUT times: the existing rollup already takes the earliest confirmed IN and latest confirmed OUT. The new single-zone path writes through the same transactional crossing/source-event writer and independent two-second Attendance refresh.

## Operator setup

1. Restart the updated API once, then refresh the browser.
2. Cameras > Time logs > select Cam64 > Edit door zones / Test anchors.
3. Select **Single-zone arrival (recommended)**. This is the default for newly drawn configurations. Existing saved configurations keep their previous directional mode until you explicitly change/save them.
4. Draw and close one polygon around the automatic body marker's path. Name the doorway and polygon. Enable attendance and save. No geometry is hardcoded. Test live markers before walking through.
5. Choose an explicit direction rule:
   - Camera designation: Exit camera logs OUT; other camera designations log IN.
   - Always IN or Always OUT: suitable for separate entry/exit views.
   - Alternate per employee: first confirmed visit of the business day is IN; each subsequent visit alternates according to the last confirmed site movement. The writer reads persisted source events and identity-review assignments, so loss of in-memory tracking state does not reset alternation. Events are labelled **Inferred direction**.
6. Arrival requires the configured short debounce (default two reliable observations over100ms). Remaining inside does not spam records. A reliable departure re-arms the next arrival; the cooldown still applies. Leaving the polygon does not itself create OUT: direction follows the configured arrival rule.
7. For one room camera that must infer both directions, you may choose alternation, but a missed visit can reverse its assumed state. For measured physical direction, use the three-zone mode or separate fixed-direction cameras. Unknown arrivals are retained for identity review, never automatically attributed to an employee.
8. Verify IN / earlyOUT / IN / OUT: First In remains the earliest IN; Last Out immediately shows each latest OUT even before shift end, remains visible after re-entry, and updates on the next OUT. Trips remain individually recorded. Select the correct site/business date.

## Anchors

Foot is the bottom-center of the detector box, not a measured ankle. Furniture can truncate or shift that box. Torso center is higher and is less dependent on visible legs. The manual selector has been removed from the editor. New/saved edits use **adaptive**: normalized body-center x, torso y at55% of body height, adjusted when a visible face is available to face-center plus1.5 face heights and bounded to35–65% of body height. It is a box/face heuristic, not a pose/occlusion model and cannot recover hidden anatomy. Reliable recent body geometry remains mandatory. The live marker and backend share identical normalized coordinates.

Older saved foot/torso geometries remain supported until edited. Saving the updated editor adopts the new body anchor; redraw/check polygons accordingly. No automatic change to the operator's polygon coordinates occurs.

## People counting

- YOLOX default confidence was0.30; now0.55 (`WORKLEDGER_PERSON_DETECTION_THRESHOLD`). An existing explicit environment override still takes precedence.
- Existing NMS was already0.45 and remains0.45. Added finite/positive box and broad human-body ratio checks (width/height0.18–1.6), retaining seated bodies.
- The footer previously counted every retained preview entity. It now counts only person-body detections with current validated geometry (<=250ms) and a detection no older than2seconds, with body-IoU duplicate suppression. Distinct non-overlapping faces prevent merging two crowded people. Face-only and old carried tracks do not inflate the count. Sticky face labels are independent and remain available.
- Motionlessness is intentionally not a rejection condition: seated/stationary employees are people. Classifier false positives with plausible geometry can still occur; a screenshot of the attendance table cannot benchmark YOLOX accuracy. Validate threshold tradeoffs on actual camera footage, especially distant seated people.

## Modified files in this request

| File | Function / change |
| --- | --- |
| `.env.example` | document configurable YOLOX0.55 default |
| `src/workledger/config.py` | person_detection_threshold default |
| `src/workledger/vision/person_detector.py` | PersonDetector init/detect; confidence and body-shape checks, existing NMS preserved |
| `src/workledger/vision/door_crossing.py` | DoorZoneInput single/directional contract and legacy validation; observe dispatch and epoch reset |
| `src/workledger/vision/single_zone.py` | NEW observe_single; debounced arrival/re-arm, duplicate/cooldown suppression, pending/review/confirmed state |
| `src/workledger/vision/door_service.py` | snapshot/refresh camera role; status mode; persist alternation from committed site/business-day events, immutable source writes |
| `src/workledger/vision/door_routes.py` | save installs role-aware config; history exposes trigger mode/direction-rule metadata |
| `src/workledger/vision/preview.py` | door_observations adaptive point; active_people and render count; refresh body-presence and face-preview metadata when merging new inference |
| `src/workledger/vision/routes.py` | frame geometry includes the same adaptive live anchor |
| `apps/web/src/DoorZoneEditor.tsx` | mode/direction controls, one-polygon drawing, automatic anchor, legacy config editing, mode-specific validation/help |
| `apps/web/src/DoorwayMonitor.tsx` | mode-specific instructions and body-marker guidance |
| `apps/web/src/DoorwayTimeLogs.tsx` | label alternating direction as inferred |
| `tests/test_single_zone.py` | NEW schema/defaults, arrival/re-arm, unreliable geometry, pending confirmation, fixed directions, actual background-writer/Attendance API alternation, state reset, occlusion anchor, stationary/duplicate/stale count, YOLOX postprocessing tests |
| `tests/test_continuous_tracking.py` | preserve sticky label assertions while excluding aged body observations from counts |
| `tests/test_preview_duplicates.py` | assert deduplicated count while retaining both tracking states and original recognition scores |
| `SINGLE_ZONE_ATTENDANCE.md` | this change note |

No database migration or new model is needed. Face detection, AdaFace BGR preprocessing, face alignment for embeddings, recognition thresholds and sticky identity rules were not modified. Attendance stays derived from committed events rather than a redundant mutable daily-cache table.

## Verification

Full pytest:197 passed, one existing Starlette/httpx deprecation warning. Ruff passed. Frontend TypeScript/Vite build passed with pnpm. Automated tests verify real source-event persistence and daily attendance after each visit, including early exits. Live camera accuracy and browser visual behavior are not claimed as measured.
