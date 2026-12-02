# Doorway monitoring follow-up — 2026-12-01

## Changes in this follow-up

- `apps/web/src/LocalVision.tsx`: added Time logs directly beside Presence; removed log table from preview dialog.
- `apps/web/src/DoorZoneEditor.tsx`: removed duplicate log table from geometry editor.
- New `apps/web/src/DoorwayMonitor.tsx`: dedicated camera-selectable logs workspace with two-second trigger status polling, camera/zone/writer health, anchor coordinates, current region, rejection reason and identity evidence; zone editor remains accessible.
- `apps/web/src/vision.css`: dedicated monitor spacing, controls and table overflow styling.
- `src/workledger/vision/door_crossing.py`, `DoorCrossingEngine.observe`: an unreliable preview-body observation previously replaced Passage immediately, erasing a valid origin/Transition path. Now it supplies no geometry and does not refresh the reliable timestamp. The last reliable path survives for at most 2.5 seconds and must still satisfy the existing guarded interpolation before a sparse crossing is accepted. Identity ambiguity/conflict makes the retained path unsafe. Longer gaps expire. No predicted anchor is accepted as an observed crossing.
- `tests/test_door_attendance_e2e.py`: repeated-trips writer/API rollup test now includes a failed body observation on each trip. Added short-gap boundary and ambiguous-identity regressions.

## Evidence and limits

The local database contains an active saved zone configuration, but zero DoorCrossing rows. This confirms the empty log table is not merely a frontend rendering problem. The unreliable-observation reset is a code-path defect; screenshots alone cannot establish whether it caused the specific historical walks.

During this audit the local frontend health proxy returned 502 and no API listener was present on port8000. Existing API log files were last written November16, so they are not evidence of today's live trigger state. No production events were fabricated or attendance rows backfilled.

The saved configuration uses a foot anchor. The foot marker must pass through the polygons; a face inside a drawn polygon does not mean the selected foot anchor is inside it. Use Edit door zones / Test anchors to inspect this. Choose torso and redraw/save only if lower body cannot be observed. Zones are never changed automatically or hardcoded.

Restart the API, refresh the browser and open Cameras > Time logs. Select Cam64 and verify Camera running, Zones enabled, Writer running and recent processing frames. Traverse all three regions in both directions. Watch the current region and identity evidence while walking. Standing in a single region deliberately produces no event. Confirmed IN/OUT records feed the existing live Attendance rollup. Unverified movements remain for review.

Recognition, alignment, model preprocessing, thresholds and identity locking were not modified in this follow-up.

Verification: 179 pytest tests passed (one existing Starlette/httpx warning). Ruff, TypeScript and Vite production build passed. Live camera traversal remains to be checked after API startup.
