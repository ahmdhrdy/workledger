# Face-only pipeline and label update — 2026-12-05

## Root causes

YOLOX ran before face inference and body-containment validation could block real faces. Previous multi-hit display gates were already removed. Progress publication still used temporary negative IDs before model association. Unknown faces lost their face rectangle on a failed visual update sooner than the requested300ms grace; body-derived counting did not describe the face rectangles actually shown.

## Default architecture

Latest native RTSP frame -> RetinaFace + existing fast anatomy -> conservative stationary filter -> positive integer track assignment -> immediate detection progress overlay -> existing AdaFace BGR112 alignment/embedding/matching for unlocked tracks -> immutable identity lock -> independent face optical flow and IoU/motion association -> visible face count and head-height zone anchors. Capture transport, matching thresholds, enrollment vectors, attendance business rules and DB schema unchanged.

YOLOX and body ReID are not constructed or called in default mode. Optional flag WORKLEDGER_PERSON_DETECTION_ENABLED=true restores body pipeline without deleting/downloading models. DefaultFalse is effective even without .env. Existing model files remain untouched.

## Verification

- pytest:243passed,one upstream Starlette/httpx deprecation warning. Existing directional/single-zone/attendance regressions included.
- workledger.vision.selftest:passed; load1.48s,blank-frame660.6ms,512-D AdaFace. YOLOX/body_reid providers executing=[] / policy=disabled;reid_dimensions0.
- pnpm --dir apps/web build:passed(TypeScript/Vite). Ruff and git diff --check passed.
- Five new focused face-only regression tests passed. Windows CPU smoke measurement is not live-camera latency or recognition accuracy acceptance; Mac not measured.

## Limits and operator verification

1. Restart API once; refresh frontend. Verify startup shows YOLOX/body ReIDdisabled. No model download/re-enrollment required.
2. First box is published on the first completed valid detection pass; CPU RetinaFace still takes time. No promise of millisecond inference or perfect zero ghosts.
3. Every visible normal face label carries a positive model ID. Unknown labels and locked names share visual tracking; a track hidden after300ms without visual evidence can retain invisible recovery state. An unobservable face cannot be localized truthfully forever.
4. Stationary filtering cannot distinguish every motionless real unknown from every static false positive. To limit harm it only learns low-confidence, image-static repeat proposals; locked identities and high-confidence detections bypass it. A new ghost may appear before enough observations establish stationarity. No hardcoded coordinates/masks.
5. Face-only counting excludes people whose faces are turned away, fully hidden, missed or no longer visually tracked. It is a face count, not room occupancy.
6. Recalibrate saved doorway polygons using Test live anchor points at face/head height. Adaptive/foot legacy anchor fields use bottom-center of face in default mode; torso usesface center. Floor-level polygons are not automatically moved. All confirmed crossing timestamps and daily rollup rules retained.

## Developer Change Log

| Modified file | Functions / blocks | What changed |
|---|---|---|
| `src/workledger/config.py` | Settings.person_detection_enabled | DefaultFalse; explicitly enable optional body pipeline only when needed. |
| `src/workledger/vision/inference.py` | Inference.__init__, _people, analyze | Do not construct YOLOX or OpenVINO body ReID by default; no body containment on default path. Associate faces to positive IDs before first progress publication; retain BGR alignment/matching and locked inference skip. |
| `src/workledger/vision/face_proposals.py` | FaceProposalGuard.accept, stationary | Face-only anatomical gate; no body support dependency. Conservative low-confidence(<.80) stationary-image cache, IoU>.95,three distinct refreshes,24px grayscale patch mean absolute change<=.75. Motion/high confidence/locked identity override. Cache128entries/30s, per camera. |
| `src/workledger/vision/presentation.py` | detection_overlay | Publish stationary suppression regions for already-carried preview geometry; positive model IDs supplied before progress. |
| `src/workledger/vision/preview.py` | _seed, _advance, render, active_people, _filter_ghost_boxes, door_observations | Independent face optical flow for known/unknown; skip duplicate body-point flow in face-only mode. Update face-track box during motion. Allow both states300ms visual-loss grace, then hide. Count deduplicated visible face rectangles. Suppress learned stationary regions even when optical flow would keep them alive. Face-bottom doorway anchors with source metadata. |
| `src/workledger/vision/runtime.py` | start, preview_loop, full-refresh publication | Optional-model readiness; preview publishes sole current face count into camera state; inference no longer overwrites it with stale track totals. Publish suppression masks. |
| `src/workledger/vision/downloads.py` | missing | Optional body models not required in face-only mode; installer/model files preserved. |
| `src/workledger/vision/routes.py` | model status / frame | Report only enabled models, face count source, disabled providers; face-only required-file readiness; empty face set counts0. |
| `src/workledger/vision/selftest.py` | main | Exercise enabled models; reid_dimensions0 explicitly signals disabled body head. |
| `apps/web/src/LocalVision.tsx` | Preview label/box renderer, model readiness text | Labels#ID · Name/#ID · Unknown; emerald#10B981 and amber#F59E0B outlines; preserve corner-bracket shape. Readiness text no longer claims four active models. |
| `apps/web/src/vision.css` | .person-overlay, .confirmed | Compact2px vertical padding,1.15line-height, high contrast amber/dark and emerald/white pills. |
| `apps/web/src/DoorZoneEditor.tsx` | editor help | Explain bottom-center face anchor and head-height polygon calibration; existing polygons never automatically moved. |
| `.env.example` | WORKLEDGER_PERSON_DETECTION_ENABLED | DocumentFalse default and optional opt-in. |
| `tests/test_face_only.py` | five new regression tests | No optional model construction; same positive ID detected→matched→locked; no AdaFace after lock; moving unknown/count/expiry; head-height anchors; stationary-cache lock override. |
| `tests/test_architecture_repair.py` | body ReID fixture | Explicitly opt into optional body mode for body-specific regression. |
| `tests/test_continuous_tracking.py` | long-running flow count test | Continuously tracked faces remain counted regardless of old body inference timestamp. |
| `tests/test_door_trigger_pipeline.py` | face-only anchor test | Assert reliable normalized head-height geometry instead of rejecting face-only observations. |
| `tests/test_face_proposals.py` | legacy body support test | Explicit optional-mode opt-in; legacy support behavior remains covered. |
| `tests/test_preview.py` | count/empty/body-feature tests | Zero active faces means0, notbody count or-1. Body-feature test explicitly opts in. |
| `tests/test_single_zone.py` | count/source evidence tests | Assert count depends on current face evidence, not person_detected/body flags. |

This report is also a new file:FACE_ONLY_PIPELINE.md. Existing uncommitted edits from earlier tasks were preserved; git diff HEAD includes those earlier changes too.
