# Fixed-position ghost / first-frame overlay repair — 2026-12-05

## Read-only recording and source findings

Reviewed test.mp4 (9.53 seconds, 286 frames) with a 12-frame contact sheet and model replay on cropped screen images. The large white door polygon is saved zone geometry, not a face rectangle. The amber label over the wall fan is the false detection. At recording time ~4.5s, replay produced a real face at confidence0.970 and another proposal over the fan at0.577. The new guard accepted the real face and rejected the fan for no body support. At8s the primary YOLOX count was0 while an auxiliary YOLOX proposal supported the real face. Filmed-screen replay is not equivalent to native-camera accuracy testing.

- inference.py:Inference.analyze previously promoted every anatomically surviving unmatched proposal into an independent face person and published it before embedding work. FaceEngine.detect_faces already checks live_geometry: anatomy was present but insufficient for fan-like texture. There was no required body cross-validation. This is a reproducible neural false positive, not evidence of broken RetinaFace anchor scaling.
- preview.py:PreviewTracker._filter_ghost_boxes previously required repeat detector sources (min_hits2, or3 even for a new lock). A repeated background proposal eventually passed, while a new real face waited another full neural pass. At CPU refresh rates near1FPS this adds seconds, not camera frames.
- Frame-count confirmation was only one source of delay: the person detector, face detector, shared CPU scheduling and analysis replay still take time. No sub100ms or zero-false-positive guarantee is made.

## Implementation / exact modified files and functions

| File | Function / block | What changed |
|---|---|---|
| src/workledger/vision/face_proposals.py (new) | FaceProposalGuard.accept, head_support | Same-frame finite confidence/anatomy plus YOLOX head-region support. Allow high-confidence large close-up faces at frame edges without a visible body. Per-camera tracker-owned unsupported-location cache:IoU>.95, three distinct sources, expires30s, capped128. Fresh human support overrides the cache; no hardcoded scene coordinates. |
| src/workledger/vision/inference.py | Inference.analyze, lines201 onward | Apply guard before independent face tracks, progress callbacks, alignment or embeddings. Unsupported proposals do not reach preview or AdaFace. Counters:proposal_invalid_anatomy, proposal_invalid_confidence, proposal_no_body_support, proposal_stationary_background. Existing recognition/side thresholds, BGR normalization and locks unchanged. |
| src/workledger/vision/person_detector.py | PersonDetector.detect | Keep>=.25 YOLOX proposals from the same forward pass as face-only support evidence. Public person detections retain configured .55 threshold, aspect filtering and .45 NMS. No second neural pass; low-confidence support never increments people count by itself. |
| src/workledger/vision/preview.py | PreviewTracker.__init__, _filter_ghost_boxes | Remove detector-source waiting entirely, including old saved min_hits values. Retain roll-aware anatomical sanity as a defensive publication filter. Current-geometry age/flow checks, identity persistence and door observations remain intact. |
| src/workledger/config.py | Settings.preview_min_hits, line53 | Default1; legacy values remain parseable but cannot delay display. |
| src/workledger/vision/runtime.py | preview constructors, lines217/383/539 | Fallback display setting1. No capture, attendance or matching changes. |
| tests/test_face_proposals.py (new) | eight regression tests | Immediate valid unknown and progress overlays; no embedding/publication for unsupported proposals; cache override/expiry/bounds; anatomy; close-up exception; auxiliary proposals preserve public count. |
| tests/test_preview.py | scheduler fixture | Use anatomically valid five-point landmarks instead of collapsed zero points. |
| tests/test_architecture_repair.py | locked body ReID fixture | Same valid-landmark fixture correction; lock assertions unchanged. |
| tests/test_realtime_pipeline.py | first-source display test | Assert immediate display even when caller passes min_hits3; retain identity/occlusion assertions. |
| tests/test_immediate_preview.py | same-frame detection/match test | Assert Scanning appears on detected progress before same-frame locked-name revision. |
| tests/test_preview_ghost_filter.py | validated unknown test | Assert no frame wait or metadata mutation, retaining bad-anatomy and door-observation tests. |

No frontend source, model weights, alignment, matching thresholds, side-view rules, identity lock manager, attendance rules or database schema changed in this repair. Existing working tree includes previous-task edits; git diff HEAD is not solely this task.

## Verification

- pytest full suite:238 passed, one upstream Starlette/httpx deprecation warning; eight new focused tests passed.
- workledger.vision.selftest:passed,512-D AdaFace/256-D ReID,CPU provider reports; load4.35s, blank-frame1298.3ms. This measures model smoke execution, not live recognition speed.
- pnpm --dir apps/web build:passed (TypeScript + Vite).
- Ruff:all checks passed.
- Filmed recording replay:real face accepted at4.5s/6s/8s; fan proposal at4.5s rejected before recognition. No camera connected or configured during verification.

## Operator check

Restart the API once with scripts/start-api.ps1 and refresh the browser. On a new detection pass a spatially supported face should immediately show Scanning; an accepted AdaFace match then uses existing identity-lock behavior. Check proposal_no_body_support / proposal_stationary_background counters for the fixed fan position. A failed YOLOX detection can still reject a distant face if no support proposal exists; the close-up edge exception is deliberately bounded. Camera placement/native stream quality remain relevant. No blacklist can promise perfect real-world performance.
