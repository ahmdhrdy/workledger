# Face preview regression repair — December 1, 2026

## Evidence

Reviewed the supplied27.6-second screen recording at0/2/.../26 seconds, including the walking person around16–18 and24–26 seconds. It shows white dots even without a person, a saved doorway outline, and analysis delays roughly1–3 seconds. A screen recording does not expose native face pixels, matcher outputs or worker exceptions, so the exact reason a particular name was absent cannot be proven from it alone.

Inspected `git diff HEAD~2` and compared RetinaFace, FaceEngine and Inference against the prior working recognition baseline9d5b65f before editing. Detector/recognizer tensor layout, scaling, RetinaFace BGR mean subtraction,112 alignment, AdaFace BGR[-1,1], CPU providers and matching thresholds were unchanged. The API logs present locally are dated November16 and are not evidence of today's run.

## Concrete defects and surgical fixes

1. `Inference.analyze` discarded a detected face if two body boxes were equally plausible, or if its center lay inside a body but outside the expected head-association band. This occurs before progress publication and embedding extraction. The face now becomes an independent face candidate when no safe body association exists. It still receives the unchanged alignment/quality gates and AdaFace matching. It is explicitly person_detected=False, so it cannot become an extra counted body or supply a reliable doorway foot/torso anchor. No thresholds were relaxed and no identity is borrowed from a body.
2. `LocalVision.Preview` contained SVG circles for zone anchors. A marker toggle had already been added in the current worktree, but still allowed dots on the normal preview. Removed the circles and toggle entirely from this component. DoorZoneEditor's explicit test markers remain. There are no cv2.circle/ctx.arc debug draws in the backend vision path or main preview after this change. Saved zone outlines are intentionally retained.
3. `VisionRuntime.loop` caught inference exceptions with only a generic state message and no diagnostic log. It now records the exception type and innermost file/function/line in state and logs new failure signatures. Decoder URLs, credentials, exception values and locals are not logged. This does not establish that the supplied recording had an exception; it makes future failures diagnosable.

## Files modified for this request

- `src/workledger/vision/inference.py`: Inference.analyze face-to-body association fallback.
- `src/workledger/vision/runtime.py`: VisionRuntime.loop inference exception reporting only.
- `apps/web/src/LocalVision.tsx`: Preview removes anchor circles/state/toggle.
- `tests/test_immediate_preview.py`: regressions for ambiguous and out-of-head-band body boxes; face still publishes and matches without assigning the body or counting a new person.
- `FACE_PREVIEW_REPAIR.md`: this note.

Single/three-zone trigger code, attendance rollups, person detector/counting algorithm, schemas, face preprocessing/providers and matching thresholds were not edited. Existing anonymous display continuity and two-source ghost suppression remain; recognized matches keep their immediate-display bypass.

## Verification / operator check

Real `python -m workledger.vision.selftest` passed: AdaFace512-D, body ReID256-D, ONNX Runtime CPU, blank-frame inference~2026ms. This is a load/inference smoke test, not a site accuracy benchmark. Targeted immediate-preview regressions:10 passed. Ruff and pnpm frontend build passed.

Restart the API once, refresh the browser, and test a clear enrolled face. The normal preview should have face corner brackets/name labels without white anchor dots. Keep editor test markers inside the Door Zone editor. If names still do not appear, inspect local API logs for `Inference failed ... error_type=... location=...` and the camera model/error/quality counters; these distinguish inference failures from valid quality/match rejections. No live-camera recognition claim is made from the screen recording.

Additional real-model check: the previously supplied enrollment JPEG was present. RetinaFace detected one face (score1.000), alignment passed, and AdaFace produced a valid512-dimensional embedding. This does not compare a live identity or measure site accuracy.

Final full pytest verification:202 passed, one existing Starlette/httpx deprecation warning. Doorway/attendance/person-count regression tests remain passing.
