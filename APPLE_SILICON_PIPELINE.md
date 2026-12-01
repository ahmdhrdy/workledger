# Apple Silicon capture, face confirmation and native alignment — 2026-12-01

## Read-only audit of the previous pipeline

- Active detector is RetinaFace ResNet50, not SCRFD. `det_10g.onnx` on disk is not selected by FaceEngine.
- Decoder used FFmpeg TCP `grab()` in a spawned process, native retrieval sampled to live_fps (maximum 15), width capped at 1280, JPEG quality 82, multiprocessing Queue(maxsize=1). Resize and JPEG encoding ran inside the same loop that drained RTSP. Thus slow conversion/encoding could postpone the next grab even though the queue itself was bounded. A bounded queue cannot remove buffering inside the camera, network or codec.
- Main runtime decoded the capped JPEG into BGR before inference. Both face detection and affine alignment operated on these capped/JPEG-compressed pixels, not native 1080p/4K pixels.
- RetinaFace input is float32 NCHW, 640x640 by default for this dynamic-shape model. Aspect-preserving linear resize is placed at top-left; bottom/right black padding becomes [-104,-117,-123] after BGR mean subtraction. No RGB swap or /255. The adapter already mapped boxes and all five landmarks back using exact horizontal/vertical scale factors and used correct xywh NMS, threshold 0.45/NMS 0.4.
- AdaFace alignment uses the existing five-point least-squares similarity transform to the 112x112 template. Tensor is native BGR, `(pixel - 127.5) / 127.5`, float32 `[1,3,112,112]`. Output is L2-normalized 512-D. Blur uses Laplacian variance on a 64x64 grayscale crop; fit and pose gates remain active.
- Supplied YOLOX-Nano input is `[1,3,416,416]`, BGR float32 0..255, aspect resize with padding 114. Body Re-ID is OpenVINO CPU, 128x256 BGR crop, NCHW float32 and normalized output. Only the three ONNX sessions are targeted for CoreML.
- RetinaFace, AdaFace and YOLOX hardcoded CPUExecutionProvider. Preview published single detections before face quality checks; first valid identity match immediately locked. Locked tracks still periodically embedded. Preview flow/correlation could indefinitely continue a mistaken rectangle while texture remained trackable.

## Current implementation

### Capture and native-resolution alignment

`capture_process` now has a dedicated grab/retrieve reader and an independent JPEG encoder. The reader continually drains the stream; it retains one immutable latest native BGR array reference, sampling retrieval at the configured live cadence. It does not resize or JPEG-encode. Encoder consumes the newest reference, creates a width<=1280 JPEG preview and overwrites the existing size-one queue. Capture still requires decoding H.264/H.265 reference frames; grab/retrieve does not imply free decoding, VideoToolbox acceleration or zero network latency.

A separate local native-frame RPC thread provides the latest native array only when a full neural refresh requests it. Decoder permits at most one outstanding request, so 4K images do not accumulate in a queue or get pickled at browser FPS. Native transfer incurs serialization/copy cost at inference cadence; this is bounded, not zero-copy. Spawn-safe IPC was tested locally. Timeout/dead-decoder cases fall back to the recent preview frame and existing reconnect logic. Source timestamps are PC receipt times, not camera hardware timestamps.

Runtime makes a working <=1280 BGR frame from the same native array and generates the paired preview JPEG. RetinaFace letterboxes native pixels directly to 640x640, maps landmarks to native coordinates, and Inference maps an additional copy of box coordinates to the working tracker/overlay frame. AdaFace aligns **directly from the original native array** and native landmarks. YOLOX/body tracking remain in the working coordinate system. Native publication cannot move the shared frame timestamp backward. All zone polygons/anchors remain normalized on the same field of view; no zones or schema were changed.

Stage metrics expose `native_alignment` (1/0), `alignment_source_width`, `alignment_source_height`, `confirmed_face_detections`, plus existing embeddings_computed/skipped. Native mode uses 1080p/4K dimensions here; a timed-out/fallback snapshot reports the capped working dimensions. Hardware/camera constraints can still dominate stream latency.

### Geometry and three-observation rectangles

`FaceEngine.detect_faces` rejects geometrically inconsistent proposals before they can reach preview. `detection_geometry` validates finite landmarks, eye-relative eye/nose/mouth ordering, eye and mouth proportions and aspect ratio **0.65–1.45**. It uses eye-aligned axes, preserving roll handling and avoiding the old horizontal nose-inside-eyes rule that rejected legitimate side views. Geometry rejections feed poor_pose diagnostics. This is not proof that every plausible background proposal is a real face.

`FaceConfirmation` requires three consecutive **independent detector observations** with one-to-one spatial association before a new rectangle may be published. Duplicate JPEG polls, flow predictions and same-source match callbacks never count. A detector miss resets the sequence; ambiguous candidates cannot borrow a unique match. Preview candidates can still be processed for identity while their rectangle is hidden. At slow model FPS, three observations add noticeable initial acquisition delay; they are not three 30-FPS video frames.

Live pixel filtering is reduced to a configurable numerical floor of 4 native pixels by default; eye separation, proportion, pose, alignment and blur gates determine usability. Existing explicit WORKLEDGER_FACE_MIN_PIXELS overrides remain effective; set it to 4 to adopt geometry-led filtering. Enrollment's separate 65-pixel floor stays unchanged. Geometry does not restore information missing from a tiny native face, nor detect a face absent at detector resolution.

A rectangle lacking fresh validated face detections expires after two seconds; if body/head visual evidence disappears, the rectangle is suppressed sooner. Locked names can remain as body-position anchors through up to two seconds of brief occlusion, while no predicted foot evidence is accepted for attendance. Lost-track appearance recovery and duplicate-identity safeguards are retained. Appearance/flow cannot fabricate a permanently visible face rectangle.

### Identity and attendance

STATE_IDENTIFYING -> STATE_LOCKED requires two matching employee votes among the latest three fresh, valid-quality comparisons within the existing vote window. Matcher thresholds, employee-level runner-up margins, AdaFace BGR input and embedding model ID remain unchanged. Progress callbacks cannot bypass the state machine by publishing a first-match name as locked.

Locked, reliable interior tracks skip routine alignment/embedding indefinitely. Exceptions are intentional: a third fresh sample must still be gathered for attendance; entry/exit cameras or active door-zone cameras refresh qualifying evidence using the existing portal interval; recovered/ambiguous tracks require fresh verification. Literally never embedding again after the second match would make the independent three-sample/five-second attendance gate impossible. Cached labels and flow do not add face-confirmation votes or refresh attendance timestamps. New crossings remain subject to the saved geometry, debounce, reliable anchors, three-sample identity evidence, pending/review and UUID-idempotent persistence rules.

This supersedes the older immediate first-result identity acquisition behavior. Tests that specifically asserted first-match locking or indefinitely carried rectangles were updated to assert two-of-three acquisition and bounded geometry while retaining name/attendance safeguards. No 85-percent total-compute saving is claimed: detector cost and scene/provider behavior still matter.

### Apple Silicon providers and dependencies

`providers.create_session` prefers CoreMLExecutionProvider with MLComputeUnits=ALL, then CPUExecutionProvider only on native Darwin arm64/aarch64 when CoreML is available. Other platforms retain CPU. Session initialization errors warn and retry CPU. Unsupported graph nodes may also execute on CPU even when CoreML is registered. Apple chooses CPU/GPU/Neural Engine execution within supported CoreML partitions; a registered provider alone does not establish hardware utilization or speedup.

Official documentation: https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html
The ordinary official macOS `onnxruntime` wheel includes CoreML when built with it. No parallel `onnxruntime-silicon` dependency or CoreML tools conversion package is added. `pyproject.toml` documents this; dependencies/uv.lock are otherwise unchanged. The existing lock includes native arm64 OpenVINO wheels, but that body model remains CPU.

API/UI status reports registered providers and removes hardcoded CPU-only text. `selftest --profile` writes node-provider JSON traces under `.local/onnx-profiles/` and summarizes provider event counts. Those traces prove ONNX partition placement, not GPU vs Neural Engine execution inside Apple's framework; use Apple Instruments for that distinction.

## Mac verification and launch

From the updated project root, using a native arm64 Python environment (not Rosetta):

```sh
uv sync --frozen
uv run python -c "import platform, onnxruntime as ort; print(platform.system(), platform.machine()); print(ort.get_available_providers())"
uv run python -m pytest -q
uv run python -m workledger.vision.selftest --profile
uv run python -m uvicorn workledger.main:app --host 127.0.0.1 --port 8000
```

Use your existing `UV_PROJECT_ENVIRONMENT` if it points to `.venv-ai`. Stop the previous API before starting another on port 8000, and hard-refresh the browser. Output should report Darwin/arm64 and CoreMLExecutionProvider available. The selftest reports each model's registered providers and node_provider_events. CPU-only counts mean acceleration was not used for that tested graph; registration alone is insufficient. First CoreML compilation may take longer than warmed inference.

Verify native_alignment=1 and native source dimensions during live full refreshes; compare decoded FPS/video age separately from full-refresh FPS/analysis age. Test multiple moving people, brief occlusion, false background proposals and repeated entry/exit traversals on the Mac. No Mac Mini is attached to this Windows workspace, so CoreML latency, NE/GPU utilization and live RTSP behavior on that hardware remain unmeasured. Zero latency, zero ghost boxes and fixed compute-saving percentages are not guaranteed.

## Changed functions and files

Line spans identify containing functions/classes after formatting.

| File | Function/class | Lines |
|---|---|---|
| `src/workledger/vision/presentation.py` | `detection_overlay` | 8–92 |
| `src/workledger/vision/capture.py` | `preview_image` | 25–29 |
| `src/workledger/vision/capture.py` | `LatestDecodedFrame` | 32–45 |
| `src/workledger/vision/capture.py` | `drain_capture` | 48–70 |
| `src/workledger/vision/capture.py` | `native_server` | 73–82 |
| `src/workledger/vision/capture.py` | `capture_process` | 85–173 |
| `src/workledger/vision/capture.py` | `Decoder` | 176–226 |
| `src/workledger/vision/providers.py` | `preferred_providers` | 13–19 |
| `src/workledger/vision/providers.py` | `create_session` | 22–40 |
| `src/workledger/vision/providers.py` | `session_report` | 43–44 |
| `src/workledger/vision/face_confirmation.py` | `FaceConfirmation` | 15–52 |
| `src/workledger/vision/face_engine.py` | `__init__` | 24–44 |
| `src/workledger/vision/face_engine.py` | `detect_faces` | 46–63 |
| `src/workledger/vision/face_align.py` | `detection_geometry` | 87–106 |
| `src/workledger/vision/retinaface.py` | `__init__` | 12–35 |
| `src/workledger/vision/person_detector.py` | `__init__` | 11–27 |
| `src/workledger/vision/inference.py` | `__init__` | 49–75 |
| `src/workledger/vision/inference.py` | `analyze` | 177–464 |
| `src/workledger/vision/identity.py` | `update` | 15–88 |
| `src/workledger/vision/preview.py` | `_seed` | 50–104 |
| `src/workledger/vision/preview.py` | `_advance` | 143–272 |
| `src/workledger/vision/preview.py` | `render` | 283–446 |
| `src/workledger/vision/runtime.py` | `load_model` | 168–183 |
| `src/workledger/vision/runtime.py` | `latest_frame` | 254–275 |
| `src/workledger/vision/runtime.py` | `loop` | 487–995 |
| `src/workledger/vision/routes.py` | `status` | 162–215 |
| `src/workledger/vision/selftest.py` | `main` | 18–73 |

Additional changed files: `src/workledger/config.py` (live crop numerical-floor validation/default); `.env.example` (same configurable floor); `pyproject.toml` (official CoreML-wheel dependency comment); `apps/web/src/LocalVision.tsx` (provider-aware labels); `README.md` (current-policy link); this `APPLE_SILICON_PIPELINE.md`.

Tests: new `tests/test_apple_pipeline.py`; changed `tests/test_immediate_preview.py`, `test_sticky_identity.py`, `test_corrections.py`, `test_preview.py`, `test_side_pose.py`, `test_continuous_tracking.py`. Tests cover provider selection/fallback, native affine crop pixels and coordinate mapping, real spawn IPC, bounded RPC requests, detector-frame confirmation, two-of-three votes, cached recognition, third attendance evidence and bounded occlusion geometry. Frontend `apps/web/dist/` regenerated. Optional selftest profiling output is generated local data, not source.


## Local verification results

Full pytest: 172 passed, one existing Starlette/httpx deprecation warning. Ruff passed. TypeScript and Vite production build passed. Real installed RetinaFace/AdaFace/YOLOX/OpenVINO smoke test passed on Windows; AdaFace remained 512-D and body Re-ID 256-D. Profiled smoke test produced CPU provider node-event counts (AdaFace 180, RetinaFace 139, YOLOX 262), correctly reflecting this host's lack of CoreML. A second normal smoke test also passed. These are functional tests, not a Mac throughput or recognition-accuracy benchmark.
