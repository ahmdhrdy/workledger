# Real-time face pipeline update — December 2, 2026

## What was actually causing delay

The capture loop was already outside inference in a killable process, using grab/retrieve and a latest-only queue. It was not accumulating a30–60-frame Python queue. However, JPEG work ran in the same capture loop, capture discarded native resolution above1280px, and locked faces still periodically executed AdaFace. Initial face display is additionally gated by independent detector observations. The heavy RetinaFace model remains the dominant first-result cost.

## Implemented behavior

1. **Reader ownership and reconnect.** `LatestRTSPReader` is a daemon thread inside the existing killable decoder process. It alone owns grab/retrieve and continuously grabs while the consumer encodes or inference is busy. Retrieve happens only on consumer request. Preview is also a consumer; retrieval cannot wait exclusively for inference or the video would freeze between inference calls. A failed grab/retrieve wakes the consumer and the existing outer loop reconnects with bounded backoff. The native reader releases its own capture handle. The one-item process queue is retained.
2. **Native recognition / smaller preview.** Capture now keeps a native-resolution JPEG alongside the <=1280px preview (native95 quality when larger; existing preview JPEG reused when native is already small). Inference reads native dimensions; RetinaFace's existing640-square, aspect-preserving BGR mean-subtracted input maps boxes and five points back to the native image. Alignment uses that native image, not detector pixels. AdaFace stays112x112 BGR float32 NCHW, now expressed exactly as `(img/255.0-0.5)/0.5`. It is algebraically equivalent to the previous normalization. RetinaFace NMS remains0.40; live confidence defaults0.50. Fixed model tensor shapes remain validated.
3. **Geometry / ghost suppression.** Live detections require aspect0.60–1.50, finite five points inside the box, and eyes above nose above mouth. Live face_min_pixels defaults0; a45px face is not rejected merely for its size. Enrollment's explicit minimum remains separate. Production preview requires three distinct detector source observations; repeated browser polls and same-frame recognition updates are not hits. Once a confirmed locked face has met the display gate, short misses do not force it through the startup gate again.
4. **Tracking / display.** Existing globally assigned IoU/proximity tracking, motion prediction and0.70new/0.30motion-adjusted-old face smoothing remain. Added bounded1.5-second damped face prediction for locked labels and short-gap face-only reassociation within1.2 old face widths. Ambiguous/crowded assignments still withhold attribution; this is not unconditional identity transfer by proximity. Body anchors and counts do not become reliable from predicted face geometry. Internal recovery memory may outlive the1.5-second display prediction. Time is used instead of45 inference frames, because this detector is not running at30FPS.
5. **Identity / matching.** Production runtime requires two same-employee votes among five quality-qualified observations. Low-quality transitions do not unlock. Default live blur score is35 on the existing standardized64px grayscale sharpness crop. Runtime unmasked matching uses0.40 with0.06 different-employee margin. Gallery/query embeddings are L2 normalized, and ranking uses the best sample per employee before calculating runner-up margin. Both existing local and optional pgvector backends remain supported; no database backend or schema was migrated. Locked tracks skip alignment/embedding calls entirely and use their last verified identity/score while association is reliable. Uncertain attribution is withheld rather than forced onto a different person.

**Masked matching:**0.33/0.06 is supported only with an explicit `masked=True` signal. The project does not include an automatic live mask classifier, so side-view yaw is not falsely interpreted as a mask. Unmarked live queries use0.40. Enrolling real masked samples remains useful, but is not a classifier. No new mask model was downloaded.

**Attendance:** identity lock time remains track verification state. Locking a face outside a saved zone does not create an IN/OUT event. Existing single-zone/three-zone event writers and daily rollups remain unchanged. No predicted-only body anchor can confirm a crossing.

## Coordinate regression caught during verification

A cached preview frame and a native analysis frame can share a timestamp but have different dimensions. `_seed` previously took source dimensions from that preview cache, which would multiply face coordinates incorrectly after native-resolution support. It now obtains native dimensions from the actual analysis source image and reuses only a compatible resized grayscale cache. A1920x1080-native/640x360-preview regression verifies identical normalized face coordinates.

## Measurements and honest limits

- Real enrollment-photo replay: one valid detected face; detector calls586.7/572.6/507.3ms; one AdaFace call84.2ms;512-D output.
- Model self-test passed, CPU, blank full pipeline~1152.5ms.
- These are local replay measurements, not RTSP exposure-to-display or recognition-accuracy measurements.
- Three independent detections at~0.5s each cannot yield a first rectangle in0.2–0.4s. Meeting that target requires a faster detector or accelerated hardware; no such model/provider substitution was silently made.
- Skipping AdaFace saves its repeated cost; it does not remove RetinaFace cost or establish an80% end-to-end speedup.
- Native JPEG preservation costs CPU/memory on4K feeds. The grab thread can drain during encoding, but delivered frame rate still depends on hardware/network.
- Frame-age counters use PC acquisition time; they do not prove camera sensor/network latency is below100ms. No universal zero-ghost/zero-lag guarantee is made.

## Files changed for this request

| File | Functions / change |
| --- | --- |
| `.env.example` | live recognition defaults and vote/display settings; no actual .env was present |
| `src/workledger/config.py` | live confidence/blur/match/minimum/vote/display defaults |
| `src/workledger/vision/capture.py` | new LatestRTSPReader; capture_process/native+preview packet lifecycle |
| `src/workledger/vision/runtime.py` | latest_frame native payload; inference source/progress/complete overlay native image; production PreviewTracker configuration |
| `src/workledger/vision/face_align.py` | live_geometry size-independent gate |
| `src/workledger/vision/face_engine.py` | live geometry filtering; equivalent explicit BGR normalization expression |
| `src/workledger/vision/inference.py` | locked-track skip and explicit masked matcher path |
| `src/workledger/vision/identity.py` | configurable two-of-five lock rule |
| `src/workledger/vision/tracking.py` | production vote wiring and bounded short-gap face proximity assignment |
| `src/workledger/vision/preview.py` | native dimension scaling, production min_hits, confirmed display memory and damped short-occlusion prediction |
| `src/workledger/vision/presentation.py` | unconfirmed candidate cannot masquerade as a locked employee |
| `src/workledger/vision/pose_matcher.py` | optional explicit masked threshold |
| `src/workledger/vision/pgvector_gallery.py` | equivalent masked policy for configured pgvector backend |
| `src/workledger/vision/gallery_index.py` | wire configured masked threshold |
| `src/workledger/vision/routes.py` | production preview confirmation and status metadata |
| `apps/web/src/LocalVision.tsx` | model-status text distinguishes identity votes from detector hits |
| `tests/test_realtime_pipeline.py` | new reader ownership/drain/failure,45px geometry, vote/skip,3-hit retention, native coordinates and proximity regressions |
| `tests/test_preview.py` | locked skip expectations |
| `tests/test_side_pose.py` | locked side-view retention without reembedding |
| `tests/test_continuous_tracking.py` | bounded1.5s prediction expiry |
| `tests/test_immediate_preview.py` | only a genuinely locked track emits locked metadata |
| `REALTIME_FACE_PIPELINE.md` | this note |

The compatibility constructors used without runtime Settings retain prior display/vote defaults; the real application passes Settings with3 display hits and2 identity votes. No doorway trigger, daily attendance, person-count algorithm, database schema or model weights were edited.

## Verification

Full pytest209 passed (one existing Starlette/httpx warning). Real vision self-test passed. Ruff and `pnpm --dir apps/web build` passed. No live camera/browser visual test is claimed.

## Run and verify

Restart the API and refresh the browser. If another machine has a .env overriding the old values, copy only the updated recognition keys from .env.example; do not overwrite its database or secrets. Watch Video age and Analysis age separately. First-box timing must be measured across three new detector observations; a page poll is not one. Once green/locked, cover or turn the face briefly and check bounded label retention; beyond1.5s unsupported face geometry may disappear while identity memory remains. Test an enrolled person and an unknown person and review false matches/missed faces on actual office footage before accepting lower thresholds. Confirm door-event behavior separately; recognition alone is not attendance.
