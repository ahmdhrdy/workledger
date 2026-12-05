# Preview stability, same-frame recognition and clock UI — 2026-12-05

## Audit before edits / exact root causes

1. Reproduced a real same-source metadata bug: time.monotonic_ns() returned identical values for detected and matched callbacks on this Windows host. Example revision21913703000000 for both; tracker.is_locked=True and display_employee_id=one, matched metadata nameEmployee, rendered resultScanning. Preview's revision comparison skipped the name update. A lock-protected strictly increasing revision generator now handles progress and final publications. This is covered with an intentionally constant clock regression.
2. Frontend does not clear boxes merely because inference is pending; it draws the backend metadata attached to the new frame. It did immediately clear source and labels on any frame request failure. Now a transient failure retains the last frame/overlay pair for at most1.5s, displays the error, and clears prolonged stale output.
3. Preview tracked downscaled640px images. Small distant faces had few corners; face features were searched with a full-image mask, LK11x11/pyramid1, and original detector appearance reference could reject normal pose change. Visual failure made rectangles disappear after300ms; frame replacement/replay could also discard fresh face-only continuity through a stale body timestamp check.
4. Existing low-latency RTSP reader, latest-frame multiprocessing queue(maxsize1), independent inference/preview threads, detected callback before embeddings, and locked-track embedding skip were already present. RetinaFaceResNet50 and unlocked AdaFace CPU work remain expensive. No millisecond neural inference guarantee is made.
5. Clock UI printed raw camera sync diagnostic statusfailed even though host/server time remained authoritative for attendance.

## Implemented tracking and publication policy

- Runtime optical-flow width960(default constructor remains640 for embedded callers unless configured); preserve native recognition input/alignment.
- ROI-only goodFeaturesToTrack:maxCorners24,qualityLevel.008,minDistance2; face inset retained. LK15x15,maxLevel2 with forward/backward error<2px,minimum3good points and residual consistency checks.
- Each face has Kalman box motion. Validated LK/correlation measurements correct it; short failures use damped,clamped prediction for at most300ms. Both locked and Unknown tracks use the same visual mechanism.
- Original detector face appearance remains a reference. Consecutive-frame appearance can also validate motion at correlation>=.55, under the strict detector budget; matched geometry updates rolling reference.
- Fresh native detector boxes are seeded and replayed through frame history to the currently displayed video frame; they override old flow coordinates and replenish points/Kalman state. Same-source name-only revisions never redo replay or extend the detector budget.
- Strict no-reconfirmation budget0.8s selected because the request also explicitly required0.5–0.8s; it takes precedence over the conflicting1–1.5s propagation request. A delayed detector result refreshes that budget only when replay has current visual support. Original input/source age is still shown independently. Invalid replay does not get fresh visual timestamps.
- After budget expiry, stale face flow stops and rectangles/count/face anchors disappear; identity tracking/recovery lives independently. A mere quality/blur rejection does not unlock an employee.
- Single-zone/directional business rules,identity matching thresholds,AdaFace nativeBGR[-1,1],enrollment gallery and DB schema unchanged. YOLOX/body ReID remain disabled.

## Active defaults and effective limits

|Stage|Default|Meaning|
|---|---|---|
|Native RTSP draining|camera-native20–25FPS if camera supplies it|Background grab loop continues; one latest-frame output slot; no accumulated application queue|
|Converted preview|LIVE_FPS15|15FPS target; supports20 if configured|
|Flow/publisher|VISUAL_TRACKING_FPS15|Independent from inference;supports20|
|Neural scheduler|INFERENCE_FPS6,PORTAL_INFERENCE_FPS6|Targets only; effective rate is limited by saved camera.target_fps,processing time and other cameras|
|Tracking width|960|No change to native detector/recognizer crop coordinates|
|Flow drift budget|0.8s|Since fresh detector confirmation successfully replayed to current visual frame|
|Visual-loss grace|0.3s|No indefinite predicted rectangle|
|Display min_hits|1|No extra detector-pass wait|
|Unlocked retry|0s|No configured artificial retry pause; first valid embedding already runs after detection callback in same analyze call|

Existing camera target_fps values are intentionally not silently rewritten. If Cam64 is saved at4FPS, its effective configured cap is4 despite global6; use Edit connection to request6. Hardware may achieve less.

## Hardware verification and measured limits

CoreML resolver already prioritizesMLProgram/ALL on arm64Mac when provider exists, validates candidate output/actual graph assignment and falls back toCPU. Added explicit unavailable/unsupported-architecture reason. This Windows host reportsCPU for RetinaFace/AdaFace; CoreML execution/timing on a real Mac cannot be confirmed here. AdaFace exact CPU-reference compatibility policy remains intact. No weights or packages downloaded.

- Full model selftest:passed;load3.63s,blank-frame1323.9ms under concurrent validation;512D AdaFace;YOLOX/bodyReIDdisabled. Not a recognition accuracy/live throughput benchmark.
- Synthetic1280x720video,960pxtracking,4OpenCVthreads:median whole-preview render17.07ms for1face(max42.18),28.14ms for4faces(max32.26). IncludesJPEG decode,resize,flow andmetadata. Single-thread measured18.47/29.96ms and was slower,so no global OpenCVthread change made. This fits15FPS's66.7ms budget in that synthetic test,not a guaranteed2–3ms budget or zero drift.
- CPU neural pass around1s cannot satisfy continuous0.8s reconfirmation by setting6FPS. Brief visible gaps can still occur under this deliberately strict cap if neural throughput is insufficient. Faster supported hardware/provider or a separately reviewed detector change would be required; no preprocessing/model swap hidden in this repair.

## Clock/UI handling

Camera card now shows ticking System Time based on server epoch plus monotonic client elapsed time in site timezone. Preview footer saysSystem Time. Camera sync failure/unverified statuses show neutral Camera OSD:Unsynced(UsingServerTime) with tooltip explaining attendance is unaffected. Raw diagnostic remains available in backend status; API explicitly identifiestimestamp_source=server. No camera RTC sync behavior or attendance clock changed.

## Verification output

- pytest:272passed,one upstream Starlette/httpx deprecation warning.
- workledger.vision.selftest:passed as above.
- pnpm --dir apps/web build:passed TypeScript/Vite.
- Ruff and git diff --check:passed.
- Real Mac CoreML and live physical camera acceptance not performed. No browser screenshot check was performed; frontend verified by build.

## Developer Change Log

|Modified file|Function/block|Change|
|---|---|---|
|`src/workledger/config.py`|Settings|Neural targets2/5→6FPS,visual10→15FPS;tracking width960;detector drift budget0.8s;explicit unknown retry0.|
|`.env.example`|scheduling/preview settings|Match targets without duplicate keys; live15FPS; preserve0.58 detection confidence and all recognition thresholds.|
|`src/workledger/vision/presentation.py`|next_revision,detection_overlay|Thread-safe strictly increasing revisions even on coarse clocks; prevents same-source matched metadata being discarded.|
|`src/workledger/vision/runtime.py`|preview constructors,preview_loop,final overlay publication|Configure tracking width/budget; allow15–20FPS scheduling; completed overlays use shared revision sequence. Existing per-camera FPS caps retained.|
|`src/workledger/vision/preview.py`|_gray,_points,_seed,_advance,render,active_people,door_observations|Runtime960px tracking,ROI-only corner extraction,LK15x15/pyramid2,per-face Kalman prediction,rolling appearance validation,flow loss grace300ms. Snap/reseed from detector replay; expire unconfirmed face geometry after0.8s while keeping identity recovery separate.|
|`src/workledger/vision/capture.py`|capture_process|Existing native grab/retrieve/latest-frame design preserved; converted preview cadence can reach20 instead of hard15.|
|`src/workledger/vision/providers.py`|detector_session|Explicit Mac CoreML-unavailable/unsupported-architecture fallback reason. Existing provider selection and numerical safety unchanged.|
|`src/workledger/vision/routes.py`|model status,list_cameras,frame preview fallback|Expose target FPS,width,budget;timestamp_source=server; configure fallback preview consistently.|
|`apps/web/src/LocalVision.tsx`|SystemClock,Preview,camera card|Tick system clock from server epoch plus monotonic elapsed time; neutral OSD badge; retain frame+metadata pair across transient request errors up to1.5s; new-camera FPS default6.|
|`apps/web/src/vision.css`|.camera-clock-badge|Neutral subdued camera OSD status styling.|
|`tests/test_preview_stability.py(new)`|five regression tests|Coarse-clock same-frame name updates,bounded flow/count/door geometry,default rates and unlocked inference,fresh detector reseeding,label revisions cannot extend drift budget.|
|`tests/test_continuous_tracking.py`|long-running flow test|Supply detector corrections every0.5s,verify continuous lock/geometry and snap across7s.|
|`tests/test_preview.py`|one missed detection count test|Short missed observation bridges; expires after detector budget instead of indefinitely tracking old texture.|
|`tests/test_provider_visibility.py`|wall-texture rejection test|Exercise actual default face-only mode; unrelated face texture cannot renew face geometry.|
|`tests/test_sticky_identity.py`|locked name/missing face test|Expired face rectangle disappears; background body/identity memory is retained in optional body mode.|

PREVIEW_STABILITY_REPORT.md is also a new documentation file. Git diff HEAD includes older uncommitted work; no unrelated files were reverted.

## Operator check

RestartAPI and refresh browser. Check SystemTime/OSDbadge, provider reports and effective cameraFPS. Test unknown moving faces,recognition on the same ID,brief head turns and genuine departures. Verify periodic detector correction and deadline expiry; check video age versus analysis age separately. On Mac runpython -m workledger.vision.selftest and inspect measured RetinaFaceexecuting providers rather than assuming GPU use from OS alone. Continue checking confirmed doorway records and FirstEntry/LastOut using existing head-height polygons.
