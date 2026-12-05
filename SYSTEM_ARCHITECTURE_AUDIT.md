# WorkLedger architecture and root-cause audit — December 5, 2026

Read-only baseline before this task's code changes. Repository: `C:/Users/User/Downloads/test_project/Workledger_V1-main`.

## 1. Full-stack/server map

`src/workledger/main.py:create_app` builds FastAPI, SQLAlchemy sessions, request authentication/tenant boundaries and application lifespan. Uvicorn is the ASGI server (`scripts/start-api.ps1`, port8000). Development Vite listens5173 and proxies `/api`. Sync FastAPI handlers execute in the thread pool; lifespan starts local vision workers. No WebSocket is used for this stream.

`vision/capture.py:Decoder` spawns one killable decoder process per camera with a one-item multiprocessing queue. `LatestRTSPReader` inside it continuously grabs on a daemon thread, retrieves on consumer demand and reconnects via the outer process loop. It sends native-resolution JPEG and <=1280px preview JPEG, each stamped with `time.time()` on the host. JPEG conversion cannot block socket draining, although it still costs CPU.

`VisionRuntime` owns the shared model/session lock and per-camera `Tracker`, `PreviewTracker`, frame cache, overlays and recognition counters. Its local-vision thread schedules full neural refreshes; preview-geometry thread updates flow and normalized body anchors independently. `BackgroundIO` is an ordered bounded thread queue for general local writes; `DoorZoneService` has its own thread/outbox for doorway writes. Database and inference work are not performed on the browser thread.

`vision/routes.py:frame` returns individual JPEG responses with `X-Workledger-Labels`, geometry, frame age, analysis age, count and revision headers. Browser polling requests a new frame; unchanged revisions can return204. This is polling JPEG with metadata, not an MJPEG socket. Preview decoding, detection refresh and display tracking have different cadences.

Frontend: React19 + TypeScript5.9 + Vite8, lucide-react icons, CSS in styles.css/vision.css. Local React state/effects/refs implement loading, actions and polling; no Redux/global state framework. `main.tsx` mounts `App.tsx`. `api.ts` handles same-origin authenticated API requests. Vite config owns the backend proxy.

| Frontend file | Responsibility |
|---|---|
| LocalVision.tsx / Preview | Camera cards, frame polling, SVG polygons, face corner brackets, names, counts, video/analysis age, camera connection form |
| DoorZoneEditor.tsx | User-drawn normalized single/three-zone geometry, direction rule, explicit live anchor tests |
| DoorwayMonitor.tsx | Camera selector and health/troubleshooting |
| DoorwayTimeLogs.tsx | Paginated newest-first crossing history, secure face thumbnails,2-second polling |
| App.tsx / AttendanceView | Daily First In/Last Out, trips, approval; independent2-second Attendance polling and door-change refresh |
| EnrollmentPhotos.tsx / DailyProfiles.tsx | Review retained enrollment samples/augmentation thumbnails; daily appearance profile views |
| Team.tsx / UserAccess.tsx | Employee and access management |
| IdentityReview.tsx / MovementCorrection.tsx | Human identity assignment and movement corrections |
| OfficeCalendar.tsx / PayrollWorkspace.tsx | Calendar policies and payroll review |

Backend business modules: models.py defines business tables and UTC-aware timestamp type; schemas.py validates API bodies; domain.py derives attendance/trips and money rules; business.py registers business routes; payroll.py computes snapshots; users.py/security.py handle access/sessions/roles; migration.py/Alembic manage schema; outbox.py supports source-event delivery; samples.py/seed.py manage explicit demo data. The source catalog below lists every Python module and exact function/class lines.

## 2. Databases/storage and data flow

`.local/workledger.db`: SQLAlchemy ORM, versioned with Alembic. At audit it used `journal_mode=delete`, not WAL. It contains companies/sites/users/employees/camera metadata, immutable source_events, identity-review overlays, approvals/calendar/payroll, zone versions and DoorCrossing history. It has NO stored daily-attendance summary table. `main.event_query` overlays human reviews; `day_rows` calls `domain.attendance` on every request.

`.local/vision/local.db`: sqlite3-managed WAL database. Cameras.payload, templates.payload, zones.payload, daily_profiles.payload and evidence_context.payload are Fernet-encrypted JSON; evidence.jpeg is encrypted JPEG. Camera credentials live in sealed payloads, not in business cameras rows. Observations are local time/zone records. Enrollment payloads include normalized512-D embeddings, model identity, metadata/thumbnail and augmentation vectors. `.local/vision/vault.key` is the encryption key; its contents are deliberately excluded from this report. Back up the key with its encrypted database.

`.local/vision/adaface/<company>/<site>/CURRENT`: atomic active-gallery generation pointer. Every generation has emp_ids.npy, emp_embeddings.npy and manifest.json. Arrays are a derived recognition index, not weight training; originals remain in encrypted templates. These derived .npy files are not encrypted by numpy and rely on protected vault-directory permissions. manifest records model identity/sample sources. Audit found47 generation directories; do not delete them blindly during debugging.

`.local/models`: installed/checksummed model weights, not databases. Current pipeline uses retinaface-resnet50.onnx, adaface_ir50_ms1mv2.onnx, yolox_nano.onnx and OpenVINO person re-identification XML/BIN. Older downloaded YuNet/SFace/SCRFD or OpenVINO detector files can exist without being active. `.local/onnx-profiles` contains ORT trace JSON; `.local/logs` contains API/web stdout/stderr. There are165 actual files in this inventory; every path and byte count is listed below.

Flow: host-stamped frame -> person/face detection -> body-track association -> aligned AdaFace embedding while unlocked -> employee-level gallery matching -> sticky identity -> normalized reliable body anchor -> DoorCrossingEngine/single_zone -> DoorZoneService outbox -> persist DoorCrossing + confirmed SourceEvent in ONE SQLAlchemy transaction -> crossing history API/secure local image route -> DoorwayTimeLogs. Attendance GET -> reviewed effective SourceEvents -> business-date filter -> MIN confirmed entry / MAX confirmed exit + trip intervals -> App.tsx. Unknown/review records do not become confirmed employee attendance until reviewed.

A successful commit survives browser refresh. Local daily_profiles intentionally expire at site midnight, but DoorCrossing/SourceEvent rows do not. Evidence images in local.db are subject to site retention, separately from historical business rows. Pending in-memory writer jobs can be lost if the process dies before commit. Relative database paths depend on cwd; supplied launch scripts set the repository root.

## 3. FPS and hardware

25FPS is camera/capture cadence. Preview publication is capped at15FPS and flow defaults10FPS. Neural sampling settings2/5FPS are upper limits, not achieved rates.1118.3ms implies a theoretical0.894 full passes/second before other costs; measured0.80 can include scheduling/contention/gap overhead. RetinaFace, YOLOX, embedding for unlocked faces, ReID, decoding and writes have separate timing costs. Dropping stale frames prevents growing delay but does not speed up the model. Two/three independent detector confirmations at~1FPS add initial-box delay; playback can remain smooth while semantic labels update slowly.

Actual Windows environment: ORT1.32.0 exposes AzureExecutionProvider and CPUExecutionProvider; the pipeline chooses CPU, not Azure. FastAPI0.143.1, Uvicorn0.54.0, SQLAlchemy2.1.4, Alembic1.20.0, NumPy2.5.4, OpenCV4.14.0.94, OpenVINO2026.4.1.

Current providers.py supports parity-checked CoreML for RetinaFace and YOLOX on Apple Silicon, but FaceEngine AdaFace is explicitly CPU-only. ReID is explicitly OpenVINO CPU. Consequently the assertion that all three ONNX models currently auto-run on Mac GPU/ANE is false. Existing ONNX files can be used without alternate weight downloads, but CoreML must be available/registered, operators supported and output compatibility checked. MLProgram requires macOS12+. Registered EPs are not proof that Apple selected GPU/ANE. Official macOS ONNX Runtime wheels include CoreML; no separate onnxruntime-silicon package is inherently required. Dependency versions already allow it; verify the installed Mac wheel with get_available_providers. This Windows host cannot validate Mac execution.

FP32-related flags do not guarantee bit-identical embeddings across runtimes. A strict gallery-compatible recognizer must compare/return the CPU reference on numerical differences; otherwise near-threshold decisions can change. Phase2 will make this policy explicit rather than promise unsupported100% GPU parity.

Official references: https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html ; https://docs.openvino.ai/2026/about-openvino/release-notes-openvino/system-requirements.html

## 4. Camera clock

The old date is burned into camera pixels by Hikvision OSD. WorkLedger does not OCR it or consume it as attendance time. capture.py uses host time.time(); crossing timestamps use observed host frame times; UTCDateTime normalizes commits and business_date applies site timezone. received_at is server commit-side time. An interpolated trajectory time is explicitly estimated, not an observed physical millisecond.

Logging into a portal coinciding with correction is consistent with camera-side RTC/NTP/browser-sync behavior, but it does not prove RTC/battery failure. No live device clock was read in this audit. Existing onvif.py discovers profiles but does not set system time. The old OSD cannot be repaired by changing React's date label; device time sync must succeed with appropriate camera permissions. Keep server NTP/timezone correct too.

## 5. Bug findings (pre-change source references)

A — preview.py:_advance (216–361) continues PREDICTED_HEAD up to1.5seconds and can refresh body flow on background texture. render (477–644) draws entities while recovery geometry remains; its last_visual_age uses max(body,face), so a fresh wall/body flow can hide an old face age. Separate per-modality observed rendering freshness<=0.3s from hidden identity cache. Never render a predicted face merely because the identity is locked. Refresh detector rectangles immediately; keep raw body anchors separate from smoothed face display.

B — tracking.py:associate/update and recovery.py keep body recovery memory, but update marks recovered tracks needs_reverification. inference.py:analyze skips embedding for every locked track yet withholds its employee when needs_reverification is true. There is then no new face pass to clear that flag: a recovered locked track can remain Unknown indefinitely. Faces that cannot attach to a body are intentionally independent face tracks; on head turns their disappearance can lose the display owner unless transfer/recovery is based on reliable body association. identity.py also retains a strong-conflict switch path. Phase2 will keep body ownership, clear only safely verified body recovery, and make a live lock immutable.

C — roll-aware geometry and separate0.45frontal/0.36side policies are already present in this worktree. FaceEngine still gates yaw<0.10, fit>18frontal/>24side, finite/frame-bound landmarks and blur35; these are possible rejection reasons, not evidence that every30–45degree face is rejected. Further changes should target measured asymmetry/fit rather than lowering all thresholds. BGR normalization currently exactly matches `(img-127.5)/127.5`. Enrollment-model mismatch and sparse side samples also remain possible and cannot be diagnosed from a missing-name screenshot alone.

D — actual SQLite contains199 DoorCrossings (10confirmed entry,189review entry),2156 SourceEvents (41confirmed entry,2115unknown entry), ZERO exits, and zero unlinked confirmed crossings. Confirmed rows exist on November17/18/19/21/22/23 and December1/2/3/5. Logs have not vanished at midnight. Cam64 is single mode, Entry camera, direction_rule=camera, adaptive anchor,100ms dwell/two samples: it emits IN only by design. Last Out cannot be computed without an OUT. The history API does not day-filter out old rows and has keyset pagination. A selected different Attendance business date or unverified identities explains some empty summaries. There is nevertheless a real durability gap before commit (RAM-only outbox), local-only retained thumbnails, no business WAL and100ms writer polling. Phase2 will add durable encrypted event spooling, atomic business-db image storage, WAL, immediate writer wakeup, explicit history filters and direction-rule visibility. It will not fabricate historical exits.

## 6. Phase2 implementation boundaries

Use a unified logged model-session resolver with strict AdaFace CPU-reference compatibility and CPU fallback; keep capture draining intact. Render only observed/recent visual geometry while retaining3–5s body/ReID identity memory. Preserve side-view gates and tests with explicit rejected reasons. Journal emitted crossings before asynchronous commit; store encrypted face evidence atomically with business rows; preserve review/security scopes and historical pagination. Auto-sync camera time best-effort in a background connection task, with sanitized visible status; use server-authoritative clock labels. No claim of zero-latency sensing, perfect identity or power-loss-proof storage is possible without measurement/backups.

## Complete existing SQLite schemas

### .local\workledger.db (journal_mode=delete)

**alembic_version** — 1 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|version_num|VARCHAR(32)|True|1|None|

**companies** — 1 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|id|VARCHAR(36)|True|1|None|
|name|VARCHAR(120)|True|0|None|
|demo|BOOLEAN|True|0|None|

**audit_log** — 162 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|id|VARCHAR(36)|True|1|None|
|company_id|VARCHAR(36)|True|0|None|
|actor_id|VARCHAR(36)|True|0|None|
|action|VARCHAR(80)|True|0|None|
|target|VARCHAR(100)|True|0|None|
|detail|JSON|True|0|None|
|created_at|DATETIME|True|0|None|

**sites** — 1 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|id|VARCHAR(36)|True|1|None|
|company_id|VARCHAR(36)|True|0|None|
|name|VARCHAR(120)|True|0|None|
|timezone|VARCHAR(80)|True|0|None|
|shift_start|VARCHAR(5)|True|0|None|
|shift_end|VARCHAR(5)|True|0|None|
|weekdays|JSON|True|0|None|
|grace_minutes|INTEGER|True|0|None|
|break_minutes|INTEGER|True|0|None|
|retention_days|INTEGER|True|0|None|
|policy_version|INTEGER|True|0|None|
|payroll_policy|JSON|True|0|'{}'|

**users** — 1 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|id|VARCHAR(36)|True|1|None|
|company_id|VARCHAR(36)|True|0|None|
|email|VARCHAR(254)|True|0|None|
|name|VARCHAR(100)|True|0|None|
|password_hash|TEXT|True|0|None|
|role|VARCHAR(20)|True|0|None|

**agents** — 0 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|id|VARCHAR(36)|True|1|None|
|company_id|VARCHAR(36)|True|0|None|
|site_id|VARCHAR(36)|True|0|None|
|name|VARCHAR(100)|True|0|None|
|token_hash|VARCHAR(64)|True|0|None|
|last_seen|DATETIME|False|0|None|

**cameras** — 2 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|id|VARCHAR(36)|True|1|None|
|company_id|VARCHAR(36)|True|0|None|
|site_id|VARCHAR(36)|True|0|None|
|name|VARCHAR(100)|True|0|None|
|role|VARCHAR(16)|True|0|None|
|target_fps|INTEGER|True|0|None|
|sample|BOOLEAN|True|0|'0'|
|system|BOOLEAN|True|0|'0'|

**employees** — 8 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|id|VARCHAR(36)|True|1|None|
|company_id|VARCHAR(36)|True|0|None|
|site_id|VARCHAR(36)|True|0|None|
|code|VARCHAR(32)|True|0|None|
|name|VARCHAR(100)|True|0|None|
|department|VARCHAR(80)|True|0|None|
|designation|VARCHAR(80)|True|0|None|
|active|BOOLEAN|True|0|None|
|monthly_salary|NUMERIC(14, 2)|True|0|None|
|overtime_rate|NUMERIC(12, 2)|True|0|None|
|salary_version|INTEGER|True|0|None|
|nickname|VARCHAR(100)|True|0|''|
|sample|BOOLEAN|True|0|'0'|
|joined_on|VARCHAR(10)|False|0|None|
|left_on|VARCHAR(10)|False|0|None|

**sessions** — 14 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|token_hash|VARCHAR(64)|True|1|None|
|user_id|VARCHAR(36)|True|0|None|
|expires_at|DATETIME|True|0|None|

**attendance_decisions** — 0 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|id|VARCHAR(36)|True|1|None|
|company_id|VARCHAR(36)|True|0|None|
|site_id|VARCHAR(36)|True|0|None|
|employee_id|VARCHAR(36)|True|0|None|
|business_date|VARCHAR(10)|True|0|None|
|outcome|VARCHAR(20)|True|0|None|
|paid_leave|BOOLEAN|True|0|None|
|overtime_minutes|INTEGER|True|0|None|
|reason|TEXT|True|0|None|
|source_revision|VARCHAR(64)|True|0|None|
|approved_by|VARCHAR(36)|True|0|None|
|approved_at|DATETIME|True|0|None|
|holiday_minutes|INTEGER|True|0|'0'|

**source_events** — 2156 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|id|VARCHAR(36)|True|1|None|
|company_id|VARCHAR(36)|True|0|None|
|site_id|VARCHAR(36)|True|0|None|
|agent_id|VARCHAR(36)|False|0|None|
|camera_id|VARCHAR(36)|True|0|None|
|employee_id|VARCHAR(36)|False|0|None|
|kind|VARCHAR(20)|True|0|None|
|identity_status|VARCHAR(20)|True|0|None|
|occurred_at|DATETIME|True|0|None|
|received_at|DATETIME|True|0|None|
|boot_id|VARCHAR(64)|True|0|None|
|sequence|INTEGER|True|0|None|
|fingerprint|VARCHAR(64)|True|0|None|
|simulated|BOOLEAN|True|0|None|

**event_reviews** — 1 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|event_id|VARCHAR(36)|True|1|None|
|company_id|VARCHAR(36)|True|0|None|
|employee_id|VARCHAR(36)|False|0|None|
|outcome|VARCHAR(20)|True|0|None|
|reason|TEXT|True|0|None|
|approved_by|VARCHAR(36)|True|0|None|
|approved_at|DATETIME|True|0|None|
|visitor_name|VARCHAR(100)|True|0|''|

**calendar_days** — 0 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|id|VARCHAR(36)|True|1|None|
|company_id|VARCHAR(36)|True|0|None|
|site_id|VARCHAR(36)|True|0|None|
|day|VARCHAR(10)|True|0|None|
|name|VARCHAR(120)|True|0|None|
|kind|VARCHAR(24)|True|0|None|
|note|TEXT|True|0|None|
|version|INTEGER|True|0|None|

**pay_adjustments** — 0 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|id|VARCHAR(36)|True|1|None|
|company_id|VARCHAR(36)|True|0|None|
|employee_id|VARCHAR(36)|True|0|None|
|month|VARCHAR(7)|True|0|None|
|kind|VARCHAR(16)|True|0|None|
|amount|NUMERIC(14, 2)|True|0|None|
|reason|TEXT|True|0|None|
|created_by|VARCHAR(36)|True|0|None|
|created_at|DATETIME|True|0|None|

**payroll_runs** — 0 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|id|VARCHAR(36)|True|1|None|
|company_id|VARCHAR(36)|True|0|None|
|site_id|VARCHAR(36)|True|0|None|
|month|VARCHAR(7)|True|0|None|
|status|VARCHAR(20)|True|0|None|
|snapshot|JSON|True|0|None|
|input_revision|VARCHAR(64)|True|0|None|
|created_by|VARCHAR(36)|True|0|None|
|created_at|DATETIME|True|0|None|
|finalized_at|DATETIME|False|0|None|
|finalized_by|VARCHAR(36)|False|0|None|

**camera_zones** — 1 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|id|VARCHAR(36)|True|1|None|
|camera_id|VARCHAR(36)|True|0|None|
|company_id|VARCHAR(36)|True|0|None|
|site_id|VARCHAR(36)|True|0|None|
|version|INTEGER|True|0|None|
|active|BOOLEAN|True|0|None|
|config|JSON|True|0|None|
|updated_by|VARCHAR(36)|True|0|None|
|updated_at|DATETIME|True|0|None|

**camera_zone_versions** — 6 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|zone_id|VARCHAR(36)|True|1|None|
|version|INTEGER|True|2|None|
|config|JSON|True|0|None|
|updated_by|VARCHAR(36)|True|0|None|
|updated_at|DATETIME|True|0|None|

**door_crossings** — 199 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|id|VARCHAR(36)|True|1|None|
|zone_id|VARCHAR(36)|True|0|None|
|zone_version|INTEGER|True|0|None|
|camera_id|VARCHAR(36)|True|0|None|
|company_id|VARCHAR(36)|True|0|None|
|site_id|VARCHAR(36)|True|0|None|
|track_id|VARCHAR(100)|True|0|None|
|employee_id|VARCHAR(36)|False|0|None|
|kind|VARCHAR(20)|True|0|None|
|status|VARCHAR(20)|True|0|None|
|occurred_at|DATETIME|True|0|None|
|received_at|DATETIME|True|0|None|
|source_event_id|VARCHAR(36)|False|0|None|
|details|JSON|True|0|None|

### .local\vision\local.db (journal_mode=wal)

**cameras** — 2 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|id|TEXT|False|1|None|
|payload|BLOB|True|0|None|

**templates** — 51 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|id|TEXT|False|1|None|
|company|TEXT|True|0|None|
|employee|TEXT|True|0|None|
|variant|TEXT|True|0|None|
|payload|BLOB|True|0|None|

**observations** — 0 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|employee|TEXT|True|0|None|
|camera|TEXT|True|0|None|
|at|REAL|True|0|None|
|zone|TEXT|True|0|None|
|method|TEXT|True|0|None|
|score|REAL|True|0|None|
|counts_work|INTEGER|True|0|0|
|zone_kind|TEXT|True|0|'unassigned'|

**evidence** — 2106 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|event_id|TEXT|False|1|None|
|company|TEXT|True|0|None|
|camera|TEXT|True|0|None|
|at|REAL|True|0|None|
|jpeg|BLOB|True|0|None|

**zones** — 0 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|camera|TEXT|False|1|None|
|payload|BLOB|True|0|None|

**daily_profiles** — 0 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|site|TEXT|True|1|None|
|employee|TEXT|True|2|None|
|day|TEXT|True|3|None|
|expires|REAL|True|0|None|
|payload|BLOB|True|0|None|

**evidence_context** — 0 rows

|Column|Type|NOT NULL|Primary-key position|Default|
|---|---|---|---|---|
|event_id|TEXT|False|1|None|
|expires|REAL|True|0|None|
|payload|BLOB|True|0|None|

## Complete .local file inventory (no secret contents)

|Path|Bytes|
|---|---|
|.local\workledger.db|2125824|
|.local\logs\api.error.log|282109|
|.local\logs\api.log|945125|
|.local\logs\web.error.log|0|
|.local\logs\web.log|179|
|.local\models\adaface_ir50_ms1mv2.onnx|174398313|
|.local\models\det_10g.onnx|16923827|
|.local\models\face_detection_yunet-LICENSE.txt|1085|
|.local\models\face_detection_yunet_2023mar.onnx|232589|
|.local\models\face_recognition_sface-LICENSE.txt|11358|
|.local\models\face_recognition_sface_2021dec.onnx|38696353|
|.local\models\manifest.json|1563|
|.local\models\OpenVINO-LICENSE.txt|11357|
|.local\models\person-detection-retail-0013.bin|1445734|
|.local\models\person-detection-retail-0013.xml|571233|
|.local\models\person-reidentification-retail-0288.bin|364098|
|.local\models\person-reidentification-retail-0288.xml|614533|
|.local\models\retinaface-resnet50.onnx|109458296|
|.local\models\w600k_r50.onnx|174383860|
|.local\models\YOLOX-LICENSE.txt|11371|
|.local\models\yolox_nano.onnx|3659407|
|.local\onnx-profiles\adaface_ir50_ms1mv2_2026-12-01_12-17-10_552.json|182756|
|.local\onnx-profiles\retinaface-resnet50_2026-12-01_12-17-11_296.json|138042|
|.local\onnx-profiles\yolox_nano_2026-12-01_12-17-13_539.json|254437|
|.local\vision\local.db|340582400|
|.local\vision\vault.key|44|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\CURRENT|36|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\00623f96-c3ac-4689-b659-754665e31dcf\emp_embeddings.npy|82048|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\00623f96-c3ac-4689-b659-754665e31dcf\emp_ids.npy|5888|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\00623f96-c3ac-4689-b659-754665e31dcf\manifest.json|4539|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\061b7170-9bfd-4958-aec0-7686ea34d253\emp_embeddings.npy|36992|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\061b7170-9bfd-4958-aec0-7686ea34d253\emp_ids.npy|2720|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\061b7170-9bfd-4958-aec0-7686ea34d253\manifest.json|2239|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\0a3eab9c-cea5-43d2-beb3-0ad1db1689c3\emp_embeddings.npy|41088|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\0a3eab9c-cea5-43d2-beb3-0ad1db1689c3\emp_ids.npy|3008|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\0a3eab9c-cea5-43d2-beb3-0ad1db1689c3\manifest.json|2449|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\0b5b8f05-7906-4db9-9e59-c14c887769bf\emp_embeddings.npy|127104|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\0b5b8f05-7906-4db9-9e59-c14c887769bf\emp_ids.npy|9056|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\0b5b8f05-7906-4db9-9e59-c14c887769bf\manifest.json|8636|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\1d06dcc7-016c-4b2f-bfe9-7324c964f94a\emp_embeddings.npy|123008|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\1d06dcc7-016c-4b2f-bfe9-7324c964f94a\emp_ids.npy|8768|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\1d06dcc7-016c-4b2f-bfe9-7324c964f94a\manifest.json|8369|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\1e778e8f-9d0b-469e-b9af-8a4b2251f6b9\emp_embeddings.npy|32896|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\1e778e8f-9d0b-469e-b9af-8a4b2251f6b9\emp_ids.npy|2432|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\1e778e8f-9d0b-469e-b9af-8a4b2251f6b9\manifest.json|2030|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\2392bad3-1af6-4127-b171-a2c2166dced1\emp_embeddings.npy|114816|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\2392bad3-1af6-4127-b171-a2c2166dced1\emp_ids.npy|8192|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\2392bad3-1af6-4127-b171-a2c2166dced1\manifest.json|7835|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\29c0d97d-9f04-4e83-928b-b95255ba73f1\emp_embeddings.npy|16512|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\29c0d97d-9f04-4e83-928b-b95255ba73f1\emp_ids.npy|1280|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\29c0d97d-9f04-4e83-928b-b95255ba73f1\manifest.json|1193|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\2c3e6714-9a4d-4f9b-833f-180de6b6a0e0\emp_embeddings.npy|135296|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\2c3e6714-9a4d-4f9b-833f-180de6b6a0e0\emp_ids.npy|9632|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\2c3e6714-9a4d-4f9b-833f-180de6b6a0e0\manifest.json|9170|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\2ff3c1d3-b3a1-4c28-9015-2491d8fe3103\emp_embeddings.npy|94336|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\2ff3c1d3-b3a1-4c28-9015-2491d8fe3103\emp_ids.npy|6752|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\2ff3c1d3-b3a1-4c28-9015-2491d8fe3103\manifest.json|6500|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\32a6be87-973e-4ce6-8eed-1e921bb3b2bc\emp_embeddings.npy|24704|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\32a6be87-973e-4ce6-8eed-1e921bb3b2bc\emp_ids.npy|1856|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\32a6be87-973e-4ce6-8eed-1e921bb3b2bc\manifest.json|1612|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\3531e698-8766-4d66-ba27-bd9ce2878d73\emp_embeddings.npy|90240|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\3531e698-8766-4d66-ba27-bd9ce2878d73\emp_ids.npy|6464|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\3531e698-8766-4d66-ba27-bd9ce2878d73\manifest.json|4957|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\3cdf3316-78eb-4fe0-9ca9-3c4dad6e1281\emp_embeddings.npy|106624|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\3cdf3316-78eb-4fe0-9ca9-3c4dad6e1281\emp_ids.npy|7616|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\3cdf3316-78eb-4fe0-9ca9-3c4dad6e1281\manifest.json|7301|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\4392f270-b5b6-405b-bc66-8f313efc018c\emp_embeddings.npy|20608|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\4392f270-b5b6-405b-bc66-8f313efc018c\emp_ids.npy|1568|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\4392f270-b5b6-405b-bc66-8f313efc018c\manifest.json|1403|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\4ae0ae0c-c84f-4bf2-b407-9b61cbd07a3c\emp_embeddings.npy|57472|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\4ae0ae0c-c84f-4bf2-b407-9b61cbd07a3c\emp_ids.npy|4160|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\4ae0ae0c-c84f-4bf2-b407-9b61cbd07a3c\manifest.json|3285|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\530c5967-cdef-482a-be53-9b361690074e\emp_embeddings.npy|86144|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\530c5967-cdef-482a-be53-9b361690074e\emp_ids.npy|6176|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\530c5967-cdef-482a-be53-9b361690074e\manifest.json|4748|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\5be7c704-2bbb-46fb-a795-22a2e54c6d71\emp_embeddings.npy|131200|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\5be7c704-2bbb-46fb-a795-22a2e54c6d71\emp_ids.npy|9344|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\5be7c704-2bbb-46fb-a795-22a2e54c6d71\manifest.json|8903|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\712de2ee-0b55-4583-8458-0d3d7ebfff10\emp_embeddings.npy|118912|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\712de2ee-0b55-4583-8458-0d3d7ebfff10\emp_ids.npy|8480|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\712de2ee-0b55-4583-8458-0d3d7ebfff10\manifest.json|8102|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\74a37caa-060a-478f-9127-dd31ca7fdef2\emp_embeddings.npy|16512|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\74a37caa-060a-478f-9127-dd31ca7fdef2\emp_ids.npy|1280|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\74a37caa-060a-478f-9127-dd31ca7fdef2\manifest.json|1193|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\74e20d52-bcfd-49d1-a6ff-6889761935f6\emp_embeddings.npy|12416|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\74e20d52-bcfd-49d1-a6ff-6889761935f6\emp_ids.npy|992|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\74e20d52-bcfd-49d1-a6ff-6889761935f6\manifest.json|984|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\7be739d6-d7b2-42b7-9272-79afbcb69872\emp_embeddings.npy|53376|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\7be739d6-d7b2-42b7-9272-79afbcb69872\emp_ids.npy|3872|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\7be739d6-d7b2-42b7-9272-79afbcb69872\manifest.json|3076|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\8535ca54-9f55-46ba-9dcb-ce64ee00beb5\emp_embeddings.npy|98432|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\8535ca54-9f55-46ba-9dcb-ce64ee00beb5\emp_ids.npy|7040|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\8535ca54-9f55-46ba-9dcb-ce64ee00beb5\manifest.json|6767|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\8a4addfa-86d5-4e72-9577-f2b3bbb869a2\emp_embeddings.npy|12416|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\8a4addfa-86d5-4e72-9577-f2b3bbb869a2\emp_ids.npy|992|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\8a4addfa-86d5-4e72-9577-f2b3bbb869a2\manifest.json|984|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\8e4b444d-7756-48b9-8d9f-1c731991b3ad\emp_embeddings.npy|4224|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\8e4b444d-7756-48b9-8d9f-1c731991b3ad\emp_ids.npy|416|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\8e4b444d-7756-48b9-8d9f-1c731991b3ad\manifest.json|566|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\9adda73f-6e54-4794-a3d2-186080c035c0\emp_embeddings.npy|86144|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\9adda73f-6e54-4794-a3d2-186080c035c0\emp_ids.npy|6176|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\9adda73f-6e54-4794-a3d2-186080c035c0\manifest.json|4748|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\9b069c1e-dbb7-4985-9cd5-a374ad8d32ec\emp_embeddings.npy|49280|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\9b069c1e-dbb7-4985-9cd5-a374ad8d32ec\emp_ids.npy|3584|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\9b069c1e-dbb7-4985-9cd5-a374ad8d32ec\manifest.json|2867|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\9e1cfe68-c205-466d-9d43-9e54699e5d93\emp_embeddings.npy|69760|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\9e1cfe68-c205-466d-9d43-9e54699e5d93\emp_ids.npy|5024|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\9e1cfe68-c205-466d-9d43-9e54699e5d93\manifest.json|3912|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\a452cb39-f769-4b97-ac56-9fe1d4008eaf\emp_embeddings.npy|8320|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\a452cb39-f769-4b97-ac56-9fe1d4008eaf\emp_ids.npy|704|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\a452cb39-f769-4b97-ac56-9fe1d4008eaf\manifest.json|775|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\ab4345fd-0e7a-41c0-a5b4-3727a1b55a5a\emp_embeddings.npy|110720|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\ab4345fd-0e7a-41c0-a5b4-3727a1b55a5a\emp_ids.npy|7904|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\ab4345fd-0e7a-41c0-a5b4-3727a1b55a5a\manifest.json|7568|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\ab9c68e7-9671-4ecb-bdc8-df29e0395d87\emp_embeddings.npy|102528|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\ab9c68e7-9671-4ecb-bdc8-df29e0395d87\emp_ids.npy|7328|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\ab9c68e7-9671-4ecb-bdc8-df29e0395d87\manifest.json|7034|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\af2a61ef-2aba-44a7-b9e4-1f5834d04a3b\emp_embeddings.npy|28800|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\af2a61ef-2aba-44a7-b9e4-1f5834d04a3b\emp_ids.npy|2144|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\af2a61ef-2aba-44a7-b9e4-1f5834d04a3b\manifest.json|1821|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\af7ee97e-40ac-44bb-a358-18598fc5406b\emp_embeddings.npy|143488|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\af7ee97e-40ac-44bb-a358-18598fc5406b\emp_ids.npy|10208|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\af7ee97e-40ac-44bb-a358-18598fc5406b\manifest.json|9704|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\b559a704-7e39-4f2b-9535-39155ff8947d\emp_embeddings.npy|24704|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\b559a704-7e39-4f2b-9535-39155ff8947d\emp_ids.npy|1856|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\b559a704-7e39-4f2b-9535-39155ff8947d\manifest.json|1612|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\bee9c0bf-be0d-49c6-9048-d9e4a04eede6\emp_embeddings.npy|4224|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\bee9c0bf-be0d-49c6-9048-d9e4a04eede6\emp_ids.npy|416|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\bee9c0bf-be0d-49c6-9048-d9e4a04eede6\manifest.json|566|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\c0367bf0-f07b-48df-b1d2-e98896eb9295\emp_embeddings.npy|20608|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\c0367bf0-f07b-48df-b1d2-e98896eb9295\emp_ids.npy|1568|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\c0367bf0-f07b-48df-b1d2-e98896eb9295\manifest.json|1403|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\c7f7edd8-bc19-4b6b-bcc2-ec6653a3107b\emp_embeddings.npy|61568|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\c7f7edd8-bc19-4b6b-bcc2-ec6653a3107b\emp_ids.npy|4448|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\c7f7edd8-bc19-4b6b-bcc2-ec6653a3107b\manifest.json|3494|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\cc7d06df-763a-4669-82d2-d373254a7c65\emp_embeddings.npy|65664|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\cc7d06df-763a-4669-82d2-d373254a7c65\emp_ids.npy|4736|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\cc7d06df-763a-4669-82d2-d373254a7c65\manifest.json|3703|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\d0efefeb-2088-41f8-b36e-8019b13720e9\emp_embeddings.npy|90240|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\d0efefeb-2088-41f8-b36e-8019b13720e9\emp_ids.npy|6464|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\d0efefeb-2088-41f8-b36e-8019b13720e9\manifest.json|6233|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\d27e425b-5355-4e03-9397-5e88a28516db\emp_embeddings.npy|128|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\d27e425b-5355-4e03-9397-5e88a28516db\emp_ids.npy|128|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\d27e425b-5355-4e03-9397-5e88a28516db\manifest.json|354|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\d5e8fb09-59e4-436a-9be5-e6d3b8bc9c12\emp_embeddings.npy|8320|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\d5e8fb09-59e4-436a-9be5-e6d3b8bc9c12\emp_ids.npy|704|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\d5e8fb09-59e4-436a-9be5-e6d3b8bc9c12\manifest.json|775|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\dd93815d-cde2-4fa7-9764-c8b0f928197b\emp_embeddings.npy|139392|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\dd93815d-cde2-4fa7-9764-c8b0f928197b\emp_ids.npy|9920|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\dd93815d-cde2-4fa7-9764-c8b0f928197b\manifest.json|9437|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\e7efe568-4e4c-4b74-bb8b-89a99d4cb563\emp_embeddings.npy|73856|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\e7efe568-4e4c-4b74-bb8b-89a99d4cb563\emp_ids.npy|5312|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\e7efe568-4e4c-4b74-bb8b-89a99d4cb563\manifest.json|4121|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\e9f64504-3208-4463-a1c4-97f954038698\emp_embeddings.npy|128|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\e9f64504-3208-4463-a1c4-97f954038698\emp_ids.npy|128|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\e9f64504-3208-4463-a1c4-97f954038698\manifest.json|354|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\eedf39a1-dd09-45e2-b0dc-3fd0130f8ee8\emp_embeddings.npy|45184|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\eedf39a1-dd09-45e2-b0dc-3fd0130f8ee8\emp_ids.npy|3296|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\eedf39a1-dd09-45e2-b0dc-3fd0130f8ee8\manifest.json|2658|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\f63f1119-5f36-4e71-b1e7-386580cb67e8\emp_embeddings.npy|86144|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\f63f1119-5f36-4e71-b1e7-386580cb67e8\emp_ids.npy|6176|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\f63f1119-5f36-4e71-b1e7-386580cb67e8\manifest.json|5966|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\fb11da7b-b096-42f6-a1ae-131a869a6190\emp_embeddings.npy|77952|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\fb11da7b-b096-42f6-a1ae-131a869a6190\emp_ids.npy|5600|
|.local\vision\adaface\5a4b09ee-f2d8-4aae-9222-74fcdb1da21b\39b6636c-73aa-43db-a55f-54ae64690840\generations\fb11da7b-b096-42f6-a1ae-131a869a6190\manifest.json|4330|

## Complete Python source/migration function map

### src/workledger/__init__.py

### src/workledger/business.py
- `EmployeeEdit` line31
  - `real_date` line39
- `CalendarInput` line45
- `PayrollPolicy` line53
- `AdjustmentInput` line59
  - `valid_month` line68
- `Reason` line73
- `ManualEvent` line77
- `register` line83

### src/workledger/config.py
- `Settings` line9
  - `validate_production` line67
- `ensure_sqlite_parent` line77

### src/workledger/domain.py
- `utc` line11
- `digest` line15
- `business_date` line19
- `attendance` line27
- `month_workdays` line117
- `money` line124
- `calculate_pay` line128

### src/workledger/main.py
- `create_app` line62

### src/workledger/migration.py
- `upgrade_local` line12

### src/workledger/models.py
- `UTCDateTime` line22
  - `process_bind_param` line28
  - `process_result_value` line36
- `uid` line42
- `now` line46
- `Base` line50
- `Company` line54
- `Site` line61
- `User` line77
- `Session` line87
- `Employee` line94
- `Camera` line114
- `Agent` line126
- `SourceEvent` line136
- `Decision` line157
- `EventReview` line175
- `PayrollRun` line187
- `CalendarDay` line212
- `PayAdjustment` line225
- `Audit` line238
- `CameraDoorZone` line249
- `DoorZoneVersion` line262
- `DoorCrossing` line271

### src/workledger/outbox.py
- `Outbox` line20
  - `__init__` line21
  - `connect` line33
  - `enqueue` line41
  - `pending` line56
  - `flush` line63
- `http_sender` line83
- `main` line124

### src/workledger/payroll.py
- `calendar_map` line13
- `day_kind` line27
- `employee_eligible` line34
- `preview` line40

### src/workledger/samples.py
- `archive_generated_lists` line6

### src/workledger/schemas.py
- `Strict` line10
- `SetupInput` line14
- `LoginInput` line23
- `EmployeeInput` line28
  - `valid_joining` line41
- `CameraInput` line47
- `PolicyInput` line54
  - `valid_zone` line65
  - `valid_days` line74
  - `distinct_shift_times` line80
- `EventInput` line86
  - `identity_binding` line98
- `EventBatch` line104
- `DecisionInput` line108
  - `valid_date` line119
  - `outcome_rules` line124
- `PayrollInput` line132
  - `valid_month` line138
- `AgentInput` line143

### src/workledger/security.py
- `token_hash` line18
- `verify_password` line22
- `sign_in` line29
- `principal` line49
- `require_role` line60

### src/workledger/seed.py
- `seed_demo` line13

### src/workledger/users.py
- `UserInput` line12
- `register` line19

### src/workledger/vision/__init__.py

### src/workledger/vision/appearance.py
- `day_window` line12
- `color_name` line18
- `clothing_colors` line42
- `DailyGallery` line70
  - `__init__` line73
  - `profiles` line78
  - `add` line87
  - `match` line124
  - `remove` line135

### src/workledger/vision/background.py
- `BackgroundIO` line8
  - `__init__` line9
  - `start` line16
  - `submit` line19
  - `status` line27
  - `run` line34
  - `shutdown` line54

### src/workledger/vision/capture.py
- `_publish` line11
- `LatestRTSPReader` line25
  - `__init__` line28
  - `run` line40
  - `latest` line65
  - `close` line76
- `capture_process` line81
- `Decoder` line170
  - `__init__` line171
  - `poll` line181
  - `close` line189

### src/workledger/vision/door_crossing.py
- `DoorPolygon` line20
  - `valid` line26
- `DoorZoneInput` line31
  - `legacy_mode` line49
  - `valid` line56
- `Passage` line90
- `DoorCrossingEngine` line110
  - `__init__` line111
  - `note` line119
  - `verification_reason` line132
  - `segment_regions` line154
  - `bridge` line180
  - `observe` line219
  - `verified` line472

### src/workledger/vision/door_routes.py
- `register_door_routes` line27

### src/workledger/vision/door_service.py
- `DoorZoneService` line30
  - `__init__` line31
  - `snapshot` line50
  - `install` line63
  - `refresh` line69
  - `config` line76
  - `status` line80
  - `observe` line110
  - `persist` line164
  - `expire_pending` line363
  - `start` line405
  - `shutdown` line414
  - `run` line423

### src/workledger/vision/downloads.py
- `fetch` line23
- `install` line30
- `missing` line103

### src/workledger/vision/enrollment.py
- `sample_metadata` line11

### src/workledger/vision/face_align.py
- `estimate_norm` line7
- `norm_crop` line40
- `landmark_geometry` line45
- `live_geometry` line87

### src/workledger/vision/face_engine.py
- `model_identity` line17
- `FaceEngine` line22
  - `__init__` line23
  - `detect_faces` line49
  - `preprocess_and_align` line63
  - `input_blob` line111
  - `get_embedding` line118
  - `augmentation_crops` line129

### src/workledger/vision/flow.py
- `Flow` line7
  - `__init__` line8
  - `prime` line13
  - `update` line29

### src/workledger/vision/gallery_index.py
- `GalleryIndex` line15
  - `__init__` line16
  - `update` line23
  - `invalidate` line134

### src/workledger/vision/identity.py
- `TrackIdentityManager` line6
  - `__init__` line7
  - `update` line15

### src/workledger/vision/inference.py
- `normalized` line16
- `rank` line24
- `Inference` line47
  - `__init__` line48
  - `_reject` line88
  - `faces` line102
  - `enrollment` line126
  - `_people` line159
  - `_body_embedding` line176
  - `analyze` line187

### src/workledger/vision/motion.py
- `assignment` line7
- `BoxMotion` line48
  - `__init__` line49
  - `predict` line59
  - `correct` line67

### src/workledger/vision/onvif.py
- `validate_host` line20
- `hostname` line38
- `rtsp_url` line42
- `_same_camera` line58
- `soap` line70
- `discover` line110

### src/workledger/vision/person_detector.py
- `PersonDetector` line10
  - `__init__` line11
  - `detect` line29

### src/workledger/vision/pgvector_gallery.py
- `PgVectorMatcher` line9
  - `__init__` line10
  - `match` line44

### src/workledger/vision/pose_matcher.py
- `PoseAdaptiveMatcher` line6
  - `__init__` line7
  - `match` line31

### src/workledger/vision/presence.py
- `summarize` line6

### src/workledger/vision/presentation.py
- `detection_overlay` line8

### src/workledger/vision/preview.py
- `PreviewTracker` line15
  - `__init__` line16
  - `_gray` line37
  - `_points` line45
  - `_face_patch` line58
  - `_face_agrees` line70
  - `_seed` line77
  - `_update_same_frame_metadata` line179
  - `_advance` line216
  - `_project_box` line363
  - `_display_key` line372
  - `_carry_display_keys` line379
  - `_filter_ghost_boxes` line418
  - `render` line477
  - `active_people` line646
  - `_visible_labels` line670
  - `hints_at` line731
  - `_carry_door_ids` line739
  - `door_observations` line776

### src/workledger/vision/providers.py
- `apple_detector_providers` line16
- `detector_session` line38

### src/workledger/vision/recovery.py
- `cosine` line6
- `RecentlyLostIdentityCache` line15
  - `__init__` line16
  - `remember` line20
  - `prune` line24
  - `candidates` line29

### src/workledger/vision/retinaface.py
- `RetinaFaceONNX` line11
  - `__init__` line12
  - `generate_priors` line42
  - `preprocess` line58
  - `postprocess` line67
  - `detect` line113

### src/workledger/vision/routes.py
- `CameraSetup` line30
  - `valid_host` line51
  - `path_required` line55
- `CameraAction` line61
- `ResolveUnknown` line65
  - `valid_assignment` line72
- `Zone` line80
  - `polygon` line94
  - `assigned` line98
- `Zones` line112
- `register` line116

### src/workledger/vision/runtime.py
- `VisionRuntime` line47
  - `__init__` line48
  - `start` line90
  - `preview_loop` line105
  - `load_model` line168
  - `connect` line188
  - `disconnect` line227
  - `shutdown` line250
  - `latest_frame` line259
  - `state` line285
  - `templates` line309
  - `_templates` line313
  - `refresh_gallery` line340
  - `_refresh_gallery` line344
  - `queue_event` line368
  - `seed_appearance` line390
  - `write_event` line404
  - `purge_retention` line485
  - `loop` line497

### src/workledger/vision/scrfd.py
- `SCRFD` line7
  - `__init__` line8
  - `detect` line19

### src/workledger/vision/selftest.py
- `main` line14

### src/workledger/vision/single_zone.py
- `observe_single` line9

### src/workledger/vision/store.py
- `LocalStore` line14
  - `__init__` line17
  - `db` line93
  - `seal` line103
  - `open` line106
  - `put_camera` line109
  - `camera` line116
  - `camera_ids` line121
  - `add_template` line125
  - `templates` line174
  - `template_preview` line203
  - `remove_template` line225
  - `remove_templates` line235
  - `put_evidence` line239
  - `evidence` line246
  - `purge_evidence` line253
  - `observe` line262
  - `purge_observations` line271
  - `observations` line280
  - `zones` line309
  - `put_zones` line314
  - `purge_daily` line318
  - `daily_profiles` line326
  - `put_daily_profile` line333
  - `remove_daily_profile` line340
  - `put_context` line344
  - `context` line351

### src/workledger/vision/timing.py
- `FrameCadence` line1
  - `__init__` line8
  - `ready` line11

### src/workledger/vision/tracking.py
- `iou` line12
- `Track` line22
- `Tracker` line71
  - `__init__` line72
  - `associate` line87
  - `update` line248
- `BodyGallery` line384
  - `__init__` line385
  - `add` line388
  - `match` line400
- `portal_ready` line407

### src/workledger/vision/zones.py
- `area` line6
- `orientation` line19
- `validate_polygon` line23
- `inside` line53
- `membership` line69
- `during_window` line90

### migrations/env.py
- `render_item` line14

### migrations/versions/8f1b84c3737c_daily_workspaces_calendar_and_payroll_.py
- `upgrade` line18
- `downgrade` line125

### migrations/versions/a91f7302c114_optional_pgvector_face_gallery.py
- `upgrade` line14
- `downgrade` line33

### migrations/versions/b72c9d310ae1_user_drawn_door_zones.py
- `upgrade` line12
- `downgrade` line62

### migrations/versions/bfc7f69b8e9a_initial_business_and_metadata_schema.py
- `upgrade` line18
- `downgrade` line305

### migrations/versions/dd46ee67ef13_add_immutable_source_identity_reviews.py
- `upgrade` line18
- `downgrade` line55
