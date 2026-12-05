# Architecture Repair and Developer Change Log — 2026-12-05

Read the companion SYSTEM_ARCHITECTURE_AUDIT.md for the pre-edit full repository/storage/schema/function catalog. That baseline was completed before edits. Existing uncommitted recognition/provider work was preserved; git status alone includes changes from earlier work and is not an attribution of every change to this task.

## Results and measured limits

- pytest: 230 passed; one upstream Starlette/httpx deprecation warning. Ruff: all checks passed. Frontend TypeScript/Vite build: passed. Model selftest: passed, 512-D AdaFace and256-D body ReID; load4.07s, blank-frame992.2ms, CPU providers on this Windows machine. These are smoke tests, not live-camera accuracy/latency acceptance.
- Native capture and latest-frame I/O were preserved. First detection still waits for a neural refresh. At1118.3ms per refresh the theoretical upper bound is0.894refresh/s before overhead;25FPS input or15FPS display does not make recognition25FPS. Sub100ms recognition and perfect accuracy cannot be guaranteed on this CPU.
- Mac CoreML runtime unavailable here. Current ORT package supports official CoreML wheels; no separate models or onnxruntime-silicon dependency added. CoreML graph assignment is measured at startup; actual GPU/ANE scheduling belongs to CoreML. AdaFace exact CPU-reference fallback deliberately costs CPU. MLProgram requires supported macOS12+.
- Preexisting native BGR112 alignment, normalization(img-127.5)/127.5, side-view thresholds0.36/.06 and frontal0.45/.08 retained. Enrollment is embedding-gallery construction, not model weight training. No gallery purged or model downloaded.
- Physical camera not connected/clock modified during verification. Connection-time sync is best effort and reports readback status. It may be rejected by permissions/firmware/clock skew. ONVIF sets manual UTC and disables DST; ISAPI preserves existing timezone offset. Host OS clock must be correct/NTP-synchronized. Burned-in camera OSD remains camera-controlled until sync succeeds.
- SQLite uses host UTC event time, formatted in site timezone. Event time resolution is milliseconds, but detection sampling and writer scheduling cannot establish the exact physical crossing millisecond. Writer commits as soon as scheduled after durable journal, not synchronously inside frame tracking.
- Frozen-background causes addressed through current visual reference checks, not by deleting recovery memory. Face box hidden after250ms without face evidence; a locked name can follow fresh body evidence without drawing a guessed face box. Ambiguous body associations withhold attribution rather than falsely label another person.

## Actual data findings and migration

- Before migration:199door_crossings (10confirmed IN,189review IN),2156source_events, zero EXIT rows and no unlinked confirmed crossings. Cam64 single-zone camera-direction rule is entry-only. This is why Last Out is empty; historical OUT times cannot be reconstructed honestly. Choose alternating visits only if the same zone is intentionally used for both directions, explicit EXIT camera, or configured three-zone direction.
- Daily Attendance has no stored rollup table: main.event_query + main.day_rows + domain.attendance derive earliest confirmed ENTRY, latest EXIT, status and complete trip intervals on each request. New commit SSE plus fallback polling refreshes that authoritative calculation. Review/unknown crossings do not clock an employee until confirmed.
- SQLite backup verified before migration: .local/backups/workledger-before-architecture-20261205-073753.db. Alembic head c26d1205face; business DB journal_mode=wal; integrity_check=ok. All199crossings and2156source_events retained.149retained historical face photos copied into encrypted business evidence; missing historical crops cannot be regenerated.
- New unknown and recognized crossings with available face crops persist encrypted JPEGs in door_face_evidence, plus immutable events in workledger.db. No fake photo is created when no face crop exists. Key vault.key remains required. Pending encrypted journal lives in .local/vision/door-outbox. Local legacy evidence can expire independently; business evidence does not use that purge.
- Refresh/midnight never deleted existing doorway rows. Historical date filters and site business-day boundaries determine visibility. All-history remains available with keyset pagination.

## Runtime data path

Native RTSP frame -> decoupled latest-frame decoder -> neural person/face pass -> persistent body identity + independent current preview geometry -> user-saved zone state -> encrypted restart journal -> background short SQL transaction(crossing + source event + encrypted photo) -> commit revision SSE -> history and Attendance API reload -> React table. Unknown events remain reviewable; they do not become payroll attendance automatically.

## Developer Change Log

| File | Layer | Functions / blocks | Change and reason |
|---|---|---|---|
| `src/workledger/vision/providers.py` | CV Engine | detector_session, recognizer_session, GalleryCompatibleSession | Unified CoreML MLProgram/CPU resolver; startup graph assignment probes and fallback. AdaFace returns CPU-reference embedding whenever accelerated output differs. This compatibility policy costs CPU and is not a promised GPU speedup. |
| `src/workledger/vision/face_engine.py` | CV Engine | FaceEngine.__init__ | Route AdaFace through unified resolver. Native BGR112 normalization/alignment unchanged. |
| `src/workledger/vision/inference.py` | CV Engine | Models.__init__, Models.analyze | Report providers; skip locked-track embeddings; recover verified body association and seed body ReID after first lock without requiring three fresh embeddings. |
| `src/workledger/vision/tracking.py` | CV Engine | Tracker.associate, Tracker.update, Tracker._bind_face_locks_to_bodies | Bind unique verified face lock/provenance to persistent body; recover lock only with unique strong current body evidence; reject ambiguous transfers. |
| `src/workledger/vision/identity.py` | CV Engine | TrackIdentityManager.update | Live identity lock immutable; conflicting observations never switch employee. Ambiguous association may withhold attribution for safety. |
| `src/workledger/vision/preview.py` | CV Engine | PreviewTracker._body_patch, _body_agrees, _seed, _advance, render | Validate flow against neural torso reference. Face rectangle requires face evidence <=250ms; body-only locked label has zero-width face rectangle. Invisible recovery memory remains separate. |
| `src/workledger/vision/runtime.py` | CV Engine | VisionRuntime connection task, _sync_camera_clock, inference label assembly | Launch nonblocking clock sync after connection; expose result; persist locked employee name on body track. Existing latest-frame capture intact. |
| `src/workledger/vision/selftest.py` | CV Engine | selftest output | Describe actual measured providers instead of hardcoded CPU-only recognition text. |
| `src/workledger/vision/camera_clock.py` | CV Engine | sync_clock, _isapi, _utc_from_onvif | Best-effort ONVIF set/readback then Hikvision Digest ISAPI fallback. Private hosts only, bounded requests, sanitized status. Host timestamp is authoritative regardless of result. |
| `src/workledger/config.py` | Backend API | Settings | camera_time_sync setting, enabled by default; no recognition threshold change in this implementation. |
| `src/workledger/main.py` | Database | create_app.configure_sqlite | WAL, busy timeout, FULL synchronization for business SQLite connections; attendance remains derived from committed source events, not a second cached summary. |
| `src/workledger/models.py` | Database | DoorFaceEvidence | Tenant/site/camera scoped encrypted JPEG table keyed by doorway crossing; permanent alongside business history. |
| `migrations/versions/c26d1205face_permanent_door_face_evidence.py` | Database | upgrade, downgrade | Add evidence table/indexes without deleting or rewriting events. |
| `src/workledger/vision/door_journal.py` | Database | DoorJournal.put, load, remove | Encrypted atomic per-event restart journal with file fsync before queue handoff; acknowledged after SQL commit. Unreadable entries retained with visible errors. |
| `src/workledger/vision/door_service.py` | Database | DoorZoneService.observe, persist, backfill_previews, start, run, status | Wake writer immediately; replay durable queue; commit crossing/source/photo atomically and idempotently; migrate retained legacy photos; expose timing/error diagnostics. |
| `src/workledger/vision/single_zone.py` | CV Engine | observe_single | Verified locked arrivals emit immediately; retain unknown debounce and outside rearming/cooldown. |
| `src/workledger/vision/door_crossing.py` | CV Engine | DoorCrossingEngine.observe | Verified directional observations bypass dwell while requiring correct ordered traversal/geometry. |
| `src/workledger/vision/door_routes.py` | Backend API | register_door_routes history, image, door-events routes | Business-day historical filter and secure business-DB images; tenant-scoped commit notification SSE, no held DB transaction across streaming. |
| `src/workledger/vision/commit_stream.py` | Backend API | revision, notifications | Read committed revision in short sessions on background thread every500ms; heartbeat and transient DB retry. |
| `src/workledger/vision/routes.py` | Backend API | list_cameras, frame, evidence image route | Host time/site zone metadata; secure permanent crossing photo fallback for review. |
| `apps/web/src/App.tsx` | Frontend UI | site effects, AttendanceView refresh | EventSource dispatches commit updates; daily rollup reloads automatically, retaining polling fallback. |
| `apps/web/src/LocalVision.tsx` | Frontend UI | Preview, camera cards | Display server-authoritative time and camera clock-sync status. |
| `apps/web/src/DoorwayMonitor.tsx` | Frontend UI | DoorwayMonitor | Remember selected camera per site; warn about IN-only camera direction configuration. |
| `apps/web/src/DoorwayTimeLogs.tsx` | Frontend UI | DoorwayTimeLogs loading/effects | All-history default plus business-date filter; refresh on committed events; coalesce concurrent loads. |
| `apps/web/src/DoorZoneEditor.tsx` | Frontend UI | editor help | Explain immediate verified arrival behavior and unknown-only debounce. |
| `apps/web/src/vision.css` | Frontend UI | history filter controls | Responsive controls for historical business-date queries. |
| `.env.example` | Backend API | WORKLEDGER_CAMERA_TIME_SYNC | Document optional camera time-sync connection task. |
| `tests/test_architecture_repair.py` | Verification | 13 regression tests | CoreML numerical fallback; body-lock transfer/recovery; missing visual evidence; durable restart/idempotence/photos/WAL; date/SSE scope; clock behavior. |
| `tests/test_continuous_tracking.py` | Verification | body-only preview test | Assert retained body identity label does not draw an unsupported face rectangle. |
| `tests/test_corrections.py` | Verification | migration head assertion | Expect new evidence migration head. |
| `tests/test_door_history.py` | Verification | photo persistence/failure tests | Assert encrypted business evidence and legacy-image-store failure independence. |
| `tests/test_single_zone.py` | Verification | direction-rule event tests | Assert first verified sample triggers immediately and next sample does not duplicate. |
| `tests/test_sticky_identity.py` | Verification | conflicting-face test | Assert locked employee cannot switch after conflicting votes. |

## Current function/line reference map

References below were regenerated after implementation; use the baseline catalog for pre-edit root-cause locations.

### src/workledger/vision/providers.py
- 16: `def apple_detector_providers():`
- 38: `def detector_session(path, options, name, default_size=640):`
- 123: `class GalleryCompatibleSession:`
- 130: `def __init__(self, accelerated, cpu, report):`
- 134: `def __getattr__(self, name):`
- 137: `def run(self, outputs, feed, *args, **kwargs):`
- 163: `def recognizer_session(path, options):`

### src/workledger/vision/face_engine.py
- 18: `def model_identity(directory):`
- 23: `class FaceEngine:`
- 24: `def __init__(self, settings):`
- 48: `def detect_faces(self, frame, threshold=None):`
- 62: `def preprocess_and_align(self, frame, box, kps, minimum):`
- 110: `def input_blob(aligned_bgr):`
- 117: `def get_embedding(self, aligned_bgr):`
- 128: `def augmentation_crops(self, aligned, masked=False):`

### src/workledger/vision/inference.py
- 16: `def normalized(vector):`
- 24: `def rank(vector, templates, threshold, margin, counts=None):`
- 47: `class Inference:`
- 48: `def __init__(self, settings):`
- 84: `def _reject(error, box, confidence, counts, rejected):`
- 98: `def faces(self, frame, counts=None, rejected=None, min_pixels=None, detection_threshold=None):`
- 122: `def enrollment(self, frame, augment_masked=False):`
- 155: `def _people(self, frame):`
- 172: `def _body_embedding(self, frame, person):`
- 183: `def analyze(`
- 217: `def head_distance(p):`

### src/workledger/vision/tracking.py
- 12: `def iou(a, b):`
- 22: `class Track:`
- 72: `class Tracker:`
- 73: `def __init__(self, confirmations=3, identity_hold_seconds=2.0, settings=None):`
- 88: `def associate(self, people, at, appearance=None, hints=None):`
- 269: `def update(self, people, at):`
- 411: `def _bind_face_locks_to_bodies(self, result, at):`
- 488: `class BodyGallery:`
- 489: `def __init__(self):`
- 492: `def add(self, company, employee, camera, vector, at):`
- 504: `def match(self, company, vector, at, threshold, margin):`
- 511: `def portal_ready(track, config, frame_shape, at, confirmations):`

### src/workledger/vision/identity.py
- 6: `class TrackIdentityManager:`
- 7: `def __init__(`
- 15: `def update(self, track, person, at):`

### src/workledger/vision/preview.py
- 15: `class PreviewTracker:`
- 16: `def __init__(self, max_age=5.0, min_hits=2):`
- 37: `def _gray(jpeg):`
- 45: `def _points(gray, box, face=False):`
- 58: `def _face_patch(gray, box):`
- 70: `def _face_agrees(gray, box, reference):`
- 78: `def _body_patch(gray, box):`
- 92: `def _body_agrees(gray, box, reference):`
- 100: `def _seed(self, analysis):`
- 203: `def _update_same_frame_metadata(self, analysis):`
- 240: `def _advance(self, gray, at):`
- 394: `def _project_box(box, matrix, width, height):`
- 403: `def _display_key(identifier, entity):`
- 410: `def _carry_display_keys(self, previous, at):`
- 449: `def _filter_ghost_boxes(self, labels, analysis):`
- 508: `def render(self, frame, analysis):`
- 691: `def active_people(self, at):`
- 715: `def _visible_labels(self, labels):`
- 718: `def priority(label):`
- 728: `def duplicate(left, right):`
- 776: `def hints_at(self, timestamp):`
- 784: `def _carry_door_ids(self, previous, at):`
- 821: `def door_observations(self, at, required_hits):`

### src/workledger/vision/runtime.py
- 47: `class VisionRuntime:`
- 48: `def __init__(self, settings, factory):`
- 90: `def start(self):`
- 105: `def preview_loop(self):`
- 168: `def load_model(self):`
- 188: `def connect(self, identifier):`
- 235: `def _sync_camera_clock(self, identifier, config, worker):`
- 254: `def disconnect(self, identifier, disable=True):`
- 277: `def shutdown(self):`
- 286: `def latest_frame(self, identifier):`
- 312: `def state(self, identifier):`
- 336: `def templates(self, company, site):`
- 340: `def _templates(self, company, site):`
- 367: `def refresh_gallery(self, company, site):`
- 371: `def _refresh_gallery(self, company, site):`
- 395: `def queue_event(self, identifier, config, track, captured, jpeg=None, force_unknown=False):`
- 417: `def seed_appearance(self, site, employee_id, identifier, vector, captured, timezone, clothing):`
- 431: `def write_event(`
- 512: `def purge_retention(self):`
- 524: `def loop(self):`
- 604: `def publish_progress(detected_people, stage):`

### src/workledger/vision/selftest.py
- 14: `def main():`

### src/workledger/vision/camera_clock.py
- 17: `def _utc_from_onvif(root):`
- 30: `class NoRedirect(HTTPRedirectHandler):`
- 31: `def redirect_request(self, *args):`
- 35: `def _isapi(config, method, body=None):`
- 56: `def sync_clock(config, moment=None):`

### src/workledger/config.py
- 9: `class Settings(BaseSettings):`
- 68: `def validate_production(self):`
- 78: `def ensure_sqlite_parent(url: str):`

### src/workledger/main.py
- 62: `def create_app(settings: Settings | None = None):`
- 77: `def configure_sqlite(connection, _):`
- 86: `async def lifespan(_):`
- 117: `async def browser_boundary(request: Request, call_next):`
- 135: `async def integrity_error(_, __):`
- 140: `def db_dependency():`
- 144: `def current_user(request: Request, db=Depends(db_dependency)):`
- 147: `def site_for(db, user, site_id):`
- 155: `def employee_for(db, user, employee_id):`
- 165: `def audit(db, user, action, target, detail=None):`
- 176: `def employee_json(employee, user):`
- 209: `def event_query(db, company_id, site_id):`
- 244: `def day_rows(db, user, site, day):`
- 302: `def payroll_preview(db, user, site, month):`
- 308: `def health():`
- 329: `def setup_status(db=Depends(db_dependency)):`
- 336: `def setup(body: SetupInput, request: Request, response: Response, db=Depends(db_dependency)):`
- 375: `def login(body: LoginInput, request: Request, response: Response, db=Depends(db_dependency)):`
- 394: `def logout(request: Request, response: Response, db=Depends(db_dependency)):`
- 403: `def me(user=Depends(current_user), db=Depends(db_dependency)):`
- 440: `def employees(site_id: str, user=Depends(current_user), db=Depends(db_dependency)):`
- 454: `def add_employee(body: EmployeeInput, user=Depends(current_user), db=Depends(db_dependency)):`
- 465: `def cameras(site_id: str, user=Depends(current_user), db=Depends(db_dependency)):`
- 492: `def add_camera(body: CameraInput, user=Depends(current_user), db=Depends(db_dependency)):`
- 503: `def save_policy(`
- 516: `def daily(site_id: str, day: date, user=Depends(current_user), db=Depends(db_dependency)):`
- 535: `def decide(body: DecisionInput, user=Depends(current_user), db=Depends(db_dependency)):`
- 604: `def events(site_id: str, day: date, user=Depends(current_user), db=Depends(db_dependency)):`
- 629: `def preview(body: PayrollInput, user=Depends(current_user), db=Depends(db_dependency)):`
- 634: `def create_run(body: PayrollInput, user=Depends(current_user), db=Depends(db_dependency)):`
- 654: `def runs(site_id: str, user=Depends(current_user), db=Depends(db_dependency)):`
- 675: `def export_csv(site_id: str, day: date, user=Depends(current_user), db=Depends(db_dependency)):`
- 693: `def safe(value):`
- 725: `def audits(user=Depends(current_user), db=Depends(db_dependency)):`
- 745: `def agents(site_id: str, user=Depends(current_user), db=Depends(db_dependency)):`
- 754: `def add_agent(body: AgentInput, user=Depends(current_user), db=Depends(db_dependency)):`
- 771: `def ingest(body: EventBatch, request: Request, db=Depends(db_dependency)):`

### src/workledger/models.py
- 23: `class UTCDateTime(TypeDecorator):`
- 29: `def process_bind_param(self, value, dialect):`
- 37: `def process_result_value(self, value, dialect):`
- 43: `def uid():`
- 47: `def now():`
- 51: `class Base(DeclarativeBase):`
- 55: `class Company(Base):`
- 62: `class Site(Base):`
- 78: `class User(Base):`
- 88: `class Session(Base):`
- 95: `class Employee(Base):`
- 115: `class Camera(Base):`
- 127: `class Agent(Base):`
- 137: `class SourceEvent(Base):`
- 158: `class Decision(Base):`
- 176: `class EventReview(Base):`
- 188: `class PayrollRun(Base):`
- 213: `class CalendarDay(Base):`
- 226: `class PayAdjustment(Base):`
- 239: `class Audit(Base):`
- 250: `class CameraDoorZone(Base):`
- 263: `class DoorZoneVersion(Base):`
- 272: `class DoorCrossing(Base):`
- 292: `class DoorFaceEvidence(Base):`

### migrations/versions/c26d1205face_permanent_door_face_evidence.py
- 12: `def upgrade():`
- 28: `def downgrade():`

### src/workledger/vision/door_journal.py
- 10: `class DoorJournal:`
- 11: `def __init__(self, store):`
- 17: `def path(self, identifier):`
- 20: `def put(self, event):`
- 36: `def _sync_directory(self):`
- 44: `def remove(self, identifier):`
- 49: `def load(self):`

### src/workledger/vision/door_service.py
- 32: `class DoorZoneService:`
- 33: `def __init__(self, factory, store=None):`
- 58: `def snapshot(row, camera_role="entry"):`
- 71: `def install(self, config):`
- 77: `def refresh(self):`
- 84: `def config(self, camera):`
- 88: `def status(self, camera):`
- 121: `def observe(self, camera, observations, at):`
- 190: `def persist(self, event):`
- 403: `def expire_pending(self):`
- 445: `def backfill_previews(self):`
- 478: `def start(self):`
- 498: `def shutdown(self):`
- 508: `def run(self):`

### src/workledger/vision/single_zone.py
- 9: `def observe_single(engine, camera, config, observations, at, polygons):`

### src/workledger/vision/door_crossing.py
- 20: `class DoorPolygon(Strict):`
- 26: `def valid(self):`
- 31: `class DoorZoneInput(Strict):`
- 49: `def legacy_mode(cls, data):`
- 56: `def valid(self):`
- 90: `class Passage:`
- 110: `class DoorCrossingEngine:`
- 111: `def __init__(self):`
- 119: `def note(self, camera, track, reason, **details):`
- 132: `def verification_reason(observation, at):`
- 154: `def segment_regions(start, end, polygons):`
- 159: `def cross(a, b):`
- 180: `def bridge(self, state, zone, point, at, polygons, observation):`
- 219: `def observe(self, camera, config, observations, at):`
- 478: `def verified(observation, at):`

### src/workledger/vision/door_routes.py
- 30: `def register_door_routes(app, local, current_user, db_dependency, camera_for, site_for, audit):`
- 31: `def output(row):`
- 42: `def get_zone(`
- 58: `def save_zone(`
- 134: `def status(`
- 153: `def crossings(`
- 279: `def door_events(`
- 299: `def crossing_face(`

### src/workledger/vision/commit_stream.py
- 13: `def revision(factory, company, site):`
- 33: `async def notifications(factory, company, site, disconnected, interval=0.5):`

### src/workledger/vision/routes.py
- 30: `class CameraSetup(Strict):`
- 51: `def valid_host(cls, value):`
- 55: `def path_required(self):`
- 61: `class CameraAction(Strict):`
- 65: `class ResolveUnknown(Strict):`
- 72: `def valid_assignment(self):`
- 80: `class Zone(Strict):`
- 94: `def polygon(cls, value):`
- 98: `def assigned(self):`
- 112: `class Zones(Strict):`
- 116: `def register(app, factory, current_user, site_for, employee_for, audit, settings):`
- 117: `def db_dependency():`
- 121: `def local(request: Request):`
- 133: `def camera_for(db, user, identifier):`
- 141: `def configure(runtime, identifier, config):`
- 162: `def status(runtime=Depends(local), user=Depends(current_user)):`
- 222: `def load_models(runtime=Depends(local), user=Depends(current_user)):`
- 232: `def list_cameras(`
- 282: `def onboard(`
- 314: `def update_camera(`
- 346: `def action(`
- 371: `def frame(`
- 464: `def archive_camera(`
- 479: `def enrollments(`
- 535: `def save_face(`
- 588: `def enrollment_image(`
- 610: `def remove_enrollment_sample(`
- 632: `def enroll(`
- 652: `def enroll_camera(`
- 673: `def remove_enrollment(`
- 694: `def presence(`
- 738: `def evidence(`
- 775: `def resolve(`
- 855: `def zones(`
- 865: `def save_zones(`
- 889: `def daily_profiles(`
- 914: `def reset_profile(`
- 928: `def identity_reviews(`
- 975: `def register_employee(`

### tests/test_architecture_repair.py
- 28: `def test_coreml_recognizer_returns_exact_cpu_reference_and_falls_back():`
- 34: `def run(self, *_args, **_kwargs):`
- 50: `def person(employee=None, body=True, **extra):`
- 63: `def test_fresh_face_lock_binds_to_unique_body_not_transient_face_id():`
- 74: `def test_ambiguous_bodies_cannot_receive_a_face_lock():`
- 87: `def test_reliable_body_recovery_clears_reverification_without_face_embedding():`
- 102: `def test_locked_body_gets_reid_seed_even_without_three_fresh_face_hits():`
- 110: `def output(self, _):`
- 113: `def __call__(self, _):`
- 131: `def test_face_disappears_without_stale_box_but_identity_memory_survives():`
- 146: `def test_restart_replays_durable_crossing_once_with_permanent_image(`
- 163: `def done():`
- 190: `def test_legacy_face_is_copied_to_business_db_without_erasing_local_history(door_client):`
- 207: `def test_historical_filter_and_commit_notification_use_saved_rows(door_client):`
- 211: `async def disconnected():`
- 214: `async def check():`
- 235: `def test_camera_sync_sets_utc_and_verifies_without_exposing_secrets(monkeypatch):`
- 239: `def soap(url, action, body, user, password):`
- 256: `def test_isapi_clock_fallback_preserves_camera_timezone(monkeypatch):`
- 265: `def request(config, method, body=None):`
- 279: `def test_camera_sync_failures_are_sanitized_and_do_not_change_server_time(monkeypatch):`
- 280: `def fail(*_):`

### tests/test_continuous_tracking.py
- 17: `def locked_analysis(source):`
- 23: `def test_slow_analysis_does_not_hide_visually_tracked_locked_face():`
- 40: `def test_lost_face_is_hidden_while_short_prediction_memory_remains():`
- 53: `def test_untextured_face_does_not_render_from_body_only_flow():`
- 72: `def test_unobserved_gap_does_not_claim_visual_continuity():`
- 82: `def test_hints_are_pinned_to_past_source_frame_not_future_geometry():`
- 92: `def test_continuous_visual_evidence_preserves_id_across_slow_detections_and_low_scores():`
- 114: `def test_stale_visual_hint_cannot_transfer_a_lock_to_replacement_person():`
- 126: `def test_visual_worker_updates_without_browser_requests_or_model_inference():`
- 153: `def test_duplicate_face_claim_does_not_erase_geometrically_locked_name():`
- 163: `def test_new_candidate_cannot_steal_visible_locked_employee():`
- 174: `def test_new_detection_corrects_stale_optical_flow_face_position():`

### tests/test_corrections.py
- 26: `def fresh(tmp_path):`
- 52: `def scope(client):`
- 56: `def employee(client, code="EMP-1"):`
- 74: `def test_blank_lists_and_profile_edit(fresh):`
- 104: `def test_combined_enrollment_validates_before_creating_employee(fresh, monkeypatch):`
- 153: `def test_daily_signatures_expire_on_local_midnight_and_survive_restart(tmp_path):`
- 181: `def test_polygon_assignments_shared_meetings_boundary_and_overlap():`
- 203: `def test_cross_camera_presence_union_keeps_unknown_and_tentative_separate():`
- 223: `def test_break_credit_is_capped_and_excluded_from_work_ratio():`
- 244: `def test_zone_allowed_time_uses_site_timezone_and_overnight_windows():`
- 257: `def test_optical_flow_moves_boxes_without_confirming_identity():`
- 273: `def manual(client, identifier, day, kind, hour):`
- 287: `def test_manual_corrections_approval_and_void_preserve_original(fresh):`
- 294: `def row():`
- 326: `def test_paid_holidays_payroll_adjustments_staleness_and_finalization(fresh):`
- 347: `def preview():`
- 403: `def test_holiday_work_requires_review_and_configurable_pay(fresh):`
- 439: `def test_interior_unknown_review_does_not_create_attendance(fresh):`
- 507: `def test_versioned_database_migration_and_unrecognized_schema_guard(tmp_path):`
- 541: `def test_hr_user_role_boundaries_and_session_revocation(fresh):`
- 610: `def test_camera_zones_api_validates_roles_assignments_and_persists(fresh):`
- 654: `def test_locked_identity_and_event_state_survive_unknown_then_one_conflicting_match():`
- 666: `def test_frame_unicode_labels_are_local_and_raw_capture_has_no_labels(fresh):`
- 696: `def test_archiving_generated_lists_preserves_history_and_releases_real_ids(tmp_path):`

### tests/test_door_history.py
- 19: `def make_event(cfg, person):`
- 25: `def test_all_statuses_page_without_omissions_or_duplicates(door_client):`
- 71: `def test_unknown_and_employee_crossings_keep_private_encrypted_face_previews(door_client):`
- 108: `def test_preview_produces_a_face_crop_for_unidentified_person():`
- 118: `def test_early_out_and_reentry_update_daily_attendance_immediately(door_client):`
- 142: `def test_unknown_traversal_uses_recent_face_even_when_destination_has_no_face(door_client):`
- 170: `def test_legacy_vault_image_failure_does_not_drop_business_image_or_attendance(`
- 176: `def fail(*args):`

### tests/test_single_zone.py
- 21: `def single(**extra):`
- 27: `def observe(x, at, **extra):`
- 33: `def test_single_polygon_default_and_legacy_directional_compatibility():`
- 44: `def test_arrival_logs_once_until_reliably_outside_and_cooldown_elapsed():`
- 62: `def test_unreliable_frames_do_not_rearm_an_inside_person():`
- 76: `def test_unknown_arrival_is_pending_then_face_lock_confirms_same_event():`
- 91: `def test_single_direction_rules(rule, role, expected):`
- 99: `def test_single_alternating_visits_commit_and_refresh_attendance_before_shift_end(door_client):`
- 122: `def committed():`
- 155: `def test_adaptive_anchor_stays_on_visible_torso_and_does_not_guess_hidden_feet():`
- 168: `def test_count_excludes_face_only_duplicates_and_stale_bodies_but_keeps_stationary():`
- 171: `def entity(box, face=None, detected=10, body=True):`
- 191: `def test_yolox_filters_weak_skinny_and_duplicate_boxes_without_motion_requirement():`
- 216: `def test_new_analysis_refreshes_body_presence_and_face_evidence_metadata():`

### tests/test_sticky_identity.py
- 14: `def observation(employee="one", box=None, body=None, **extra):`
- 28: `def step(tracker, people, at):`
- 33: `def lock(tracker, body=None):`
- 42: `def test_lock_survives_failed_match_quality_loss_and_face_absence():`
- 56: `def test_cached_or_duplicate_frames_do_not_create_votes():`
- 66: `def test_body_only_matches_never_lock():`
- 74: `def test_loss_recovery_preserves_id_and_event_state_but_requires_reverification():`
- 90: `def test_same_position_without_matching_appearance_does_not_restore_identity():`
- 98: `def test_recovery_expires_and_cannot_assign_one_identity_twice():`
- 116: `def test_live_body_identity_never_switches_even_after_strong_conflicting_votes():`
- 126: `def test_ambiguous_association_withholds_locked_identity():`
- 134: `def test_crossing_while_looking_away_uses_lock_without_counting_new_face_votes():`
- 146: `def test_occlusion_never_creates_a_crossing():`
- 157: `def test_locked_preview_stays_green_and_label_survives_missing_face():`
- 174: `def test_preview_does_not_double_count_reassigned_overlapping_id():`
- 184: `def test_global_assignment_matches_brute_force_optimum():`
- 203: `def test_first_valid_match_stays_locked_through_subsequent_failures():`
- 212: `def test_weak_conflicting_matches_never_switch_lock():`
- 221: `def test_fresh_face_can_restore_lost_identity_without_body_match():`
- 242: `def test_appearance_resolves_crowded_motion_assignment():`
- 259: `def test_candidate_evidence_for_other_employee_cannot_authorize_attendance():`

## Final business evidence schema

### door_face_evidence

| Column | Type | Required | Primary key |
|---|---|---|---|
| crossing_id | VARCHAR(36) | True | True |
| company_id | VARCHAR(36) | True | False |
| site_id | VARCHAR(36) | True | False |
| camera_id | VARCHAR(36) | True | False |
| captured_at | DATETIME | True | False |
| jpeg | BLOB | True | False |

## Sources for cross-platform claims

- https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html
- https://docs.openvino.ai/2026/about-openvino/release-notes-openvino/system-requirements.html

## Operator verification

1. Stop/restart the API using the existing start-api script; refresh the web app. Existing startup migration is idempotent. Do not launch duplicate API workers against the same physical camera.
2. Check startup provider reports and selftest output on each machine. Windows should report CPU. Mac must actually list and assign CoreML partitions; CPU fallback is an honest result, not proof of GPU execution.
3. Verify Cam64 zone direction deliberately. Entry-only emits IN only. Walk out of the configured zone and return; standing in place must not spam events. Test OUT with configured EXIT/alternating or correct three-zone traversal.
4. Check writer running, queued count returning0, durable_outbox/error, last_commit timing. Review newest history and All history/date filter. Confirm unknown crops appear when available.
5. Choose matching site and business date in Attendance. Confirm first IN remains earliest and each OUT immediately becomes newest Last Out, even before shift end; later reentry preserves trip history.
6. Test turn/occlusion/body recovery with two people crossing; lock must not switch to another employee. Face rectangle should vanish if face geometry is no longer current while body name can remain. Measure live latency; no live accuracy or sub100ms promise was validated here.
7. Back up business DB, local vault DB and vault.key together; encrypted snapshots cannot be decrypted with DB alone. Back up pending journal when preserving in-flight events.
