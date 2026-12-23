import logging
import threading
import time
from collections import Counter, deque
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np
from sqlalchemy import select

from workledger.domain import digest
from workledger.models import Camera, Employee, Site, SourceEvent

from .appearance import DailyGallery, clothing_colors, day_window
from .background import BackgroundIO
from .capture import Decoder
from .diagnostics import LiveDiagnostics, RecognitionTrace
from .door_service import DoorZoneService
from .downloads import missing
from .face_engine import MODEL_REVISION, model_identity
from .flow import Flow
from .gallery_index import GalleryIndex
from .inference import Inference
from .presentation import detection_overlay, next_revision
from .preview import PreviewTracker
from .raw_frames import RawFrameDistributor
from .store import LocalStore
from .stream_logging import SummaryGate, stream_event
from .tracking import Tracker, portal_ready
from .zones import during_window, membership

logger = logging.getLogger(__name__)

METRICS_WINDOW_SECONDS = 5
RECOGNITION_COUNTERS = (
    "no_face",
    "too_small",
    "too_blurry",
    "invalid_boundary",
    "poor_pose",
    "below_threshold",
    "ambiguous_match",
    "confirmation_reset",
)


class VisionRuntime:
    def __init__(self, settings, factory):
        self.settings, self.factory = settings, factory
        self.stream_log_queue = None
        self.stream_summary_gates = {}
        self.model_id = (
            model_identity(settings.model_dir)
            if (Path(settings.model_dir) / "adaface_ir50_ms1mv2.onnx").exists()
            else MODEL_REVISION
        )
        self.store = LocalStore(settings.local_data_dir, model_id=self.model_id)
        self.gallery_index = GalleryIndex(
            settings.local_data_dir, self.model_id, settings, factory=factory
        )
        self.doors = DoorZoneService(factory, self.store)
        self.io = BackgroundIO()
        self.gallery_errors = {}
        self.gallery_build_lock = threading.RLock()
        self.lock = threading.RLock()
        # Control actions serialize, but neither raw publishing nor HTTP takes this lock.
        self.camera_lifecycle_lock = threading.RLock()
        # Registry lock protects only short reference lookups, never joins/model work.
        self.raw_lock = threading.Lock()
        self.raw_sources = {}
        self.model_lock = threading.Lock()
        self.model = None
        self.model_state = "not_loaded"
        self.model_message = "Install the models to enable local inference"
        self.workers, self.states, self.frames, self.trackers = {}, {}, {}, {}
        self.overlays = {}
        self.preview_trackers = {}
        self.preview_frames = {}
        self.configs = {}
        self.diagnostics = LiveDiagnostics(max_cameras=settings.max_active_cameras)
        self.processed, self.last_inference = {}, {}
        self.refresh_times = {}
        self.recognition_counts = {}
        self.gallery = DailyGallery(self.store)
        self.flows = {}
        self.last_daily_purge = 0
        self.stop = threading.Event()
        self.boot = str(uuid4())
        self.sequence = 0
        self.templates_cache = {}
        self.last_observation = {}
        self.last_retention = 0
        self.thread = threading.Thread(target=self.loop, name="local-vision", daemon=True)
        self.door_thread = threading.Thread(
            target=self.preview_loop, name="preview-geometry", daemon=True
        )

    def start(self):
        self.io.start()
        self.doors.start()
        self.thread.start()
        self.door_thread.start()
        if not missing(self.settings.model_dir, self.settings.person_detection_enabled):
            threading.Thread(target=self.load_model, daemon=True).start()
        for identifier in self.store.camera_ids():
            config = self.store.camera(identifier)
            if config.get("enabled"):
                try:
                    self.connect(identifier)
                except ValueError:
                    pass

    def preview_loop(self):
        """Fast geometry worker, independent of model locks and browser polling."""
        while not self.stop.is_set():
            began = time.monotonic()
            with self.lock:
                previews = list(self.preview_trackers.items())
            for identifier, preview in previews:
                if self.stop.is_set():
                    break
                try:
                    doors = getattr(self, "doors", None)
                    # Same lock order as the frame route: preview then runtime.
                    lock_began = time.perf_counter()
                    with preview.lock:
                        lock_acquired = time.perf_counter()
                        with self.lock:
                            if self.preview_trackers.get(identifier) is not preview:
                                continue
                            frame = self.latest_frame(identifier)
                            overlay = self.overlays.get(identifier)
                            publisher = self.raw_source(identifier)
                            geometry_ticket = publisher.geometry_ticket() if publisher is not None else None
                        if not frame or time.time() - frame["at"] > 2:
                            continue
                        result = preview.render(frame, overlay)
                        door_observations = preview.door_observations(
                            frame["at"], getattr(self.settings, "confirmation_frames", 3)
                        )
                    lock_released = time.perf_counter()
                    publish_began = time.perf_counter()
                    doors = getattr(self, "doors", None)
                    if doors is not None:
                        doors.observe(identifier, door_observations, frame["at"])
                    with self.lock:
                        if self.preview_trackers.get(identifier) is preview:
                            if hasattr(self, "preview_frames"):
                                self.preview_frames[identifier] = (
                                    frame,
                                    overlay,
                                    result,
                                    door_observations,
                                )
                            self.states.setdefault(identifier, {}).update(
                                preview_performance={
                                    **getattr(preview, "performance", {}),
                                    "worker_lock_wait_ms": (lock_acquired-lock_began)*1000,
                                    "worker_lock_hold_ms": (lock_released-lock_acquired)*1000,
                                    "publication_ms": (time.perf_counter()-publish_began)*1000,
                                    "previous_packet_age_ms": (time.time()-self.states.get(identifier, {}).get("preview_published_at", time.time()))*1000,
                                },
                                preview_published_at=time.time(),
                                visual_tracking_at=frame["at"],
                                visual_tracking_ms=result["tracking_ms"],
                                visual_people=result["people"],
                                people=result["people"],
                                visual_tracking_error=False,
                            )
                    source = self.raw_source(identifier)
                    if source is not None:
                        door_config = doors.config(identifier) if doors is not None else None
                        geometry = {
                            **((overlay or {}).get("geometry", {})),
                            "door": door_config if door_config and door_config.get("active") else None,
                            "anchors": [
                                {"track_id": o["track_id"],
                                 "point": o[(door_config or {}).get("anchor", "foot")],
                                 "reliable": o["reliable"], "foot": o["foot"],
                                 "torso": o["torso"], "adaptive": o.get("adaptive", o["torso"])}
                                for o in door_observations
                            ],
                        }
                        # Serialization takes place outside the raw slot lock. No attendance
                        # decision is made here; doors.observe above remains authoritative.
                        source.publish_geometry(frame, overlay, result, geometry, ticket=geometry_ticket)
                    gate = self.stream_summary_gates.setdefault(
                        ("preview", identifier),
                        SummaryGate(getattr(self.settings, "stream_log_summary_seconds", 5.0)),
                    )
                    if gate.ready():
                        stream_event(
                            "preview", "worker_summary", camera_id=identifier,
                            frame_age_ms=max(0, time.time()-frame["at"])*1000,
                            duration_ms=result["tracking_ms"],
                            lock_wait_ms=(lock_acquired-lock_began)*1000,
                            lock_hold_ms=(lock_released-lock_acquired)*1000,
                            decode_ms=preview.performance.get("jpeg_decode_ms"),
                            resize_ms=preview.performance.get("resize_ms"),
                            catchup_ms=preview.performance.get("catchup_ms"),
                            catchup_frames=preview.performance.get("catchup_frames"),
                            people_count=result["people"],
                        )
                except Exception as error:
                    stream_event("preview", "worker_error", level="ERROR",
                                 camera_id=identifier, error_type=type(error).__name__)
                    with self.lock:
                        if not self.states.get(identifier, {}).get("visual_tracking_error"):
                            logger.warning(
                                "Preview/door geometry failed camera=%s error_type=%s",
                                identifier,
                                type(error).__name__,
                            )
                        self.states.setdefault(identifier, {}).update(visual_tracking_error=True)
            self.stop.wait(
                max(
                    0.005,
                    1
                    / max(
                        self.settings.visual_tracking_fps,
                        min(getattr(self.settings, "live_fps", 15), 20),
                    )
                    - (time.monotonic() - began),
                )
            )

    def load_model(self):
        with self.model_lock:
            if self.model is not None:
                return self.model
            self.model_state = "loading"
            try:
                self.model = Inference(self.settings)
                self.model_state, self.model_message = (
                    "ready",
                    "Models loaded; AdaFace uses FP32 CPU. See model providers for detector execution.",
                )
            except Exception:
                self.model_state, self.model_message = (
                    "error",
                    "Model loading failed. Run the model self-test; check downloaded files and CPU runtime.",
                )
                logger.warning("Local inference model loading failed; run model self-test")
                raise ValueError(self.model_message) from None
            return self.model

    def raw_source(self, identifier):
        """A short registry lookup; it never acquires runtime/preview/model locks."""
        # Older embedded/test runtimes may supply frames without a live decoder.
        if not hasattr(self, "raw_sources"):
            return None
        with self.raw_lock:
            return self.raw_sources.get(identifier)

    def raw_status(self, identifier):
        source = self.raw_source(identifier)
        if source is None:
            return {"raw_worker_alive": False, "raw_frame_age_ms": None}
        return source.status()

    def connect(self, identifier):
        # Includes reconnect's disconnect+create sequence: no duplicate Decoder race.
        with self.camera_lifecycle_lock:
            if self.stop.is_set():
                raise ValueError("Camera runtime is stopping")
            return self._connect(identifier)

    def _connect(self, identifier):
        config = self.store.camera(identifier)
        if not config or not config.get("path"):
            raise ValueError("Discover the camera stream or provide its RTSP path first")
        with self.factory() as db:
            camera = db.get(Camera, identifier)
            if not camera:
                raise ValueError("Camera metadata was removed")
            site = db.get(Site, camera.site_id)
            config.update(
                role=camera.role,
                target_fps=camera.target_fps,
                company_id=camera.company_id,
                site_id=camera.site_id,
                timezone=site.timezone,
                live_fps=self.settings.live_fps,
                decode_threads=self.settings.decode_threads,
            )
        self.disconnect(identifier, disable=False)
        with self.lock:
            if len(self.workers) >= self.settings.max_active_cameras:
                raise ValueError("Active camera limit reached; stop another camera first")
            self.workers[identifier] = Decoder(
                config, log_queue=self.stream_log_queue, camera_id=identifier,
                log_level=getattr(self.settings, "stream_log_level", "INFO"),
                summary_seconds=getattr(self.settings, "stream_log_summary_seconds", 5.0),
            )
            source = RawFrameDistributor(
                self.workers[identifier], identifier,
                getattr(self.settings, "stream_log_summary_seconds", 5.0),
            )
            with self.raw_lock:
                self.raw_sources[identifier] = source
            self.configs[identifier] = config
            self.trackers[identifier] = Tracker(
                confirmations=self.settings.confirmation_frames, settings=self.settings
            )
            self.flows[identifier] = Flow()
            self.preview_trackers[identifier] = PreviewTracker(
                min_hits=getattr(self.settings, "preview_min_hits", 1),
                tracking_width=self.settings.preview_tracking_width,
                detector_ttl=self.settings.preview_detector_ttl,
                visual_grace=self.settings.preview_visual_grace,
            )
            self.refresh_times[identifier] = deque()
            self.recognition_counts[identifier] = Counter(
                {name: 0 for name in RECOGNITION_COUNTERS}
            )
            self.states[identifier] = {"state": "connecting", "message": "Opening RTSP over TCP"}
            config["enabled"] = True
            self.store.put_camera(identifier, config)
            worker = self.workers[identifier]
        # Only the distributor drains Decoder.poll(). Model/geometry workers read snapshots.
        source.start()
        if getattr(self.settings, "camera_time_sync", True) and self.settings.mode != "test":
            threading.Thread(
                target=self._sync_camera_clock,
                args=(identifier, dict(config), worker),
                name="camera-clock",
                daemon=True,
            ).start()

    def _sync_camera_clock(self, identifier, config, worker):
        from .camera_clock import sync_clock

        with self.lock:
            self.states.setdefault(identifier, {})["camera_clock_sync"] = {"status": "syncing"}
        try:
            result = sync_clock(config)
        except Exception as error:
            result = {"status": "failed", "error_type": type(error).__name__}
        with self.lock:
            if self.workers.get(identifier) is worker:
                self.states.setdefault(identifier, {})["camera_clock_sync"] = result
        logger.info(
            "Camera clock camera=%s status=%s method=%s",
            identifier,
            result["status"],
            result.get("method", "none"),
        )

    def disconnect(self, identifier, disable=True):
        with self.camera_lifecycle_lock:
            return self._disconnect(identifier, disable)

    def _disconnect(self, identifier, disable=True):
        # Remove first so HTTP cannot acquire a stopped camera's publisher.
        with self.raw_lock:
            source = self.raw_sources.pop(identifier, None)
        if source is not None:
            source.close()  # Stop the queue consumer BEFORE Decoder closes the queue.
        if getattr(self, "diagnostics", None) is not None:
            self.diagnostics.reset(identifier)
        with self.lock:
            decoder = self.workers.pop(identifier, None)
            shutdown_ms = None
            if decoder:
                shutdown_began = time.perf_counter()
                decoder.close()
                shutdown_ms = (time.perf_counter()-shutdown_began)*1000
            self.states[identifier] = {"state": "stopped"}
            self.frames.pop(identifier, None)
            self.overlays.pop(identifier, None)
            self.preview_trackers.pop(identifier, None)
            self.preview_frames.pop(identifier, None)
            self.configs.pop(identifier, None)
            self.trackers.pop(identifier, None)
            self.flows.pop(identifier, None)
            self.processed.pop(identifier, None)
            self.last_inference.pop(identifier, None)
            self.refresh_times.pop(identifier, None)
            self.recognition_counts.pop(identifier, None)
            if disable:
                config = self.store.camera(identifier)
                if config:
                    config["enabled"] = False
                    self.store.put_camera(identifier, config)

        stream_event("runtime", "camera_disconnected",
                     camera_id=identifier, duration_ms=shutdown_ms)
        self.stream_summary_gates.pop(("preview", identifier), None)

    def shutdown(self):
        # Serialize this transition with connect(): shutdown must not miss a
        # decoder/distributor created concurrently with its final worker snapshot.
        with self.camera_lifecycle_lock:
            self.stop.set()
        if getattr(self, "diagnostics", None) is not None:
            self.diagnostics.close()
        if self.thread.ident is not None:
            self.thread.join(timeout=5)
        if self.door_thread.ident is not None:
            self.door_thread.join(timeout=4)
        self.doors.shutdown()
        self.io.shutdown()
        for identifier in list(self.workers):
            self.disconnect(identifier, disable=False)

    def latest_frame(self, identifier):
        """Adapt the latest immutable raw snapshot to existing recognition consumers.

        Keeping this adapter preserves original tracking/attendance inputs. It never
        consumes the decoder queue; raw publication proceeds while this lock is busy.
        """
        source = self.raw_source(identifier)
        captured, message = source.read() if source is not None else (None, None)
        with self.lock:
            if message:
                state = self.states.setdefault(identifier, {})
                state.update(
                    state=message["state"],
                    message=message.get("message", "Stream receiving"),
                )
                if captured is not None:
                    state.update(
                        last_frame=captured.captured_at,
                        decoded_fps=message.get("decoded_fps", 0),
                        source_width=message.get("source_width"),
                        source_height=message.get("source_height"),
                        source_fps=message.get("source_fps"),
                        capture_metrics=message.get("capture_metrics"),
                    )
                    self.frames[identifier] = captured.as_frame()
            return self.frames.get(identifier)

    def state(self, identifier):
        source = self.raw_source(identifier)
        _, capture_state = source.read() if source is not None else (None, {})
        distribution = source.status() if source is not None else {}
        with self.lock:
            result = dict(
                self.states.get(
                    identifier,
                    {"state": "not_configured" if not self.store.camera(identifier) else "stopped"},
                )
            )
            # Capture health must not look stale merely because recognition or
            # geometry has not called latest_frame recently.
            result.update(capture_state)
            result["raw_distribution"] = distribution
            if result.get("state") == "online" and time.time() - result.get("last_frame", 0) > 8:
                result["state"] = "stale"
            refreshes = self.refresh_times.get(identifier)
            if refreshes is not None:
                cutoff = time.monotonic() - METRICS_WINDOW_SECONDS
                while refreshes and refreshes[0] <= cutoff:
                    refreshes.popleft()
                result["full_refresh_fps"] = round(len(refreshes) / METRICS_WINDOW_SECONDS, 1)
                result["recognition_counts"] = dict(self.recognition_counts[identifier])
            if result["state"] != "online":
                result["decoded_fps"] = 0
                result["full_refresh_fps"] = 0
                result.pop("frame_age_ms", None)
            result.update(self.io.status())
            return result

    def templates(self, company, site):
        with self.gallery_build_lock:
            return self._templates(company, site)

    def _templates(self, company, site):
        cached = self.templates_cache.get((company, site))
        if cached is None or time.monotonic() - cached[0] > 5:
            with self.factory() as db:
                active = {
                    employee.id: employee.nickname or employee.name
                    for employee in db.scalars(
                        select(Employee).where(
                            Employee.company_id == company,
                            Employee.site_id == site,
                            Employee.active.is_(True),
                            Employee.sample.is_(False),
                        )
                    ).all()
                }
            cached = (
                time.monotonic(),
                [
                    {**t, "name": active[t["employee_id"]]}
                    for t in self.store.templates(company)
                    if t["employee_id"] in active
                ],
            )
            self.gallery_index.update(company, site, cached[1])
            self.templates_cache[(company, site)] = cached
        return cached[1]

    def gallery_snapshot(self, company, site):
        with self.gallery_build_lock:
            templates = self._templates(company, site)
            return templates, self.gallery_index.snapshot(company, site)

    def refresh_gallery(self, company, site, invalidate_employees=()):
        with self.gallery_build_lock:
            self.templates_cache.pop((company, site), None)
            try:
                self._templates(company, site)
                entry = self.gallery_index.snapshot(company, site)
                self.gallery_errors.pop((company, site), None)
            except Exception as error:
                # Fail closed after a persisted biometric mutation. Never serve
                # an obsolete matcher that can still recognize deleted samples.
                self.templates_cache.pop((company, site), None)
                self.gallery_index.invalidate(company, site)
                self.gallery_errors[(company, site)] = type(error).__name__
                logger.error(
                    "Gallery publication failed company=%s site=%s error_type=%s",
                    company,
                    site,
                    type(error).__name__,
                )
                if invalidate_employees:
                    self.invalidate_identities(company, site, set(invalidate_employees))
                return {
                    "status": "pending_rebuild",
                    "error": "Gallery export failed; retry rebuild.",
                }
            if invalidate_employees:
                self.invalidate_identities(company, site, set(invalidate_employees))
            return {key: entry[key] for key in ("version", "model_id", "samples", "embeddings")}

    def invalidate_identities(self, company, site, employees):
        # Explicit administrator correction/deletion is the sole exception to
        # sticky locks. Additions do not reset any camera or live track.
        from contextlib import nullcontext

        with self.model.lock if self.model is not None else nullcontext():
            with self.lock:
                cameras = [
                    (key, self.trackers.get(key), self.preview_trackers.get(key))
                    for key, cfg in self.configs.items()
                    if cfg["company_id"] == company and cfg["site_id"] == site
                ]
            for camera, tracker, preview in cameras:
                if tracker is None:
                    continue
                ids = {
                    key for key, t in tracker.tracks.items() if t.locked_employee_id in employees
                }
                tracker.tracks = {key: t for key, t in tracker.tracks.items() if key not in ids}
                tracker.recovery.entries = {
                    key: t
                    for key, t in tracker.recovery.entries.items()
                    if t.locked_employee_id not in employees
                }
                if preview is not None:
                    with preview.lock:
                        preview.entities = {
                            key: e for key, e in preview.entities.items() if key not in ids
                        }
                        preview.face_memory = {
                            key: e for key, e in preview.face_memory.items() if key not in ids
                        }
                        preview.result_key = None
                with self.lock:
                    overlay = self.overlays.get(camera)
                    if overlay:
                        self.overlays[camera] = {
                            **overlay,
                            "persons": [
                                p for p in overlay.get("persons", []) if p["id"] not in ids
                            ],
                            "labels": [
                                p for p in overlay.get("labels", []) if p.get("track_id") not in ids
                            ],
                            "revision": next_revision(),
                        }
                    self.preview_frames.pop(camera, None)
                source = self.raw_source(camera)
                if source is not None:
                    source.invalidate_geometry()  # Respect explicit admin identity corrections.

    def queue_event(self, identifier, config, track, captured, jpeg=None, force_unknown=False):
        # Freeze only data consumed by write_event, never the mutable live track.
        body = track.latest.get("body")
        snapshot = SimpleNamespace(
            employee_id=track.employee_id,
            score=track.score,
            latest={
                "body": body.copy() if body is not None else None,
                "clothing": dict(track.latest.get("clothing", {})),
            },
        )
        return self.io.submit(
            self.write_event,
            identifier,
            dict(config),
            snapshot,
            captured,
            jpeg,
            force_unknown,
            str(uuid4()),
        )

    def seed_appearance(self, site, employee_id, identifier, vector, captured, timezone, clothing):
        with self.factory() as db:
            employee = db.get(Employee, employee_id)
            if employee is None:
                return
            details = {
                "name": employee.name,
                "code": employee.code,
                "nickname": employee.nickname,
                "clothing": clothing,
                "source": "face",
            }
        self.gallery.add(site, employee_id, identifier, vector, captured, timezone, details)

    def write_event(
        self, identifier, config, track, captured, jpeg=None, force_unknown=False, event_id=None
    ):
        employee = None if force_unknown else track.employee_id
        event_id = event_id or str(uuid4())
        with self.factory() as db:
            if db.get(SourceEvent, event_id) is not None:
                return True
            if employee:
                active = db.scalar(
                    select(Employee.id).where(
                        Employee.id == employee,
                        Employee.company_id == config["company_id"],
                        Employee.site_id == config["site_id"],
                        Employee.active.is_(True),
                    )
                )
                if not active:
                    return False
                latest = db.scalar(
                    select(SourceEvent)
                    .where(
                        SourceEvent.company_id == config["company_id"],
                        SourceEvent.site_id == config["site_id"],
                        SourceEvent.employee_id == employee,
                        SourceEvent.identity_status == "confirmed",
                    )
                    .order_by(SourceEvent.occurred_at.desc())
                    .limit(1)
                )
                if (
                    latest
                    and latest.kind == config["role"]
                    and captured - latest.occurred_at.timestamp() < 3600
                ):
                    return False
            self.sequence += 1
            payload = {
                "id": event_id,
                "employee": employee,
                "camera": identifier,
                "at": captured,
                "score": track.score,
            }
            db.add(
                SourceEvent(
                    id=event_id,
                    company_id=config["company_id"],
                    site_id=config["site_id"],
                    agent_id=None,
                    camera_id=identifier,
                    employee_id=employee,
                    kind=config["role"],
                    identity_status="confirmed" if employee else "unknown",
                    occurred_at=datetime.fromtimestamp(captured, UTC),
                    boot_id=self.boot,
                    sequence=self.sequence,
                    fingerprint=digest(payload),
                    simulated=False,
                )
            )
            db.commit()
        if jpeg:
            try:
                self.store.put_evidence(event_id, config["company_id"], identifier, captured, jpeg)
            except Exception:
                logger.warning("Attendance saved; local event evidence could not be stored")
        body = track.latest.get("body")
        if body is not None:
            _, expires = day_window(captured, config.get("timezone", "Asia/Dhaka"))
            self.store.put_context(
                event_id,
                expires,
                {
                    "body": body.tolist(),
                    "at": captured,
                    "clothing": track.latest.get("clothing", {}),
                },
            )
        return True

    def purge_retention(self):
        with self.factory() as db:
            for site in db.scalars(select(Site)).all():
                camera_ids = db.scalars(
                    select(Camera.id).where(
                        Camera.site_id == site.id, Camera.company_id == site.company_id
                    )
                ).all()
                before = time.time() - site.retention_days * 86400
                self.store.purge_evidence(camera_ids, before)
                self.store.purge_observations(camera_ids, before)

    def loop(self):
        while not self.stop.wait(0.015):
            if time.time() - self.last_daily_purge > 1:
                current = time.time()
                self.io.submit(self.store.purge_daily, current)
                # Also remove expired identities from live boxes at midnight.
                for camera_id, config in list(self.configs.items()):
                    day, _ = day_window(current, config.get("timezone", "Asia/Dhaka"))
                    if config.get("identity_day") not in {None, day}:
                        self.trackers[camera_id] = Tracker(
                            confirmations=self.settings.confirmation_frames, settings=self.settings
                        )
                        self.flows[camera_id] = Flow()
                        self.overlays.pop(camera_id, None)
                        self.preview_trackers[camera_id] = PreviewTracker(
                            min_hits=getattr(self.settings, "preview_min_hits", 1),
                            tracking_width=self.settings.preview_tracking_width,
                            detector_ttl=self.settings.preview_detector_ttl,
                            visual_grace=self.settings.preview_visual_grace,
                        )
                    config["identity_day"] = day
                self.last_daily_purge = current
            if time.time() - self.last_retention > 3600:
                if self.io.submit(self.purge_retention):
                    self.last_retention = time.time()
            with self.lock:
                identifiers = sorted(
                    self.workers,
                    key=lambda identifier: (
                        0 if self.configs[identifier]["role"] in {"entry", "exit"} else 1,
                        self.last_inference.get(identifier, 0),
                    ),
                )
            for identifier in identifiers:
                if self.stop.is_set():
                    break
                try:
                    with self.lock:
                        decoder = self.workers.get(identifier)
                        if decoder is None:
                            continue
                        frame = self.latest_frame(identifier)
                        config = self.configs.get(identifier)
                        active_tracker = self.trackers.get(identifier)
                    if not decoder.process.is_alive():
                        self.states[identifier] = {
                            "state": "error",
                            "message": "Decoder stopped. Reconnect this camera.",
                        }
                    if (
                        not frame
                        or not config
                        or self.model is None
                        or time.time() - frame["at"] > 3
                    ):
                        continue
                    if frame["at"] == self.processed.get(identifier):
                        continue
                    full_refresh = time.monotonic() - self.last_inference.get(
                        identifier, 0
                    ) >= 1 / min(
                        config["target_fps"],
                        self.settings.portal_inference_fps
                        if config["role"] in {"entry", "exit"}
                        else self.settings.inference_fps,
                    )
                    if full_refresh:
                        # Schedule from the start, so model execution does not
                        # add another delay to every confirmation observation.
                        self.last_inference[identifier] = time.monotonic()
                    self.processed[identifier] = frame["at"]
                    began = time.perf_counter()
                    image = cv2.imdecode(
                        np.frombuffer(frame.get("native_jpeg", frame["jpeg"]), np.uint8),
                        cv2.IMREAD_COLOR,
                    )
                    frame_counts = Counter()
                    templates, gallery_entry = self.gallery_snapshot(
                        config["company_id"], config["site_id"]
                    )
                    names = {
                        sample["employee_id"]: sample.get("name", "Unknown") for sample in templates
                    }
                    camera_zones = self.store.zones(identifier)

                    def publish_progress(detected_people, stage):
                        snapshot = detection_overlay(
                            {
                                **frame,
                                "jpeg": frame.get("native_jpeg", frame["jpeg"]),
                                "shape": image.shape,
                            },
                            detected_people,
                            active_tracker,
                            names,
                            stage,
                        )
                        with self.lock:
                            if (
                                self.gallery_index.entries.get(
                                    (config["company_id"], config["site_id"])
                                )
                                is not gallery_entry
                                or self.trackers.get(identifier) is not active_tracker
                                or self.workers.get(identifier) is not decoder
                            ):
                                return
                            snapshot["geometry"] = self.overlays.get(identifier, {}).get(
                                "geometry", {}
                            )
                            self.overlays[identifier] = snapshot

                    door_config = self.doors.config(identifier)
                    door_active = bool(door_config and door_config.get("active"))
                    diagnostic_trace = None
                    hub = getattr(self, "diagnostics", None)
                    if full_refresh and hub is not None and hub.active(identifier):
                        diagnostic_trace = RecognitionTrace(
                            identifier,
                            frame["at"],
                            gallery_entry["version"],
                            gallery_entry["model_id"],
                            names,
                        )
                    people = (
                        self.model.analyze(
                            image,
                            templates,
                            frame_counts,
                            tracker=active_tracker,
                            on_progress=publish_progress,
                            at=frame["at"],
                            role="entry" if door_active else config["role"],
                            matcher=gallery_entry["matcher"],
                            **({"diagnostics": diagnostic_trace} if diagnostic_trace else {}),
                        )
                        if full_refresh
                        else []
                    )
                    refreshed_at = time.monotonic()
                    for person in people:
                        if (
                            not person.get("employee_id")
                            and not person.get("identity_conflict")
                            and person.get("body") is not None
                            and person.get("face_vector") is None
                        ):
                            employee, score = self.gallery.match(
                                config["site_id"],
                                person["body"],
                                frame["at"],
                                self.settings.reid_threshold,
                                self.settings.reid_margin,
                            )
                            if employee:
                                person.update(
                                    employee_id=employee, score=score, method="body_tentative"
                                )
                    claimed = {}
                    for person in people:
                        if person.get("employee_id"):
                            claimed.setdefault(person["employee_id"], []).append(person)
                    for matches in claimed.values():
                        if len(matches) > 1:
                            face_matches = [
                                person for person in matches if person.get("method") == "face"
                            ]
                            for person in matches:
                                if len(face_matches) != 1 or person is not face_matches[0]:
                                    person.update(
                                        employee_id=None, method="unknown", identity_conflict=True
                                    )
                    with self.lock:
                        tracker = self.trackers.get(identifier)
                        if (
                            tracker is None
                            or tracker is not active_tracker
                            or self.workers.get(identifier) is not decoder
                        ):
                            continue
                        if (
                            self.gallery_index.entries.get(
                                (config["company_id"], config["site_id"])
                            )
                            is not gallery_entry
                        ):
                            continue
                        if full_refresh:
                            previous_face_hits = {
                                track.id: track.hits
                                for track in tracker.tracks.values()
                                if track.method == "face"
                                and track.hits > 0
                                and frame["at"] - track.seen < self.settings.track_lost_seconds
                            }
                            tracks = tracker.update(people, frame["at"])
                            frame_counts["confirmation_reset"] += sum(
                                track.id in previous_face_hits
                                and (
                                    track.method != "face"
                                    or track.hits <= previous_face_hits[track.id]
                                )
                                for track in tracks
                            )
                            refreshes = self.refresh_times[identifier]
                            refreshes.append(refreshed_at)
                            cutoff = refreshed_at - METRICS_WINDOW_SECONDS
                            while refreshes and refreshes[0] <= cutoff:
                                refreshes.popleft()
                            self.recognition_counts[identifier].update(frame_counts)
                            self.flows[identifier].prime(image, tracks, frame["at"])
                        else:
                            tracks = self.flows[identifier].update(image, tracker, frame["at"])
                    for track in tracks:
                        if (
                            full_refresh
                            and track.employee_id
                            and track.method == "face"
                            and track.hits >= self.settings.confirmation_frames
                        ):
                            if track.latest.get("body") is not None and track.latest.get(
                                "body_fresh", True
                            ):
                                track.latest["clothing"] = clothing_colors(image, track.box)
                                self.io.submit(
                                    self.seed_appearance,
                                    config["site_id"],
                                    track.employee_id,
                                    identifier,
                                    track.latest["body"].copy(),
                                    frame["at"],
                                    config.get("timezone", "Asia/Dhaka"),
                                    dict(track.latest["clothing"]),
                                )
                        # Attendance never accepts a body-only similarity.
                        if full_refresh and config["role"] in {"entry", "exit"} and not door_active:
                            ready = portal_ready(
                                track,
                                config,
                                image.shape,
                                frame["at"],
                                self.settings.confirmation_frames,
                            )
                            if (
                                ready
                                and track.is_locked
                                and (
                                    track.crossing_at > track.crossing_emitted_at
                                    if config.get("trigger", "presence") == "line"
                                    else not track.emitted
                                )
                            ):
                                if self.queue_event(
                                    identifier, config, track, frame["at"], frame["jpeg"]
                                ):
                                    track.emitted = True
                                    track.crossing_emitted_at = track.crossing_at
                        if (
                            full_refresh
                            and not door_active
                            and (
                                (
                                    not track.employee_id
                                    or config["role"] in {"entry", "exit"}
                                    and not track.is_locked
                                )
                                and track.observations >= 8
                                and not track.unknown_emitted
                                and (
                                    config["role"] == "interior"
                                    and track.latest.get("face_vector") is not None
                                    or config["role"] != "interior"
                                    and (
                                        config.get("trigger", "presence") == "presence"
                                        or track.crossing_at
                                    )
                                )
                            )
                        ):
                            track.latest["clothing"] = clothing_colors(image, track.box)
                            if self.queue_event(
                                identifier,
                                config,
                                track,
                                frame["at"],
                                frame["jpeg"],
                                force_unknown=True,
                            ):
                                track.unknown_emitted = True
                        if (
                            config["role"] == "interior"
                            and full_refresh
                            and track.employee_id
                            and track.is_locked
                            and track.hits >= self.settings.confirmation_frames
                            and track.association_reliable
                            and not track.needs_reverification
                        ):
                            key = (identifier, track.employee_id)
                            if frame["at"] - self.last_observation.get(key, 0) >= 1:
                                zone = membership(
                                    track.box,
                                    image.shape,
                                    camera_zones,
                                    track.employee_id,
                                )
                                accepted = self.io.submit(
                                    self.store.observe,
                                    track.employee_id,
                                    identifier,
                                    frame["at"],
                                    zone["name"],
                                    "face" if track.method == "face" else "tracking",
                                    track.score,
                                    zone["counts_as_work"]
                                    and during_window(
                                        zone, frame["at"], config.get("timezone", "Asia/Dhaka")
                                    ),
                                    zone["kind"]
                                    if during_window(
                                        zone, frame["at"], config.get("timezone", "Asia/Dhaka")
                                    )
                                    else "outside_allowed_time",
                                )
                                if accepted:
                                    self.last_observation[key] = frame["at"]
                        face_box = track.latest.get("face_box")
                        if face_box is None:
                            continue
                        display_identity = (
                            track.display_employee_id
                            if track.association_reliable and frame["at"] <= track.display_until
                            else None
                        )
                        name = next(
                            (
                                s.get("name", s["employee_id"][:8])
                                for s in templates
                                if s["employee_id"] == display_identity
                            ),
                            "Unknown",
                        )
                        reason = track.latest.get("face_preview_reason")
                        if reason and display_identity is None:
                            name = "Unknown"
                        elif not full_refresh and name != "Unknown":
                            name += " (tracking)"
                        # The browser draws Unicode labels at readable CSS size.
                        track.latest["display_name"] = name
                        if track.is_locked:
                            track.locked_employee_name = name
                    if not full_refresh:
                        self.states[identifier]["tracking_ms"] = round(
                            (time.perf_counter() - began) * 1000, 1
                        )
                        continue
                    employee_names = names
                    with self.lock:
                        if (
                            identifier not in self.workers
                            or self.trackers.get(identifier) is not active_tracker
                        ):
                            continue
                        h, w = image.shape[:2]
                        labels = [
                            {
                                "track_id": t.id,
                                "attendance_proof": {
                                    "face_lock_employee_id": t.locked_employee_id
                                    if t.is_locked
                                    else None,
                                    "face_verified_at": t.verified_at,
                                    "attendance_verified_at": t.attendance_verified_at,
                                    "attendance_employee_id": t.attendance_employee_id,
                                    "hits": t.hits,
                                    "needs_reverification": t.needs_reverification,
                                    "association_reliable": t.association_reliable,
                                },
                                "transition_reason": t.transition_reason,
                                "name": t.latest.get("display_name", "Unknown")[:32],
                                "x": max(0, min(0.95, t.latest["face_box"][0] / w)),
                                "y": max(0, min(0.95, t.latest["face_box"][1] / h)),
                                "source_width": w,
                                "source_height": h,
                                "width": max(
                                    0, (t.latest["face_box"][2] - t.latest["face_box"][0]) / w
                                ),
                                "height": max(
                                    0, (t.latest["face_box"][3] - t.latest["face_box"][1]) / h
                                ),
                                "confirmed": t.is_locked and t.association_reliable,
                                "locked": t.is_locked and t.association_reliable,
                                "employee_id": t.locked_employee_id
                                if t.association_reliable
                                else None,
                                "identity_status": t.identity_state,
                                "latest_match_score": round(t.last_face_score, 3),
                                "last_verified_age_ms": round(
                                    max(0, frame["at"] - t.verified_at) * 1000
                                )
                                if t.is_locked
                                else None,
                                "identity_expires_at": 0 if t.is_locked else t.display_until,
                                "method": t.method,
                                "identity_state": (
                                    "tracking"
                                    if t.display_employee_id
                                    and frame["at"] <= t.display_until
                                    and not (
                                        t.method == "face"
                                        and t.hits >= self.settings.confirmation_frames
                                    )
                                    else "current"
                                ),
                                "quality_reason": t.latest.get("face_preview_reason"),
                                "score": round(
                                    t.display_score
                                    if t.display_employee_id and frame["at"] <= t.display_until
                                    else t.score,
                                    3,
                                ),
                                "detection_score": round(t.latest.get("detection_score", 0), 3),
                            }
                            for t in [track for track in tracks if track.latest.get("face_box")][
                                :30
                            ]
                        ]
                        self.overlays[identifier] = {
                            "source_jpeg": frame.get("native_jpeg", frame["jpeg"]),
                            "at": frame["at"],
                            "revision": next_revision(),
                            "stage": "complete",
                            "suppressed_faces": getattr(active_tracker, "suppressed_faces", []),
                            "background_hotspots": active_tracker.face_proposal_guard.regions(
                                frame["at"]
                            )
                            if hasattr(active_tracker, "face_proposal_guard")
                            else [],
                            "labels": labels,
                            "persons": [
                                {
                                    "id": track.id,
                                    "face_landmarks": np.asarray(track.latest["face_kps"]).tolist()
                                    if track.latest.get("face_kps") is not None
                                    else None,
                                    "person_detected": track.latest.get("person_detected", False),
                                    "box": list(track.box),
                                    "face_box": track.latest.get(
                                        "preview_face_box", track.latest.get("face_box")
                                    ),
                                    "label": next(
                                        (
                                            label
                                            for label in labels
                                            if label["track_id"] == track.id
                                        ),
                                        {
                                            "track_id": track.id,
                                            "attendance_proof": {
                                                "face_lock_employee_id": track.locked_employee_id
                                                if track.is_locked
                                                else None,
                                                "face_verified_at": track.verified_at,
                                                "attendance_verified_at": track.attendance_verified_at,
                                                "attendance_employee_id": track.attendance_employee_id,
                                                "hits": track.hits,
                                                "needs_reverification": track.needs_reverification,
                                                "association_reliable": track.association_reliable,
                                            },
                                            "transition_reason": track.transition_reason,
                                            "name": employee_names.get(
                                                track.display_employee_id, "Unknown"
                                            )
                                            if track.association_reliable
                                            and frame["at"] <= track.display_until
                                            else "Unknown",
                                            "identity_state": "tracking",
                                            "identity_expires_at": 0
                                            if track.is_locked
                                            else track.display_until,
                                            "confirmed": track.is_locked
                                            and track.association_reliable,
                                            "locked": track.is_locked
                                            and track.association_reliable,
                                            "identity_status": track.identity_state,
                                            "employee_id": track.locked_employee_id
                                            if track.association_reliable
                                            else None,
                                            "score": track.display_score,
                                            "method": track.method,
                                        },
                                    ),
                                }
                                for track in tracks
                            ],
                            "geometry": {
                                "zones": [
                                    {"name": zone["name"], "points": zone["points"]}
                                    for zone in camera_zones
                                ],
                                "line": {
                                    "axis": config.get("line_axis", "vertical"),
                                    "position": config.get("line_position", 0.5),
                                }
                                if config.get("trigger") == "line"
                                else None,
                            },
                        }
                        elapsed_ms = round((time.perf_counter() - began) * 1000, 1)
                        self.states[identifier].update(
                            inference_error=False,
                            **(
                                {
                                    "inference_ms": elapsed_ms,
                                    "model_stages_ms": self.model.timings,
                                    "detected_people": self.states[identifier].get(
                                        "visual_people", 0
                                    ),
                                    "people_count_at": frame["at"],
                                }
                                if full_refresh
                                else {"tracking_ms": elapsed_ms}
                            ),
                            processing_mode="model" if full_refresh else "tracking",
                            frame_age_ms=round((time.time() - frame["at"]) * 1000, 1),
                            recognized=sum(t.is_locked and t.association_reliable for t in tracks),
                            last_inference=frame["at"],
                        )
                    if diagnostic_trace is not None:
                        try:
                            hub.publish(diagnostic_trace.finish(people, active_tracker, elapsed_ms))
                        except Exception:
                            logger.debug("Diagnostic observation discarded camera=%s", identifier)
                    # Reconsider due portal cameras after every inference, with
                    # oldest-first fairness among workplace cameras.
                    if full_refresh:
                        break
                except Exception as error:
                    import traceback

                    frames = traceback.extract_tb(error.__traceback__)
                    last = frames[-1] if frames else None
                    location = (
                        f"{Path(last.filename).name}:{last.name}:{last.lineno}"
                        if last
                        else "unknown"
                    )
                    signature = (type(error).__name__, location)
                    with self.lock:
                        state = self.states.setdefault(identifier, {})
                        previous = (
                            state.get("inference_error_type"),
                            state.get("inference_error_location"),
                        )
                        state.update(
                            message=f"Face inference failed ({signature[0]} at {location}); inspect API log",
                            inference_error=True,
                            inference_error_type=signature[0],
                            inference_error_location=location,
                        )
                    if signature != previous:
                        # Log the failing operation, without decoder URLs, secrets or locals.
                        logger.error(
                            "Inference failed camera=%s error_type=%s location=%s",
                            identifier,
                            signature[0],
                            location,
                        )
                    self.stop.wait(0.1)
