"""Immutable hot configs and asynchronous, idempotent crossing persistence."""

import copy
import logging
import threading
import time
from datetime import UTC, datetime, timedelta
from datetime import time as day_time
from uuid import uuid4
from zoneinfo import ZoneInfo

from sqlalchemy import and_, or_, select

from workledger.domain import business_date, digest
from workledger.models import (
    Camera,
    CameraDoorZone,
    DoorCrossing,
    DoorFaceEvidence,
    Employee,
    EventReview,
    Site,
    SourceEvent,
)

from .door_crossing import DoorCrossingEngine
from .door_journal import DoorJournal

logger = logging.getLogger("uvicorn.error.workledger.door.storage")


class DoorZoneService:
    def __init__(self, factory, store=None):
        self.factory = factory
        self.store = store
        self.journal = DoorJournal(store) if store is not None else None
        self.journal_error = None
        self.backfill_cursor = ""
        self.wake = threading.Event()
        self.face_previews = {}
        self.lock = threading.RLock()
        self.configs = {}
        self.applied = {}
        self.engine = DoorCrossingEngine()
        self.outbox = {}
        self.error = None
        self.retry_counts = {}
        self.last_failed_event = None
        self.heartbeat = None
        self.last_commit_at = None
        self.last_commit_ms = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name="door-event-writer", daemon=True)
        self.boot = str(uuid4())
        self.sequence = 0

    @staticmethod
    def snapshot(row, camera_role="entry"):
        return {
            **copy.deepcopy(row.config),
            "id": row.id,
            "camera_id": row.camera_id,
            "camera_role": camera_role,
            "company_id": row.company_id,
            "site_id": row.site_id,
            "version": row.version,
            "active": row.active,
            "effective_at": row.updated_at.timestamp(),
        }

    def install(self, config):
        with self.lock:
            old = self.configs.get(config["camera_id"])
            if old is None or config["version"] >= old["version"]:
                self.configs[config["camera_id"]] = copy.deepcopy(config)

    def refresh(self):
        with self.factory() as db:
            rows = db.scalars(select(CameraDoorZone)).all()
            snapshots = [self.snapshot(row, db.get(Camera, row.camera_id).role) for row in rows]
        for config in snapshots:
            self.install(config)

    def config(self, camera):
        with self.lock:
            return copy.deepcopy(self.configs.get(camera))

    def status(self, camera):
        with self.lock:
            config = self.configs.get(camera)
            return {
                "saved_version": config["version"] if config else 0,
                "active": bool(config and config.get("active")),
                "anchor": config.get("anchor") if config else None,
                "mode": config.get("mode", "directional") if config else None,
                "single_direction": config.get("single_direction", "camera") if config else None,
                "last_processed_at": self.engine.diagnostics.get(camera, {}).get("at"),
                "last_processed_age_ms": round(
                    max(0, time.time() - self.engine.diagnostics[camera]["at"]) * 1000
                )
                if self.engine.diagnostics.get(camera, {}).get("at")
                else None,
                "tracks": [
                    track
                    for track in self.engine.diagnostics.get(camera, {}).get("tracks", {}).values()
                    if time.time() - track.get("at", 0) <= 10
                ],
                "reason_counts": dict(self.engine.diagnostics.get(camera, {}).get("counts", {})),
                "applied_version": self.applied.get(camera),
                "writer_error": self.error or self.journal_error,
                "durable_outbox": self.journal is not None,
                "writer_running": self.thread.is_alive(),
                "writer_heartbeat": self.heartbeat,
                "last_commit_at": self.last_commit_at,
                "last_commit_ms": self.last_commit_ms,
                "retry_count": sum(self.retry_counts.values()),
                "last_failed_event": self.last_failed_event,
                "pending_writes": sum(e["camera_id"] == camera for e in self.outbox.values()),
            }

    def observe(self, camera, observations, at):
        with self.lock:
            config = self.configs.get(camera)
            if not config:
                return
            if len(self.outbox) >= 4096:
                self.error = "Crossing persistence backlog full; doorway processing paused"
                logger.error(
                    "Door crossing backlog full camera=%s queued=%s", camera, len(self.outbox)
                )
                return
            for observation in observations:
                if (
                    observation.get("face_jpeg")
                    and 0 <= at - observation.get("face_preview_at", -1e9) <= 5
                ):
                    self.face_previews[(camera, str(observation["track_id"]))] = (
                        observation["face_preview_at"],
                        observation["face_jpeg"],
                        observation.get("face_preview_kind", "cropped"),
                        observation.get("employee_id"),
                    )
            self.face_previews = {
                key: value for key, value in self.face_previews.items() if at - value[0] <= 5
            }
            events = self.engine.observe(camera, config, observations, at)
            for observation in observations:
                diagnostic = (
                    self.engine.diagnostics.get(camera, {})
                    .get("tracks", {})
                    .get(str(observation["track_id"]))
                )
                if diagnostic is not None:
                    diagnostic["employee_name"] = observation.get("employee_name")
            self.applied[camera] = config["version"]
            self.engine.diagnostics.setdefault(camera, {})["at"] = at
            for event in events:
                preview = self.face_previews.get((camera, event["track_id"]))
                if preview and preview[3] in (None, event.get("employee_id")):
                    event["face_jpeg"] = preview[1]
                    event["face_preview_kind"] = preview[2]
                    event["face_preview_at"] = preview[0]
                # Confirmation/expiry updates must not discard the original crop.
                previous = self.outbox.get(event["id"], {})
                queued = {**previous, **event}
                if self.journal is not None:
                    try:
                        self.journal.put(queued)
                        self.journal_error = None
                    except Exception as error:
                        self.journal_error = (
                            "Durable outbox unavailable; event remains uncommitted in memory"
                        )
                        logger.error(
                            "Door durable spool failed crossing=%s error_type=%s",
                            event["id"],
                            type(error).__name__,
                        )
                self.outbox[event["id"]] = queued
                self.wake.set()
                logger.info(
                    "Door crossing camera=%s track=%s direction=%s status=%s reason=%s",
                    camera,
                    event["track_id"],
                    event["kind"],
                    event["status"],
                    event["reason"],
                )

    def persist(self, event):
        began = time.perf_counter()
        event = dict(event)
        jpeg = event.pop("face_jpeg", None)
        with self.factory() as db:
            zone = db.get(CameraDoorZone, event["zone_id"])
            camera = db.get(Camera, event["camera_id"])
            if (
                zone is None
                or camera is None
                or zone.camera_id != camera.id
                or zone.company_id != event["company_id"]
                or zone.site_id != event["site_id"]
                or camera.company_id != zone.company_id
                or camera.site_id != zone.site_id
            ):
                raise ValueError("Door crossing has invalid camera/zone/company/site scope")
            row = db.scalar(
                select(DoorCrossing).where(DoorCrossing.id == event["id"]).with_for_update()
            )
            if row is not None and (
                row.status == "confirmed"
                or row.status == "review"
                and row.source_event_id is not None
            ):
                return
            if row is not None and row.status == "review":
                event = {
                    **event,
                    "status": "review",
                    "reason": row.details.get("reason", "Identity review required"),
                }
            if (
                event.get("direction_rule") == "alternate"
                and event["status"] == "confirmed"
                and event.get("employee_id")
            ):
                site = db.get(Site, event["site_id"])
                moment = datetime.fromtimestamp(event["occurred_at"], UTC)
                day = business_date(moment, site.timezone, site.shift_start)
                begin = datetime.combine(
                    day, day_time.fromisoformat(site.shift_start), ZoneInfo(site.timezone)
                ) - timedelta(hours=4)
                previous = db.scalar(
                    select(SourceEvent)
                    .outerjoin(EventReview, EventReview.event_id == SourceEvent.id)
                    .where(
                        SourceEvent.company_id == event["company_id"],
                        SourceEvent.site_id == event["site_id"],
                        SourceEvent.occurred_at >= begin,
                        SourceEvent.occurred_at <= moment,
                        SourceEvent.id != event["id"],
                        SourceEvent.kind.in_(["entry", "exit"]),
                        or_(
                            and_(
                                EventReview.event_id.is_(None),
                                SourceEvent.identity_status == "confirmed",
                                SourceEvent.employee_id == event["employee_id"],
                            ),
                            and_(
                                EventReview.outcome == "assigned",
                                EventReview.employee_id == event["employee_id"],
                            ),
                        ),
                    )
                    .order_by(SourceEvent.occurred_at.desc(), SourceEvent.id.desc())
                    .limit(1)
                )
                event["kind"] = "exit" if previous and previous.kind == "entry" else "entry"
            details = {
                key: value
                for key, value in event.items()
                if key
                in {
                    "reason",
                    "trigger_mode",
                    "direction_rule",
                    "deadline",
                    "anchor",
                    "confidence",
                    "door_name",
                    "timestamp_precision",
                    "interpolation_bounds",
                    "face_preview_kind",
                    "face_preview_at",
                }
            }
            if row is not None:
                for key in (
                    "has_face_preview",
                    "face_preview_kind",
                    "face_preview_at",
                    "enrollment",
                ):
                    if key in row.details:
                        details.setdefault(key, row.details[key])
            encrypted_jpeg = None
            if jpeg and self.store is not None:
                try:
                    encrypted_jpeg = self.store.cipher.encrypt(jpeg)
                    details["has_face_preview"] = True
                except Exception as error:
                    details["face_preview_error"] = "Image encryption unavailable"
                    logger.warning(
                        "Door face encryption failed crossing=%s error_type=%s",
                        event["id"],
                        type(error).__name__,
                    )
            employee = (
                db.scalar(
                    select(Employee).where(
                        Employee.id == event.get("employee_id"),
                        Employee.company_id == event["company_id"],
                        Employee.site_id == event["site_id"],
                    )
                )
                if event.get("employee_id")
                else None
            )
            safe_employee = employee.id if employee is not None else None
            if row is None:
                row = DoorCrossing(
                    id=event["id"],
                    zone_id=event["zone_id"],
                    zone_version=event["zone_version"],
                    camera_id=event["camera_id"],
                    company_id=event["company_id"],
                    site_id=event["site_id"],
                    track_id=event["track_id"],
                    employee_id=safe_employee,
                    kind=event["kind"],
                    status=event["status"],
                    occurred_at=datetime.fromtimestamp(event["occurred_at"], UTC),
                    details=details,
                )
                db.add(row)
            row.status, row.details = event["status"], details
            row.kind = event["kind"]
            row.employee_id = safe_employee
            if row.status == "confirmed":
                if employee is None or not employee.active or employee.sample:
                    row.status = "review"
                    row.details = {
                        **details,
                        "reason": "Employee is unavailable or outside this site",
                    }
                else:
                    # One source event per crossing, independent of same-day/hour repeats.
                    if db.get(SourceEvent, event["id"]) is None:
                        self.sequence += 1
                        db.add(
                            SourceEvent(
                                id=event["id"],
                                company_id=row.company_id,
                                site_id=row.site_id,
                                agent_id=None,
                                camera_id=row.camera_id,
                                employee_id=row.employee_id,
                                kind=row.kind,
                                identity_status="confirmed",
                                occurred_at=row.occurred_at,
                                boot_id=self.boot,
                                sequence=self.sequence,
                                fingerprint=digest(event),
                                simulated=False,
                            )
                        )
                        db.flush()
                    row.source_event_id = event["id"]
            if row.status == "review" and row.source_event_id is None:
                if db.get(SourceEvent, event["id"]) is None:
                    self.sequence += 1
                    db.add(
                        SourceEvent(
                            id=event["id"],
                            company_id=row.company_id,
                            site_id=row.site_id,
                            agent_id=None,
                            camera_id=row.camera_id,
                            employee_id=None,
                            kind=row.kind,
                            identity_status="unknown",
                            occurred_at=row.occurred_at,
                            boot_id=self.boot,
                            sequence=self.sequence,
                            fingerprint=digest(event),
                            simulated=False,
                        )
                    )
                    db.flush()
                row.source_event_id = event["id"]
            if encrypted_jpeg is not None:
                db.flush()  # Parent crossing/source rows exist in this same transaction.
                image = db.get(DoorFaceEvidence, row.id)
                if image is None:
                    image = DoorFaceEvidence(
                        crossing_id=row.id,
                        company_id=row.company_id,
                        site_id=row.site_id,
                        camera_id=row.camera_id,
                        captured_at=datetime.fromtimestamp(
                            event.get("face_preview_at", event["occurred_at"]), UTC
                        ),
                        jpeg=encrypted_jpeg,
                    )
                    db.add(image)
                else:
                    image.jpeg = encrypted_jpeg
            db.commit()
            self.last_commit_at = time.time()
            self.last_commit_ms = round((time.perf_counter() - began) * 1000, 3)
            logger.info(
                "Door crossing persisted camera=%s crossing=%s status=%s",
                event["camera_id"],
                event["id"],
                row.status,
            )

    def expire_pending(self):
        with self.lock:
            confirming = {
                key for key, event in self.outbox.items() if event["status"] == "confirmed"
            }
        expired = []
        with self.factory() as db:
            rows = db.scalars(
                select(DoorCrossing)
                .where(
                    or_(
                        DoorCrossing.status == "pending",
                        (DoorCrossing.status == "review") & DoorCrossing.source_event_id.is_(None),
                    )
                )
                .limit(500)
            ).all()
            for row in rows:
                if row.status == "review" or (
                    row.id not in confirming
                    and row.details.get("deadline", float("inf")) < time.time()
                ):
                    expired.append(
                        {
                            "id": row.id,
                            "zone_id": row.zone_id,
                            "zone_version": row.zone_version,
                            "camera_id": row.camera_id,
                            "company_id": row.company_id,
                            "site_id": row.site_id,
                            "track_id": row.track_id,
                            "employee_id": row.employee_id,
                            "kind": row.kind,
                            "occurred_at": row.occurred_at.timestamp(),
                            **row.details,
                            "status": "review",
                            "reason": "Verification window expired",
                        }
                    )
        for event in expired:
            self.persist(event)

    def backfill_previews(self):
        """Copy retained legacy local photos without deleting or rewriting history."""
        if self.store is None:
            return
        with self.factory() as db:
            rows = db.scalars(
                select(DoorCrossing)
                .outerjoin(DoorFaceEvidence, DoorFaceEvidence.crossing_id == DoorCrossing.id)
                .where(
                    DoorFaceEvidence.crossing_id.is_(None), DoorCrossing.id > self.backfill_cursor
                )
                .order_by(DoorCrossing.id)
                .limit(100)
            ).all()
            cursor = self.backfill_cursor
            for row in rows:
                if row.details.get("has_face_preview"):
                    jpeg = self.store.evidence(row.id, row.company_id)
                    if jpeg:
                        db.add(
                            DoorFaceEvidence(
                                crossing_id=row.id,
                                company_id=row.company_id,
                                site_id=row.site_id,
                                camera_id=row.camera_id,
                                captured_at=row.occurred_at,
                                jpeg=self.store.cipher.encrypt(jpeg),
                            )
                        )
                cursor = row.id
            db.commit()
            self.backfill_cursor = cursor

    def start(self):
        if self.journal is not None:
            with self.lock:
                for event in self.journal.load():
                    self.outbox.setdefault(event["id"], event)
                if self.journal.errors:
                    self.journal_error = (
                        "Unreadable durable events retained; inspect vault key/storage"
                    )
                    logger.error(
                        "Door durable replay unreadable count=%s", len(self.journal.errors)
                    )
        try:
            self.refresh()
        except Exception as error:
            self.error = "Door configuration storage unavailable; writer will retry"
            logger.error("Door configuration startup failed error_type=%s", type(error).__name__)
        if not self.thread.is_alive():
            self.thread.start()

    def shutdown(self):
        self.stop.set()
        self.wake.set()
        if self.thread.is_alive():
            self.thread.join(timeout=4)
        if self.outbox:
            logger.error(
                "Door writer stopped with uncommitted crossings count=%s", len(self.outbox)
            )

    def run(self):
        polled = 0
        while not self.stop.is_set() or self.outbox:
            self.heartbeat = time.time()
            errors = []
            with self.lock:
                batch = list(self.outbox.items())[:64]
            for identifier, event in batch:
                try:
                    self.persist(event)
                    with self.lock:
                        if self.outbox.get(identifier) is event:
                            if self.journal is not None:
                                self.journal.remove(identifier)
                            self.outbox.pop(identifier, None)
                        self.retry_counts.pop(identifier, None)
                except Exception as error:
                    with self.lock:
                        self.retry_counts[identifier] = self.retry_counts.get(identifier, 0) + 1
                        self.last_failed_event = identifier
                        if self.outbox.get(identifier) is event:
                            self.outbox.pop(identifier)
                            self.outbox[identifier] = event
                    message = (
                        "Invalid crossing scope; queued event requires repair"
                        if isinstance(error, ValueError)
                        else "Door log storage unavailable; queued writes will retry"
                    )
                    errors.append(message)
                    logger.error(
                        "Door write retry crossing=%s camera=%s attempt=%s error_type=%s",
                        identifier,
                        event.get("camera_id"),
                        self.retry_counts[identifier],
                        type(error).__name__,
                    )
            if not self.stop.is_set() and time.monotonic() - polled > 1:
                try:
                    self.refresh()
                    self.expire_pending()
                    self.backfill_previews()
                except Exception as error:
                    errors.append("Door config/expiry storage unavailable; retrying")
                    logger.error("Door maintenance retry error_type=%s", type(error).__name__)
                polled = time.monotonic()
            self.error = "; ".join(sorted(set(errors))) if errors else None
            if self.stop.is_set() and errors:
                break
            self.wake.wait(0.05 if not errors else 0.25)
            self.wake.clear()
