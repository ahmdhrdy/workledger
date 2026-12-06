"""Explicit, tenant-scoped captured-face enrollment and immutable movement reviews."""

import hashlib
import inspect
import logging
import sqlite3
import sys
from functools import wraps
from logging.handlers import RotatingFileHandler
from typing import Literal
from uuid import UUID, uuid4

import cv2
import numpy as np
from cryptography.fernet import InvalidToken
from fastapi import Depends, HTTPException
from pydantic import Field, model_validator
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError, OperationalError

from workledger.domain import digest
from workledger.models import (
    Audit,
    DoorCrossing,
    DoorFaceEvidence,
    Employee,
    EventReview,
    SourceEvent,
    now,
)
from workledger.schemas import Strict
from workledger.security import require_role

from .enrollment import sample_metadata

logger = logging.getLogger(__name__)


def record_capture_failure(function, args, kwargs, message, reference):
    logger.exception("%s reference=%s", message, reference)
    handler = None
    try:
        runtime = inspect.signature(function).bind_partial(*args, **kwargs).arguments.get("runtime")
        if runtime is None:
            return
        directory = runtime.store.directory.parent / "logs"
        directory.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            directory / "enrollment.error.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        )
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        record = logger.makeRecord(
            logger.name,
            logging.ERROR,
            __file__,
            0,
            "%s reference=%s",
            (message, reference),
            sys.exc_info(),
        )
        handler.handle(record)
    except Exception:
        # A failed log destination must never replace the original API error.
        logger.warning("Could not persist enrollment error reference=%s", reference)
    finally:
        if handler:
            handler.close()


def capture_errors(function):
    @wraps(function)
    def guarded(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except HTTPException:
            raise
        except InvalidToken:
            logger.exception("Captured face cannot be decrypted")
            raise HTTPException(
                400, "Face capture cannot be decrypted with this vault key"
            ) from None
        except (OSError, sqlite3.Error, OperationalError):
            reference = str(uuid4())
            record_capture_failure(function, args, kwargs, "Capture storage unavailable", reference)
            raise HTTPException(
                503, f"Enrollment storage unavailable; retry. Reference: {reference}"
            ) from None
        except Exception:
            reference = str(uuid4())
            record_capture_failure(function, args, kwargs, "Capture enrollment failed", reference)
            raise HTTPException(
                500, f"Enrollment failed. Check API console logs. Reference: {reference}"
            ) from None

    return guarded


class NewEmployee(Strict):
    name: str = Field(min_length=2, max_length=100)
    code: str = Field(min_length=1, max_length=32)
    department: str = Field(default="Operations", min_length=1, max_length=80)
    designation: str = Field(default="Employee", min_length=1, max_length=80)

    @model_validator(mode="after")
    def clean(self):
        for key in ("name", "code", "department", "designation"):
            value = getattr(self, key).strip()
            if not value:
                raise ValueError(f"{key} cannot be blank")
            setattr(self, key, value)
        return self


class CaptureEnrollment(Strict):
    employee_id: UUID | None = None
    new_employee: NewEmployee | None = None
    pose_type: Literal["auto", "front", "left_30", "right_30", "masked"] = "auto"
    update_time_log: bool = True
    expected_version: str | None = None

    @model_validator(mode="after")
    def target(self):
        if bool(self.employee_id) == bool(self.new_employee):
            raise ValueError("Choose an existing employee or provide a new employee, exclusively")
        return self


def capture_features(runtime, jpeg, aligned):
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None or max(image.shape[:2]) > 4096:
        raise HTTPException(400, "Invalid captured face image")
    try:
        face = runtime.load_model().capture_enrollment(image, aligned=aligned)
        vector = np.asarray(face["vector"], dtype=np.float32).reshape(-1)
        if vector.shape != (512,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-8:
            raise ValueError("Invalid 512-dimensional face embedding")
        face["vector"] = vector / np.linalg.norm(vector)
        metadata = sample_metadata(image, face, "Reviewed camera capture", jpeg)
        metadata["status"] = "approved"
        return face, metadata
    except (ValueError, cv2.error) as error:
        raise HTTPException(400, str(error)) from None


def capture_employee(db, user, site_id, body, previous):
    if body.new_employee:
        employee = db.scalar(
            select(Employee).where(
                Employee.company_id == user.company_id, Employee.code == body.new_employee.code
            )
        )
        if employee:
            if (
                previous.get("employee_id") != employee.id
                or previous.get("new_employee") != body.new_employee.model_dump()
                or previous.get("requested_by") != user.id
            ):
                raise HTTPException(
                    409, "Employee code is already in use; choose Assign to Existing Employee"
                )
        else:
            employee = Employee(
                company_id=user.company_id, site_id=site_id, **body.new_employee.model_dump()
            )
            db.add(employee)
            try:
                db.flush()
            except IntegrityError:
                db.rollback()
                raise HTTPException(409, "Employee code is already in use") from None
    else:
        employee = db.get(Employee, str(body.employee_id))
    if (
        employee is None
        or employee.company_id != user.company_id
        or employee.site_id != site_id
        or not employee.active
        or employee.sample
    ):
        raise HTTPException(422, "Select an active employee in this camera site")
    return employee


def register_capture_enrollment(app, local, current_user, db_dependency, camera_for, audit):
    @app.post("/api/v1/local/cameras/{camera_id}/door-crossings/{crossing_id}/enrollment")
    @capture_errors
    def enroll_crossing(
        camera_id: str,
        crossing_id: str,
        body: CaptureEnrollment,
        runtime=Depends(local),
        user=Depends(current_user),
        db=Depends(db_dependency),
    ):
        require_role(user, "admin", "hr")
        camera = camera_for(db, user, camera_id)
        row = db.scalar(
            select(DoorCrossing).where(
                DoorCrossing.id == crossing_id,
                DoorCrossing.company_id == user.company_id,
                DoorCrossing.camera_id == camera.id,
                DoorCrossing.site_id == camera.site_id,
            )
        )
        if row is None:
            raise HTTPException(404, "Doorway event not found")
        evidence = db.scalar(
            select(DoorFaceEvidence).where(
                DoorFaceEvidence.crossing_id == row.id,
                DoorFaceEvidence.company_id == user.company_id,
                DoorFaceEvidence.camera_id == camera.id,
                DoorFaceEvidence.site_id == camera.site_id,
            )
        )
        try:
            jpeg = (
                runtime.store.cipher.decrypt(evidence.jpeg)
                if evidence
                else runtime.store.evidence(row.id, user.company_id)
            )
        except InvalidToken:
            logger.exception("Capture decryption failed crossing=%s", row.id)
            raise HTTPException(
                400, "Capture cannot be decrypted with this installation's vault key"
            ) from None
        if not jpeg:
            raise HTTPException(404, "Face snapshot unavailable")
        with runtime.gallery_build_lock:
            db.refresh(row)
            previous = row.details.get("enrollment", {})
            # Validate before creating an employee or committing any enrollment intent.
            features = (
                capture_features(runtime, jpeg, row.details.get("face_preview_kind") == "aligned")
                if body.new_employee
                else None
            )
            employee = capture_employee(db, user, camera.site_id, body, previous)
            desired = (
                previous.get("employee_id") == employee.id
                and previous.get("pose_type") == body.pose_type
                and previous.get("update_time_log") == body.update_time_log
            )
            existing = next(
                (
                    sample
                    for sample in runtime.store.templates(user.company_id)
                    if sample.get("source_crossing_id") == row.id
                    and sample["employee_id"] == employee.id
                ),
                None,
            )
            if (
                previous.get("state") == "completed"
                and desired
                and existing
                and existing.get("sha256") == hashlib.sha256(jpeg).hexdigest()
            ):
                gallery = runtime.refresh_gallery(user.company_id, camera.site_id)
                if gallery.get("status") == "pending_rebuild":
                    raise HTTPException(503, "Gallery rebuild pending; retry")
                return {
                    "ok": True,
                    "sample_id": existing["id"],
                    "duplicate": True,
                    "gallery": gallery,
                    "employee_id": employee.id,
                    "attendance_updated": body.update_time_log,
                }
            retry = (
                previous.get("state") == "pending"
                and desired
                and previous.get("requested_by") == user.id
            )
            if (
                body.expected_version != previous.get("version", previous.get("requested_at"))
                and not retry
            ):
                raise HTTPException(
                    409, "This capture changed. Close the dialog, refresh logs and try again."
                )
            face, metadata = features or capture_features(
                runtime, jpeg, row.details.get("face_preview_kind") == "aligned"
            )
            metadata.update(site_id=camera.site_id, pose_type=body.pose_type)
            intent = {
                "state": "pending",
                "new_employee": body.new_employee.model_dump() if body.new_employee else None,
                "version": str(uuid4()),
                "employee_id": employee.id,
                "pose_type": body.pose_type,
                "update_time_log": body.update_time_log,
                "requested_by": user.id,
                "requested_at": now().isoformat(),
            }
            version_column = DoorCrossing.details["enrollment"]["version"].as_string()
            predicate = (
                (version_column == previous["version"])
                if previous.get("version")
                else version_column.is_(None)
            )
            if not previous.get("version") and previous.get("requested_at"):
                predicate &= (
                    DoorCrossing.details["enrollment"]["requested_at"].as_string()
                    == previous["requested_at"]
                )
            changed = db.execute(
                update(DoorCrossing)
                .where(
                    DoorCrossing.id == row.id, DoorCrossing.company_id == user.company_id, predicate
                )
                .values(details={**row.details, "enrollment": intent})
                .execution_options(synchronize_session=False)
            ).rowcount
            if changed != 1:
                db.rollback()
                raise HTTPException(
                    409, "This capture changed; refresh the time logs before saving"
                )
            audit(db, user, "door.capture_enrollment_requested", row.id, intent)
            db.commit()  # Durable, compare-and-swap intent before crossing stores.
            db.refresh(row)
            variant = "uncovered" if body.pose_type == "auto" else body.pose_type
            try:
                sample, old_owner, duplicate = runtime.store.upsert_crossing_template(
                    user.company_id, employee.id, row.id, variant, face["vector"].tolist(), metadata
                )
                gallery = runtime.refresh_gallery(
                    user.company_id,
                    camera.site_id,
                    invalidate_employees={old_owner}
                    if old_owner and old_owner != employee.id
                    else (),
                )
            except ValueError as error:
                row.details = {
                    **row.details,
                    "enrollment": {**intent, "state": "rejected", "reason": str(error)},
                }
                db.commit()
                raise HTTPException(422, str(error)) from None
            except (OSError, sqlite3.Error, OperationalError) as error:
                logger.exception("Capture enrollment storage failed crossing=%s", row.id)
                raise HTTPException(
                    503, "Enrollment pending; retry this action to finish safely"
                ) from error
            if gallery.get("status") == "pending_rebuild":
                raise HTTPException(
                    503, "Sample saved; gallery rebuild pending. Retry this action."
                )
            if body.update_time_log:
                source = db.get(SourceEvent, row.source_event_id or row.id)
                if source is None:
                    source = SourceEvent(
                        id=row.id,
                        company_id=row.company_id,
                        site_id=row.site_id,
                        camera_id=row.camera_id,
                        agent_id=None,
                        employee_id=None,
                        kind=row.kind,
                        identity_status="unknown",
                        occurred_at=row.occurred_at,
                        boot_id="review-" + row.id,
                        sequence=0,
                        fingerprint=digest([row.id, "manual_identity_source"]),
                        simulated=False,
                    )
                    db.add(source)
                    db.flush()
                row.source_event_id = source.id
                review = db.get(EventReview, source.id)
                if review is None:
                    review = EventReview(event_id=source.id, company_id=user.company_id)
                    db.add(review)
                review.employee_id = employee.id
                review.outcome = "assigned"
                review.reason = "Captured face enrollment / identity correction"
                review.approved_by = user.id
                review.approved_at = now()
                review.visitor_name = ""
            row.details = {
                **row.details,
                "enrollment": {
                    **intent,
                    "state": "completed",
                    "sample_id": sample,
                    "completed_at": now().isoformat(),
                    "gallery_version": gallery["version"],
                },
            }
            audit(
                db,
                user,
                "door.capture_enrolled",
                row.id,
                {
                    "employee_id": employee.id,
                    "sample_id": sample,
                    "previous_gallery_owner": old_owner,
                    "update_time_log": body.update_time_log,
                },
            )
            db.commit()
            return {
                "ok": True,
                "sample_id": sample,
                "duplicate": duplicate,
                "gallery": gallery,
                "employee_id": employee.id,
                "attendance_updated": body.update_time_log,
            }

    @app.post("/api/v1/local/events/{event_id}/enrollment")
    @capture_errors
    def enroll_review(
        event_id: str,
        body: CaptureEnrollment,
        runtime=Depends(local),
        user=Depends(current_user),
        db=Depends(db_dependency),
    ):
        require_role(user, "admin", "hr")
        crossing = db.scalar(
            select(DoorCrossing).where(
                DoorCrossing.company_id == user.company_id,
                (DoorCrossing.id == event_id) | (DoorCrossing.source_event_id == event_id),
            )
        )
        if crossing:
            return enroll_crossing(crossing.camera_id, crossing.id, body, runtime, user, db)
        source = db.scalar(
            select(SourceEvent).where(
                SourceEvent.id == event_id, SourceEvent.company_id == user.company_id
            )
        )
        if source is None:
            raise HTTPException(404, "Detection not found")
        camera_for(db, user, source.camera_id)
        jpeg = runtime.store.evidence(source.id, user.company_id)
        if not jpeg:
            raise HTTPException(400, "No retained face capture; use Face Enrollment with a photo")
        with runtime.gallery_build_lock:
            face, metadata = capture_features(runtime, jpeg, False)
            metadata.update(site_id=source.site_id, pose_type=body.pose_type)
            existing = next(
                (
                    s
                    for s in runtime.store.templates(user.company_id)
                    if s.get("source_crossing_id") == source.id
                ),
                None,
            )
            # Durable audit intent permits retry after a cross-store write failure.
            intent = db.scalar(
                select(Audit)
                .where(
                    Audit.company_id == user.company_id,
                    Audit.actor_id == user.id,
                    Audit.target == source.id,
                    Audit.action == "identity.capture_enrollment_requested",
                )
                .order_by(Audit.created_at.desc())
                .limit(1)
            )
            previous = intent.detail if intent else {}
            if existing and body.new_employee:
                owner = db.get(Employee, existing["employee_id"])
                if owner and all(
                    getattr(owner, k) == v for k, v in body.new_employee.model_dump().items()
                ):
                    previous = {
                        "employee_id": owner.id,
                        "new_employee": body.new_employee.model_dump(),
                        "requested_by": user.id,
                    }
            employee = capture_employee(db, user, source.site_id, body, previous)
            # Commit the employee before publishing a gallery containing its foreign key.
            audit(
                db,
                user,
                "identity.capture_enrollment_requested",
                source.id,
                {
                    "employee_id": employee.id,
                    "requested_by": user.id,
                    "new_employee": body.new_employee.model_dump() if body.new_employee else None,
                },
            )
            db.commit()
            try:
                sample, old_owner, duplicate = runtime.store.upsert_crossing_template(
                    user.company_id,
                    employee.id,
                    source.id,
                    "uncovered" if body.pose_type == "auto" else body.pose_type,
                    face["vector"].tolist(),
                    metadata,
                )
                gallery = runtime.refresh_gallery(
                    user.company_id,
                    source.site_id,
                    invalidate_employees={old_owner}
                    if old_owner and old_owner != employee.id
                    else (),
                )
            except ValueError as error:
                raise HTTPException(400, str(error)) from None
            except (OSError, sqlite3.Error, OperationalError):
                logger.exception("Review gallery persistence failed event=%s", source.id)
                raise HTTPException(503, "Enrollment storage unavailable; retry safely") from None
            if gallery.get("status") == "pending_rebuild":
                raise HTTPException(
                    503, "Sample saved; gallery rebuild pending. Retry this action."
                )
            if body.update_time_log:
                review = db.get(EventReview, source.id)
                if review is None:
                    review = EventReview(event_id=source.id, company_id=user.company_id)
                    db.add(review)
                review.employee_id, review.outcome = employee.id, "assigned"
                review.reason = "Reviewed capture enrolled into AdaFace gallery"
                review.approved_by, review.approved_at, review.visitor_name = user.id, now(), ""
            audit(db, user, "identity.capture_enrolled", source.id, {"sample_id": sample})
            db.commit()
            return {
                "ok": True,
                "sample_id": sample,
                "employee_id": employee.id,
                "duplicate": duplicate,
                "gallery": gallery,
                "attendance_updated": body.update_time_log,
            }
