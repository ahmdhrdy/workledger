"""Tenant-scoped administrator door config; saves never reconnect cameras."""

import base64
import json
from datetime import date, datetime, timedelta
from datetime import time as day_time
from zoneinfo import ZoneInfo

from fastapi import Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.exc import IntegrityError

from workledger.domain import utc
from workledger.models import (
    CameraDoorZone,
    DoorCrossing,
    DoorFaceEvidence,
    DoorZoneVersion,
    Employee,
    EventReview,
    now,
)
from workledger.security import require_role

from .door_crossing import DoorZoneInput
from .door_service import DoorZoneService


def register_door_routes(app, local, current_user, db_dependency, camera_for, site_for, audit):
    def output(row):
        return {
            "version": row.version,
            "id": row.id,
            "camera_id": row.camera_id,
            "active": row.active,
            **row.config,
            "updated_at": row.updated_at.isoformat(),
        }

    from .crossing_enrollment import register_capture_enrollment

    register_capture_enrollment(app, local, current_user, db_dependency, camera_for, audit)

    @app.get("/api/v1/local/cameras/{identifier}/door-zone")
    def get_zone(
        identifier: str,
        runtime=Depends(local),
        user=Depends(current_user),
        db=Depends(db_dependency),
    ):
        camera = camera_for(db, user, identifier)
        site_for(db, user, camera.site_id)
        row = db.scalar(select(CameraDoorZone).where(CameraDoorZone.camera_id == identifier))
        return (
            output(row)
            if row
            else {"camera_id": identifier, "version": 0, "active": False, "zones": []}
        )

    @app.put("/api/v1/local/cameras/{identifier}/door-zone")
    def save_zone(
        identifier: str,
        body: DoorZoneInput,
        runtime=Depends(local),
        user=Depends(current_user),
        db=Depends(db_dependency),
    ):
        require_role(user, "admin")
        camera = camera_for(db, user, identifier)
        site_for(db, user, camera.site_id)
        row = db.scalar(select(CameraDoorZone).where(CameraDoorZone.camera_id == identifier))
        if (row.version if row else 0) != body.expected_version:
            raise HTTPException(
                409, "Door zone changed elsewhere. Reload saved geometry before saving."
            )
        config = body.model_dump(exclude={"expected_version"}, mode="json")
        stamp = now()
        if row:
            previous = row.version
            changed = db.execute(
                update(CameraDoorZone)
                .where(CameraDoorZone.id == row.id, CameraDoorZone.version == previous)
                .values(
                    config=config,
                    active=body.active,
                    version=previous + 1,
                    updated_by=user.id,
                    updated_at=stamp,
                )
            )
            if changed.rowcount != 1:
                db.rollback()
                raise HTTPException(409, "Door zone changed elsewhere; reload first")
            db.refresh(row)
        else:
            row = CameraDoorZone(
                camera_id=identifier,
                company_id=user.company_id,
                site_id=camera.site_id,
                version=1,
                active=body.active,
                config=config,
                updated_by=user.id,
                updated_at=stamp,
            )
            db.add(row)
            try:
                db.flush()
            except IntegrityError:
                db.rollback()
                raise HTTPException(409, "Door zone changed elsewhere; reload first") from None
        db.add(
            DoorZoneVersion(
                zone_id=row.id,
                version=row.version,
                config=config,
                updated_by=user.id,
                updated_at=stamp,
            )
        )
        audit(
            db,
            user,
            "camera.door_zone_updated",
            identifier,
            {"version": row.version, "active": row.active},
        )
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            raise HTTPException(409, "Door zone changed elsewhere; reload first") from None
        runtime.doors.install(DoorZoneService.snapshot(row, camera.role))
        return {**output(row), **runtime.doors.status(identifier)}

    @app.get("/api/v1/local/cameras/{identifier}/door-zone/status")
    def status(
        identifier: str,
        runtime=Depends(local),
        user=Depends(current_user),
        db=Depends(db_dependency),
    ):
        camera = camera_for(db, user, identifier)
        site_for(db, user, camera.site_id)
        return {
            **runtime.doors.status(identifier),
            "camera_running": identifier in runtime.workers,
            "camera_name": camera.name,
            "camera_role": camera.role,
            "visual_tracking_error": runtime.states.get(identifier, {}).get(
                "visual_tracking_error", False
            ),
        }

    @app.get("/api/v1/local/cameras/{identifier}/door-crossings")
    def crossings(
        identifier: str,
        limit: int = 100,
        before: str | None = None,
        page: bool = False,
        day: date | None = None,
        from_day: date | None = None,
        to_day: date | None = None,
        search: str = "",
        runtime=Depends(local),
        user=Depends(current_user),
        db=Depends(db_dependency),
    ):
        require_role(user, "admin", "hr")
        camera = camera_for(db, user, identifier)
        site = site_for(db, user, camera.site_id)
        scope = [DoorCrossing.camera_id == identifier, DoorCrossing.company_id == user.company_id]
        if day is not None:
            from_day = to_day = day
        if from_day and to_day and from_day > to_day:
            raise HTTPException(400, "Start date must be before end date")

        def boundary(value):
            return datetime.combine(
                value, day_time.fromisoformat(site.shift_start), ZoneInfo(site.timezone)
            ) - timedelta(hours=4)

        if from_day:
            scope.append(DoorCrossing.occurred_at >= boundary(from_day))
        if to_day:
            scope.append(DoorCrossing.occurred_at < boundary(to_day + timedelta(days=1)))
        if search.strip():
            # Match the effective identity, not the original owner after HR reclassification.
            term = (
                "%"
                + search.strip()
                .lower()
                .replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
                + "%"
            )
            reviewed_id = (
                select(EventReview.employee_id)
                .where(
                    EventReview.event_id == DoorCrossing.source_event_id,
                    EventReview.company_id == user.company_id,
                )
                .scalar_subquery()
            )
            has_review = (
                select(EventReview.event_id)
                .where(
                    EventReview.event_id == DoorCrossing.source_event_id,
                    EventReview.company_id == user.company_id,
                )
                .exists()
            )
            people = select(Employee.id).where(
                Employee.company_id == user.company_id,
                Employee.site_id == camera.site_id,
                or_(
                    func.lower(Employee.name).like(term, escape="\\"),
                    func.lower(Employee.code).like(term, escape="\\"),
                ),
            )
            scope.append(
                or_(
                    and_(has_review, reviewed_id.in_(people)),
                    and_(~has_review, DoorCrossing.employee_id.in_(people)),
                )
            )
        query = (
            select(DoorCrossing, Employee.name, Employee.code)
            .outerjoin(Employee, Employee.id == DoorCrossing.employee_id)
            .where(*scope)
        )
        if before:
            try:
                value = json.loads(base64.urlsafe_b64decode(before.encode()))
                moment, cursor_id = datetime.fromisoformat(value[0]), str(value[1])
            except (ValueError, TypeError, IndexError, KeyError):
                raise HTTPException(422, "Invalid doorway history cursor") from None
            query = query.where(
                or_(
                    DoorCrossing.occurred_at < moment,
                    and_(DoorCrossing.occurred_at == moment, DoorCrossing.id < cursor_id),
                )
            )
        size = max(1, min(limit, 500))
        rows = db.execute(
            query.order_by(DoorCrossing.occurred_at.desc(), DoorCrossing.id.desc()).limit(size + 1)
        ).all()
        more = len(rows) > size
        rows = rows[:size]
        event_ids = [row.source_event_id for row, _, _ in rows if row.source_event_id]
        reviews = {
            review.event_id: review
            for review in db.scalars(
                select(EventReview).where(
                    EventReview.company_id == user.company_id, EventReview.event_id.in_(event_ids)
                )
            ).all()
        }
        reviewed_people = {
            identifier: (name, code)
            for identifier, name, code in db.execute(
                select(Employee.id, Employee.name, Employee.code).where(
                    Employee.company_id == user.company_id,
                    Employee.site_id == camera.site_id,
                    Employee.id.in_(
                        [review.employee_id for review in reviews.values() if review.employee_id]
                    ),
                )
            ).all()
        }
        result = []
        captured_samples = {
            sample.get("source_crossing_id"): sample
            for sample in runtime.store.templates(user.company_id)
            if sample.get("source_crossing_id")
        }
        for row, name, code in rows:
            review = reviews.get(row.source_event_id)
            result.append(
                {
                    "id": row.id,
                    "kind": row.kind,
                    "direction": "IN" if row.kind == "entry" else "OUT",
                    "trigger_mode": row.details.get("trigger_mode", "directional"),
                    "direction_rule": row.details.get("direction_rule"),
                    "timestamp": utc(row.occurred_at)
                    .astimezone(ZoneInfo(site.timezone))
                    .isoformat(),
                    "timezone": site.timezone,
                    "camera_id": row.camera_id,
                    "site_id": row.site_id,
                    "timestamp_precision": row.details.get("timestamp_precision", "observed"),
                    "interpolation_bounds": row.details.get("interpolation_bounds"),
                    "employee_id": review.employee_id if review else row.employee_id,
                    "employee_name": reviewed_people.get(review.employee_id, (None, None))[0]
                    if review
                    else name,
                    "employee_code": reviewed_people.get(review.employee_id, (None, None))[1]
                    if review
                    else code,
                    "face_preview_url": f"/api/v1/local/cameras/{identifier}/door-crossings/{row.id}/face"
                    if row.details.get("has_face_preview")
                    else None,
                    "enrollment": {
                        "version": row.details.get("enrollment", {}).get(
                            "version", row.details.get("enrollment", {}).get("requested_at")
                        ),
                        "state": row.details.get("enrollment", {}).get("state", "completed"),
                        "sample_id": captured_samples[row.id]["id"],
                        "employee_id": captured_samples[row.id]["employee_id"],
                    }
                    if row.id in captured_samples
                    else {
                        "state": row.details.get("enrollment", {}).get("state"),
                        "version": row.details.get("enrollment", {}).get(
                            "version", row.details.get("enrollment", {}).get("requested_at")
                        ),
                    },
                    "face_preview_kind": row.details.get("face_preview_kind"),
                    "face_preview_at": row.details.get("face_preview_at"),
                    "camera_name": camera.name,
                    "zone_name": row.details.get("door_name", "Doorway"),
                    "confidence": row.details.get("confidence"),
                    "track_id": row.track_id,
                    "status": ("confirmed" if review.outcome == "assigned" else review.outcome)
                    if review
                    else row.status,
                    "occurred_at": row.occurred_at.isoformat(),
                    "zone_version": row.zone_version,
                    "reason": review.reason if review else row.details.get("reason", ""),
                }
            )
        if page:
            cursor = (
                base64.urlsafe_b64encode(
                    json.dumps([rows[-1][0].occurred_at.isoformat(), rows[-1][0].id]).encode()
                ).decode()
                if more and rows
                else None
            )
            return {
                "items": result,
                "next_cursor": cursor,
                "total": db.scalar(select(func.count()).select_from(DoorCrossing).where(*scope)),
            }
        return result

    @app.get("/api/v1/local/door-events")
    def door_events(
        request: Request,
        site_id: str,
        runtime=Depends(local),
        user=Depends(current_user),
        db=Depends(db_dependency),
    ):
        require_role(user, "admin", "hr")
        site_for(db, user, site_id)
        company = user.company_id
        db.close()  # Never retain a transaction for a long-lived stream.
        from .commit_stream import notifications

        return StreamingResponse(
            notifications(runtime.factory, company, site_id, request.is_disconnected),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/v1/local/cameras/{identifier}/door-crossings/{crossing_id}/face")
    def crossing_face(
        identifier: str,
        crossing_id: str,
        runtime=Depends(local),
        user=Depends(current_user),
        db=Depends(db_dependency),
    ):
        require_role(user, "admin", "hr")
        camera = camera_for(db, user, identifier)
        site_for(db, user, camera.site_id)
        row = db.scalar(
            select(DoorCrossing).where(
                DoorCrossing.id == crossing_id,
                DoorCrossing.camera_id == identifier,
                DoorCrossing.company_id == user.company_id,
            )
        )
        if row is None or not row.details.get("has_face_preview"):
            raise HTTPException(404, "Face preview unavailable")
        image = db.scalar(
            select(DoorFaceEvidence).where(
                DoorFaceEvidence.crossing_id == row.id,
                DoorFaceEvidence.company_id == user.company_id,
                DoorFaceEvidence.site_id == camera.site_id,
                DoorFaceEvidence.camera_id == camera.id,
            )
        )
        jpeg = (
            runtime.store.cipher.decrypt(image.jpeg)
            if image is not None
            else runtime.store.evidence(row.id, user.company_id)
        )
        if not jpeg:
            raise HTTPException(404, "Face preview expired or unavailable")
        return Response(
            jpeg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )
