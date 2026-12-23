"""Authenticated polling endpoints; never start capture/models or write business data."""

import time
from uuid import UUID

from fastapi import Depends, HTTPException, Query, Response

from workledger.schemas import Strict
from workledger.security import require_role


class DiagnosticControl(Strict):
    enabled: bool
    lease_id: UUID | None = None


def register_diagnostic_routes(app, local, current_user, db_dependency, camera_for, settings):
    def authorize(db, user, identifier):
        require_role(user, "admin", "hr")
        return camera_for(db, user, identifier)

    @app.post("/api/v1/local/cameras/{identifier}/diagnostics")
    def control(
        identifier: str,
        body: DiagnosticControl,
        response: Response,
        runtime=Depends(local),
        user=Depends(current_user),
        db=Depends(db_dependency),
    ):
        authorize(db, user, identifier)
        response.headers["Cache-Control"] = "no-store"
        if body.enabled:
            try:
                token = runtime.diagnostics.enable(identifier, user.id)
            except ValueError as error:
                raise HTTPException(429, str(error)) from None
            return {"enabled": True, "lease_id": token, "lease_seconds": runtime.diagnostics.ttl}
        if body.lease_id:
            runtime.diagnostics.disable(str(body.lease_id), identifier, user.id)
        return {"enabled": False}

    @app.get("/api/v1/local/cameras/{identifier}/diagnostics")
    def observations(
        identifier: str,
        response: Response,
        lease_id: UUID,
        after: int = Query(default=0, ge=0),
        runtime=Depends(local),
        user=Depends(current_user),
        db=Depends(db_dependency),
    ):
        camera = authorize(db, user, identifier)
        response.headers["Cache-Control"] = "no-store"
        snapshot = runtime.diagnostics.snapshot(identifier, user.id, str(lease_id), after)
        status = runtime.state(identifier)
        timestamp = time.time()
        sample = snapshot["sample"]
        generation = runtime.gallery_index.entries.get((camera.company_id, camera.site_id))
        gallery_changed = bool(
            sample and generation and sample["gallery_version"] != generation["version"]
        )
        snapshot.update(
            schema_version=1,
            camera_id=identifier,
            camera_name=camera.name,
            server_time=timestamp,
            stale=not sample
            or timestamp - sample["frame_at"] > 3
            or status["state"] != "online"
            or bool(status.get("inference_error"))
            or gallery_changed,
            freshness_reason="gallery_changed"
            if gallery_changed
            else "inference_error"
            if status.get("inference_error")
            else "frame_or_connection"
            if not sample or timestamp - sample["frame_at"] > 3 or status["state"] != "online"
            else "current",
            input_age_ms=max(0, (timestamp - sample["frame_at"]) * 1000) if sample else None,
            performance={
                # Sanitized counters only: no JPEGs, labels, vectors or identities.
                "raw_distribution": status.get("raw_distribution", {}),
                "preview_worker_alive": runtime.door_thread.is_alive(),
                "inference_worker_alive": runtime.thread.is_alive(),
                "preview_packet_age_ms": (
                    max(0, timestamp-status["preview_published_at"])*1000
                    if status.get("preview_published_at") else None
                ),
                "preview_timings": {
                    key: value for key, value in status.get("preview_performance", {}).items()
                    if key in {
                        "worker_lock_wait_ms", "worker_lock_hold_ms", "jpeg_decode_ms",
                        "resize_ms", "catchup_ms", "catchup_frames", "publication_ms",
                        "previous_packet_age_ms",
                    }
                },
                "connection": status["state"],
                "capture_fps_measured": status.get("decoded_fps"),
                "inference_fps_measured": status.get("full_refresh_fps"),
                "inference_fps_target": min(
                    camera.target_fps,
                    settings.portal_inference_fps
                    if camera.role in {"entry", "exit"}
                    else settings.inference_fps,
                ),
                "preview_fps_target": settings.live_fps,
                "source_fps_nominal": status.get("source_fps"),
                "frame_age_ms": max(0, (timestamp - status["last_frame"]) * 1000)
                if status.get("last_frame")
                else None,
                "capture_counters": status.get("capture_metrics"),
                "capture_fps_definition": "grab rate over rolling 5 seconds; startup window may undercount",
                "network_drops": None,
            },
        )
        return snapshot
