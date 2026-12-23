"""Optional bounded in-memory observations. No images, vectors, database or model calls."""

import copy
import queue
import re
import threading
import time
from collections import deque
from functools import wraps
from uuid import uuid4

MAX_FACES = 30
MAX_TRACKS = 100
SHARPNESS_VERSION = "laplacian_gray64_inter_area_v1"


def observation_only(method):
    @wraps(method)
    def safe(self, *args, **kwargs):
        began = time.perf_counter()
        outer = self.depth == 0
        self.depth += 1
        try:
            result = method(self, *args, **kwargs)
        except Exception:
            self.errors += 1
            self.current = None
            result = None
        finally:
            self.depth -= 1
            if outer:
                self.observer_ms += (time.perf_counter() - began) * 1000
        if method.__name__ == "finish" and result is not None:
            result["observer_ms"] = self.observer_ms
        return result

    return safe


class RecognitionTrace:
    def __init__(self, camera, at, gallery_version, model_id, names):
        self.camera, self.at = camera, at
        self.version, self.model_id, self.names = gallery_version, model_id, names
        self.faces, self.stages = [], {}
        self.current = None
        self.started = time.perf_counter()
        self.observer_ms = 0.0
        self.errors = 0
        self.depth = 0

    def call(self, stage, function, *args, **kwargs):
        began = time.perf_counter()
        try:
            result = function(*args, **kwargs)
        except Exception as error:
            elapsed = (time.perf_counter() - began) * 1000
            self.record_call(stage, None, elapsed, error)
            raise
        elapsed = (time.perf_counter() - began) * 1000
        self.record_call(stage, result, elapsed)
        return result

    @observation_only
    def record_call(self, stage, result, elapsed, error=None):
        self.stages[stage + "_ms"] = self.stages.get(stage + "_ms", 0) + elapsed
        if error is not None:
            if stage == "alignment" and self.current is not None:
                self.current.update(alignment_status="rejected", rejection_reason=str(error))
                score = re.search(r"64px sharpness ([0-9.]+)", str(error))
                if score:
                    self.current["sharpness"] = float(score[1])
            return
        if stage == "alignment" and self.current is not None:
            quality = result[1]
            self.current.update(
                alignment_status="aligned",
                sharpness=quality.get("quality"),
                native_sharpness=quality.get("native_sharpness"),
                alignment_error=quality.get("alignment_error"),
                yaw_ratio=quality.get("yaw_ratio"),
            )
        if self.current is not None and stage in {"alignment", "adaface", "matching"}:
            self.current[stage + "_ms"] = elapsed

    @observation_only
    def detections(self, detections):
        for index, (box, confidence, _) in enumerate(detections[:MAX_FACES]):
            self.faces.append(
                {
                    "face_index": index + 1,
                    "box": [float(v) for v in box],
                    "native_width": float(box[2] - box[0]),
                    "native_height": float(box[3] - box[1]),
                    "detection_confidence": float(confidence),
                    "track_id": None,
                    "sharpness": None,
                    "sharpness_version": SHARPNESS_VERSION,
                    "alignment_status": "not_attempted",
                    "fresh": False,
                    "cached": False,
                    "decision": "not_attempted",
                    "top1": None,
                    "top2": None,
                    "margin": None,
                    "rejection_reason": None,
                    "gallery_version": self.version,
                    "model_id": self.model_id,
                }
            )

    @observation_only
    def face(self, person):
        box = [float(v) for v in person["face_box"]]
        self.current = next((face for face in self.faces if face["box"] == box), None)
        if self.current is not None:
            self.current["track_id"] = person.get("_track_id")

    @observation_only
    def proposal(self, box, accepted, reason):
        row = next((f for f in self.faces if f["box"] == [float(v) for v in box]), None)
        if row is not None and not accepted:
            row.update(decision="proposal_rejected", rejection_reason=reason)

    @observation_only
    def matched(self, scores, decision, threshold, required_margin):
        # Callback receives only existing top-two scalar scores, never an embedding.
        if self.current is None:
            return

        def candidate(item):
            score, employee = item
            employee = str(employee)
            return {
                "employee_id": employee,
                "name": self.names.get(employee, employee),
                "score": float(score),
            }

        row = self.current
        row.update(
            top1=candidate(scores[0]) if scores else None,
            top2=candidate(scores[1]) if len(scores) > 1 else None,
            margin=float(decision[2]),
            fresh=True,
            decision="accepted" if decision[0] else "rejected",
            accepted_employee_id=decision[0],
            threshold=float(threshold),
            required_margin=float(required_margin),
        )
        if decision[0] is None:
            row["rejection_reason"] = (
                "below_threshold" if decision[1] < threshold else "ambiguous_match"
            )

    @observation_only
    def finish(self, people, tracker, elapsed_ms):
        for person in people:
            if "face_box" not in person:
                continue
            self.face(person)
            if self.current is not None:
                if person.get("recognition_skipped"):
                    self.current.update(
                        cached=True,
                        fresh=False,
                        decision="cached",
                        cached_score=float(person.get("score", 0)),
                        alignment_status="skipped_cached",
                    )
                if person.get("face_preview_reason"):
                    self.current["rejection_reason"] = person["face_preview_reason"]
        tracks = []
        for track in list(tracker.tracks.values())[:MAX_TRACKS]:
            display = (
                track.display_employee_id
                if track.association_reliable and self.at <= track.display_until
                else None
            )
            tracks.append(
                {
                    "track_id": track.id,
                    "candidate_id": track.last_face_identity,
                    "locked_id": track.locked_employee_id,
                    "display_id": display,
                    "identity_state": track.identity_state,
                    "observations": track.observations,
                    "seen_at": track.seen,
                    "recovered": track.recovered,
                    "transition_reason": track.transition_reason,
                    "candidate_name": self.names.get(track.last_face_identity),
                    "locked_name": self.names.get(track.locked_employee_id),
                }
            )
        return {
            "camera_id": self.camera,
            "frame_at": self.at,
            "completed_at": time.time(),
            "gallery_version": self.version,
            "model_id": self.model_id,
            "faces": self.faces,
            "tracks": tracks,
            "stages": self.stages,
            "total_inference_ms": elapsed_ms,
            "observer_ms": self.observer_ms,
            "observer_errors": self.errors,
        }


class LiveDiagnostics:
    """Expiring per-viewer leases, a nonblocking producer queue and bounded camera rings."""

    def __init__(self, max_cameras=8, event_limit=256, queue_limit=32, ttl=20):
        self.max_cameras, self.event_limit, self.ttl = max_cameras, event_limit, ttl
        self.queue = queue.Queue(maxsize=queue_limit)
        self.lock = threading.RLock()
        self.leases, self.deadlines, self.cameras = {}, {}, {}
        self.sequence, self.dropped, self.aggregation_ms = 0, 0, 0.0
        self.stop = threading.Event()
        self.thread = None

    def _expire(self):
        tick = time.monotonic()
        self.leases = {k: v for k, v in self.leases.items() if v[2] > tick}
        self.deadlines = {
            camera: max(v[2] for v in self.leases.values() if v[0] == camera)
            for camera in {v[0] for v in self.leases.values()}
        }
        for camera in list(self.cameras):
            if camera not in self.deadlines:
                self.cameras.pop(camera, None)

    def enable(self, camera, owner):
        with self.lock:
            self._expire()
            if (
                len(self.leases) >= 32
                or camera not in self.deadlines
                and len(self.deadlines) >= self.max_cameras
            ):
                raise ValueError("Diagnostics viewer limit reached")
            token = str(uuid4())
            self.leases[token] = (camera, owner, time.monotonic() + self.ttl)
            self._expire()
            if self.thread is None:
                self.thread = threading.Thread(
                    target=self._run, name="recognition-diagnostics", daemon=True
                )
                self.thread.start()
            return token

    def disable(self, token, camera, owner):
        with self.lock:
            if self.leases.get(token, ())[:2] == (camera, owner):
                self.leases.pop(token)
            self._expire()

    def active(self, camera):
        # Read-only scalar lookup on the inference path; no collector/API lock.
        return self.deadlines.get(camera, 0) > time.monotonic()

    def publish(self, sample):
        if self.stop.is_set() or not self.active(sample["camera_id"]):
            return
        try:
            self.queue.put_nowait(sample)
        except queue.Full:
            self.dropped += 1

    def _event(self, state, sample, kind, track_id=None, employee_id=None, detail=None):
        self.sequence += 1
        if len(state["events"]) == self.event_limit:
            state["dropped_through"] = state["events"][0]["id"]
        employee_name = next(
            (
                t.get("locked_name") or t.get("candidate_name")
                for t in sample["tracks"]
                if employee_id and employee_id in {t.get("locked_id"), t.get("candidate_id")}
            ),
            None,
        )
        state["events"].append(
            {
                "id": self.sequence,
                "type": kind,
                "camera_id": sample["camera_id"],
                "timestamp": sample["completed_at"],
                "frame_at": sample["frame_at"],
                "track_id": track_id,
                "employee_id": employee_id,
                "employee_name": employee_name,
                "detail": detail,
            }
        )

    def consume(self, sample):
        with self.lock:
            if not self.active(sample["camera_id"]):
                return
            state = self.cameras.setdefault(
                sample["camera_id"],
                {
                    "events": deque(maxlen=self.event_limit),
                    "previous": {},
                    "sample": None,
                    "dropped_through": 0,
                },
            )
            previous = state["previous"]
            for face in sample["faces"]:
                self._event(state, sample, "face_detected", face["track_id"])
                if face["alignment_status"] == "rejected":
                    self._event(
                        state,
                        sample,
                        "quality_rejected",
                        face["track_id"],
                        detail=face["rejection_reason"],
                    )
                elif face["rejection_reason"] and face["decision"] in {
                    "proposal_rejected",
                    "not_attempted",
                }:
                    self._event(
                        state,
                        sample,
                        "face_proposal_rejected"
                        if face["decision"] == "proposal_rejected"
                        else "recognition_unavailable",
                        face["track_id"],
                        detail=face["rejection_reason"],
                    )
                if face["fresh"]:
                    self._event(
                        state,
                        sample,
                        "recognition_" + face["decision"],
                        face["track_id"],
                        face.get("accepted_employee_id"),
                        (face["rejection_reason"] or "")
                        + (
                            f" · unverified candidate: {face['top1']['name']} ({face['top1']['employee_id']})"
                            if face["decision"] == "rejected" and face.get("top1")
                            else ""
                        ),
                    )
            current = {track["track_id"]: track for track in sample["tracks"]}
            for identifier, track in current.items():
                old = previous.get(identifier)
                if old is None:
                    self._event(
                        state,
                        sample,
                        "track_created" if track["observations"] == 1 else "track_observed",
                        identifier,
                        track["locked_id"],
                    )
                if track["recovered"] and (old is None or not old["recovered"]):
                    self._event(state, sample, "track_recovered", identifier, track["locked_id"])
                if old is not None and old["display_id"] != track["display_id"]:
                    kind = (
                        "employee_to_unknown"
                        if old["display_id"] and not track["display_id"]
                        else "identity_changed"
                    )
                    if old["display_id"] and track["display_id"]:
                        kind = "employee_to_different_employee"
                    self._event(
                        state,
                        sample,
                        kind,
                        identifier,
                        track["display_id"],
                        f"{old.get('locked_name') or old['display_id'] or 'Unknown'} → {track.get('locked_name') if track['display_id'] else 'Unknown'}",
                    )
            for identifier in previous.keys() - current.keys():
                self._event(
                    state,
                    sample,
                    "track_lost",
                    identifier,
                    previous[identifier]["locked_id"],
                    "Removed from tracker memory; not a recognition rejection",
                )
            state.update(previous=current, sample=sample)

    def _run(self):
        while not self.stop.is_set():
            try:
                sample = self.queue.get(timeout=0.25)
            except queue.Empty:
                with self.lock:
                    self._expire()
                continue
            try:
                began = time.perf_counter()
                self.consume(sample)
                self.aggregation_ms = (time.perf_counter() - began) * 1000
            except Exception:
                self.dropped += 1
            finally:
                self.queue.task_done()

    def snapshot(self, camera, owner, token, after=0):
        with self.lock:
            self._expire()
            if self.leases.get(token, ())[:2] != (camera, owner):
                return {"enabled": False, "sample": None, "events": [], "cursor": self.sequence}
            self.leases[token] = (camera, owner, time.monotonic() + self.ttl)
            self._expire()
            state = self.cameras.get(camera, {})
            events = list(state.get("events", []))
            sample = state.get("sample")
            return copy.deepcopy(
                {
                    "enabled": True,
                    "sample": sample,
                    "sample_age_ms": max(0, (time.time() - sample["completed_at"]) * 1000)
                    if sample
                    else None,
                    "events": [event for event in events if event["id"] > after],
                    "cursor": events[-1]["id"] if events else after,
                    "history_gap": bool(after and after < state.get("dropped_through", 0)),
                    "event_capacity": self.event_limit,
                    "diagnostic_samples_dropped": self.dropped,
                    "aggregation_ms": self.aggregation_ms,
                }
            )

    def reset(self, camera):
        with self.lock:
            self.cameras.pop(camera, None)

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=1)


def match_diagnostic(callback, scores, decision, threshold, margin):
    """An observer failure can never change a match return value."""
    if callback is not None:
        try:
            callback(scores, decision, threshold, margin)
        except Exception:
            pass
