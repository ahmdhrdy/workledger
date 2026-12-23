"""Track preview geometry on displayed frames independently of neural inference."""

import threading
import time
from collections import deque
from contextlib import contextmanager
from uuid import uuid4

import cv2
import numpy as np

from .face_align import landmark_geometry, norm_crop
from .motion import BoxMotion
from .tracking import iou


class PreviewTracker:
    def __init__(
        self, max_age=5.0, min_hits=1, tracking_width=640, detector_ttl=0.8, visual_grace=0.3
    ):
        self.tracking_width = tracking_width
        self.detector_ttl = detector_ttl
        self.visual_grace = visual_grace
        self.lock = threading.RLock()
        self.performance = {}
        self.history = deque(maxlen=180)
        self.snapshots = deque(maxlen=180)
        self.analysis_at = -1.0
        self.analysis_revision = -1
        self.at = -1.0
        self.gray = None
        self.entities = {}
        self.face_memory = {}
        self.max_age = max_age
        # min_hits is retained for callers with saved settings; display is same-frame.
        self.min_hits = 1
        self.result_key = None
        self.result = None
        self.replaying = False
        self.door_model_ids = {}

    @contextmanager
    def measured_lock(self):
        began = time.perf_counter()
        with self.lock:
            acquired = time.perf_counter()
            self.performance = {"lock_wait_ms": (acquired - began) * 1000}
            try:
                yield
            finally:
                self.performance["lock_hold_ms"] = (time.perf_counter() - acquired) * 1000

    def _gray(self, jpeg):
        began = time.perf_counter()
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        self.performance["jpeg_decode_ms"] = (time.perf_counter() - began) * 1000
        if image is None:
            raise ValueError("Invalid preview frame")
        height, width = image.shape
        target_width = min(self.tracking_width, width)
        began = time.perf_counter()
        resized = cv2.resize(image, (target_width, max(1, round(height * target_width / width))))
        self.performance["resize_ms"] = (time.perf_counter() - began) * 1000
        return resized, (width, height)

    @staticmethod
    def _points(gray, box, face=False):
        height, width = gray.shape
        x1, y1, x2, y2 = np.asarray(box).astype(int)
        if face:
            inset = max(2, round(min(x2 - x1, y2 - y1) * 0.15))
            x1, y1, x2, y2 = x1 + inset, y1 + inset, x2 - inset, y2 - inset
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        points = cv2.goodFeaturesToTrack(
            gray[y1:y2, x1:x2], maxCorners=24, qualityLevel=0.008, minDistance=2
        )
        return points + np.array([[[x1, y1]]], np.float32) if points is not None else None

    @staticmethod
    def _face_patch(gray, box):
        if box is None:
            return None
        x1, y1, x2, y2 = np.asarray(box).astype(int)
        inset = max(1, round(min(x2 - x1, y2 - y1) * 0.15))
        patch = gray[
            max(0, y1 + inset) : min(gray.shape[0], y2 - inset),
            max(0, x1 + inset) : min(gray.shape[1], x2 - inset),
        ]
        return cv2.resize(patch, (32, 32)) if patch.size and min(patch.shape) >= 4 else None

    @staticmethod
    def _face_agrees(gray, box, reference, threshold=0.4):
        patch = PreviewTracker._face_patch(gray, box)
        if patch is None or reference is None or patch.std() < 5 or reference.std() < 5:
            return False
        score = float(cv2.matchTemplate(patch, reference, cv2.TM_CCOEFF_NORMED)[0, 0])
        return np.isfinite(score) and score >= threshold

    @staticmethod
    def _body_patch(gray, box):
        x1, y1, x2, y2 = np.asarray(box, float)
        w, h = x2 - x1, y2 - y1
        crop = gray[
            max(0, int(y1 + h * 0.15)) : min(gray.shape[0], int(y1 + h * 0.65)),
            max(0, int(x1 + w * 0.2)) : min(gray.shape[1], int(x2 - w * 0.2)),
        ]
        return (
            cv2.GaussianBlur(cv2.resize(crop, (32, 32)), (3, 3), 0)
            if crop.size and min(crop.shape) >= 4
            else None
        )

    @staticmethod
    def _body_agrees(gray, box, reference):
        patch = PreviewTracker._body_patch(gray, box)
        if patch is None or reference is None:
            return False
        if patch.std() < 5 or reference.std() < 5:
            return bool(np.mean(np.abs(patch.astype(float) - reference.astype(float))) < 12)
        return bool(cv2.matchTemplate(patch, reference, cv2.TM_CCOEFF_NORMED)[0, 0] >= 0.25)

    def _seed(self, analysis):
        cached = next((item for item in reversed(self.history) if item[0] == analysis["at"]), None)
        native = cv2.imdecode(np.frombuffer(analysis["source_jpeg"], np.uint8), cv2.IMREAD_COLOR)
        if native is None:
            raise ValueError("Invalid native analysis frame")
        height, width = native.shape[:2]
        target_width = min(self.tracking_width, width)
        target_shape = (max(1, round(height * target_width / width)), target_width)
        gray = (
            cached[1]
            if cached is not None and cached[1].shape == target_shape
            else cv2.resize(
                cv2.cvtColor(native, cv2.COLOR_BGR2GRAY), (target_shape[1], target_shape[0])
            )
        )
        scale = np.array([gray.shape[1] / width, gray.shape[0] / height] * 2)
        entities = {}
        for person in analysis["persons"]:
            box = np.asarray(person["box"], dtype=float) * scale
            face = person.get("face_box")
            label = dict(person.get("label") or {})
            if face is not None:
                face = np.asarray(face, dtype=float) * scale
                size = np.maximum(box[2:] - box[:2], 1)
                self.face_memory[person["id"]] = {
                    "at": analysis["at"],
                    "relative": (face - np.tile(box[:2], 2)) / np.tile(size, 2),
                    "label": label,
                    "reference": self._face_patch(gray, face),
                }
            else:
                memory = self.face_memory.get(person["id"])
                if memory and analysis["at"] - memory["at"] <= 1.5:
                    size = np.maximum(box[2:] - box[:2], 1)
                    face = np.tile(box[:2], 2) + memory["relative"] * np.tile(size, 2)
                    label = label or dict(memory["label"])
            face_jpeg, preview_kind = None, None
            if person.get("face_box") is not None:
                if native is not None:
                    bounds = np.asarray(person["face_box"], dtype=float)
                    try:
                        landmark_geometry(person.get("face_landmarks"), bounds)
                        crop = norm_crop(native, person["face_landmarks"])
                        preview_kind = "aligned"
                    except (ValueError, TypeError, cv2.error):
                        x1, y1, x2, y2 = bounds.astype(int)
                        crop = native[
                            max(0, y1) : min(native.shape[0], y2),
                            max(0, x1) : min(native.shape[1], x2),
                        ]
                        preview_kind = "cropped"
                    if crop.size:
                        ok, encoded = cv2.imencode(
                            ".jpg", cv2.resize(crop, (112, 112)), [cv2.IMWRITE_JPEG_QUALITY, 85]
                        )
                        if ok:
                            face_jpeg = encoded.tobytes()
            entities[person["id"]] = {
                "face_jpeg": face_jpeg,
                "face_preview_at": analysis["at"],
                "face_preview_kind": preview_kind,
                "box": box,
                "door_track_id": (
                    self.door_model_ids[person["id"]][0]
                    if person["id"] > 0
                    and person["id"] in self.door_model_ids
                    and 0
                    <= (self.history[-1][0] if self.history else analysis["at"])
                    - self.door_model_ids[person["id"]][1]
                    <= 2.5
                    and self.door_model_ids[person["id"]][2] in (None, label.get("employee_id"))
                    else "door-" + uuid4().hex
                ),
                "person_detected": person.get("person_detected", True),
                "source_box": np.asarray(person["box"], dtype=float),
                "source_face": np.asarray(person["face_box"], dtype=float)
                if person.get("face_box") is not None
                else None,
                "body_points": self._points(gray, box)
                if person.get("person_detected", True)
                else None,
                "body_reference": self._body_patch(gray, box),
                "face": face,
                "face_points": self._points(gray, face, face=True) if face is not None else None,
                "face_reference": self.face_memory.get(person["id"], {}).get("reference"),
                "flow_reference": self._face_patch(gray, face),
                "face_motion": BoxMotion(face, analysis["at"]) if face is not None else None,
                "detector_confirmed_at": analysis["at"],
                "label": label,
                "face_tracked_at": analysis["at"]
                if person.get("face_box") is not None
                else self.face_memory.get(person["id"], {}).get("at", -1e9),
                "body_tracked_at": analysis["at"],
                "detected_at": analysis["at"],
                "carried": False,
                "head_velocity": np.zeros(2),
                "points_refreshed_at": analysis["at"],
                "continuity_since": analysis["at"],
                "geometry_state": "DETECTED",
            }
        self.face_memory = {
            identifier: memory
            for identifier, memory in self.face_memory.items()
            if identifier in entities and analysis["at"] - memory["at"] <= self.max_age
        }
        self.entities = entities
        self.gray, self.at, self.analysis_at = gray, analysis["at"], analysis["at"]
        self.analysis_revision = analysis.get("revision", 0)

    def _update_same_frame_metadata(self, analysis):
        """Recognition revisions cannot require replaying the same video twice."""
        if analysis["at"] != self.analysis_at:
            return False
        remaining = dict(self.entities)
        matched = []
        for person in analysis["persons"]:
            face = person.get("face_box")
            candidates = []
            for old_id, entity in remaining.items():
                old_face = entity.get("source_face")
                same_face = (face is None and old_face is None) or (
                    face is not None
                    and old_face is not None
                    and np.allclose(face, old_face, atol=0.001)
                )
                if same_face and np.allclose(person["box"], entity["source_box"], atol=0.001):
                    candidates.append((old_id, entity))
            if len(candidates) != 1:
                return False
            old_id, entity = candidates[0]
            remaining.pop(old_id)
            matched.append((person, old_id, entity))
        entities = {}
        for person, old_id, entity in matched:
            entity["label"] = dict(person.get("label") or {})
            entity["person_detected"] = person.get("person_detected", True)
            entities[person["id"]] = entity
            if old_id != person["id"] and old_id in self.face_memory:
                self.face_memory[person["id"]] = self.face_memory.pop(old_id)
        for old_id, entity in remaining.items():
            if entity.get("carried"):
                entities[old_id] = entity
        self.entities = entities
        self.analysis_revision = analysis.get("revision", 0)
        return True

    def _advance(self, gray, at):
        if at <= self.at:
            return
        if self.gray is None or self.gray.shape != gray.shape:
            self.entities.clear()
            self.gray, self.at = gray, at
            return
        dt = at - self.at
        if not self.replaying:
            for entity in self.entities.values():
                if (
                    at - entity.get("detector_confirmed_at", entity["detected_at"])
                    > self.detector_ttl
                ):
                    entity["face"] = entity["face_points"] = None
                    if not entity.get("person_detected", True):
                        entity["body_points"] = None
        # A slow refresh is not an instruction to erase all detections.
        # Forward/backward flow and correlation must still validate movement.
        if dt > 0.75:
            for entity in self.entities.values():
                entity["continuity_since"] = at
        groups, arrays = [], []
        offset = 0
        for identifier, entity in self.entities.items():
            for kind in ("body", "face"):
                points = entity[kind + "_points"]
                if points is not None and len(points) >= 3:
                    groups.append((identifier, kind, offset, offset + len(points)))
                    arrays.append(points)
                    offset += len(points)
        movements = {}
        if arrays:
            original = np.concatenate(arrays)
            moved, status, _ = cv2.calcOpticalFlowPyrLK(
                self.gray, gray, original, None, winSize=(15, 15), maxLevel=2
            )
            if moved is not None:
                back, reverse, _ = cv2.calcOpticalFlowPyrLK(
                    gray, self.gray, moved, None, winSize=(15, 15), maxLevel=2
                )
                if back is not None:
                    valid = (
                        (status.ravel() == 1)
                        & (reverse.ravel() == 1)
                        & (np.linalg.norm(original - back, axis=2).ravel() < 2)
                    )
                    for identifier, kind, left, right in groups:
                        good = valid[left:right]
                        entity = self.entities[identifier]
                        minimum = 3
                        if good.sum() < minimum:
                            entity[kind + "_points"] = None
                            continue
                        src, dst = original[left:right][good], moved[left:right][good]
                        delta = np.median(dst - src, axis=0).reshape(2)
                        residual = np.linalg.norm((dst - src).reshape(-1, 2) - delta, axis=1)
                        if np.mean(residual <= 3) < 0.6:
                            entity[kind + "_points"] = None
                            continue
                        if np.linalg.norm(delta) > max(gray.shape) * 0.18:
                            entity[kind + "_points"] = None
                            continue
                        matrix, _ = cv2.estimateAffinePartial2D(
                            src.reshape(-1, 2), dst.reshape(-1, 2), method=cv2.LMEDS
                        )
                        if matrix is None or not 0.9 <= np.linalg.norm(matrix[:, 0]) <= 1.1:
                            matrix = np.array([[1, 0, delta[0]], [0, 1, delta[1]]])
                        movements[(identifier, kind)] = matrix
                        entity[kind + "_points"] = dst.reshape(-1, 1, 2)
        # Small head motion can be lost in torso-dominated pyramid flow.
        # A bounded face-only correlation search supplies an independent update.
        height, width = gray.shape
        for identifier, entity in self.entities.items():
            face = entity["face"]
            if face is None:
                continue
            x1, y1, x2, y2 = np.asarray(face).astype(int)
            inset = max(1, round(min(x2 - x1, y2 - y1) * 0.15))
            tx1, ty1 = max(0, x1 + inset), max(0, y1 + inset)
            tx2, ty2 = min(width, x2 - inset), min(height, y2 - inset)
            template = self.gray[ty1:ty2, tx1:tx2]
            padding = max(8, min(24, round(max(x2 - x1, y2 - y1) * 0.35)))
            sx1, sy1 = max(0, tx1 - padding), max(0, ty1 - padding)
            search = gray[sy1 : min(height, ty2 + padding), sx1 : min(width, tx2 + padding)]
            if (
                min(template.shape) < 8
                or float(template.std()) < 5
                or search.shape[0] < template.shape[0]
                or search.shape[1] < template.shape[1]
            ):
                continue
            correlation = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            _, quality, _, location = cv2.minMaxLoc(correlation)
            if quality >= 0.75:
                dx, dy = sx1 + location[0] - tx1, sy1 + location[1] - ty1
                movements[(identifier, "face")] = np.array([[1, 0, dx], [0, 1, dy]], dtype=float)
                entity["face_points"] = self._points(gray, face + [dx, dy, dx, dy], face=True)
        height, width = gray.shape
        for identifier, entity in self.entities.items():
            body_transform = movements.get((identifier, "body"))
            if body_transform is not None and not self._body_agrees(
                gray,
                self._project_box(entity["box"], body_transform, width, height),
                entity.get("body_reference"),
            ):
                body_transform = None
                entity["body_points"] = None
            if body_transform is not None:
                entity["body_tracked_at"] = at
                entity["box"] = self._project_box(entity["box"], body_transform, width, height)
            if entity["face"] is not None:
                motion = entity.get("face_motion")
                predicted_face = motion.predict(at) if motion is not None else entity["face"]
                face_transform = movements.get((identifier, "face"))
                if face_transform is not None:
                    candidate = self._project_box(entity["face"], face_transform, width, height)
                    if not (
                        self._face_agrees(gray, candidate, entity.get("face_reference"))
                        or self._face_agrees(
                            gray, candidate, entity.get("flow_reference"), threshold=0.55
                        )
                    ):
                        face_transform = None
                if face_transform is not None:
                    old_face = entity["face"]
                    new_face = self._project_box(old_face, face_transform, width, height)
                    body_delta = body_transform[:, 2] if body_transform is not None else np.zeros(2)
                    relative_velocity = (new_face[:2] - old_face[:2] - body_delta) / max(dt, 0.001)
                    entity["head_velocity"] = (
                        0.5 * entity["head_velocity"] + 0.5 * relative_velocity
                    )
                    entity["prediction_velocity"] = (new_face[:2] - old_face[:2]) / max(dt, 0.001)
                    entity["face"] = new_face
                    if motion is not None:
                        motion.correct(new_face)
                    patch = self._face_patch(gray, new_face)
                    if patch is not None:
                        entity["flow_reference"] = patch
                    if not entity.get("person_detected", True):
                        entity["box"] = new_face.copy()
                    entity["face_tracked_at"] = at
                    entity["geometry_state"] = "HEAD_TRACKED"
                elif body_transform is not None and at - entity["face_tracked_at"] <= 1.5:
                    predicted = body_transform.copy()
                    # Decay relative head velocity; torso motion is applied once.
                    predicted[:, 2] += np.clip(entity["head_velocity"] * dt, -4, 4)
                    entity["head_velocity"] *= 0.75
                    entity["face"] = self._project_box(entity["face"], predicted, width, height)
                    entity["geometry_state"] = "PREDICTED_HEAD"
                elif 0 <= at - entity["face_tracked_at"] <= self.visual_grace:
                    velocity = entity.get("prediction_velocity", np.zeros(2)) * 0.8
                    entity["prediction_velocity"] = velocity
                    delta = np.clip(
                        predicted_face[:2] - entity["face"][:2]
                        if motion is not None
                        else velocity * dt,
                        -4,
                        4,
                    )
                    if motion is not None:
                        motion.filter.statePost[4:] *= 0.8
                    entity["face"] = entity["face"] + np.tile(delta, 2)
                    entity["geometry_state"] = "PREDICTED_HEAD"
                else:
                    entity["face"] = None
                    entity["geometry_state"] = "BODY_TRACKED"
                if entity["face"] is not None and min(entity["face"][2:] - entity["face"][:2]) < 4:
                    entity["face"] = None
            if at - entity["points_refreshed_at"] >= 0.75:
                if body_transform is not None:
                    entity["body_points"] = self._points(gray, entity["box"])
                if movements.get((identifier, "face")) is not None and entity["face"] is not None:
                    entity["face_points"] = self._points(gray, entity["face"], face=True)
                entity["points_refreshed_at"] = at
        self.entities = {
            identifier: entity
            for identifier, entity in self.entities.items()
            if min(entity["box"][2:] - entity["box"][:2]) >= 8
            and at - max(entity["body_tracked_at"], entity["face_tracked_at"])
            <= (1.5 if entity["label"].get("locked") else 0.75)
        }
        self.gray, self.at = gray, at

    @staticmethod
    def _project_box(box, matrix, width, height):
        x1, y1, x2, y2 = box
        center = np.array([(x1 + x2) / 2, (y1 + y2) / 2]) @ matrix[:, :2].T + matrix[:, 2]
        size = np.array([x2 - x1, y2 - y1]) * np.linalg.norm(matrix[:, 0])
        return np.r_[center - size / 2, center + size / 2].clip(
            [0, 0, 0, 0], [width, height, width, height]
        )

    @staticmethod
    def _display_key(identifier, entity):
        # Door UUIDs belong to attendance geometry, not face display confirmation.
        return entity.get(
            "display_key",
            ("model", identifier) if identifier > 0 else entity.get("door_track_id", identifier),
        )

    def _carry_display_keys(self, previous, at):
        """Transfer anonymous display-hit continuity only, never identity or door state."""
        used = {
            identifier for identifier in self.entities if identifier > 0 and identifier in previous
        }
        for identifier, entity in self.entities.items():
            if identifier > 0 and identifier in previous:
                entity["display_key"] = self._display_key(identifier, previous[identifier])
                continue
            if entity.get("face") is None:
                continue
            ranked = sorted(
                (
                    (iou(entity["face"], old["face"]), old_id, old)
                    for old_id, old in previous.items()
                    if old_id not in used
                    and old.get("face") is not None
                    and 0 <= at - old["face_tracked_at"] <= 0.25
                ),
                key=lambda item: item[0],
                reverse=True,
            )
            if (
                not ranked
                or ranked[0][0] < 0.2
                or (len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.1)
            ):
                continue
            score, old_id, old = ranked[0]
            competitors = [
                iou(other["face"], old["face"])
                for other_id, other in self.entities.items()
                if other_id != identifier and other.get("face") is not None
            ]
            if competitors and score - max(competitors) < 0.1:
                continue
            entity["display_key"] = self._display_key(old_id, old)
            used.add(old_id)

    def _filter_ghost_boxes(self, labels, analysis):
        """Same-frame proposals were validated before publication; never wait N passes.

        Keep this display hook separate from tracker/attendance confirmations.
        Current visual freshness is enforced by render(), including carried locks.
        """
        people = {person["id"]: person for person in analysis["persons"]}
        visible = []
        for label in labels:
            face_box = [
                label["x"] * label.get("source_width", 1),
                label["y"] * label.get("source_height", 1),
                (label["x"] + label["width"]) * label.get("source_width", 1),
                (label["y"] + label["height"]) * label.get("source_height", 1),
            ]
            if not label.get("locked") and any(
                iou(face_box, box) > 0.9 for box in analysis.get("suppressed_faces", [])
            ):
                continue
            center = (
                (np.asarray(face_box[:2]) + face_box[2:]) / 2 / max(label.get("source_width", 1), 1)
            )
            if (
                not label.get("locked")
                and label.get("detection_score", 0) < 0.90
                and any(
                    np.linalg.norm(center - np.asarray(region["center"])) < region["radius"]
                    for region in analysis.get("background_hotspots", [])
                )
            ):
                continue
            points = people.get(label.get("track_id"), {}).get("face_landmarks")
            if points is not None:
                points = np.asarray(points, float)
                if points.shape != (5, 2) or not np.isfinite(points).all():
                    continue
                eye = points[1] - points[0]
                down = np.array([-eye[1], eye[0]])
                origin = points[:2].mean(axis=0)
                if not 0 < (points[2] - origin) @ down < (points[3:].mean(axis=0) - origin) @ down:
                    continue
            visible.append(label)
        return visible

    def render(self, frame, analysis):
        began = time.perf_counter()
        with self.measured_lock():
            timestamp = frame["at"]
            key = (timestamp, id(analysis), analysis.get("revision", 0) if analysis else None)
            if key == self.result_key:
                return self.result
            if not self.history or timestamp != self.history[-1][0]:
                gray, dimensions = self._gray(frame["jpeg"])
                self.history.append((timestamp, gray, dimensions))
                while self.history and timestamp - self.history[0][0] > 12:
                    self.history.popleft()
            if not analysis:
                return {"labels": [], "people": 0, "analysis_age_ms": -1, "tracking_ms": 0}
            age = max(0, timestamp - analysis["at"])
            # Compatibility for older integrations supplying label-only metadata.
            if "persons" not in analysis or "source_jpeg" not in analysis:
                return {
                    "labels": analysis.get("labels", []) if age <= self.max_age else [],
                    "people": sum(
                        label.get("width", 0) > 0 and label.get("height", 0) > 0
                        for label in analysis.get("labels", [])
                    )
                    if age <= self.max_age
                    else 0,
                    "analysis_age_ms": round(age * 1000),
                    "tracking_ms": 0,
                }
            _, current, (source_width, source_height) = self.history[-1]
            is_new = (analysis["at"], analysis.get("revision", 0)) > (
                self.analysis_at,
                self.analysis_revision,
            )
            metadata_only = is_new and self._update_same_frame_metadata(analysis)
            if is_new and not metadata_only:
                self._advance(current, timestamp)
                previous = self.entities
                self._seed(analysis)
                self.replaying = True
                catchup_began = time.perf_counter()
                catchup_frames = 0
                try:
                    for at, gray, _ in self.history:
                        if at > self.at:
                            self._advance(gray, at)
                            catchup_frames += 1
                finally:
                    self.replaying = False
                    self.performance["catchup_ms"] = (time.perf_counter() - catchup_began) * 1000
                    self.performance["catchup_frames"] = catchup_frames
                # A delayed neural result is confirmation only if replay has
                # current visual support. Track source age separately.
                for person in analysis["persons"]:
                    entity = self.entities.get(person["id"])
                    if (
                        entity
                        and person.get("face_box") is not None
                        and timestamp - entity["face_tracked_at"] <= 0.3
                    ):
                        entity["detector_confirmed_at"] = timestamp
                self._carry_door_ids(previous, timestamp)
                self._carry_display_keys(previous, timestamp)
                incoming = {person["id"]: person for person in analysis["persons"]}
                # Keep current visual geometry rather than snapping back to delayed inference.
                for identifier, entity in previous.items():
                    if timestamp - max(entity["body_tracked_at"], entity["face_tracked_at"]) > 0.3:
                        continue
                    if identifier in incoming:
                        replacement = self.entities.get(identifier)
                        if replacement is None or iou(entity["box"], replacement["box"]) >= 0.2:
                            entity["label"] = dict(incoming[identifier].get("label") or {})
                            # Fresh detector geometry replayed to this video frame
                            # corrects drift. Never let old flow override a new face box.
                            if (
                                replacement is not None
                                and replacement["face"] is not None
                                and incoming[identifier].get("face_box") is not None
                            ):
                                entity["face"] = replacement["face"]
                                if not replacement.get("person_detected", True):
                                    entity["box"] = replacement["box"].copy()
                                for attribute in (
                                    "detector_confirmed_at",
                                    "face_motion",
                                    "flow_reference",
                                    "face_reference",
                                ):
                                    entity[attribute] = replacement.get(attribute)
                                entity["face_points"] = replacement["face_points"]
                                entity["face_reference"] = replacement.get("face_reference")
                                entity["face_tracked_at"] = replacement["face_tracked_at"]
                                entity["head_velocity"] = replacement["head_velocity"]
                                entity["geometry_state"] = replacement["geometry_state"]
                            if replacement is not None:
                                entity["body_reference"] = replacement.get("body_reference")
                            entity["detected_at"] = analysis["at"]
                            entity["person_detected"] = incoming[identifier].get(
                                "person_detected", True
                            )
                            if replacement is not None and replacement.get("face_jpeg"):
                                for field in ("face_jpeg", "face_preview_at", "face_preview_kind"):
                                    entity[field] = replacement[field]
                            entity["carried"] = False
                            self.entities[identifier] = entity
                    elif not any(
                        iou(entity["box"], other["box"]) > 0.35 for other in self.entities.values()
                    ):
                        entity["carried"] = True
                        self.entities[identifier] = entity
            else:
                self._advance(current, timestamp)
            labels = []
            if self.entities:
                height, width = current.shape
                for identifier, entity in self.entities.items():
                    face_fresh = (
                        entity["face"] is not None
                        and 0 <= timestamp - entity["face_tracked_at"] <= self.visual_grace
                        and 0
                        <= timestamp - entity.get("detector_confirmed_at", entity["detected_at"])
                        <= self.detector_ttl
                    )
                    body_fresh = (
                        entity.get("person_detected", True)
                        and 0 <= timestamp - entity["body_tracked_at"] <= 0.25
                    )
                    label = dict(entity["label"])
                    if not face_fresh and not (label.get("locked") and body_fresh):
                        continue
                    if not face_fresh:
                        if not label.get("locked"):
                            continue
                        # A label anchor is honest when no face rectangle is available.
                        box = entity["box"]
                        face = np.array([box[0], box[1], box[0], box[1]]) / [
                            width,
                            height,
                            width,
                            height,
                        ]
                    else:
                        face = entity["face"] / [width, height, width, height]
                    if (
                        timestamp > self.analysis_at + 0.15
                        and not label.get("locked")
                        and label.get("identity_expires_at", 0) > 0
                    ):
                        label.update(identity_state="tracking", confirmed=False)
                    if (
                        not label.get("locked")
                        and label.get("identity_state") == "tracking"
                        and time.time() > label.get("identity_expires_at", 0)
                    ):
                        label.update(
                            name="Unknown", confirmed=False, score=0, identity_state="current"
                        )
                    if label.get("locked"):
                        label.update(
                            confirmed=True, identity_state="tracking" if age > 0.15 else "current"
                        )
                    label.update(
                        x=float(face[0]),
                        y=float(face[1]),
                        width=float(face[2] - face[0]),
                        height=float(face[3] - face[1]),
                        source_width=source_width,
                        source_height=source_height,
                        track_id=identifier,
                        tracking_state=entity["geometry_state"],
                        last_visual_age_ms=round(
                            max(
                                0,
                                timestamp
                                - (
                                    entity["face_tracked_at"]
                                    if face_fresh
                                    else entity["body_tracked_at"]
                                ),
                            )
                            * 1000
                        ),
                    )
                    labels.append(label)
            self.snapshots.append(
                (
                    timestamp,
                    {
                        identifier: {
                            "at": timestamp,
                            "box": (
                                entity["box"]
                                * np.array(
                                    [
                                        source_width / current.shape[1],
                                        source_height / current.shape[0],
                                    ]
                                    * 2
                                )
                            ).tolist(),
                            "visual_at": entity["face_tracked_at"]
                            if not entity.get("person_detected", True)
                            else entity["body_tracked_at"],
                            "continuity_since": entity["continuity_since"],
                            "detected_at": entity["detected_at"],
                        }
                        for identifier, entity in self.entities.items()
                        if 0
                        <= timestamp - max(entity["body_tracked_at"], entity["face_tracked_at"])
                        <= 0.3
                    },
                )
            )
            self.result_key = key
            visible = self._visible_labels(self._filter_ghost_boxes(labels, analysis))
            self.result = {
                "labels": visible,
                "people": sum(
                    label.get("width", 0) > 0 and label.get("height", 0) > 0 for label in visible
                ),
                "analysis_age_ms": round(age * 1000),
                "tracking_ms": round((time.perf_counter() - began) * 1000, 1),
            }
            return self.result

    def active_people(self, at):
        """Count active face rectangles, independent of identity or body detection."""
        labels = []
        if self.gray is None:
            return 0
        h, w = self.gray.shape
        for identifier, entity in self.entities.items():
            face = entity.get("face")
            if (
                face is not None
                and 0 <= at - entity["face_tracked_at"] <= self.visual_grace
                and 0
                <= at - entity.get("detector_confirmed_at", entity["detected_at"])
                <= self.detector_ttl
            ):
                labels.append(
                    {
                        **entity["label"],
                        "track_id": identifier,
                        "x": face[0] / w,
                        "y": face[1] / h,
                        "width": (face[2] - face[0]) / w,
                        "height": (face[3] - face[1]) / h,
                    }
                )
        return len(self._visible_labels(labels))

    def _visible_labels(self, labels):
        """Face-level suppression for presentation only. Never merge tracking state."""

        def priority(label):
            entity = self.entities.get(label.get("track_id"), {})
            return (
                bool(label.get("locked") or label.get("confirmed")),
                not entity.get("carried", False),
                entity.get("detected_at", -1),
                entity.get("face_tracked_at", -1),
                label.get("detection_score", 0),
            )

        def duplicate(left, right):
            # Never hide two different positively identified employees.
            a_id, b_id = left.get("employee_id"), right.get("employee_id")
            if a_id and b_id and a_id != b_id and left.get("locked") and right.get("locked"):
                return False
            if (
                min(
                    left.get("width", 0),
                    left.get("height", 0),
                    right.get("width", 0),
                    right.get("height", 0),
                )
                <= 0
            ):
                return False
            a = np.array(
                [left["x"], left["y"], left["x"] + left["width"], left["y"] + left["height"]]
            )
            b = np.array(
                [right["x"], right["y"], right["x"] + right["width"], right["y"] + right["height"]]
            )
            sizes_a, sizes_b = a[2:] - a[:2], b[2:] - b[:2]
            areas = float(np.prod(sizes_a)), float(np.prod(sizes_b))
            intersection = float(
                np.prod(np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])))
            )
            overlap = intersection / max(sum(areas) - intersection, 1e-12)
            containment = intersection / max(min(areas), 1e-12)
            ratio = max(areas) / max(min(areas), 1e-12)
            center_distance = np.linalg.norm(
                ((a[:2] + a[2:]) - (b[:2] + b[2:])) / np.maximum(sizes_a + sizes_b, 1e-12)
            )
            if ratio <= 3 and center_distance <= 0.6 and (overlap >= 0.4 or containment >= 0.8):
                return True
            carried = any(
                self.entities.get(label.get("track_id"), {}).get("carried", False)
                for label in (left, right)
            )
            return carried and ratio <= 2 and center_distance <= 0.5 and overlap >= 0.2

        ranked = sorted(enumerate(labels), key=lambda item: priority(item[1]), reverse=True)
        kept = []
        for index, label in ranked:
            if not any(duplicate(label, other) for _, other in kept):
                kept.append((index, label))
        # Stable order avoids unrelated labels being rearranged between frames.
        return [label for _, label in sorted(kept)]

    def hints_at(self, timestamp):
        """Return past-only geometry pinned to the exact inference source time."""
        with self.lock:
            for at, hints in reversed(self.snapshots):
                if at <= timestamp and timestamp - at <= 0.25:
                    return {key: dict(value) for key, value in hints.items()}
            return {}

    def _carry_door_ids(self, previous, at):
        """Geometry-only continuity across provisional/authoritative preview ID revisions.

        Never transfers an employee label or face proof. Crowded/ambiguous pairs
        receive a new door trajectory rather than borrowing another person's path.
        """
        eligible = {
            key: entity
            for key, entity in previous.items()
            if 0 <= at - entity["body_tracked_at"] <= 0.25
        }
        for key, entity in self.entities.items():
            ranked = sorted(
                (
                    (iou(entity["box"], old["box"]), old_key, old)
                    for old_key, old in eligible.items()
                ),
                key=lambda item: item[0],
                reverse=True,
            )
            if not ranked or ranked[0][0] < 0.5:
                continue
            if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.15:
                continue
            score, old_key, old = ranked[0]
            competitors = [
                iou(other["box"], old["box"])
                for other_key, other in self.entities.items()
                if other_key != key
            ]
            if competitors and score - max(competitors) < 0.15:
                continue
            left, right = entity["label"].get("employee_id"), old["label"].get("employee_id")
            if left and right and left != right:
                continue
            entity["door_track_id"] = old.get("door_track_id", str(old_key))

    def door_observations(self, at, required_hits):
        """Only observed torso geometry; never the smoothed face rectangle."""
        with self.lock:
            if self.gray is None:
                return []
            h, w = self.gray.shape
            observations = []
            for identifier, entity in self.entities.items():
                face_mode = not entity.get("person_detected", True)
                if face_mode and (
                    entity.get("face") is None
                    or not 0 <= at - entity["face_tracked_at"] <= 0.3
                    or not 0
                    <= at - entity.get("detector_confirmed_at", entity["detected_at"])
                    <= self.detector_ttl
                ):
                    continue
                x1, y1, x2, y2 = entity["face"] if face_mode else entity["box"]
                visual_at = entity["face_tracked_at"] if face_mode else entity["body_tracked_at"]
                label = entity["label"]
                proof = label.get("attendance_proof", {})
                if identifier > 0 and 0 <= at - visual_at <= 0.3:
                    self.door_model_ids[identifier] = (
                        entity.get("door_track_id", str(identifier)),
                        visual_at,
                        label.get("employee_id"),
                    )
                # Stable upper/lower torso compromise; never infer hidden feet.
                anchor_y = y1 + (y2 - y1) * 0.55
                if entity.get("face") is not None:
                    fx1, fy1, fx2, fy2 = entity["face"]
                    anchor_y = np.clip(
                        (fy1 + fy2) / 2 + 1.5 * (fy2 - fy1),
                        y1 + (y2 - y1) * 0.35,
                        y1 + (y2 - y1) * 0.65,
                    )
                observations.append(
                    {
                        "track_id": entity.get("door_track_id", str(identifier)),
                        "visual_track_id": identifier,
                        "employee_name": label.get("name") if label.get("employee_id") else None,
                        "face_jpeg": entity.get("face_jpeg"),
                        "face_preview_at": entity.get("face_preview_at", -1e9),
                        "face_preview_kind": entity.get("face_preview_kind"),
                        "identity_reliable": proof.get("association_reliable", True),
                        "face_lock_employee_id": proof.get("face_lock_employee_id"),
                        "face_verified_at": proof.get("face_verified_at", -1e9),
                        "body_box": [float(x1 / w), float(y1 / h), float(x2 / w), float(y2 / h)],
                        "confidence": label.get("score"),
                        "foot": [float((x1 + x2) / 2 / w), float(y2 / h)],
                        "torso": [float((x1 + x2) / 2 / w), float((y1 + y2) / 2 / h)],
                        "adaptive": [
                            float((x1 + x2) / 2 / w),
                            float((y2 if face_mode else anchor_y) / h),
                        ],
                        "anchor_source": "face_bottom" if face_mode else "body",
                        "employee_id": label.get("employee_id") if label.get("locked") else None,
                        "reliable": bool(0 <= at - visual_at <= 0.3),
                        "attendance_verified_at": proof.get("attendance_verified_at", -1e9),
                        "attendance_employee_id": proof.get("attendance_employee_id"),
                        "hits": proof.get("hits", 0),
                        "required_hits": required_hits,
                        "needs_reverification": proof.get("needs_reverification", True),
                    }
                )
            self.door_model_ids = {
                key: value for key, value in self.door_model_ids.items() if at - value[1] <= 2.5
            }
            return observations
