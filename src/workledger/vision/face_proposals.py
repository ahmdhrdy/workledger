"""Same-frame live face validation; never changes recognition/alignment thresholds."""

import numpy as np

from .face_align import live_geometry


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return intersection / max(
        1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    )


class FaceProposalGuard:
    def __init__(self, min_confidence=0.58):
        self.min_confidence = min_confidence
        self.background = []
        self.spawn_history = {}
        self.hotspots = []

    @staticmethod
    def head_support(box, bodies):
        cx, cy = (np.asarray(box[:2]) + box[2:]) / 2
        for body in bodies:
            x1, y1, x2, y2 = body
            width, height = x2 - x1, y2 - y1
            if (
                width > 0
                and height > 0
                and x1 - 0.10 * width <= cx <= x2 + 0.10 * width
                and y1 - 0.18 * height <= cy <= y1 + 0.50 * height
            ):
                return True
        return False

    def accept(
        self, box, confidence, kps, shape, bodies, at, *, face_only=False, frame=None, locked=False
    ):
        if not np.isfinite(confidence) or not 0 <= confidence <= 1:
            return False, "invalid_confidence"
        if confidence < self.min_confidence:
            return False, "below_detection_threshold"
        if not live_geometry(kps, box):
            return False, "invalid_anatomy"
        if face_only and not locked and confidence < 0.90 and self.in_hotspot(box, shape, at):
            return False, "background_hotspot"
        if face_only:
            # Only distinct-track hotspots mute the default face-only path.
            # One motionless genuine unknown is not evidence of a background object.
            return True, "anatomy_valid"
        h, w = shape[:2]
        x1, y1, x2, y2 = np.asarray(box, float)
        close = (
            (x2 - x1 >= 0.15 * w or y2 - y1 >= 0.20 * h)
            and (x1 <= 0.10 * w or y1 <= 0.10 * h or x2 >= 0.90 * w or y2 >= 0.90 * h)
            and confidence >= 0.80
        )
        supported = self.head_support(box, bodies)
        self.background = [entry for entry in self.background if 0 <= at - entry["at"] <= 30]
        if supported or close:
            # A real person at yesterday's ghost location must never be blacklisted.
            self.background = [entry for entry in self.background if iou(box, entry["box"]) <= 0.5]
            return True, "body_supported" if supported else "close_edge_face"
        entry = next((entry for entry in self.background if iou(box, entry["box"]) > 0.95), None)
        if entry is None:
            entry = {"box": list(box), "at": at, "hits": 0, "source_at": None}
            self.background.append(entry)
        if entry["source_at"] != at:
            entry["hits"] += 1
            entry["source_at"] = at
        entry["at"] = at
        self.background = self.background[-128:]
        return False, "stationary_background" if entry["hits"] >= 3 else "no_body_support"

    def stationary(self, box, confidence, frame, at, locked):
        import cv2

        self.background = [e for e in self.background if 0 <= at - e["at"] <= 30]
        if locked or confidence >= 0.80:
            self.background = [e for e in self.background if iou(box, e["box"]) <= 0.5]
            return True, "anatomy_valid"
        x1, y1, x2, y2 = np.asarray(box, int)
        h, w = frame.shape[:2]
        crop = frame[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
        if not crop.size:
            return False, "invalid_crop"
        patch = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (24, 24)).astype(float)
        entry = next((e for e in self.background if iou(box, e["box"]) > 0.95), None)
        if entry is None:
            entry = {"box": list(box), "at": at, "hits": 0, "source_at": None, "patch": patch}
            self.background.append(entry)
        if entry.get("source_at") != at:
            unchanged = np.mean(np.abs(patch - entry.get("patch", patch))) <= 0.75
            entry["hits"] = entry["hits"] + 1 if unchanged else 1
            entry.update(source_at=at, patch=patch)
        entry["at"] = at
        self.background = self.background[-128:]
        return entry["hits"] < 3, "stationary_background" if entry["hits"] >= 3 else "anatomy_valid"

    def in_hotspot(self, box, shape, at):
        self.hotspots = [h for h in self.hotspots if 0 <= at - h["at"] <= 15]
        center = (np.asarray(box[:2]) + box[2:]) / 2 / shape[1]
        return any(np.linalg.norm(center - h["center"]) < 0.12 for h in self.hotspots)

    def observe_tracks(self, people, tracker, shape, at):
        """Distinct unmatched model IDs, bounded motion, camera-local 30s window."""
        self.spawn_history = {
            key: entry for key, entry in self.spawn_history.items() if 0 <= at - entry["at"] <= 30
        }
        for person in people:
            box = person.get("face_box")
            identifier = person.get("_track_id")
            if box is None or identifier is None:
                continue
            center = (np.asarray(box[:2]) + box[2:]) / 2 / shape[1]
            track = tracker.tracks.get(identifier)
            matched = bool(person.get("employee_id") or (track and track.is_locked))
            entry = self.spawn_history.setdefault(
                identifier,
                {
                    "origin": center.copy(),
                    "center": center,
                    "at": at,
                    "moved": False,
                    "matched": False,
                },
            )
            entry.update(
                center=center,
                at=at,
                matched=entry["matched"] or matched,
                moved=entry["moved"] or np.linalg.norm(center - entry["origin"]) >= 0.12,
            )
            if matched:
                self.hotspots = [
                    h for h in self.hotspots if np.linalg.norm(center - h["center"]) >= 0.12
                ]
                continue
            neighbors = [
                e
                for e in self.spawn_history.values()
                if not e["matched"]
                and not e["moved"]
                and np.linalg.norm(center - e["center"]) < 0.12
            ]
            if len(neighbors) >= 3 and not entry["moved"]:
                existing = next(
                    (h for h in self.hotspots if np.linalg.norm(center - h["center"]) < 0.12), None
                )
                if existing is None:
                    self.hotspots.append({"center": center.copy(), "at": at})
                else:
                    existing["at"] = at
        self.hotspots = self.hotspots[-64:]
        self.spawn_history = dict(
            sorted(self.spawn_history.items(), key=lambda item: item[1]["at"])[-256:]
        )
        blocked = []
        accepted = []
        for person in people:
            box = person.get("face_box")
            track = tracker.tracks.get(person.get("_track_id"))
            known = bool(person.get("employee_id") or (track and track.is_locked))
            if (
                box is not None
                and not known
                and person.get("detection_score", 0) < 0.90
                and self.in_hotspot(box, shape, at)
            ):
                blocked.append(list(box))
            else:
                accepted.append(person)
        return accepted, blocked

    def regions(self, at):
        return [
            {"center": entry["center"].tolist(), "radius": 0.12}
            for entry in self.hotspots
            if 0 <= at - entry["at"] <= 15
        ]
