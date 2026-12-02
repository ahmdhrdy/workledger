"""Latest-frame ownership, full-resolution coordinates and verified identity scheduling."""

import threading
import time

import cv2
import numpy as np
import pytest
from test_preview import analysis, frame, scene, scheduler

from workledger.config import Settings
from workledger.vision.capture import LatestRTSPReader
from workledger.vision.face_align import live_geometry
from workledger.vision.identity import TrackIdentityManager
from workledger.vision.pose_matcher import PoseAdaptiveMatcher
from workledger.vision.preview import PreviewTracker
from workledger.vision.tracking import Track, Tracker


class FakeCapture:
    def __init__(self):
        self.grabs = self.retrieves = 0
        self.fail = False
        self.released = False
        self.owners = set()

    def grab(self):
        self.owners.add(threading.get_ident())
        time.sleep(0.002)
        self.grabs += 1
        return not self.fail

    def retrieve(self):
        self.owners.add(threading.get_ident())
        self.retrieves += 1
        return True, np.full((12, 16, 3), self.grabs % 255, np.uint8)

    def release(self):
        self.released = True


def test_reader_drains_during_consumer_work_and_retrieves_only_on_demand():
    cap, stop = FakeCapture(), threading.Event()
    reader = LatestRTSPReader(cap, stop)
    try:
        _, first, _ = reader.latest()
        previous, conversions = cap.grabs, cap.retrieves
        time.sleep(0.03)  # Simulated encoding/inference; reader continues draining.
        assert cap.grabs > previous and cap.retrieves == conversions
        _, latest, _ = reader.latest()
        assert latest[0, 0, 0] > first[0, 0, 0]
        assert len(cap.owners) == 1 and threading.get_ident() not in cap.owners
        cap.fail = True
        with pytest.raises(RuntimeError):
            reader.latest()
    finally:
        reader.close()
        reader.thread.join(1)
    assert cap.released


def test_geometry_accepts_45_pixel_face_and_rejects_non_anatomical_points():
    box = [0, 0, 45, 45]
    good = [[10, 12], [32, 12], [22, 24], [13, 35], [31, 35]]
    assert live_geometry(good, box)
    bad = np.array(good)
    bad[2] = [22, 5]
    assert not live_geometry(bad, box)
    bad[2] = [50, 24]
    assert not live_geometry(bad, box)


def test_production_lock_requires_two_votes_and_weak_frames_never_unlock():
    track = Track(1, [0, 0, 45, 45], 1)
    manager = TrackIdentityManager(lock_votes=2)
    vector = np.eye(1, 512, dtype=np.float32)[0]
    good = {
        "employee_id": "one",
        "method": "face",
        "score": 0.44,
        "face_vector": vector,
        "attendance_eligible": True,
    }
    manager.update(track, good, 1)
    assert not track.is_locked and track.identity_state == "CANDIDATE"
    manager.update(track, {"method": "unknown", "face_vector": vector}, 1.1)
    manager.update(track, good, 1.2)
    assert track.is_locked and track.locked_employee_id == "one"
    manager.update(track, {"method": "unknown"}, 1.3)
    assert track.is_locked and track.display_employee_id == "one"


def test_locked_track_does_not_call_alignment_or_embedding_again():
    model, vector, calls = scheduler()
    tracker = Tracker(settings=Settings())
    matcher = PoseAdaptiveMatcher(["one"], [vector])
    image = np.zeros((120, 120, 3), np.uint8)
    for at in (1, 1.1):
        tracker.update(model.analyze(image, [], tracker=tracker, at=at, matcher=matcher), at)

    def fail(*args):
        pytest.fail("Locked track executed recognition")

    model.engine.preprocess_and_align = fail
    model.engine.get_embedding = fail
    people = model.analyze(image, [], tracker=tracker, at=1.2, matcher=matcher)
    assert people[0]["employee_id"] == "one" and people[0]["recognition_skipped"]
    assert len(calls) == 2


def test_three_detector_sources_required_even_for_new_lock_but_hold_survives_miss():
    preview = PreviewTracker(min_hits=3)
    for index, at in enumerate((1, 1.1, 1.2)):
        source = frame(scene(), at)
        metadata = analysis(source)
        metadata["persons"][0]["label"].update(employee_id="one", locked=True, confirmed=True)
        result = preview.render(source, metadata)
        assert bool(result["labels"]) == (index == 2)
    missing = frame(scene(), 1.3)
    result = preview.render(missing, analysis(missing, []))
    assert result["labels"] and result["labels"][0]["employee_id"] == "one"
    # Cached/predicted geometry never creates a qualifying body observation.
    result = preview.render(frame(np.zeros_like(scene()), 1.8), analysis(missing, []))
    assert not any(o["reliable"] for o in preview.door_observations(1.8, 3))


def test_native_analysis_and_small_preview_share_normalized_coordinates():
    native = cv2.resize(scene(), (1920, 1080))
    full = frame(native, 1)
    metadata = analysis(full)
    person = metadata["persons"][0]
    person["box"] = (np.array(person["box"]) * 3).tolist()
    person["face_box"] = (np.array(person["face_box"]) * 3).tolist()
    person["label"].update(employee_id="one", locked=True)
    preview = PreviewTracker()
    output = preview.render(frame(scene(), 1), metadata)
    assert output["labels"][0]["x"] == pytest.approx(120 / 640, abs=0.005)
    assert output["labels"][0]["width"] == pytest.approx(70 / 640, abs=0.005)


def test_face_reentry_within_1_2_width_keeps_locked_track():
    tracker = Tracker()
    vector = np.eye(1, 512, dtype=np.float32)[0]
    first = {
        "box": [10, 10, 50, 50],
        "face_box": [10, 10, 50, 50],
        "person_detected": False,
        "employee_id": "one",
        "method": "face",
        "score": 0.6,
        "face_vector": vector,
    }
    original = tracker.update([first], 1)[0]
    new = {
        "box": [50, 10, 90, 50],
        "face_box": [50, 10, 90, 50],
        "person_detected": False,
        "employee_id": None,
        "method": "unknown",
        "score": 0,
    }
    current = tracker.update([new], 2)[0]
    assert current.id == original.id and current.locked_employee_id == "one"
