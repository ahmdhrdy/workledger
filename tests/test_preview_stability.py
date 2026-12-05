"""Coarse Windows clocks, bounded flow, detector correction and FPS defaults."""

import cv2
import numpy as np
from test_preview import analysis, frame, scene, scheduler

from workledger.config import Settings
from workledger.vision import presentation
from workledger.vision.pose_matcher import PoseAdaptiveMatcher
from workledger.vision.preview import PreviewTracker
from workledger.vision.tracking import Tracker


def test_coarse_clock_cannot_discard_same_source_matched_revision(monkeypatch):
    monkeypatch.setattr(presentation.time, "monotonic_ns", lambda: 100)
    tracker = Tracker()
    preview = PreviewTracker()
    image = np.random.default_rng(24).integers(0, 256, (120, 120, 3), np.uint8)
    source = {**frame(image, 1), "shape": image.shape}
    person = {"box": [10, 10, 100, 100], "face_box": [10, 10, 100, 100], "detection_score": 0.9}
    detected = presentation.detection_overlay(
        source, [person], tracker, {"one": "Employee"}, "detected"
    )
    preview.render(source, detected)
    person.update(employee_id="one", method="face", score=0.6)
    tracker.update([person], 1)
    matched = presentation.detection_overlay(
        source, [person], tracker, {"one": "Employee"}, "matched"
    )
    assert matched["revision"] > detected["revision"]
    assert preview.render(source, matched)["labels"][0]["name"] == "Employee"


def test_flow_and_count_expire_after_point8_seconds_without_detector_refresh():
    preview = PreviewTracker(detector_ttl=0.8)
    image = scene()
    source = frame(image, 1)
    metadata = analysis(source)
    metadata["persons"][0].update(person_detected=False)
    for i in range(8):
        moved = cv2.warpAffine(image, np.float32([[1, 0, i], [0, 1, 0]]), (640, 360))
        result = preview.render(frame(moved, 1 + i * 0.1), metadata)
        assert result["labels"] and result["people"] == 1
    moved = cv2.warpAffine(image, np.float32([[1, 0, 9], [0, 1, 0]]), (640, 360))
    result = preview.render(frame(moved, 1.81), metadata)
    assert not result["labels"] and result["people"] == 0
    assert not preview.door_observations(1.81, 3)


def test_runtime_resolution_and_fps_defaults_and_unlocked_same_pass_attempts():
    settings = Settings(_env_file=None)
    assert (
        settings.live_fps,
        settings.visual_tracking_fps,
        settings.inference_fps,
        settings.portal_inference_fps,
    ) == (15, 15, 6, 6)
    assert settings.preview_detector_ttl == 0.8 and settings.preview_tracking_width == 960
    model, vector, calls = scheduler()
    tracker = Tracker(settings=model.settings)
    matcher = PoseAdaptiveMatcher(["other"], [-vector])
    for at in (1, 1.1):
        tracker.update(
            model.analyze(
                np.zeros((120, 120, 3), np.uint8), [], tracker=tracker, at=at, matcher=matcher
            ),
            at,
        )
    assert len(calls) == 2


def test_fresh_detector_resets_points_and_drift_budget():
    preview = PreviewTracker()
    image = scene()
    source = frame(image, 1)
    first = analysis(source)
    preview.render(source, first)
    current = frame(image, 1.6)
    second = analysis(current)
    result = preview.render(current, second)
    assert result["labels"] and preview.entities[1]["detector_confirmed_at"] == 1.6
    assert preview.entities[1]["face_points"] is not None
    assert preview.entities[1]["face_motion"] is not None


def test_same_frame_name_revision_does_not_extend_detector_drift_budget():
    preview = PreviewTracker()
    image = scene()
    source = frame(image, 1)
    metadata = analysis(source)
    metadata["persons"][0]["person_detected"] = False
    preview.render(source, metadata)
    preview.render(frame(image, 1.6), metadata)
    revised = {**metadata, "revision": 2}
    revised["persons"][0]["label"].update(name="Employee", locked=True)
    preview.render(frame(image, 1.7), revised)
    assert preview.entities[1]["detector_confirmed_at"] == 1
    assert not preview.render(frame(image, 1.81), revised)["labels"]
