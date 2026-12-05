"""Default face-only execution, stable IDs, counts and head-height door anchors."""

from types import SimpleNamespace

import cv2
import numpy as np
from test_preview import analysis, frame, scene, scheduler

from workledger.config import Settings
from workledger.vision import inference
from workledger.vision.face_proposals import FaceProposalGuard
from workledger.vision.pose_matcher import PoseAdaptiveMatcher
from workledger.vision.presentation import detection_overlay
from workledger.vision.preview import PreviewTracker
from workledger.vision.tracking import Tracker


def test_disabled_body_models_never_construct_or_execute(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("Disabled person detector constructed")

    monkeypatch.setattr(inference, "PersonDetector", fail)
    monkeypatch.setattr(inference, "missing", lambda _: [])
    monkeypatch.setattr(
        inference,
        "FaceEngine",
        lambda _: SimpleNamespace(detector=SimpleNamespace(provider_info={}), rec_provider_info={}),
    )
    model = inference.Inference(Settings())
    assert model.person_detector is None and model.reid_model is None
    assert model._people(np.zeros((20, 20, 3), np.uint8)) == []
    assert model.provider_info["yolox"]["policy"] == "disabled"


def test_progress_positive_id_matches_unknown_then_permanent_lock():
    model, vector, calls = scheduler()
    tracker = Tracker(settings=model.settings)
    snapshots = []
    image = np.zeros((120, 120, 3), np.uint8)
    source = frame(image, 1)
    matcher = PoseAdaptiveMatcher(["one"], [vector])
    people = model.analyze(
        image,
        [],
        tracker=tracker,
        at=1,
        matcher=matcher,
        on_progress=lambda people, stage: snapshots.append(
            detection_overlay(
                {**source, "shape": image.shape}, people, tracker, {"one": "Employee"}, stage
            )
        ),
    )
    identifier = snapshots[0]["labels"][0]["track_id"]
    assert identifier > 0
    track = tracker.update(people, 1)[0]
    assert track.id == identifier and track.is_locked

    def fail(*args):
        raise AssertionError("Locked AdaFace rerun")

    model.engine.get_embedding = fail
    returned = model.analyze(image, [], tracker=tracker, at=1.1, matcher=matcher)
    assert returned[0]["_track_id"] == identifier and returned[0]["employee_id"] == "one"
    assert len(calls) == 1


def test_unknown_face_flows_counts_and_expires_after_visual_loss():
    preview = PreviewTracker()
    image = scene()
    source = frame(image, 1)
    metadata = analysis(source)
    metadata["persons"][0].update(person_detected=False)
    metadata["persons"][0]["label"] = {"name": "Unknown", "locked": False, "confirmed": False}
    for i in range(8):
        moved = cv2.warpAffine(image, np.float32([[1, 0, i * 2], [0, 1, 0]]), (640, 360))
        result = preview.render(frame(moved, 1 + i * 0.1), metadata)
        assert result["people"] == 1 and result["labels"][0]["track_id"] == 1
    result = preview.render(frame(np.zeros_like(image), 2.1), metadata)
    assert result["people"] == 0 and not result["labels"]


def test_face_anchor_is_bottom_center_and_unknown_geometry_remains_reviewable():
    preview = PreviewTracker()
    source = frame(scene(), 1)
    metadata = analysis(source)
    metadata["persons"][0]["person_detected"] = False
    preview.render(source, metadata)
    observation = preview.door_observations(1, 3)[0]
    assert observation["reliable"] and observation["anchor_source"] == "face_bottom"
    assert np.allclose(observation["adaptive"], [155 / 640, 150 / 360])


def test_one_stationary_low_confidence_face_is_not_a_background_hotspot():
    guard = FaceProposalGuard()
    box = np.array([300, 100, 350, 160])
    kps = np.array([[310, 115], [340, 115], [325, 132], [312, 149], [338, 149]])
    image = np.zeros((360, 640, 3), np.uint8)
    for at in (1, 2, 3):
        accepted, reason = guard.accept(
            box, 0.75, kps, image.shape, [], at, face_only=True, frame=image
        )
    assert accepted and reason == "anatomy_valid"
    assert guard.accept(
        box, 0.75, kps, image.shape, [], 4, face_only=True, frame=image, locked=True
    )[0]
