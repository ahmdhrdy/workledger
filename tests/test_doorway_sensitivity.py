"""Small/foreshortened live proposals retain frame-one overlays and sticky matching."""

import numpy as np
import pytest
from test_preview import frame, scheduler

from workledger.vision.face_align import live_geometry
from workledger.vision.face_proposals import FaceProposalGuard
from workledger.vision.pose_matcher import PoseAdaptiveMatcher
from workledger.vision.presentation import detection_overlay
from workledger.vision.tracking import Tracker


@pytest.mark.parametrize("width", [35, 45, 65, 80])
@pytest.mark.parametrize("score", [0.58, 0.60, 0.69])
def test_small_side_faces_pass_without_global_spacing_rejection(width, score):
    box = np.array([100, 100, 100 + width, 100 + width / 0.65])
    kps = np.array([[0.30, 0.25], [0.42, 0.25], [0.62, 0.50], [0.43, 0.78], [0.49, 0.78]]) * [
        width,
        width / 0.65,
    ] + [100, 100]
    assert live_geometry(kps, box)
    assert FaceProposalGuard().accept(box, score, kps, (480, 640), [], 1, face_only=True)[0]


def test_below_floor_fan_and_invalid_anatomy_still_rejected():
    box = np.array([10, 10, 60, 70])
    points = np.array([[25, 25], [40, 25], [45, 40], [33, 55], [39, 55]])
    assert not FaceProposalGuard().accept(box, 0.52, points, (480, 640), [], 1, face_only=True)[0]
    points[2, 1] = 20
    assert not live_geometry(points, box)


def test_point_60_detection_publishes_then_matches_on_same_positive_id_without_wait():
    model, vector, calls = scheduler()
    tracker = Tracker(settings=model.settings)
    image = np.zeros((120, 120, 3), np.uint8)
    source = frame(image, 1)
    snapshots = []
    raw = model.engine.detect_faces(image)[0]
    model.engine.detect_faces = lambda _: [(raw[0], 0.60, raw[2])]
    people = model.analyze(
        image,
        [],
        tracker=tracker,
        at=1,
        matcher=PoseAdaptiveMatcher(["one"], [vector]),
        on_progress=lambda people, stage: snapshots.append(
            (
                stage,
                detection_overlay(
                    {**source, "shape": image.shape}, people, tracker, {"one": "Employee"}, stage
                ),
            )
        ),
    )
    stage, overlay = snapshots[0]
    identifier = overlay["labels"][0]["track_id"]
    assert stage == "detected" and identifier > 0
    assert any(stage == "matched" for stage, _ in snapshots)
    track = tracker.update(people, 1)[0]
    assert track.id == identifier and track.is_locked and track.locked_employee_id == "one"
    assert len(calls) == 1
