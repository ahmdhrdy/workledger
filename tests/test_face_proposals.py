"""No waiting for humans; no publication or embedding for unsupported background."""

from collections import Counter

import numpy as np
from test_preview import analysis, frame, scene, scheduler

from workledger.vision.face_proposals import FaceProposalGuard
from workledger.vision.presentation import detection_overlay
from workledger.vision.preview import PreviewTracker
from workledger.vision.tracking import Tracker


def points(box):
    x, y, x2, y2 = box
    return np.array([[0.28, 0.3], [0.72, 0.3], [0.5, 0.55], [0.32, 0.8], [0.68, 0.8]]) * [
        x2 - x,
        y2 - y,
    ] + [x, y]


def test_first_frame_body_support_and_static_cache_cannot_block_later_person():
    guard = FaceProposalGuard()
    box = np.array([400, 150, 430, 190])
    kps = points(box)
    for at in (1, 2, 3):
        accepted, reason = guard.accept(box, 0.90, kps, (720, 1280), [], at)
        assert not accepted
    assert reason == "stationary_background"
    assert guard.accept(box, 0.90, kps, (720, 1280), [[380, 140, 480, 400]], 4) == (
        True,
        "body_supported",
    )
    assert not guard.background


def test_close_edge_face_allowed_without_body_but_small_background_not_allowed():
    guard = FaceProposalGuard()
    box = np.array([0, 20, 240, 280])
    assert guard.accept(box, 0.9, points(box), (720, 1280), [], 1)[0]
    box = np.array([400, 200, 430, 240])
    assert not guard.accept(box, 0.9, points(box), (720, 1280), [], 2)[0]


def test_body_and_static_cache_never_override_bad_anatomy():
    guard = FaceProposalGuard()
    box = np.array([100, 80, 150, 140])
    kps = points(box)
    kps[2, 1] = 70
    assert guard.accept(box, 0.99, kps, (720, 1280), [[80, 60, 200, 500]], 1) == (
        False,
        "invalid_anatomy",
    )


def test_unsupported_proposal_never_published_or_embedded():
    model, _, calls = scheduler()
    model.settings.person_detection_enabled = True
    box = np.array([300, 200, 340, 250])
    model.engine.detect_faces = lambda f: [(box, 0.9, points(box))]
    tracker = Tracker(settings=model.settings)
    seen = []
    counts = Counter()
    people = model.analyze(
        np.zeros((720, 1280, 3), np.uint8),
        [],
        counts=counts,
        tracker=tracker,
        at=1,
        on_progress=lambda people, stage: seen.extend(p.get("face_box") for p in people),
    )
    assert people == [] and calls == [] and seen == []
    assert counts["proposal_no_body_support"] == 1


def test_valid_unknown_face_is_visible_on_first_detection_progress_not_after_matching():
    model, _, calls = scheduler()
    tracker = Tracker(settings=model.settings)
    source = frame(np.zeros((120, 120, 3), np.uint8), 1)
    snapshots = []
    model.analyze(
        np.zeros((120, 120, 3), np.uint8),
        [],
        tracker=tracker,
        at=1,
        on_progress=lambda people, stage: snapshots.append(
            detection_overlay({**source, "shape": (120, 120, 3)}, people, tracker, {}, stage)
        ),
    )
    assert snapshots[0]["stage"] == "detected" and snapshots[0]["labels"]
    preview = PreviewTracker(min_hits=5)
    assert preview.render(source, snapshots[0])["labels"]
    assert calls == []  # empty gallery intentionally avoids recognition work


def test_cache_bounded_and_expiring():
    guard = FaceProposalGuard()
    for i in range(160):
        box = np.array([200 + i * 8, 100, 205 + i * 8, 107])
        guard.accept(box, 0.9, points(box), (720, 2000), [], i * 0.01)
    assert len(guard.background) <= 128
    box = np.array([400, 150, 430, 190])
    guard.accept(box, 0.9, points(box), (720, 2000), [], 60)
    assert len(guard.background) == 1


def test_no_extra_display_confirmation_for_unknown_body_supported_face():
    source = frame(scene(), 1)
    metadata = analysis(source)
    metadata["persons"][0]["label"].update(name="Scanning...", confirmed=False, locked=False)
    assert PreviewTracker(min_hits=3).render(source, metadata)["labels"]


def test_support_proposals_do_not_change_public_person_count():
    from types import SimpleNamespace

    from workledger.vision.person_detector import PersonDetector

    detector = PersonDetector.__new__(PersonDetector)
    detector.height = detector.width = 416
    detector.threshold = 0.55
    detector.input = "images"
    boxes = np.array([[10, 10, 60, 150], [200, 10, 250, 150]], float)
    values = np.zeros((2, 85), np.float32)
    values[:, :2] = (boxes[:, :2] + boxes[:, 2:]) / 2 / 8
    values[:, 2:4] = np.log((boxes[:, 2:] - boxes[:, :2]) / 8)
    values[:, 4] = 1
    values[:, 5] = [0.9, 0.4]
    detector.grid = np.zeros((2, 2))
    detector.stride = np.full((2, 1), 8)
    detector.session = SimpleNamespace(run=lambda *_: [values[None]])
    assert len(detector.detect(np.zeros((416, 416, 3), np.uint8))) == 1
    assert len(detector.face_support_boxes) == 2
