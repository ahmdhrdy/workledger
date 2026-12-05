"""Reject fan-like proposals before first-frame publication, without body models."""

from types import SimpleNamespace

import numpy as np
import pytest

from workledger.config import Settings
from workledger.vision.face_align import live_geometry
from workledger.vision.face_proposals import FaceProposalGuard

BOX = np.array([100, 100, 200, 220], float)
GOOD = np.array([[125, 130], [175, 130], [150, 160], [130, 195], [170, 195]], float)


def test_default_threshold_rejects_screenshot_score_before_any_track():
    assert Settings(_env_file=None).live_detection_threshold == 0.58
    assert (
        FaceProposalGuard().accept(BOX, 0.52, GOOD, (720, 1280), [], 1, face_only=True)[1]
        == "below_detection_threshold"
    )


@pytest.mark.parametrize("kind", ["eyes", "nose_above_eyes", "mouth_above_nose", "aspect"])
def test_fan_clustered_or_inverted_geometry_rejected(kind):
    points = GOOD.copy()
    box = BOX.copy()
    if kind == "eyes":
        points[0] = [147, 130]
        points[1] = [153, 130]
    if kind == "nose_above_eyes":
        points[2, 1] = 120
    if kind == "mouth_above_nose":
        points[3:, 1] = 155
    if kind == "aspect":
        box = np.array([100, 100, 300, 220])
    assert not live_geometry(points, box)


def test_valid_anatomy_visible_on_first_pass_without_body_support():
    guard = FaceProposalGuard()
    image = np.zeros((720, 1280, 3), np.uint8)
    assert guard.accept(BOX, 0.85, GOOD, image.shape, [], 1, face_only=True, frame=image)[0]


def proposal(identifier, x=0, score=0.75, employee=None):
    return {
        "_track_id": identifier,
        "face_box": (BOX + [x, 0, x, 0]).tolist(),
        "detection_score": score,
        "employee_id": employee,
    }


def test_three_distinct_oscillating_unknown_spawns_mute_region_without_iou95():
    guard = FaceProposalGuard()
    tracker = SimpleNamespace(tracks={})
    for identifier, x in [(1, 0), (2, 18), (3, -12)]:
        accepted, blocked = guard.observe_tracks(
            [proposal(identifier, x)], tracker, (720, 1280), identifier
        )
    assert not accepted and blocked
    assert guard.in_hotspot(BOX, (720, 1280), 3)
    assert not guard.in_hotspot(BOX, (720, 1280), 19)


def test_repeated_same_track_is_not_three_spawn_hotspot_and_cross_room_motion_excluded():
    guard = FaceProposalGuard()
    tracker = SimpleNamespace(tracks={})
    for t in range(1, 5):
        guard.observe_tracks([proposal(1)], tracker, (720, 1280), t)
    assert not guard.hotspots
    guard.observe_tracks([proposal(1, 200)], tracker, (720, 1280), 5)
    guard.observe_tracks([proposal(2, 200)], tracker, (720, 1280), 6)
    guard.observe_tracks([proposal(3, 200)], tracker, (720, 1280), 7)
    assert not guard.hotspots


def test_matched_or_locked_identity_clears_hotspot_and_keeps_name():
    guard = FaceProposalGuard()
    tracker = SimpleNamespace(tracks={})
    for t in (1, 2, 3):
        guard.observe_tracks([proposal(t)], tracker, (720, 1280), t)
    assert guard.hotspots
    tracker.tracks[4] = SimpleNamespace(is_locked=True)
    accepted, blocked = guard.observe_tracks([proposal(4, employee="one")], tracker, (720, 1280), 4)
    assert accepted and not blocked and not guard.hotspots


def test_hotspot_hides_carried_unknown_rectangle_but_not_locked_employee():
    from test_preview import analysis, frame, scene

    from workledger.vision.preview import PreviewTracker

    source = frame(scene(), 1)
    metadata = analysis(source)
    metadata["persons"][0]["label"].update(locked=False, confirmed=False, detection_score=0.75)
    metadata["background_hotspots"] = [{"center": [155 / 640, 115 / 640], "radius": 0.12}]
    assert not PreviewTracker().render(source, metadata)["labels"]
    metadata["persons"][0]["label"].update(locked=True, confirmed=True, employee_id="one")
    assert PreviewTracker().render(source, metadata)["labels"]
