"""Display filtering never changes recognition metadata or doorway observations."""

import copy

import pytest
from test_preview import analysis, frame, scene

from workledger.vision.preview import PreviewTracker


def unconfirmed(source, landmarks=None):
    metadata = analysis(source)
    person = metadata["persons"][0]
    person["label"] = {"name": "Unknown", "locked": False, "confirmed": False}
    person["face_landmarks"] = landmarks
    return metadata


def test_unknown_rectangle_needs_two_sources_not_repeated_polls_or_revisions():
    preview = PreviewTracker()
    first = frame(scene(), 1)
    metadata = unconfirmed(first)
    saved = copy.deepcopy(metadata)
    assert preview.render(first, metadata)["labels"] == []
    for _ in range(4):
        assert preview.render(first, metadata)["labels"] == []
    revised = {**metadata, "revision": 1}
    assert preview.render(first, revised)["labels"] == []
    assert metadata == saved
    # The hidden rectangle did not remove body observations used by door geometry.
    assert len(preview.door_observations(1, 3)) == 1
    second = frame(scene(), 1.2)
    assert len(preview.render(second, unconfirmed(second))["labels"]) == 1
    missing = frame(scene(), 1.4)
    assert preview.render(missing, analysis(missing, []))["labels"] == []
    returned = frame(scene(), 1.6)
    assert preview.render(returned, unconfirmed(returned))["labels"] == []


def test_valid_employee_match_keeps_previous_immediate_display():
    preview = PreviewTracker()
    source = frame(scene(), 1)
    metadata = unconfirmed(source)
    metadata["persons"][0]["label"].update(
        employee_id="person", locked=True, confirmed=True, name="Employee"
    )
    result = preview.render(source, metadata)
    assert result["labels"][0]["name"] == "Employee" and result["labels"][0]["width"] > 0


@pytest.mark.parametrize("nose_y,visible", [(110, True), (70, False), (145, False)])
def test_display_anatomy_allows_side_view_but_filters_reversed_vertical_order(nose_y, visible):
    preview = PreviewTracker()
    # Nose outside the horizontal eye span is a valid side-view layout.
    landmarks = [[130, 95], [155, 95], [175, nose_y], [155, 135], [180, 135]]
    for at in (1, 1.2):
        source = frame(scene(), at)
        result = preview.render(source, unconfirmed(source, landmarks))
    assert bool(result["labels"]) == visible


def test_display_confirmation_uses_model_id_not_changing_door_uuid():
    preview = PreviewTracker()
    first = frame(scene(), 1)
    preview.render(first, unconfirmed(first))
    previous_key = preview.entities[1]["door_track_id"]
    # A door-geometry handoff may change independently from the face track.
    preview.entities[1]["door_track_id"] = "replacement-door-id"
    second = frame(scene(), 1.2)
    result = preview.render(second, unconfirmed(second))
    assert result["labels"] and previous_key != "replacement-door-id"
    assert result["labels"][0]["name"] == "Unknown"


def test_anonymous_face_confirmation_survives_body_box_reassociation():
    preview = PreviewTracker()
    first = frame(scene(), 1)
    metadata = unconfirmed(first)
    metadata["persons"][0]["id"] = -1
    preview.render(first, metadata)
    old_key = preview.entities[-1]["door_track_id"]
    second = frame(scene(), 1.2)
    metadata = unconfirmed(second)
    metadata["persons"][0].update(id=-2, box=[0, 0, 350, 340])
    result = preview.render(second, metadata)
    assert result["labels"] and result["labels"][0]["name"] == "Unknown"
    # Only display confirmation crosses this handoff, never an employee label.
    assert not result["labels"][0].get("employee_id")
    assert preview.entities[-2]["door_track_id"] != old_key


def test_new_model_track_only_carries_display_confirmation_not_identity():
    preview = PreviewTracker()
    first = frame(scene(), 1)
    preview.render(first, unconfirmed(first))
    second = frame(scene(), 1.2)
    metadata = unconfirmed(second)
    metadata["persons"][0].update(id=7, box=[0, 0, 350, 340])
    result = preview.render(second, metadata)
    assert result["labels"] and result["labels"][0]["name"] == "Unknown"
    third = frame(scene(), 1.4)
    metadata = unconfirmed(third)
    metadata["persons"][0].update(id=7, box=[0, 0, 350, 340])
    result = preview.render(third, metadata)
    assert result["labels"] and not result["labels"][0].get("employee_id")
