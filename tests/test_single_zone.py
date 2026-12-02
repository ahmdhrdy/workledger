"""Single-zone arrival, adaptive geometry, body counting and attendance regressions."""

from datetime import UTC, datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from sqlalchemy import select
from test_door_attendance_e2e import configure, locked, wait_until
from test_door_zones import config, payload
from test_door_zones import door_client as door_client
from test_preview import analysis, frame, scene

from workledger.models import CameraDoorZone
from workledger.vision.door_crossing import DoorCrossingEngine, DoorZoneInput
from workledger.vision.person_detector import PersonDetector
from workledger.vision.preview import PreviewTracker


def single(**extra):
    cfg = config(mode="single", anchor="adaptive", single_direction="entry", **extra)
    cfg["zones"] = cfg["zones"][:1]
    return cfg


def observe(x, at, **extra):
    result = locked(x, at, adaptive=[x, 0.5])
    result.update(extra)
    return result


def test_single_polygon_default_and_legacy_directional_compatibility():
    data = payload()
    data["zones"] = data["zones"][:1]
    data.pop("anchor")
    new = DoorZoneInput(**data)
    assert new.mode == "single" and new.anchor == "adaptive"
    assert DoorZoneInput(**payload()).mode == "directional"
    with pytest.raises(ValueError):
        DoorZoneInput(**{**data, "mode": "directional"})


def test_arrival_logs_once_until_reliably_outside_and_cooldown_elapsed():
    engine, cfg = DoorCrossingEngine(), single(cooldown_ms=1500)
    events = []
    for at, x in [
        (1, 0.15),
        (1.2, 0.15),
        (1.4, 0.15),
        (2, 0.15),
        (2.2, 0.99),
        (2.4, 0.99),
        (3, 0.15),
        (3.2, 0.15),
    ]:
        events += engine.observe("camera", cfg, [observe(x, at)], at)
    assert len(events) == 2 and all(e["status"] == "confirmed" for e in events)
    assert events[0]["occurred_at"] == 1 and events[1]["occurred_at"] == 3


def test_unreliable_frames_do_not_rearm_an_inside_person():
    engine, cfg = DoorCrossingEngine(), single(cooldown_ms=0)
    events = []
    for at, x, reliable in [
        (1, 0.15, True),
        (1.2, 0.15, True),
        (1.5, 0.99, False),
        (2, 0.99, False),
        (2.2, 0.15, True),
    ]:
        events += engine.observe("camera", cfg, [observe(x, at, reliable=reliable)], at)
    assert len(events) == 1


def test_unknown_arrival_is_pending_then_face_lock_confirms_same_event():
    engine, cfg = DoorCrossingEngine(), single()
    for at in (1, 1.2):
        events = engine.observe(
            "camera", cfg, [observe(0.15, at, employee_id=None, face_lock_employee_id=None)], at
        )
    assert len(events) == 1 and events[0]["status"] == "pending"
    confirmed = engine.observe("camera", cfg, [observe(0.15, 1.4)], 1.4)
    assert confirmed[0]["id"] == events[0]["id"] and confirmed[0]["status"] == "confirmed"


@pytest.mark.parametrize(
    "rule,role,expected",
    [("entry", "exit", "entry"), ("exit", "entry", "exit"), ("camera", "exit", "exit")],
)
def test_single_direction_rules(rule, role, expected):
    engine, cfg = DoorCrossingEngine(), single()
    cfg.update(single_direction=rule, camera_role=role)
    for at in (1, 1.2):
        result = engine.observe("camera", cfg, [observe(0.15, at)], at)
    assert result[0]["kind"] == expected


def test_single_alternating_visits_commit_and_refresh_attendance_before_shift_end(door_client):
    client, camera, employee = door_client
    runtime, previous = configure(client, camera)
    body = payload(
        expected_version=1, mode="single", single_direction="alternate", anchor="adaptive"
    )
    body["zones"] = body["zones"][:1]
    assert client.put(f"/api/v1/local/cameras/{camera}/door-zone", json=body).status_code == 200
    with client.app.state.session_factory() as db:
        zone = db.scalar(select(CameraDoorZone).where(CameraDoorZone.camera_id == camera))
        zone.updated_at = datetime(2020, 1, 1, tzinfo=UTC)
        db.commit()
    runtime.doors.refresh()
    runtime.doors.start()
    first = None
    last_out = None
    try:
        for index, hour in enumerate((9, 10, 11, 12)):
            base = datetime(2026, 12, 1, hour, tzinfo=ZoneInfo("Asia/Dhaka")).timestamp()
            for dt, x in [(0, 0.99), (0.2, 0.99), (0.4, 0.15), (0.6, 0.15)]:
                at = base + dt
                runtime.doors.observe(camera, [locked(x, at, employee, adaptive=[x, 0.5])], at)

            def committed():
                logs = client.get(f"/api/v1/local/cameras/{camera}/door-crossings").json()
                return (
                    logs
                    if len(logs) == index + 1
                    and runtime.doors.status(camera)["pending_writes"] == 0
                    else None
                )

            logs = wait_until(committed)
            assert logs[0]["direction"] == ("IN" if index % 2 == 0 else "OUT")
            rows = client.get(
                "/api/v1/attendance", params={"site_id": previous["site_id"], "day": "2026-12-01"}
            ).json()["rows"]
            row = next(row for row in rows if row["employee"]["id"] == employee)
            first = first or row["first_in"]
            assert row["first_in"] == first
            if index % 2:
                last_out = row["last_out"]
                assert (
                    datetime.fromisoformat(last_out).astimezone(ZoneInfo("Asia/Dhaka")).hour == hour
                )
            assert row["last_out"] == last_out
            assert row["live_status"] == ("inside" if index % 2 == 0 else "outside")
            if index == 0:
                # Losing all in-memory passage state must not reset alternating direction.
                with runtime.doors.lock:
                    runtime.doors.engine = DoorCrossingEngine()
        assert row["trip_count"] == 2
    finally:
        runtime.doors.shutdown()


def test_adaptive_anchor_stays_on_visible_torso_and_does_not_guess_hidden_feet():
    preview = PreviewTracker()
    source = frame(scene(), 1)
    preview.render(source, analysis(source))
    full = preview.door_observations(1, 3)[0]
    assert full["adaptive"][1] < full["foot"][1]
    metadata = analysis(frame(scene(), 2))
    metadata["persons"][0]["box"] = [100, 60, 220, 180]
    preview._seed(metadata)
    occluded = preview.door_observations(2, 3)[0]
    assert 0.2 <= occluded["adaptive"][1] <= 0.5


def test_count_excludes_face_only_duplicates_and_stale_bodies_but_keeps_stationary():
    preview = PreviewTracker()

    def entity(box, face=None, detected=10, body=True):
        return {
            "box": np.array(box, float),
            "face": face,
            "person_detected": body,
            "detected_at": detected,
            "body_tracked_at": 10,
        }

    preview.entities = {
        1: entity([10, 10, 100, 200]),
        2: entity([11, 10, 101, 200]),
        3: entity([200, 10, 300, 200]),
        4: entity([400, 10, 450, 80], body=False),
        5: entity([500, 10, 600, 200], detected=7),
    }
    assert preview.active_people(10) == 2
    assert preview.active_people(10.3) == 0


def test_yolox_filters_weak_skinny_and_duplicate_boxes_without_motion_requirement():
    detector = PersonDetector.__new__(PersonDetector)
    detector.height = detector.width = 416
    detector.threshold = 0.55
    detector.input = "images"
    boxes = np.array(
        [
            [10, 10, 50, 110],
            [11, 10, 51, 110],
            [120, 10, 130, 200],
            [200, 10, 250, 110],
            [300, 10, 350, 110],
        ],
        float,
    )
    values = np.zeros((5, 85), np.float32)
    values[:, :2] = (boxes[:, :2] + boxes[:, 2:]) / 2 / 8
    values[:, 2:4] = np.log((boxes[:, 2:] - boxes[:, :2]) / 8)
    values[:, 4] = 1
    values[:, 5] = [0.9, 0.8, 0.9, 0.9, 0.5]
    detector.grid, detector.stride = np.zeros((5, 2)), np.full((5, 1), 8)
    detector.session = SimpleNamespace(run=lambda *_: [values[None]])
    assert len(detector.detect(np.zeros((416, 416, 3), np.uint8))) == 2


def test_new_analysis_refreshes_body_presence_and_face_evidence_metadata():
    preview = PreviewTracker()
    source = frame(scene(), 10)
    preview.render(source, analysis(source))
    newer = frame(scene(), 10.2)
    preview.render(newer, analysis(newer))
    assert preview.entities[1]["face_preview_at"] == 10.2
    metadata = analysis(frame(scene(), 10.4))
    metadata["persons"][0]["person_detected"] = False
    preview.render(frame(scene(), 10.4), metadata)
    assert preview.active_people(10.4) == 0
