"""Paginated doorway history, private face evidence and intraday attendance."""

from datetime import UTC, datetime
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from test_door_attendance_e2e import configure
from test_door_zones import door_client as door_client
from test_door_zones import feed
from test_preview import analysis, frame, scene

from workledger.vision.door_crossing import DoorCrossingEngine
from workledger.vision.preview import PreviewTracker


def make_event(cfg, person):
    event = feed(DoorCrossingEngine(), cfg, [0.15, 0.15, 0.45, 0.45, 0.75, 0.75])[0]
    event.update(employee_id=person, occurred_at=datetime(2026, 12, 1, 9, tzinfo=UTC).timestamp())
    return event


def test_all_statuses_page_without_omissions_or_duplicates(door_client):
    client, camera, person = door_client
    runtime, cfg = configure(client, camera)
    original = make_event(cfg, person)
    expected = set()
    for index in range(113):
        identifier = str(uuid4())
        event = {
            **original,
            "id": identifier,
            "status": ["confirmed", "pending", "review"][index % 3],
        }
        if index % 3:
            event["employee_id"] = None
        runtime.doors.persist(event)
        expected.add(identifier)
    base = f"/api/v1/local/cameras/{camera}/door-crossings"
    found, before, ordering, statuses = [], None, [], set()
    seen_cursors = set()
    while True:
        params = {"page": "true", "limit": 25}
        if before:
            params["before"] = before
        response = client.get(base, params=params)
        assert response.status_code == 200, response.text
        page = response.json()
        assert page["total"] == 113
        for row in page["items"]:
            found.append(row["id"])
            ordering.append((row["occurred_at"], row["id"]))
            statuses.add(row["status"])
            if row["status"] == "confirmed":
                assert row["employee_name"] and row["employee_code"]
        before = page["next_cursor"]
        if not before:
            break
        assert before not in seen_cursors, page
        seen_cursors.add(before)
    assert len(found) == len(set(found)) == 113 and set(found) == expected
    assert ordering == sorted(ordering, reverse=True)
    assert statuses == {"confirmed", "pending", "review"}
    assert client.get(base, params={"before": "invalid"}).status_code == 422
    # Existing clients still receive a list.
    assert isinstance(client.get(base).json(), list)


def test_unknown_and_employee_crossings_keep_private_encrypted_face_previews(door_client):
    client, camera, person = door_client
    runtime, cfg = configure(client, camera)
    image = np.zeros((112, 112, 3), np.uint8)
    image[:, :, 0] = 200  # BGR preservation, independent of recognizer.
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    jpeg = encoded.tobytes()
    event = make_event(cfg, person)
    for employee, status in [(person, "confirmed"), (None, "review")]:
        current = {
            **event,
            "id": str(uuid4()),
            "employee_id": employee,
            "status": status,
            "face_jpeg": jpeg,
            "face_preview_kind": "aligned",
        }
        runtime.doors.persist(current)
        base = f"/api/v1/local/cameras/{camera}/door-crossings"
        rows = client.get(base).json()
        row = next(row for row in rows if row["id"] == current["id"])
        assert row["face_preview_url"] and row["face_preview_kind"] == "aligned"
        response = client.get(row["face_preview_url"])
        assert response.status_code == 200 and response.content == jpeg
        assert response.headers["cache-control"] == "no-store"
        assert runtime.store.evidence(current["id"], "another-company") is None
        with runtime.store.db() as db:
            stored = db.execute(
                "SELECT jpeg FROM evidence WHERE event_id=?", (current["id"],)
            ).fetchone()[0]
            assert stored != jpeg  # ciphertext at rest
        assert (
            client.get(row["face_preview_url"].replace(current["id"], "missing")).status_code == 404
        )
    client.cookies.clear()
    assert client.get(row["face_preview_url"]).status_code == 401


def test_preview_produces_a_face_crop_for_unidentified_person():
    preview = PreviewTracker()
    source = frame(scene(), 1)
    preview.render(source, analysis(source))
    observation = preview.door_observations(1, 3)[0]
    assert observation["employee_id"] is None
    crop = cv2.imdecode(np.frombuffer(observation["face_jpeg"], np.uint8), cv2.IMREAD_COLOR)
    assert crop.shape == (112, 112, 3)


def test_early_out_and_reentry_update_daily_attendance_immediately(door_client):
    client, camera, person = door_client
    runtime, cfg = configure(client, camera)
    original = make_event(cfg, person)
    first, last_out = None, None
    for hour, kind in [(9, "entry"), (10, "exit"), (11, "entry"), (12, "exit")]:
        at = datetime(2026, 12, 1, hour, tzinfo=ZoneInfo("Asia/Dhaka"))
        event = {**original, "id": str(uuid4()), "kind": kind, "occurred_at": at.timestamp()}
        runtime.doors.persist(event)
        rows = client.get(
            "/api/v1/attendance", params={"site_id": cfg["site_id"], "day": "2026-12-01"}
        ).json()["rows"]
        row = next(row for row in rows if row["employee"]["id"] == person)
        if first is None:
            first = row["first_in"]
        assert row["first_in"] == first
        if kind == "exit":
            last_out = row["last_out"]
            assert datetime.fromisoformat(last_out).astimezone(ZoneInfo("Asia/Dhaka")).hour == hour
        assert row["last_out"] == last_out
        assert row["live_status"] == ("inside" if kind == "entry" else "outside")
    assert row["event_count"] == 4 and row["trip_count"] == 2


def test_unknown_traversal_uses_recent_face_even_when_destination_has_no_face(door_client):
    client, camera, person = door_client
    runtime, cfg = configure(client, camera)
    # Keep actual config scope while using a deterministic, valid observation time.
    base = datetime(2026, 12, 1, 9, tzinfo=UTC).timestamp()
    _, encoded = cv2.imencode(".jpg", np.full((112, 112, 3), 120, np.uint8))
    jpeg = encoded.tobytes()
    for index, x in enumerate([0.15, 0.15, 0.45, 0.45, 0.75, 0.75]):
        at = base + index * 0.2
        observation = {
            "track_id": "visitor",
            "foot": [x, 0.5],
            "torso": [x, 0.5],
            "reliable": True,
            "employee_id": None,
            "needs_reverification": True,
        }
        if index == 0:
            observation.update(face_jpeg=jpeg, face_preview_at=at, face_preview_kind="aligned")
        runtime.doors.observe(camera, [observation], at)
    assert len(runtime.doors.outbox) == 1
    event = next(iter(runtime.doors.outbox.values()))
    assert event["status"] == "pending" and event["face_jpeg"] == jpeg
    runtime.doors.persist(event)
    row = client.get(f"/api/v1/local/cameras/{camera}/door-crossings").json()[0]
    assert row["employee_name"] is None and client.get(row["face_preview_url"]).content == jpeg


def test_image_storage_failure_does_not_drop_attendance(door_client, monkeypatch):
    client, camera, person = door_client
    runtime, cfg = configure(client, camera)

    def fail(*args):
        raise OSError("test image store failure")

    monkeypatch.setattr(runtime.store, "put_evidence", fail)
    event = {**make_event(cfg, person), "face_jpeg": b"test-image"}
    runtime.doors.persist(event)
    row = client.get(f"/api/v1/local/cameras/{camera}/door-crossings").json()[0]
    assert row["status"] == "confirmed" and row["face_preview_url"] is None
