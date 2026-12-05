"""Architecture fixes: exact embedding compatibility, recovery and durable event flow."""

import asyncio
import json
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime

import cv2
import numpy as np
import pytest
from sqlalchemy import func, select, text
from test_door_attendance_e2e import configure, wait_until
from test_door_history import make_event
from test_door_zones import door_client as door_client
from test_preview import analysis, frame, scene, scheduler

from workledger.models import DoorCrossing, DoorFaceEvidence, SourceEvent
from workledger.vision import camera_clock
from workledger.vision.commit_stream import notifications
from workledger.vision.door_service import DoorZoneService
from workledger.vision.pose_matcher import PoseAdaptiveMatcher
from workledger.vision.preview import PreviewTracker
from workledger.vision.providers import GalleryCompatibleSession
from workledger.vision.tracking import Tracker


def test_coreml_recognizer_returns_exact_cpu_reference_and_falls_back():
    expected = np.ones((1, 512), np.float32)

    class Session:
        fail = False

        def run(self, *_args, **_kwargs):
            if self.fail:
                raise RuntimeError("test failure")
            return [expected + np.float32(0.000001)]

    gpu = Session()
    cpu = type("CPU", (), {"run": lambda *args, **kwargs: [expected.copy()]})()
    report = {}
    session = GalleryCompatibleSession(gpu, cpu, report)
    assert np.array_equal(session.run(None, {})[0], expected)
    assert report["cpu_reference_returns"] == 1
    gpu.fail = True
    assert np.array_equal(session.run(None, {})[0], expected)
    assert report["executing"] == ["CPUExecutionProvider"]


def person(employee=None, body=True, **extra):
    value = {
        "box": [100, 50, 200, 250],
        "person_detected": body,
        "employee_id": employee,
        "method": "face" if employee else "unknown",
        "score": 0.8 if employee else 0,
        "face_vector": np.eye(1, 512, dtype=np.float32)[0] if employee else None,
    }
    value.update(extra)
    return value


def test_fresh_face_lock_binds_to_unique_body_not_transient_face_id():
    tracker = Tracker()
    body = person()
    face = person("one", body=False, box=[120, 70, 170, 120], face_box=[120, 70, 170, 120])
    result = tracker.update([body, face], 1)
    assert len(result) == 1
    assert result[0].latest["person_detected"] and result[0].is_locked
    assert result[0].locked_employee_id == "one" and result[0].box == [100, 50, 200, 250]
    assert result[0].latest["face_box"] == [120, 70, 170, 120]


def test_ambiguous_bodies_cannot_receive_a_face_lock():
    tracker = Tracker()
    result = tracker.update(
        [
            person(),
            person(),
            person("one", body=False, box=[120, 70, 170, 120], face_box=[120, 70, 170, 120]),
        ],
        1,
    )
    assert all(not track.is_locked for track in result if track.latest["person_detected"])


def test_reliable_body_recovery_clears_reverification_without_face_embedding():
    tracker = Tracker()
    current = tracker.update([person("one", face_box=[120, 70, 170, 120])], 1)[0]
    reference = np.ones(256, np.float32)
    current.body_vector = reference
    returned = person()
    tracker.associate(
        [returned], 4.5, appearance=lambda candidate: candidate.update(body=reference.copy())
    )
    assert returned["_body_identity_verified"]
    recovered = tracker.update([returned], 4.5)[0]
    assert recovered.id == current.id and recovered.locked_employee_id == "one"
    assert not recovered.needs_reverification and recovered.is_locked


def test_locked_body_gets_reid_seed_even_without_three_fresh_face_hits():
    model, vector, calls = scheduler()
    model.settings.person_detection_enabled = True
    tracker = Tracker()
    model._people = lambda _: [person(face_box=None)]
    # Omit face_box until detector assigns it.
    model._people = lambda _: [{k: v for k, v in person().items() if k != "face_box"}]

    class Reid:
        def output(self, _):
            return "embedding"

        def __call__(self, _):
            return {"embedding": np.ones((1, 256), np.float32)}

    model.reid_model = Reid()
    image = np.zeros((280, 240, 3), np.uint8)
    # Match stub detector face to this body unambiguously.
    model.engine.detect_faces = lambda _: [
        (
            np.array([120.0, 70.0, 170.0, 120.0]),
            0.99,
            np.array([[133, 85], [157, 85], [145, 97], [135, 110], [155, 110]]),
        )
    ]
    matcher = PoseAdaptiveMatcher(["one"], [vector])
    for at in (1, 1.1):
        tracks = tracker.update(
            model.analyze(image, [], tracker=tracker, at=at, role="entry", matcher=matcher), at
        )
    assert tracks[0].is_locked and tracks[0].body_vector is not None
    assert len(calls) == 1


def test_face_disappears_without_stale_box_but_identity_memory_survives():
    preview = PreviewTracker()
    source = frame(scene(), 10)
    metadata = analysis(source)
    metadata["persons"][0]["label"].update(employee_id="one", locked=True)
    preview.render(source, metadata)
    removed = scene()
    removed[50:270, 90:230] = 0
    for at in (10.1, 10.2, 10.3, 10.4):
        result = preview.render(frame(removed, at), metadata)
    assert not result["labels"]
    assert preview.entities[1]["label"]["employee_id"] == "one"


@pytest.mark.parametrize("status,employee_known", [("confirmed", True), ("review", False)])
def test_restart_replays_durable_crossing_once_with_permanent_image(
    door_client, status, employee_known
):
    client, camera, employee = door_client
    runtime, cfg = configure(client, camera)
    event = make_event(cfg, employee if employee_known else None)
    _, encoded = cv2.imencode(".jpg", np.full((112, 112, 3), 90, np.uint8))
    jpeg = encoded.tobytes()
    event.update(status=status, face_jpeg=jpeg, face_preview_kind="aligned")
    runtime.doors.journal.put(event)  # Simulate exit before the writer committed.
    disk = next(runtime.doors.journal.root.glob("*.event")).read_bytes()
    assert b"employee_id" not in disk and jpeg not in disk
    restored = DoorZoneService(runtime.factory, runtime.store)
    runtime.doors = restored
    restored.start()
    try:

        def done():
            rows = client.get(f"/api/v1/local/cameras/{camera}/door-crossings").json()
            return rows if len(rows) == 1 and not restored.outbox else None

        row = wait_until(done)[0]
        runtime.store.purge_evidence([camera], time.time() + 100000)
        assert client.get(row["face_preview_url"]).content == jpeg
        with runtime.factory() as db:
            assert db.scalar(select(func.count()).select_from(SourceEvent)) == 1
            assert db.get(DoorFaceEvidence, event["id"]).jpeg != jpeg
            assert db.execute(text("pragma journal_mode")).scalar() == "wal"
        assert not list(restored.journal.root.glob("*.event"))
        restored.journal.put(event)  # Simulate commit succeeded but acknowledgement did not.
    finally:
        restored.shutdown()
    again = DoorZoneService(runtime.factory, runtime.store)
    runtime.doors = again
    again.start()
    try:
        wait_until(lambda: not list(again.journal.root.glob("*.event")))
        with runtime.factory() as db:
            assert db.scalar(select(func.count()).select_from(DoorCrossing)) == 1
            assert db.scalar(select(func.count()).select_from(SourceEvent)) == 1
    finally:
        again.shutdown()


def test_legacy_face_is_copied_to_business_db_without_erasing_local_history(door_client):
    client, camera, employee = door_client
    runtime, cfg = configure(client, camera)
    event = make_event(cfg, employee)
    runtime.doors.persist(event)
    jpeg = b"legacy-jpeg-bytes"
    runtime.store.put_evidence(event["id"], cfg["company_id"], camera, event["occurred_at"], jpeg)
    with runtime.factory() as db:
        row = db.get(DoorCrossing, event["id"])
        row.details = {**row.details, "has_face_preview": True}
        db.commit()
    runtime.doors.backfill_previews()
    runtime.store.purge_evidence([camera], time.time() + 100000)
    row = client.get(f"/api/v1/local/cameras/{camera}/door-crossings").json()[0]
    assert client.get(row["face_preview_url"]).content == jpeg


def test_historical_filter_and_commit_notification_use_saved_rows(door_client):
    client, camera, employee = door_client
    runtime, cfg = configure(client, camera)

    async def disconnected():
        return False

    async def check():
        stream = notifications(
            runtime.factory, cfg["company_id"], cfg["site_id"], disconnected, interval=0.001
        )
        before = await anext(stream)
        runtime.doors.persist(make_event(cfg, employee))
        after = await asyncio.wait_for(anext(stream), 2)
        assert before != after
        await stream.aclose()

    asyncio.run(check())
    base = f"/api/v1/local/cameras/{camera}/door-crossings"
    assert len(client.get(base, params={"day": "2026-12-01"}).json()) == 1
    assert client.get(base, params={"day": "2026-12-02"}).json() == []
    assert len(client.get(base).json()) == 1
    assert (
        client.get("/api/v1/local/door-events", params={"site_id": "foreign-site"}).status_code
        == 404
    )


def test_camera_sync_sets_utc_and_verifies_without_exposing_secrets(monkeypatch):
    moment = datetime(2026, 12, 5, 6, 7, 8, tzinfo=UTC)
    calls = []

    def soap(url, action, body, user, password):
        calls.append(action)
        if action.endswith("SetSystemDateAndTime"):
            assert "<tt:Year>2026</tt:Year>" in body
            return ET.fromstring("<ok/>")
        return ET.fromstring(
            "<r><UTCDateTime><Time><Hour>6</Hour><Minute>7</Minute><Second>8</Second></Time><Date><Year>2026</Year><Month>12</Month><Day>5</Day></Date></UTCDateTime></r>"
        )

    monkeypatch.setattr(camera_clock, "soap", soap)
    result = camera_clock.sync_clock(
        {"host": "192.168.0.64", "username": "ipcam", "password": "secret"}, moment
    )
    assert result["status"] == "synced" and result["drift_seconds"] == 0
    assert "secret" not in json.dumps(result) and len(calls) == 2


def test_isapi_clock_fallback_preserves_camera_timezone(monkeypatch):
    moment = datetime(2026, 12, 5, 6, 7, 8, tzinfo=UTC)
    monkeypatch.setattr(
        camera_clock, "soap", lambda *_: (_ for _ in ()).throw(ValueError("clock auth"))
    )
    current = ET.fromstring(
        "<Time><timeMode>manual</timeMode><localTime>2000-01-02T00:00:00+06:00</localTime><timeZone>CST-6:00:00</timeZone></Time>"
    )

    def request(config, method, body=None):
        nonlocal current
        if method == "PUT":
            current = ET.fromstring(body)
            assert current.find("timeZone").text == "CST-6:00:00"
            assert current.find("localTime").text == "2026-12-05T12:07:08+06:00"
            return ET.fromstring("<ResponseStatus><statusCode>1</statusCode></ResponseStatus>")
        return current

    monkeypatch.setattr(camera_clock, "_isapi", request)
    result = camera_clock.sync_clock({"host": "192.168.0.64", "password": "secret"}, moment)
    assert result == {"status": "synced", "method": "ISAPI", "drift_seconds": 0}


def test_camera_sync_failures_are_sanitized_and_do_not_change_server_time(monkeypatch):
    def fail(*_):
        raise PermissionError("secret-url")

    monkeypatch.setattr(camera_clock, "soap", fail)
    monkeypatch.setattr(camera_clock, "_isapi", fail)
    result = camera_clock.sync_clock({"host": "192.168.0.64", "password": "secret"})
    assert result["status"] == "failed" and "secret" not in json.dumps(result)
    with pytest.raises(ValueError):
        camera_clock.sync_clock({"host": "127.0.0.1"})
