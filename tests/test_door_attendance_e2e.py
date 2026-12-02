"""Door geometry -> background persistence -> live Attendance API regression tests."""

import time
from datetime import UTC, datetime
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import select
from test_door_zones import config, feed, obs, payload
from test_door_zones import door_client as door_client

from workledger.models import CameraDoorZone, DoorCrossing, Site, SourceEvent
from workledger.vision.door_crossing import DoorCrossingEngine


def locked(x, at, employee="person", **extra):
    return obs(
        x,
        at,
        verified=False,
        employee_id=employee,
        hits=1,
        face_lock_employee_id=employee,
        face_verified_at=max(0, at - 3600),
        confidence=0.64,
        body_box=[x - 0.1, 0.2, x + 0.1, 0.8],
        **extra,
    )


def test_reliable_prior_face_lock_confirms_without_three_new_door_samples():
    engine, cfg = DoorCrossingEngine(), config()
    events = []
    for index, x in enumerate([0.15, 0.15, 0.45, 0.45, 0.75, 0.75]):
        at = 1 + index * 0.2
        events += engine.observe("camera", cfg, [locked(x, at)], at)
    assert len(events) == 1 and events[0]["status"] == "confirmed"
    assert events[0]["reason"] == "verified_face_lock"


@pytest.mark.parametrize("gap,accepted", [(2.5, True), (2.501, False)])
def test_interpolation_has_hard_2_5_second_limit(gap, accepted):
    engine, cfg = DoorCrossingEngine(), config()
    engine.observe("camera", cfg, [locked(0.15, 1)], 1)
    engine.observe("camera", cfg, [locked(0.15, 1.2)], 1.2)
    result = engine.observe("camera", cfg, [locked(0.75, 1.2 + gap)], 1.2 + gap)
    assert bool(result) == accepted
    if accepted:
        assert result[0]["timestamp_precision"] == "interpolated"
        assert 1.2 < result[0]["occurred_at"] < 1.2 + gap


def test_segment_missing_transition_or_unreliable_lock_cannot_interpolate():
    cfg = config()
    # A and B are unchanged; the transition is away from the actual anchor path.
    cfg["zones"][1]["points"] = [[0.35, 0.05], [0.6, 0.05], [0.6, 0.15], [0.35, 0.15]]
    engine = DoorCrossingEngine()
    for at, x in [(1, 0.15), (1.2, 0.15), (2, 0.75)]:
        assert engine.observe("camera", cfg, [locked(x, at)], at) == []
    engine = DoorCrossingEngine()
    cfg = config()
    for at, x in [(1, 0.15), (1.2, 0.15), (2, 0.75)]:
        assert engine.observe("camera", cfg, [locked(x, at, identity_reliable=False)], at) == []


def test_reverse_traversals_rearm_cooldown_for_every_complete_trip():
    engine, cfg = DoorCrossingEngine(), config(cooldown_ms=1500)
    events = []
    for index, x in enumerate([0.15, 0.15, 0.75, 0.15, 0.75, 0.15]):
        at = 1 + index * 0.2
        events += engine.observe("camera", cfg, [locked(x, at)], at)
    assert [e["kind"] for e in events] == ["entry", "exit", "entry", "exit"]


def configure(client, camera):
    assert (
        client.put(f"/api/v1/local/cameras/{camera}/door-zone", json=payload()).status_code == 200
    )
    runtime = client.app.state.vision
    with client.app.state.session_factory() as db:
        row = db.scalar(select(CameraDoorZone).where(CameraDoorZone.camera_id == camera))
        row.updated_at = datetime(2020, 1, 1, tzinfo=UTC)
        site = db.get(Site, row.site_id)
        site.timezone = "Asia/Dhaka"
        site.shift_start = "09:00"
        db.commit()
    runtime.doors.refresh()
    return runtime, {**runtime.doors.config(camera), "effective_at": 0}


def wait_until(check, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(0.03)
    pytest.fail("Door background writer did not reach the expected state")


def test_repeated_sparse_trips_update_logs_and_daily_rollup_after_each_commit(door_client):
    client, camera, person = door_client
    runtime, cfg = configure(client, camera)
    runtime.doors.start()
    expected = []
    try:
        for index, (hour, start, end) in enumerate(
            [(9, 0.15, 0.75), (12, 0.75, 0.15), (13, 0.15, 0.75), (17, 0.75, 0.15)]
        ):
            base = datetime(2026, 12, 1, hour, tzinfo=ZoneInfo("Asia/Dhaka")).timestamp()
            for offset, x in [(0, start), (0.2, start), (0.4, start), (2, end)]:
                at = base + offset
                runtime.doors.observe(camera, [locked(x, at, person, reliable=offset != 0.4)], at)

            def committed():
                rows = client.get(f"/api/v1/local/cameras/{camera}/door-crossings").json()
                return (
                    rows
                    if len(rows) == index + 1 and not runtime.doors.status(camera)["pending_writes"]
                    else None
                )

            logs = wait_until(committed)
            last = max(logs, key=lambda row: row["occurred_at"])
            expected.append(last)
            assert last["status"] == "confirmed" and last["employee_id"] == person
            assert last["direction"] == ("IN" if index % 2 == 0 else "OUT")
            assert last["camera_id"] == camera and last["confidence"] == 0.64
            assert (
                last["timestamp"].endswith("+06:00")
                and last["timestamp_precision"] == "interpolated"
            )
            response = client.get(
                "/api/v1/attendance", params={"site_id": cfg["site_id"], "day": "2026-12-01"}
            )
            assert response.status_code == 200, response.text
            daily = next(row for row in response.json()["rows"] if row["employee"]["id"] == person)
            assert daily["first_in"] == expected[0]["occurred_at"]
            assert daily["event_count"] == index + 1 and daily["trip_count"] == (index + 1) // 2
            assert daily["last_out"] == (
                expected[index if index % 2 else index - 1]["occurred_at"] if index else None
            )
            assert daily["live_status"] == ("inside" if index % 2 == 0 else "outside")
        moments = [datetime.fromisoformat(row["occurred_at"]) for row in expected]
        inside_seconds = sum((moments[i + 1] - moments[i]).total_seconds() for i in (0, 2))
        assert daily["inside_minutes"] == int(inside_seconds // 60)
        assert daily["away_minutes"] == int((moments[2] - moments[1]).total_seconds() // 60)
        assert len(daily["trip_intervals"]) == 2
        with client.app.state.session_factory() as db:
            assert len(db.scalars(select(DoorCrossing)).all()) == 4
            assert len(db.scalars(select(SourceEvent)).all()) == 4
    finally:
        runtime.doors.shutdown()


def test_failed_event_does_not_block_valid_event_and_remains_visible_for_retry(door_client):
    client, camera, person = door_client
    runtime, cfg = configure(client, camera)
    event = feed(DoorCrossingEngine(), cfg, [0.15, 0.15, 0.45, 0.45, 0.75, 0.75])[0]
    event.update(employee_id=person, occurred_at=time.time())
    broken = {**event, "id": str(uuid4()), "zone_id": "missing-zone"}
    runtime.doors.outbox[broken["id"]] = broken
    runtime.doors.outbox[event["id"]] = event
    runtime.doors.start()
    try:
        wait_until(lambda: client.get(f"/api/v1/local/cameras/{camera}/door-crossings").json())
        status = wait_until(
            lambda: (
                runtime.doors.status(camera)
                if runtime.doors.status(camera)["writer_error"]
                else None
            )
        )
        assert status["last_failed_event"] == broken["id"] and status["retry_count"] >= 1
        assert broken["id"] in runtime.doors.outbox
    finally:
        runtime.doors.shutdown()


def test_expired_unverified_crossing_appears_in_identity_review_without_attendance(door_client):
    from workledger.domain import business_date

    client, camera, person = door_client
    runtime, cfg = configure(client, camera)
    event = feed(DoorCrossingEngine(), cfg, [0.15, 0.15, 0.45, 0.45, 0.75, 0.75], verified=False)[0]
    at = time.time() - 10
    event.update(employee_id=person, occurred_at=at, deadline=at + 1)
    runtime.doors.persist(event)
    runtime.doors.expire_pending()
    with client.app.state.session_factory() as db:
        source = db.get(SourceEvent, event["id"])
        assert source.identity_status == "unknown" and source.employee_id is None
        site = db.get(Site, cfg["site_id"])
        day = business_date(
            datetime.fromtimestamp(at, UTC), site.timezone, site.shift_start
        ).isoformat()
    review = client.get(
        "/api/v1/local/identity-reviews", params={"site_id": cfg["site_id"], "day": day}
    )
    assert review.status_code == 200 and any(row["id"] == event["id"] for row in review.json())
    daily = client.get("/api/v1/attendance", params={"site_id": cfg["site_id"], "day": day}).json()
    assert all(row["first_in"] is None for row in daily["rows"])

    # Reviewing identity updates both views without mutating immutable source events.
    result = client.post(
        f"/api/v1/local/events/{event['id']}/resolve",
        json={
            "employee_id": person,
            "classification": "employee",
            "reason": "Verified by operator",
        },
    )
    assert result.status_code == 200, result.text
    logs = client.get(f"/api/v1/local/cameras/{camera}/door-crossings").json()
    assert logs[0]["status"] == "confirmed" and logs[0]["employee_id"] == person
    daily = client.get("/api/v1/attendance", params={"site_id": cfg["site_id"], "day": day}).json()
    assert (
        next(row for row in daily["rows"] if row["employee"]["id"] == person)["first_in"]
        is not None
    )
    with client.app.state.session_factory() as db:
        assert db.get(SourceEvent, event["id"]).identity_status == "unknown"


def test_rollup_min_max_and_open_duration_preserve_anomaly_flags():
    from types import SimpleNamespace

    from workledger.domain import attendance

    site = SimpleNamespace(
        timezone="Asia/Dhaka", shift_start="09:00", grace_minutes=0, policy_version=1
    )

    def event(identifier, kind, hour):
        return SimpleNamespace(
            id=identifier,
            kind=kind,
            occurred_at=datetime(2026, 12, 1, hour, tzinfo=UTC),
            fingerprint=identifier,
            identity_status="confirmed",
        )

    closed = attendance(
        [event("1", "entry", 3), event("2", "exit", 5), event("3", "exit", 6)],
        datetime(2026, 12, 1).date(),
        site,
    )
    assert closed["first_in"].hour == 3 and closed["last_out"].hour == 6
    assert closed["inside_minutes"] == 120 and not closed["complete"]
    assert "Exit without a matching entry" in closed["issues"]
    opened = attendance(
        [event("1", "entry", 3)],
        datetime(2026, 12, 1).date(),
        site,
        as_of=datetime(2026, 12, 1, 4, 30, tzinfo=UTC),
    )
    assert opened["inside_minutes"] == 0 and opened["live_inside_minutes"] == 90
    assert opened["trip_intervals"][0]["exit"] is None


@pytest.mark.parametrize("gap,expected", [(0.5, True), (2.5, True), (2.501, False)])
def test_unreliable_preview_update_preserves_only_short_verified_paths(gap, expected):
    engine, cfg = DoorCrossingEngine(), config()
    for at in (1, 1.2):
        engine.observe("camera", cfg, [locked(0.15, at)], at)
    # A failed optical-flow frame must neither supply coordinates nor erase origin.
    assert engine.observe("camera", cfg, [locked(0.99, 1.3, reliable=False)], 1.3) == []
    at = 1.2 + gap
    result = engine.observe("camera", cfg, [locked(0.75, at)], at)
    assert bool(result) == expected
    if expected:
        assert result[0]["status"] == "confirmed"


def test_unreliable_identity_during_geometry_gap_cannot_confirm():
    engine, cfg = DoorCrossingEngine(), config()
    for at in (1, 1.2):
        engine.observe("camera", cfg, [locked(0.15, at)], at)
    engine.observe("camera", cfg, [locked(0.45, 1.3, reliable=False, identity_reliable=False)], 1.3)
    assert engine.observe("camera", cfg, [locked(0.75, 1.7)], 1.7) == []
