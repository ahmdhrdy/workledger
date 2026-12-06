"""Regression coverage for capture review, image access and historical filters."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlalchemy import func, select
from test_capture_gallery import setup_capture, url
from test_door_zones import door_client as door_client

from workledger.models import DoorCrossing, Employee, EventReview


def new_profile():
    return {
        "name": "New colleague",
        "code": "NEW-105",
        "department": "Engineering",
        "designation": "Engineer",
    }


def test_new_employee_capture_is_visible_and_retry_does_not_duplicate(door_client):
    client, camera, person = door_client
    runtime, cfg, event, calls = setup_capture(client, camera, person, False)
    body = {"new_employee": new_profile(), "pose_type": "right_30"}
    first = client.post(url(camera, event), json=body)
    assert first.status_code == 200, first.text
    employee = first.json()["employee_id"]
    retry = client.post(url(camera, event), json=body)
    assert retry.status_code == 200 and retry.json()["duplicate"], retry.text
    with client.app.state.session_factory() as db:
        assert (
            db.scalar(select(func.count()).select_from(Employee).where(Employee.code == "NEW-105"))
            == 1
        )
        review = db.get(EventReview, event["id"])
        assert review.employee_id == employee
    samples = runtime.store.templates(cfg["company_id"])
    assert len(samples) == 1 and samples[0]["employee_id"] == employee
    assert samples[0]["pose_type"] == "right_30" and samples[0]["status"] == "approved"
    assert samples[0]["has_preview"] and len(samples[0]["augmentations"]) == 1
    listing = client.get("/api/v1/local/enrollments", params={"site_id": cfg["site_id"]})
    assert listing.status_code == 200 and "NEW-105" in listing.text


def test_invalid_capture_does_not_create_employee(door_client):
    client, camera, person = door_client
    runtime, cfg, event, _ = setup_capture(client, camera, person, False)

    def reject(*args, **kwargs):
        raise ValueError("Face too blurry")

    runtime.load_model = lambda: type("Engine", (), {"capture_enrollment": reject})()
    response = client.post(url(camera, event), json={"new_employee": new_profile()})
    assert response.status_code == 400 and "blurry" in response.text
    with client.app.state.session_factory() as db:
        assert db.scalar(select(Employee).where(Employee.code == "NEW-105")) is None


def test_existing_code_conflict_and_exclusive_target(door_client):
    client, camera, person = door_client
    _, _, event, _ = setup_capture(client, camera, person)
    with client.app.state.session_factory() as db:
        code = db.get(Employee, person).code
    response = client.post(
        url(camera, event), json={"new_employee": {**new_profile(), "code": code}}
    )
    assert response.status_code == 409
    assert (
        client.post(
            url(camera, event), json={"employee_id": person, "new_employee": new_profile()}
        ).status_code
        == 422
    )


def test_identity_review_pending_capture_assigns_and_evidence_no_longer_crashes(door_client):
    client, camera, person = door_client
    runtime, cfg, event, calls = setup_capture(client, camera, person, False, "pending")
    base = "/api/v1/local"
    reviews = client.get(base + "/identity-reviews", params={"site_id": cfg["site_id"]})
    assert reviews.status_code == 200, reviews.text
    row = next(r for r in reviews.json() if r["id"] == event["id"])
    assert client.get(row["face_preview_url"]).status_code == 200
    response = client.post(base + f"/events/{event['id']}/enrollment", json={"employee_id": person})
    assert response.status_code == 200, response.text
    evidence = client.get(base + f"/events/{event['id']}/evidence")
    assert evidence.status_code == 200, evidence.text
    assert len(runtime.store.templates(cfg["company_id"])) == 1 and calls == [True]
    reviewed = client.get(base + "/identity-reviews", params={"site_id": cfg["site_id"]}).json()
    assert next(r for r in reviewed if r["id"] == event["id"])["outcome"] == "assigned"


@pytest.mark.parametrize(
    "classification,outcome", [("visitor", "visitor"), ("false_detection", "dismissed")]
)
def test_pending_review_visitor_or_dismiss(door_client, classification, outcome):
    client, camera, person = door_client
    _, cfg, event, _ = setup_capture(client, camera, person, False, "pending")
    response = client.post(
        f"/api/v1/local/events/{event['id']}/resolve",
        json={
            "classification": classification,
            "visitor_name": "Visitor",
            "reason": "Verified by operator",
        },
    )
    assert response.status_code == 200, response.text
    with client.app.state.session_factory() as db:
        assert db.get(EventReview, event["id"]).outcome == outcome


def test_multiday_range_and_effective_employee_search(door_client):
    client, camera, person = door_client
    runtime, cfg, event, _ = setup_capture(client, camera, person)
    for day in (2, 3):
        runtime.doors.persist(
            {
                **event,
                "id": str(uuid4()),
                "occurred_at": datetime(2026, 12, day, 9, tzinfo=UTC).timestamp(),
            }
        )
    base = f"/api/v1/local/cameras/{camera}/door-crossings"
    assert client.get(base, params={"page": True}).json()["total"] == 3
    page = client.get(
        base, params={"page": True, "from_day": "2026-12-02", "to_day": "2026-12-03", "limit": 1}
    ).json()
    assert page["total"] == 2 and page["next_cursor"]
    with client.app.state.session_factory() as db:
        code = db.get(Employee, person).code
    assert client.get(base, params={"page": True, "search": code}).json()["total"] == 3
    assert client.get(base, params={"page": True, "search": "not a colleague"}).json()["total"] == 0
    assert (
        client.get(base, params={"from_day": "2026-12-03", "to_day": "2026-12-01"}).status_code
        == 400
    )
    response = client.post(url(camera, event), json={"new_employee": new_profile()})
    assert response.status_code == 200, response.text
    assert client.get(base, params={"page": True, "search": "NEW-105"}).json()["total"] == 1
    assert client.get(base, params={"page": True, "search": code}).json()["total"] == 2


def test_legacy_review_retries_new_employee_after_storage_failure(door_client):
    from workledger.models import DoorFaceEvidence

    client, camera, person = door_client
    runtime, cfg, event, calls = setup_capture(client, camera, person, False)
    with runtime.factory() as db:
        evidence = db.get(DoorFaceEvidence, event["id"])
        jpeg = runtime.store.cipher.decrypt(evidence.jpeg)
        db.delete(evidence)
        db.delete(db.get(DoorCrossing, event["id"]))
        db.commit()
    runtime.store.put_evidence(event["id"], cfg["company_id"], camera, event["occurred_at"], jpeg)
    original = runtime.store.upsert_crossing_template

    def unavailable(*args, **kwargs):
        raise OSError("disk unavailable")

    runtime.store.upsert_crossing_template = unavailable
    endpoint = f"/api/v1/local/events/{event['id']}/enrollment"
    body = {"new_employee": new_profile()}
    assert client.post(endpoint, json=body).status_code == 503
    runtime.store.upsert_crossing_template = original
    response = client.post(endpoint, json=body)
    assert response.status_code == 200, response.text
    assert calls == [
        False,
        False,
    ]  # Legacy unaligned evidence still uses normal detection/alignment.
    with runtime.factory() as db:
        assert (
            db.scalar(select(func.count()).select_from(Employee).where(Employee.code == "NEW-105"))
            == 1
        )
        assert db.get(EventReview, event["id"]).employee_id == response.json()["employee_id"]


def test_capture_storage_error_is_actionable_not_uncaught_500(door_client):
    client, camera, person = door_client
    runtime, cfg, event, _ = setup_capture(client, camera, person, False)
    original = runtime.store.upsert_crossing_template

    def unavailable(*args, **kwargs):
        import sqlite3

        raise sqlite3.OperationalError("database is locked")

    runtime.store.upsert_crossing_template = unavailable
    response = client.post(url(camera, event), json={"employee_id": person})
    assert response.status_code == 503, response.text
    runtime.store.upsert_crossing_template = original
    assert client.post(url(camera, event), json={"employee_id": person}).status_code == 200
