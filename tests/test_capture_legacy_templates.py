"""Regression for legacy list templates blocking captured-face enrollment."""

from datetime import datetime

import pytest
from test_capture_gallery import setup_capture, url, vector
from test_door_zones import door_client as door_client

from workledger.models import Employee, SourceEvent


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("assignment", ["existing", "new", "review"])
def test_capture_assignment_with_legacy_vectors(door_client, known, assignment):
    client, camera, person = door_client
    original_person = person
    with client.app.state.session_factory() as db:
        employee = db.get(Employee, person)
        employee.name, employee.code = "Ridoy", "101"
        if known:
            original = Employee(
                company_id=employee.company_id,
                site_id=employee.site_id,
                name="Originally assigned employee",
                code="OLD-103",
            )
            db.add(original)
            db.flush()
            original_person = original.id
        db.commit()
    runtime, cfg, event, calls = setup_capture(client, camera, original_person, known)
    legacy_payload = runtime.store.seal([0.0] * 128)
    with runtime.store.db() as db:
        db.execute(
            "INSERT INTO templates VALUES (?,?,?,?,?)",
            ("legacy-vector", cfg["company_id"], person, "uncovered", legacy_payload),
        )
    body = {"employee_id": person, "pose_type": "front", "update_time_log": True}
    if assignment == "new":
        body = {
            "new_employee": {"name": "New Employee", "code": "NEW-102"},
            "pose_type": "front",
            "update_time_log": True,
        }
    endpoint = (
        f"/api/v1/local/events/{event['id']}/enrollment"
        if assignment == "review"
        else url(camera, event)
    )
    response = client.post(endpoint, json=body)
    assert response.status_code == 200, response.text
    saved = response.json()
    target = saved["employee_id"]
    gallery = runtime.gallery_index.snapshot(cfg["company_id"], cfg["site_id"])
    assert gallery["version"] == saved["gallery"]["version"]
    assert gallery["matcher"].match(vector(), 0.9)[0] == target
    enrollment = client.get("/api/v1/local/enrollments", params={"site_id": cfg["site_id"]})
    assert enrollment.status_code == 200
    samples = next(r for r in enrollment.json() if r["employee_id"] == target)["samples"]
    sample = next(r for r in samples if r["id"] == saved["sample_id"])
    assert sample["status"] == "approved" and sample["has_preview"]
    assert sample["augmentations"] == [{"kind": "horizontal_flip"}]
    for suffix in ["", "?augmentation=horizontal_flip"]:
        assert (
            client.get(
                f"/api/v1/local/employees/{target}/enrollment/{sample['id']}/image{suffix}"
            ).status_code
            == 200
        )
    history = client.get(f"/api/v1/local/cameras/{camera}/door-crossings").json()
    row = next(r for r in history if r["id"] == event["id"])
    assert row["employee_id"] == target and row["status"] == "confirmed"
    if assignment != "new":
        assert row["employee_name"] == "Ridoy" and row["employee_code"] == "101"
    daily = client.get(
        "/api/v1/attendance", params={"site_id": cfg["site_id"], "day": "2026-12-01"}
    )
    assert daily.status_code == 200
    first_in = next(r for r in daily.json()["rows"] if r["employee"]["id"] == target)["first_in"]
    assert datetime.fromisoformat(first_in).timestamp() == event["occurred_at"]
    if known:
        assert (
            next(r for r in daily.json()["rows"] if r["employee"]["id"] == original_person)[
                "first_in"
            ]
            is None
        )
    with runtime.factory() as db:
        source = db.get(SourceEvent, event["id"])
        assert source.employee_id == (original_person if known else None)
        assert source.occurred_at.timestamp() == event["occurred_at"]
    with runtime.store.db() as db:
        assert (
            db.execute("SELECT payload FROM templates WHERE id=?", ("legacy-vector",)).fetchone()[0]
            == legacy_payload
        )
    # A retry finishes idempotently and never duplicates the approved sample.
    again = client.post(endpoint, json=body)
    assert again.status_code == 200, again.text
    assert again.json()["sample_id"] == saved["sample_id"]


def test_exception_reference_is_persisted_with_traceback(door_client):
    client, camera, person = door_client
    runtime, cfg, event, _ = setup_capture(client, camera, person, False)

    def broken(*args, **kwargs):
        raise RuntimeError("synthetic enrollment failure")

    runtime.store.upsert_crossing_template = broken
    response = client.post(url(camera, event), json={"employee_id": person})
    assert response.status_code == 500
    reference = response.json()["detail"].split("Reference: ")[1]
    log = (runtime.store.directory.parent / "logs/enrollment.error.log").read_text(encoding="utf-8")
    assert reference in log and "RuntimeError: synthetic enrollment failure" in log
    assert "Traceback (most recent call last)" in log
