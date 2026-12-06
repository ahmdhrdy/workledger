"""Captured-face gallery corrections, snapshot isolation and immutable attendance review."""

import base64
import threading
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np
import pytest
from test_door_attendance_e2e import configure
from test_door_history import make_event
from test_door_zones import door_client as door_client

from workledger.models import DoorCrossing, Employee, EventReview, Site, SourceEvent
from workledger.vision.gallery_index import GalleryIndex
from workledger.vision.inference import Inference
from workledger.vision.tracking import Track, Tracker


def vector():
    result = np.zeros(512, np.float32)
    result[0] = 1
    return result


def setup_capture(client, camera, person, known=True, status=None):
    runtime, cfg = configure(client, camera)
    event = make_event(cfg, person if known else None)
    event["status"] = status or ("confirmed" if known else "review")
    image = np.random.default_rng(7).integers(0, 256, (112, 112, 3), np.uint8)
    _, encoded = cv2.imencode(".jpg", image)
    event.update(face_jpeg=encoded.tobytes(), face_preview_kind="aligned")
    runtime.doors.persist(event)
    calls = []

    def capture(image, aligned=False):
        calls.append(aligned)
        return {
            "vector": vector(),
            "quality": 120,
            "detection_score": None,
            "augmentations": [
                {
                    "kind": "horizontal_flip",
                    "vector": vector().tolist(),
                    "thumbnail": base64.b64encode(encoded).decode(),
                }
            ],
        }

    runtime.load_model = lambda: SimpleNamespace(capture_enrollment=capture)
    return runtime, cfg, event, calls


def url(camera, event):
    return f"/api/v1/local/cameras/{camera}/door-crossings/{event['id']}/enrollment"


@pytest.mark.parametrize("known", [True, False])
def test_known_and_unknown_capture_enrolls_flips_and_reloads_without_duplicate(door_client, known):
    client, camera, person = door_client
    runtime, cfg, event, calls = setup_capture(client, camera, person, known)
    tr = Tracker()
    tr.tracks[1] = Track(1, [0, 0, 100, 100], 1, is_locked=True, locked_employee_id=person)
    runtime.configs[camera] = {"company_id": cfg["company_id"], "site_id": cfg["site_id"]}
    runtime.trackers[camera] = tr
    body = {"employee_id": person, "pose_type": "front", "update_time_log": True}
    response = client.post(url(camera, event), json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    entry = runtime.gallery_index.snapshot(cfg["company_id"], cfg["site_id"])
    assert entry["matcher"].match(vector(), 0.9)[0] == person
    assert (
        entry["embeddings"] == 2
        and entry["samples"] == 1
        and entry["matcher"].matrix.flags.c_contiguous
    )
    assert (
        not entry["matcher"].matrix.flags.writeable
        and runtime.trackers[camera] is tr
        and tr.tracks[1].is_locked
    )
    assert calls == [True]
    duplicate = client.post(url(camera, event), json=body)
    assert duplicate.status_code == 200, duplicate.text
    assert (
        duplicate.json()["duplicate"]
        and len(runtime.store.templates(cfg["company_id"])) == 1
        and len(calls) == 1
    )
    row = client.get(f"/api/v1/local/cameras/{camera}/door-crossings").json()[0]
    assert row["enrollment"]["sample_id"] == result["sample_id"] and row["employee_id"] == person
    daily = client.get(
        "/api/v1/attendance", params={"site_id": cfg["site_id"], "day": "2026-12-01"}
    ).json()
    assert next(r for r in daily["rows"] if r["employee"]["id"] == person)["first_in"] is not None
    deleted = client.delete(f"/api/v1/local/employees/{person}/enrollment/{result['sample_id']}")
    assert deleted.status_code == 200, deleted.text
    assert not runtime.gallery_index.snapshot(cfg["company_id"], cfg["site_id"])[
        "matcher"
    ].employee_ids
    assert 1 not in tr.tracks


def test_reclassify_moves_only_linked_sample_and_rollup_preserves_source(door_client):
    client, camera, person = door_client
    runtime, cfg, event, _ = setup_capture(client, camera, person)
    body = {"employee_id": person, "pose_type": "front", "update_time_log": True}
    first = client.post(url(camera, event), json=body)
    assert first.status_code == 200, first.text
    original = runtime.gallery_index.snapshot(cfg["company_id"], cfg["site_id"])
    with runtime.factory() as db:
        source = db.get(SourceEvent, event["id"])
        fingerprint = source.fingerprint
        other = Employee(
            company_id=cfg["company_id"],
            site_id=cfg["site_id"],
            code="OTHER",
            name="Correct employee",
            sample=False,
            active=True,
        )
        db.add(other)
        db.commit()
        other_id = other.id
    stale = client.post(url(camera, event), json={**body, "employee_id": other_id})
    assert stale.status_code == 409
    row = client.get(f"/api/v1/local/cameras/{camera}/door-crossings").json()[0]
    response = client.post(
        url(camera, event),
        json={
            **body,
            "employee_id": other_id,
            "pose_type": "left_30",
            "expected_version": row["enrollment"]["version"],
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["sample_id"] == first.json()["sample_id"]
    samples = runtime.store.templates(cfg["company_id"])
    assert len(samples) == 1 and samples[0]["employee_id"] == other_id
    new = runtime.gallery_index.snapshot(cfg["company_id"], cfg["site_id"])
    assert (
        new["version"] != original["version"] and new["matcher"].match(vector(), 0.9)[0] == other_id
    )
    assert (
        original["matcher"].match(vector(), 0.9)[0] == person
    )  # prior immutable snapshot unchanged
    with runtime.factory() as db:
        source = db.get(SourceEvent, event["id"])
        assert source.employee_id == person and source.fingerprint == fingerprint
        assert db.get(EventReview, source.id).employee_id == other_id
    daily = client.get(
        "/api/v1/attendance", params={"site_id": cfg["site_id"], "day": "2026-12-01"}
    ).json()["rows"]
    assert next(r for r in daily if r["employee"]["id"] == person)["first_in"] is None
    assert next(r for r in daily if r["employee"]["id"] == other_id)["first_in"] is not None


def test_enrollment_only_does_not_reassign_movement_and_rejects_other_site(door_client):
    client, camera, person = door_client
    runtime, cfg, event, _ = setup_capture(client, camera, person, False)
    with runtime.factory() as db:
        site = Site(company_id=cfg["company_id"], name="Other site")
        db.add(site)
        db.flush()
        other = Employee(
            company_id=cfg["company_id"],
            site_id=site.id,
            code="X",
            name="Wrong site",
            active=True,
            sample=False,
        )
        db.add(other)
        db.commit()
        other_id = other.id
    assert client.post(url(camera, event), json={"employee_id": other_id}).status_code == 422
    response = client.post(
        url(camera, event), json={"employee_id": person, "update_time_log": False}
    )
    assert response.status_code == 200, response.text
    row = client.get(f"/api/v1/local/cameras/{camera}/door-crossings").json()[0]
    assert (
        row["employee_id"] is None and row["status"] == "review" and row["enrollment"]["sample_id"]
    )
    assert (
        client.post(url(camera, {"id": str(uuid4())}), json={"employee_id": person}).status_code
        == 404
    )


def test_failed_export_has_durable_intent_and_retry_is_idempotent(door_client, monkeypatch):
    client, camera, person = door_client
    runtime, cfg, event, _ = setup_capture(client, camera, person)
    original = runtime.gallery_index.update

    def fail(*args):
        raise OSError("test disk failure")

    monkeypatch.setattr(runtime.gallery_index, "update", fail)
    body = {"employee_id": person}
    response = client.post(url(camera, event), json=body)
    assert response.status_code == 503, response.text
    assert len(runtime.store.templates(cfg["company_id"])) == 1
    with runtime.factory() as db:
        assert db.get(DoorCrossing, event["id"]).details["enrollment"]["state"] == "pending"
    assert (cfg["company_id"], cfg["site_id"]) not in runtime.gallery_index.entries
    monkeypatch.setattr(runtime.gallery_index, "update", original)
    response = client.post(url(camera, event), json=body)
    assert response.status_code == 200, response.text
    assert len(runtime.store.templates(cfg["company_id"])) == 1


def test_fingerprint_includes_employee_assignment_and_matcher_buffers_are_immutable(tmp_path):
    from workledger.config import Settings

    index = GalleryIndex(tmp_path, "test", Settings())
    sample = {"id": "same", "employee_id": "old", "vector": vector().tolist()}
    first = index.update("company", "site", [sample])
    second = index.update("company", "site", [{**sample, "employee_id": "new"}])
    assert second["version"] != first["version"]
    assert (
        first["matcher"].match(vector(), 0.9)[0] == "old"
        and second["matcher"].match(vector(), 0.9)[0] == "new"
    )
    assert np.load(second["path"] + "/emp_embeddings.npy", allow_pickle=False).shape == (1, 512)
    with pytest.raises(ValueError):
        second["matcher"].matrix[0, 0] = 0


def test_aligned_capture_embedding_preserves_bgr_and_flip():
    model = Inference.__new__(Inference)
    model.lock = threading.RLock()
    model.settings = SimpleNamespace(face_blur_min=0)
    image = np.random.default_rng(1).integers(0, 256, (112, 112, 3), np.uint8)
    seen = []

    def embedding(value):
        seen.append(value.copy())
        return vector()

    model.engine = SimpleNamespace(get_embedding=embedding)
    result = model.capture_enrollment(image, aligned=True)
    assert np.array_equal(seen[0], image) and np.array_equal(seen[1], cv2.flip(image, 1))
    assert result["augmentations"][0]["kind"] == "horizontal_flip"


def test_high_confidence_assignment_precedes_lower_confidence_recovery():
    tracker = Tracker()
    track = tracker.update([{"box": [10, 10, 50, 60], "method": "unknown"}], 1)[0]
    high = {"box": [14, 10, 54, 60], "method": "unknown", "detection_score": 0.9}
    low = {"box": [10, 10, 50, 60], "method": "unknown", "detection_score": 0.6}
    tracker.associate([low, high], 1.1)
    assert high["_track_id"] == track.id and low["_track_id"] != track.id


def test_pending_crossing_manual_assignment_survives_background_persistence(door_client):
    client, camera, person = door_client
    runtime, cfg, event, _ = setup_capture(client, camera, person, False, status="pending")
    with runtime.factory() as db:
        assert db.get(SourceEvent, event["id"]) is None
    response = client.post(url(camera, event), json={"employee_id": person})
    assert response.status_code == 200, response.text
    runtime.doors.persist({**event, "status": "review"})
    row = client.get(f"/api/v1/local/cameras/{camera}/door-crossings").json()[0]
    assert row["employee_id"] == person and row["status"] == "confirmed"
    assert row["enrollment"]["sample_id"] == response.json()["sample_id"]


def test_gallery_publication_failure_keeps_previous_disk_generation(tmp_path, monkeypatch):
    from workledger.config import Settings

    index = GalleryIndex(tmp_path, "test", Settings())
    sample = {"id": "first", "employee_id": "one", "vector": vector().tolist()}
    original = index.update("company", "site", [sample])
    pointer = index.root / "company" / "site" / "CURRENT"
    before = pointer.read_text()
    with pytest.raises(ValueError):
        index.update("company", "site", [{**sample, "vector": [0.0] * 512}])
    assert pointer.read_text() == before and index.snapshot("company", "site") is original
