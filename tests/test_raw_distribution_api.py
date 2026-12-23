"""Authenticated frame delivery without runtime/model/geometry lock acquisition."""

import base64
import json
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from workledger.config import Settings
from workledger.main import create_app
from workledger.models import Camera, Company, Site
from workledger.vision.raw_frames import RawFrameDistributor


class ForbiddenLock:
    def __enter__(self):
        pytest.fail("Frame HTTP request acquired a processing lock")

    def __exit__(self, *args):
        pass


@pytest.fixture
def camera_api(tmp_path):
    app = create_app(Settings(
        database_url="sqlite:///:memory:", mode="test", local_ai=True,
        local_data_dir=str(tmp_path / "vault"), model_dir=str(tmp_path / "models"),
    ))
    with TestClient(app, headers={"x-workledger-request": "1"}) as client:
        setup = client.post("/api/v1/setup", json={
            "company": "Camera tests", "site": "Test site", "name": "Test owner",
            "email": "raw@example.test", "password": "test-only-password-123",
        })
        assert setup.status_code == 201
        workspace = client.get("/api/v1/me").json()
        with app.state.session_factory() as db:
            camera = Camera(company_id=workspace["company"]["id"],
                            site_id=workspace["sites"][0]["id"], name="Camera", role="entry")
            db.add(camera)
            db.commit()
            camera_id = camera.id
        runtime = app.state.vision
        source = RawFrameDistributor(SimpleNamespace(poll=lambda: None), camera_id)
        with runtime.raw_lock:
            runtime.raw_sources[camera_id] = source
        try:
            yield client, camera_id, runtime, source
        finally:
            source.close()


def publish(source, jpeg=b"JPEG", age=0):
    source.ingest({"state": "online", "at": time.time()-age,
                   "capture_monotonic": time.monotonic()-age, "jpeg": jpeg})


def test_frame_route_does_not_wait_for_geometry_or_inference(camera_api):
    client, camera, runtime, source = camera_api
    original = runtime.lock
    runtime.lock = ForbiddenLock()
    runtime.model_lock = ForbiddenLock()
    try:
        publish(source)
        response = client.get(f"/api/v1/local/cameras/{camera}/frame")
        assert response.status_code == 200 and response.content == b"JPEG"
        assert float(response.headers["X-Captured-At"]) == source.snapshot().captured_at
        assert json.loads(base64.b64decode(response.headers["X-Workledger-Labels"])) == []
        repeated = client.get(f"/api/v1/local/cameras/{camera}/frame",
                              params={"after": response.headers["X-Preview-Revision"]})
        assert repeated.status_code == 204
        publish(source, b"NEW")
        next_frame = client.get(f"/api/v1/local/cameras/{camera}/frame",
                               params={"after": response.headers["X-Preview-Revision"]})
        assert next_frame.status_code == 200 and next_frame.content == b"NEW"
    finally:
        runtime.lock = original


def test_stale_geometry_is_excluded_while_new_jpeg_is_served(camera_api):
    client, camera, _, source = camera_api
    publish(source, age=1)
    old = source.snapshot()
    source.publish_geometry(old.as_frame(), {"at": old.captured_at},
                            {"labels": [{"name": "old"}], "people": 1, "tracking_ms": 1},
                            {"door": None, "anchors": [{"point": [0.5, 0.5]}]})
    publish(source, b"new")
    response = client.get(f"/api/v1/local/cameras/{camera}/frame")
    assert response.status_code == 200 and response.content == b"new"
    assert json.loads(base64.b64decode(response.headers["X-Workledger-Labels"])) == []
    assert "anchors" not in json.loads(base64.b64decode(response.headers["X-Workledger-Geometry"]))
    assert response.headers["X-Analysis-Captured-At"] == str(old.captured_at)


def test_fresh_geometry_and_unavailable_capture(camera_api):
    client, camera, _, source = camera_api
    assert client.get(f"/api/v1/local/cameras/{camera}/frame").status_code == 503
    publish(source)
    source.publish_geometry(source.snapshot().as_frame(), {},
                            {"labels": [{"track_id": 3}], "people": 1, "tracking_ms": 2}, {})
    response = client.get(f"/api/v1/local/cameras/{camera}/frame")
    assert response.status_code == 200
    assert json.loads(base64.b64decode(response.headers["X-Workledger-Labels"])) == [{"track_id": 3}]
    publish(source, age=9)
    assert client.get(f"/api/v1/local/cameras/{camera}/frame").status_code == 503


def test_authentication_company_authorization_and_stop(camera_api):
    client, camera, runtime, source = camera_api
    publish(source)
    cookies = dict(client.cookies)
    client.cookies.clear()
    assert client.get(f"/api/v1/local/cameras/{camera}/frame").status_code == 401
    client.cookies.update(cookies)
    with client.app.state.session_factory() as db:
        company = Company(name="Other company")
        db.add(company)
        db.flush()
        site = Site(company_id=company.id, name="Other site")
        db.add(site)
        db.flush()
        other = Camera(company_id=company.id, site_id=site.id, name="Other camera", role="entry")
        db.add(other)
        db.commit()
        other_id = other.id
    assert client.get(f"/api/v1/local/cameras/{other_id}/frame").status_code == 404
    with runtime.raw_lock:
        runtime.raw_sources.pop(camera)
    source.close()
    assert client.get(f"/api/v1/local/cameras/{camera}/frame").status_code == 503


def test_concurrent_reconnects_leave_one_decoder_and_shutdown_all_distributors(camera_api, monkeypatch):
    _, camera, runtime, _ = camera_api
    instances, failures = [], []

    class DecoderFixture:
        def __init__(self, config, **logging_options):
            self.alive = True
            self.process = SimpleNamespace(is_alive=lambda: self.alive)
            instances.append(self)
            assert sum(item.alive for item in instances) == 1

        def poll(self):
            return None

        def close(self):
            self.alive = False

    monkeypatch.setattr("workledger.vision.runtime.Decoder", DecoderFixture)
    runtime.store.put_camera(camera, {"path": "/test-only", "enabled": True})

    def reconnect():
        try:
            runtime.connect(camera)
        except Exception as error:
            failures.append(error)

    threads = [threading.Thread(target=reconnect) for _ in range(2)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(3)
        assert not failures
        assert all(not thread.is_alive() for thread in threads)
        assert len(instances) == 2 and sum(item.alive for item in instances) == 1
        assert len(runtime.workers) == len(runtime.raw_sources) == 1
        source = runtime.raw_source(camera)
        assert source.thread.is_alive()
    finally:
        runtime.disconnect(camera, disable=False)
    assert not source.thread.is_alive()
    assert all(not instance.alive for instance in instances)
    assert runtime.raw_source(camera) is None


def test_runtime_shutdown_stops_distributor_and_rejects_new_connections(camera_api):
    _, camera, runtime, source = camera_api
    closed = []
    decoder = SimpleNamespace(
        poll=lambda: None, process=SimpleNamespace(is_alive=lambda: not closed),
        close=lambda: closed.append(True),
    )
    source.decoder = decoder
    runtime.workers[camera] = decoder
    source.start()
    runtime.shutdown()
    assert closed == [True]
    assert not source.thread.is_alive()
    assert not runtime.workers and not runtime.raw_sources
    with pytest.raises(ValueError, match="stopping"):
        runtime.connect(camera)
