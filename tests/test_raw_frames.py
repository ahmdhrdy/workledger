"""Camera-free concurrency tests: no models, enrollment, or attendance data."""

import base64
import json
import queue
import threading
import time
from types import SimpleNamespace

from workledger.vision.raw_frames import RawFrameDistributor, preview_delivery
from workledger.vision.runtime import VisionRuntime


class DecoderFixture:
    def __init__(self):
        self.queue = queue.Queue(maxsize=1)
        self.process = SimpleNamespace(is_alive=lambda: True)
        self.poll_threads = set()

    def poll(self):
        self.poll_threads.add(threading.current_thread().name)
        try:
            return self.queue.get_nowait()
        except queue.Empty:
            return None


def message(jpeg=b"JPEG", age=0):
    return {
        "state": "online", "at": time.time() - age,
        "capture_monotonic": time.monotonic() - age,
        "jpeg": jpeg, "native_jpeg": jpeg,
    }


def wait_until(predicate):
    deadline = time.monotonic() + 2
    while not predicate():
        assert time.monotonic() < deadline, "Distributor did not advance"
        time.sleep(0.005)


def test_raw_distribution_continues_while_model_and_geometry_are_blocked():
    decoder = DecoderFixture()
    source = RawFrameDistributor(decoder, "test")
    # These represent runtime/model/preview critical sections. The distributor
    # must neither acquire them nor execute the blocked workers' computations.
    locks = [threading.Lock(), threading.Lock(), threading.Lock()]
    for lock in locks:
        lock.acquire()
    source.start()
    try:
        for index in range(12):
            decoder.queue.put(message(str(index).encode()), timeout=1)
            wait_until(lambda: source.snapshot() is not None and source.snapshot().sequence >= index+1)
        assert source.snapshot().jpeg == b"11"
        assert decoder.poll_threads == {"raw-frames-test"}
    finally:
        for lock in locks:
            lock.release()
        source.close()
    assert not source.thread.is_alive()
    assert source.snapshot() is None


def test_latest_slot_and_metrics_history_are_bounded_and_bytes_are_not_copied():
    source = RawFrameDistributor(DecoderFixture(), "test")
    jpeg = b"one allocation"
    for _ in range(600):
        source.ingest(message(jpeg))
    frame = source.snapshot()
    assert frame.sequence == 600
    assert frame.jpeg is jpeg and frame.as_frame()["jpeg"] is jpeg
    assert len(source._points) <= 256
    assert source.status()["raw_replacements"] == 599
    source.close()


def test_old_geometry_cannot_hold_back_new_jpeg_or_refresh_its_identity_timestamp():
    source = RawFrameDistributor(DecoderFixture(), "test")
    source.ingest(message(b"old", age=1))
    old = source.snapshot()
    result = {"labels": [{"name": "test identity"}], "people": 1, "tracking_ms": 4}
    assert source.publish_geometry(old.as_frame(), {"at": old.captured_at-2}, result,
                                   {"zones": [], "anchors": [{"point": [0.1, 0.1]}]})
    source.ingest(message(b"new"))
    jpeg, headers = preview_delivery(*source.view())
    assert jpeg == b"new"
    assert float(headers["X-Captured-At"]) == source.snapshot().captured_at
    assert float(headers["X-Analysis-Captured-At"]) == old.captured_at-2
    assert json.loads(base64.b64decode(headers["X-Workledger-Labels"])) == []
    assert "anchors" not in json.loads(base64.b64decode(headers["X-Workledger-Geometry"]))
    source.close()


def test_fresh_geometry_uses_separate_revision_and_keeps_raw_frame_unchanged():
    source = RawFrameDistributor(DecoderFixture(), "test")
    source.ingest(message())
    frame = source.snapshot()
    first = preview_delivery(*source.view())[1]
    result = {"labels": [{"track_id": 1}], "people": 1, "tracking_ms": 2}
    source.publish_geometry(frame.as_frame(), {"at": frame.captured_at-0.5}, result, {})
    second = preview_delivery(*source.view())[1]
    assert first["X-Frame-Revision"] == second["X-Frame-Revision"]
    assert first["X-Preview-Revision"] != second["X-Preview-Revision"]
    assert second["X-People-Count"] == "1"
    assert second["X-Analysis-Age-Ms"] == "500.0"
    source.publish_geometry(frame.as_frame(), {"at": frame.captured_at-0.5}, result, {})
    assert preview_delivery(*source.view())[1]["X-Preview-Revision"] == second["X-Preview-Revision"]
    source.close()


def test_reconnect_invalidates_old_geometry_and_late_publications():
    source = RawFrameDistributor(DecoderFixture(), "test")
    source.ingest(message())
    old = source.snapshot()
    source.ingest({"state": "reconnecting"})
    assert source.snapshot() is None and preview_delivery(*source.view()) is None
    source.ingest(message(b"reconnected"))
    assert source.snapshot().generation != old.generation
    assert not source.publish_geometry(old.as_frame(), {}, {"labels": [], "people": 0, "tracking_ms": 0}, {})
    assert preview_delivery(*source.view())[0] == b"reconnected"
    source.close()
    source.ingest(message(b"late"))
    assert source.snapshot() is None


def test_many_snapshot_consumers_do_not_consume_or_start_another_decoder():
    decoder = DecoderFixture()
    source = RawFrameDistributor(decoder, "test")
    source.start()
    try:
        decoder.queue.put(message())
        wait_until(lambda: source.snapshot() is not None)
        revision = source.snapshot().revision
        for _ in range(100):
            assert source.snapshot().revision == revision
            preview_delivery(*source.view())
        assert decoder.poll_threads == {source.thread.name}
    finally:
        source.close()


def test_unavailable_stale_and_raw_only_delivery():
    source = RawFrameDistributor(DecoderFixture(), "test")
    assert preview_delivery(*source.view()) is None
    source.ingest(message(age=9))
    assert preview_delivery(*source.view()) is None
    source.ingest(message())
    jpeg, headers = preview_delivery(*source.view(), raw=True)
    assert jpeg == b"JPEG"
    assert json.loads(base64.b64decode(headers["X-Workledger-Labels"])) == []
    assert json.loads(base64.b64decode(headers["X-Workledger-Geometry"])) == {}
    source.close()


def test_actual_preview_worker_can_block_without_blocking_raw_publication():
    decoder = DecoderFixture()
    source = RawFrameDistributor(decoder, "test")
    entered, release = threading.Event(), threading.Event()

    class SlowPreview:
        lock = threading.RLock()
        performance = {}

        def render(self, frame, analysis):
            entered.set()
            assert release.wait(2)
            return {"labels": [], "people": 0, "tracking_ms": 1}

        def door_observations(self, *args):
            return []

    runtime = VisionRuntime.__new__(VisionRuntime)
    runtime.lock = threading.RLock()
    runtime.raw_lock = threading.Lock()
    runtime.raw_sources = {"test": source}
    runtime.stop = threading.Event()
    runtime.preview_trackers = {"test": SlowPreview()}
    runtime.workers = {"test": decoder}
    runtime.frames, runtime.states = {}, {}
    runtime.overlays, runtime.preview_frames = {}, {}
    runtime.stream_summary_gates = {}
    runtime.settings = SimpleNamespace(visual_tracking_fps=15, live_fps=15)
    geometry = threading.Thread(target=runtime.preview_loop)
    source.start()
    try:
        decoder.queue.put(message(b"first"))
        wait_until(lambda: source.snapshot() is not None)
        geometry.start()
        assert entered.wait(1)
        with runtime.lock:
            for sequence in range(2, 8):
                decoder.queue.put(message(str(sequence).encode()))
                wait_until(lambda: source.snapshot().sequence >= sequence)
            assert runtime.preview_frames == {}  # Geometry really is blocked.
            assert preview_delivery(*source.view())[0] == b"7"
    finally:
        runtime.stop.set()
        release.set()
        if geometry.ident is not None:
            geometry.join(2)
        source.close()
    assert not geometry.is_alive() and not source.thread.is_alive()


def test_admin_invalidation_cannot_be_undone_by_an_inflight_geometry_result():
    source = RawFrameDistributor(DecoderFixture(), "test")
    source.ingest(message())
    frame, ticket = source.snapshot(), source.geometry_ticket()
    source.invalidate_geometry()
    assert not source.publish_geometry(frame.as_frame(), {},
                                       {"labels": [{"name": "old"}], "people": 1, "tracking_ms": 1},
                                       {}, ticket=ticket)
    assert source.snapshot() is frame and source.geometry() is None
    source.close()
