"""Apple provider policy, native BGR crops, detector votes and bounded capture I/O."""

import multiprocessing as mp
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from test_preview import scheduler
from test_sticky_identity import observation, step

from workledger.vision import providers
from workledger.vision.capture import Decoder, LatestDecodedFrame, native_server, preview_image
from workledger.vision.face_align import detection_geometry, norm_crop
from workledger.vision.face_confirmation import FaceConfirmation
from workledger.vision.pose_matcher import PoseAdaptiveMatcher
from workledger.vision.tracking import Tracker, portal_ready


def test_coreml_priority_only_on_arm_mac(monkeypatch):
    monkeypatch.setattr(providers.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(providers.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(
        providers.ort,
        "get_available_providers",
        lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )
    assert providers.preferred_providers()[0][0] == "CoreMLExecutionProvider"
    assert providers.preferred_providers()[0][1]["MLComputeUnits"] == "ALL"
    monkeypatch.setattr(providers.platform, "system", lambda: "Windows")
    assert providers.preferred_providers() == ["CPUExecutionProvider"]


def test_missing_or_failed_coreml_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(providers.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(providers.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(providers.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    assert providers.preferred_providers() == ["CPUExecutionProvider"]
    monkeypatch.setattr(
        providers.ort,
        "get_available_providers",
        lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )
    calls = []

    def create(path, sess_options, providers):
        calls.append(providers)
        if len(providers) > 1:
            raise RuntimeError("unsupported CoreML partition")
        return "cpu-session"

    monkeypatch.setattr(providers.ort, "InferenceSession", create)
    assert providers.create_session("local.onnx") == "cpu-session"
    assert calls[-1] == ["CPUExecutionProvider"] and len(calls) == 2


def test_three_detector_hits_not_three_requests_and_miss_resets():
    confirmation = FaceConfirmation()
    box = np.array([10.0, 10.0, 70.0, 80.0])
    assert confirmation.update([box], 1) == [False]
    assert confirmation.update([box], 1) == [False]
    assert confirmation.update([box + 1], 1.1) == [False]
    assert confirmation.update([box + 2], 1.2) == [True]
    assert confirmation.update([], 1.3) == []
    assert confirmation.update([box], 1.4) == [False]


def test_impossible_geometry_rejected_but_eye_rotated_valid_geometry_accepted():
    points = np.array(
        [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ]
    )
    assert detection_geometry(points, [0, 0, 112, 112])["eye_distance"] > 30
    for bad in (points[[3, 4, 2, 0, 1]], np.zeros((5, 2))):
        with pytest.raises(ValueError):
            detection_geometry(bad, [0, 0, 112, 112])
    with pytest.raises(ValueError):
        detection_geometry(points, [0, 0, 250, 112])


def test_native_alignment_uses_original_pixels_and_maps_boxes_to_working_frame():
    model, vector, _ = scheduler()
    native = np.random.default_rng(4).integers(0, 256, (1080, 1920, 3), np.uint8)
    working = cv2.resize(native, (480, 270))
    box = np.array([400.0, 200.0, 800.0, 700.0])
    kps = np.array([[480, 360], [680, 360], [580, 460], [500, 580], [660, 580]], np.float32)
    model.engine.detect_faces = lambda source: [(box, 0.95, kps)]
    crops = []

    def align(source, actual_box, actual_kps, minimum):
        assert (
            source is native and np.array_equal(actual_box, box) and np.array_equal(actual_kps, kps)
        )
        crop = norm_crop(source, actual_kps)
        crops.append(crop)
        return crop, {"yaw_ratio": 0.9, "quality": 100}

    model.engine.preprocess_and_align = align
    people = model.analyze(
        working,
        [],
        tracker=Tracker(),
        at=1,
        matcher=PoseAdaptiveMatcher(["one"], [vector]),
        native_frame=native,
    )
    assert np.allclose(people[0]["face_box"], box * 0.25)
    assert np.array_equal(crops[0], norm_crop(native, kps))
    assert preview_image(native).shape == (720, 1280, 3)


def test_locked_interior_skips_embedding_but_door_verifies_independently():
    model, vector, calls = scheduler()
    tracker = Tracker()
    matcher = PoseAdaptiveMatcher(["one"], [vector])
    image = np.zeros((120, 120, 3), np.uint8)
    for at in (1, 1.1, 1.2):
        people = model.analyze(image, [], tracker=tracker, at=at, matcher=matcher)
        track = tracker.update(people, at)[0]
    assert track.is_locked and len(calls) == 3
    track.seen = 20
    people = model.analyze(image, [], tracker=tracker, at=20, matcher=matcher)
    assert len(calls) == 3 and people[0]["recognition_skipped"]
    tracker.update(people, 20)
    model.analyze(image, [], tracker=tracker, at=20.1, matcher=matcher, role="entry")
    assert len(calls) == 4


def test_two_of_three_votes_do_not_bypass_three_sample_attendance():
    tracker = Tracker()
    step(tracker, [observation()], 1)
    assert not next(iter(tracker.tracks.values())).is_locked
    step(tracker, [observation(None, face_vector=np.ones(512))], 1.1)
    track = step(tracker, [observation()], 1.2)[0]
    assert track.is_locked and not portal_ready(track, {}, (480, 640), 1.2, 3)


def test_native_rpc_transfers_latest_full_resolution_bgr_without_jpeg():
    parent, child = mp.get_context("spawn").Pipe()
    latest = LatestDecodedFrame()
    stop = threading.Event()
    image = np.full((1080, 1920, 3), [13, 47, 191], np.uint8)
    latest.put({"native": image, "at": time.time()})
    worker = threading.Thread(target=native_server, args=(child, latest, stop), daemon=True)
    worker.start()
    try:
        parent.send("latest")
        assert parent.poll(2)
        result = parent.recv()
        assert result["native"].shape == image.shape and np.array_equal(result["native"], image)
    finally:
        stop.set()
        worker.join(1)
        parent.close()
        child.close()


def test_native_timeout_does_not_accumulate_requests():
    decoder = Decoder.__new__(Decoder)
    decoder.native_lock = threading.Lock()
    decoder.native_pending = False
    sent = []
    decoder.native_connection = SimpleNamespace(send=sent.append, poll=lambda timeout: False)
    for _ in range(5):
        assert decoder.native_frame(0) is None
    assert sent == ["latest"]


def test_new_preview_rectangle_needs_three_detector_observations():
    from test_preview import frame

    from workledger.vision.presentation import detection_overlay

    model, vector, _ = scheduler()
    tracker = Tracker()
    matcher = PoseAdaptiveMatcher(["one"], [vector])
    image = np.zeros((120, 120, 3), np.uint8)
    for index, at in enumerate((1, 1.1, 1.2)):
        people = model.analyze(image, [], tracker=tracker, at=at, matcher=matcher)
        tracker.update(people, at)
        source = {**frame(image, at), "shape": image.shape}
        overlay = detection_overlay(source, people, tracker, {"one": "Employee"}, "complete")
        assert bool(overlay["labels"]) == (index == 2)


def _native_spawn_fixture(connection, stop):
    latest = LatestDecodedFrame()
    latest.put({"native": np.full((1080, 1920, 3), [1, 97, 211], np.uint8), "at": time.time()})
    native_server(connection, latest, stop)


def test_native_rpc_is_spawn_safe():
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    stop = context.Event()
    process = context.Process(target=_native_spawn_fixture, args=(child, stop), daemon=True)
    process.start()
    child.close()
    try:
        parent.send("latest")
        assert parent.poll(15), "Spawned decoder did not answer native frame request"
        packet = parent.recv()
        assert packet["native"].shape == (1080, 1920, 3)
        assert np.array_equal(packet["native"][0, 0], [1, 97, 211])
    finally:
        stop.set()
        process.join(3)
        if process.is_alive():
            process.terminate()
            process.join(2)
        parent.close()
