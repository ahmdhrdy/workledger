"""Provider fallback, side anatomy and invisible lost-identity regressions."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_preview import analysis, frame, scene
from test_side_pose import engine, image, side_points

from workledger.config import Settings
from workledger.vision import providers
from workledger.vision.face_align import live_geometry
from workledger.vision.face_engine import FaceEngine
from workledger.vision.pose_matcher import PoseAdaptiveMatcher
from workledger.vision.preview import PreviewTracker


def test_acceleration_selection_is_apple_detector_only(monkeypatch):
    monkeypatch.setattr(providers.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(providers.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(
        providers.ort,
        "get_available_providers",
        lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )
    assert providers.apple_detector_providers()[0][0] == "CoreMLExecutionProvider"
    monkeypatch.setattr(providers.platform, "system", lambda: "Windows")
    assert providers.apple_detector_providers() == ["CPUExecutionProvider"]


@pytest.mark.parametrize("different", [False, True])
def test_coreml_requires_cpu_output_parity_and_actual_node_assignment(monkeypatch, different):
    monkeypatch.setattr(
        providers,
        "apple_detector_providers",
        lambda: [("CoreMLExecutionProvider", {}), "CPUExecutionProvider"],
    )

    class Session:
        def __init__(self, path, sess_options, providers):
            self.gpu = len(providers) > 1
            self.prefix = getattr(sess_options, "profile_file_prefix", "")

        def get_providers(self):
            return (
                ["CoreMLExecutionProvider", "CPUExecutionProvider"]
                if self.gpu
                else ["CPUExecutionProvider"]
            )

        def get_inputs(self):
            return [SimpleNamespace(name="input", shape=[1, 3, 4, 4])]

        def run(self, *args):
            return [np.array([[0.6 if different and self.gpu else 0.5, 0.5]], np.float32)]

        def end_profiling(self):
            path = Path(self.prefix + ".json")
            path.write_text(
                json.dumps([{"cat": "Node", "args": {"provider": "CoreMLExecutionProvider"}}])
            )
            return str(path)

    monkeypatch.setattr(providers.ort, "InferenceSession", Session)
    session, report = providers.detector_session(
        "test.onnx", SimpleNamespace(enable_profiling=False), "retinaface"
    )
    assert session.gpu == (not different)
    assert report["parity_checked"] == (not different)
    assert report["executing"] == (
        ["CPUExecutionProvider"] if different else ["CoreMLExecutionProvider"]
    )


def test_roll_and_side_nose_outside_eye_span_survive_live_filter():
    points = side_points()
    for degrees in (-35, 0, 35):
        theta = np.deg2rad(degrees)
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        moved = (points - [150, 150]) @ rotation.T + [150, 150]
        box = np.r_[moved.min(axis=0) - 20, moved.max(axis=0) + 20]
        assert live_geometry(moved, box)
        aligned, quality = engine().preprocess_and_align(image(), box, moved, 0)
        assert aligned.shape == (112, 112, 3) and abs(quality["nose_offset"]) > 0.45


def test_frontal_and_side_margins_are_distinct():
    settings = Settings(_env_file=None)
    assert (settings.face_threshold, settings.face_margin) == (0.45, 0.08)
    assert (settings.side_face_threshold, settings.side_face_margin) == (0.36, 0.06)
    reference = np.eye(1, 512, dtype=np.float32)[0]
    query = np.zeros(512, np.float32)
    query[0], query[1] = 0.40, np.sqrt(1 - 0.4**2)
    matcher = PoseAdaptiveMatcher(
        ["one"],
        [reference],
        settings.face_threshold,
        settings.face_margin,
        settings.side_face_threshold,
        settings.side_face_margin,
    )
    assert matcher.match(query, 0.3)[0] == "one"
    assert matcher.match(query, 0.9)[0] is None


def test_cpu_bgr_tensor_matches_original_gallery_preprocessing_exactly():
    face = np.random.default_rng(2).integers(0, 256, (112, 112, 3), dtype=np.uint8)
    expected = ((face.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
    assert np.array_equal(FaceEngine.input_blob(face), expected)


def test_wall_texture_cannot_refresh_lost_face_and_identity_memory_is_kept():
    preview = PreviewTracker()
    original = scene()
    source = frame(original, 10)
    metadata = analysis(source)
    metadata["persons"][0]["label"].update(locked=True, employee_id="one", name="Employee")
    metadata["persons"][0]["person_detected"] = False
    assert preview.render(source, metadata)["labels"]
    # Keep background/body texture but replace the original face with unrelated texture.
    changed = original.copy()
    changed[80:150, 120:190] = np.random.default_rng(999).integers(
        0, 256, (70, 70, 3), dtype=np.uint8
    )
    for at in (10.1, 10.2, 10.3, 10.4):
        result = preview.render(frame(changed, at), metadata)
    assert not result["labels"]
    assert preview.entities[1]["label"]["employee_id"] == "one"


def test_fresh_detection_overrides_stale_face_geometry():
    preview = PreviewTracker()
    source = frame(scene(), 10)
    metadata = analysis(source)
    metadata["persons"][0]["label"].update(locked=True, employee_id="one")
    preview.render(source, metadata)
    later = frame(scene(), 10.2)
    current = analysis(later)
    current["persons"][0]["face_box"] = [145, 80, 215, 150]
    current["persons"][0]["label"].update(locked=True, employee_id="one")
    result = preview.render(later, current)
    assert result["labels"][0]["x"] == pytest.approx(145 / 640, abs=0.005)
