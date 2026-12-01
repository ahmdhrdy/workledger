"""Exercise actual installed models locally, without a connected camera."""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from workledger.config import Settings

from .inference import Inference
from .providers import session_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true", help="Write ONNX node/provider profiles")
    args = parser.parse_args()
    if args.profile:
        os.environ["WORKLEDGER_ONNX_PROFILE"] = "1"
    started = time.perf_counter()
    engine = Inference(Settings())
    loaded = time.perf_counter() - started
    frame = np.zeros((480, 640, 3), np.uint8)
    started = time.perf_counter()
    people = engine.analyze(frame, [])
    # Exercise the re-identification head even though a blank frame has no people.
    features = engine.reid_model([np.zeros((1, 3, 256, 128), np.float32)])[
        engine.reid_model.output(0)
    ]
    assert np.isfinite(features).all() and features.size > 0
    face_features = engine.engine.get_embedding(np.zeros((112, 112, 3), np.uint8))
    assert face_features.shape == (512,) and np.isfinite(face_features).all()
    assert people == []
    profile_reports = {}
    if args.profile:
        for name, session in (
            ("adaface", engine.engine.rec_session),
            ("retinaface", engine.engine.detector.model),
            ("yolox", engine.person_detector.session),
        ):
            path = session.end_profiling()
            counts = {}
            for event in json.loads(Path(path).read_text(encoding="utf-8")):
                provider = event.get("args", {}).get("provider")
                if provider:
                    counts[provider] = counts.get(provider, 0) + 1
            profile_reports[name] = {"file": path, "node_provider_events": counts}
    print(
        json.dumps(
            {
                "status": "passed",
                "load_seconds": round(loaded, 2),
                "blank_frame_ms": round((time.perf_counter() - started) * 1000, 1),
                "reid_dimensions": int(features.size),
                "recognizer": "adaface_ir50_ms1mv2.onnx",
                "face_dimensions": int(face_features.size),
                "face_runtime": "ONNX Runtime",
                "providers": {
                    "adaface": session_report(engine.engine.rec_session),
                    "retinaface": session_report(engine.engine.detector.model),
                    "yolox": session_report(engine.person_detector.session),
                },
                "model_id": engine.engine.model_id,
                "opencv": cv2.__version__,
                "profiles": profile_reports,
                "notice": "Smoke test only; recognition accuracy and camera capacity not measured",
            }
        )
    )


if __name__ == "__main__":
    main()
