"""Platform-aware ONNX sessions; registration is not proof of node acceleration."""

import logging
import os
import platform
from pathlib import Path

import onnxruntime as ort

logger = logging.getLogger("uvicorn.error.workledger.providers")


def preferred_providers():
    available = ort.get_available_providers()
    if platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        if "CoreMLExecutionProvider" in available:
            return [("CoreMLExecutionProvider", {"MLComputeUnits": "ALL"}), "CPUExecutionProvider"]
        logger.warning("CoreML unavailable in installed ONNX Runtime; using CPU")
    return ["CPUExecutionProvider"]


def create_session(path, options=None):
    providers = preferred_providers()
    if os.environ.get("WORKLEDGER_ONNX_PROFILE") == "1":
        options = options or ort.SessionOptions()
        root = Path(".local/onnx-profiles")
        root.mkdir(parents=True, exist_ok=True)
        options.enable_profiling = True
        options.profile_file_prefix = str(root / Path(path).stem)
    try:
        return ort.InferenceSession(str(path), sess_options=options, providers=providers)
    except Exception as error:
        if providers == ["CPUExecutionProvider"]:
            raise
        logger.warning(
            "CoreML session initialization failed (%s); retrying CPU", type(error).__name__
        )
        return ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )


def session_report(session):
    return {"registered": session.get_providers(), "available": ort.get_available_providers()}
