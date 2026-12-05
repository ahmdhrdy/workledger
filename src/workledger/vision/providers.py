"""Unified CoreML/CPU sessions with measured assignment and strict gallery compatibility."""

import json
import logging
import platform
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort

logger = logging.getLogger("uvicorn.error.workledger.providers")


def apple_detector_providers():
    if (
        platform.system() == "Darwin"
        and platform.machine().lower() in {"arm64", "aarch64"}
        and "CoreMLExecutionProvider" in ort.get_available_providers()
    ):
        return [
            (
                "CoreMLExecutionProvider",
                {
                    "ModelFormat": "MLProgram",
                    "MLComputeUnits": "ALL",
                    "RequireStaticInputShapes": "1",
                    "EnableOnSubgraphs": "0",
                    "AllowLowPrecisionAccumulationOnGPU": "0",
                },
            ),
            "CPUExecutionProvider",
        ]
    return ["CPUExecutionProvider"]


def detector_session(path, options, name, default_size=640):
    cpu = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    report = {
        "registered": cpu.get_providers(),
        "executing": ["CPUExecutionProvider"],
        "policy": "CPU-only",
        "parity_checked": False,
    }
    providers = apple_detector_providers()
    if platform.system() == "Darwin" and len(providers) == 1:
        report["fallback_reason"] = (
            "CoreML unavailable or unsupported architecture; verify arm64 ONNX Runtime build"
        )
    if len(providers) > 1:
        candidate = None
        try:
            with tempfile.TemporaryDirectory(prefix="workledger-ort-") as directory:
                options.enable_profiling = True
                options.profile_file_prefix = str(Path(directory) / name)
                try:
                    candidate = ort.InferenceSession(
                        str(path), sess_options=options, providers=providers
                    )
                finally:
                    options.enable_profiling = False
                shape = [
                    v
                    if isinstance(v, int) and v > 0
                    else (1 if i == 0 else 3 if i == 1 else default_size)
                    for i, v in enumerate(cpu.get_inputs()[0].shape)
                ]
                rng = np.random.default_rng(42)
                for kind in ("blank", "texture"):
                    blob = (
                        np.zeros(shape, np.float32)
                        if kind == "blank"
                        else rng.uniform(0, 255, shape).astype(np.float32)
                    )
                    if name == "adaface":
                        blob = blob / 127.5 - 1.0 if kind != "blank" else blob
                    if name == "retinaface":
                        blob -= np.array([104, 117, 123], np.float32)[None, :, None, None]
                    expected = cpu.run(None, {cpu.get_inputs()[0].name: blob})
                    actual = candidate.run(None, {candidate.get_inputs()[0].name: blob})
                    if len(expected) != len(actual) or any(
                        a.shape != b.shape
                        or not np.isfinite(b).all()
                        or not np.allclose(a, b, rtol=1e-3, atol=1e-4)
                        for a, b in zip(expected, actual)
                    ):
                        raise ValueError("Detector output differs from CPU reference")
                profile = Path(candidate.end_profiling())
                events = json.loads(profile.read_text())
                counts = Counter(
                    e.get("args", {}).get("provider")
                    for e in events
                    if e.get("cat") == "Node" and e.get("args", {}).get("provider")
                )
                if not counts.get("CoreMLExecutionProvider"):
                    raise ValueError("No measured CoreML graph partition")
                report = {
                    "registered": candidate.get_providers(),
                    "executing": sorted(counts),
                    "profile_node_events": dict(counts),
                    "policy": "CoreML ALL / CPU fallback",
                    "parity_checked": True,
                    "hardware_note": "Core ML chooses CPU/GPU/ANE internally; ORT assignment alone is not a hardware trace",
                }
                if name == "adaface":
                    report["precision_policy"] = "CPU-reference output parity on every embedding"
                    candidate = GalleryCompatibleSession(candidate, cpu, report)
                logger.info("Model provider model=%s report=%s", name, json.dumps(report))
                return candidate, report
        except Exception as error:
            if candidate is not None:
                try:
                    candidate.end_profiling()
                except Exception:
                    pass
            report["fallback_reason"] = type(error).__name__
            logger.warning(
                "Detector CoreML rejected model=%s error_type=%s; using CPU",
                name,
                type(error).__name__,
            )
    logger.info("Model provider model=%s report=%s", name, json.dumps(report))
    return cpu, report


class GalleryCompatibleSession:
    """CoreML runs, but returned embeddings are exactly CPU-reference compatible.

    MLProgram/FP32 options alone cannot guarantee identical gallery decisions.
    Comparison costs CPU; this deliberate policy must be visible in diagnostics.
    """

    def __init__(self, accelerated, cpu, report):
        self.accelerated, self.cpu, self.report = accelerated, cpu, report
        self.disabled = False

    def __getattr__(self, name):
        return getattr(self.cpu if self.disabled else self.accelerated, name)

    def run(self, outputs, feed, *args, **kwargs):
        expected = self.cpu.run(outputs, feed, *args, **kwargs)
        if self.disabled:
            return expected
        try:
            actual = self.accelerated.run(outputs, feed, *args, **kwargs)
            exact = len(actual) == len(expected) and all(
                np.array_equal(a, b) for a, b in zip(expected, actual)
            )
            if exact:
                return actual
            self.report["cpu_reference_returns"] = self.report.get("cpu_reference_returns", 0) + 1
            if self.report["cpu_reference_returns"] == 1:
                logger.info(
                    "AdaFace CoreML differs numerically; returning CPU-compatible embeddings"
                )
            return expected
        except Exception as error:
            self.disabled = True
            self.report.update(
                executing=["CPUExecutionProvider"], fallback_reason=type(error).__name__
            )
            logger.warning("AdaFace CoreML runtime fallback error_type=%s", type(error).__name__)
            return expected


def recognizer_session(path, options):
    return detector_session(path, options, "adaface", 112)
