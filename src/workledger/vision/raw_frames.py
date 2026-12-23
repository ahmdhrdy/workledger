"""Latest-only distribution of the EXISTING decoder's JPEGs.

This module must not import OpenCV, models, tracking or attendance services.
One distributor owns Decoder.poll(); every other consumer reads immutable snapshots.
"""

import base64
import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from uuid import uuid4

from .stream_logging import SummaryGate, stream_event


def _header(value):
    """Serialize before taking the publication lock; no image data is encoded here."""
    return base64.b64encode(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    ).decode()


@dataclass(frozen=True, slots=True)
class RawFrame:
    generation: str
    sequence: int
    captured_at: float
    captured_tick: float
    jpeg: bytes
    native_jpeg: bytes

    @property
    def revision(self):
        return f"{self.generation}:{self.sequence}"

    def age_ms(self):
        # Duration uses monotonic time; captured_at remains the original wall clock.
        return max(0, time.monotonic() - self.captured_tick) * 1000

    def as_frame(self):
        # Copy six small references, NOT either JPEG's bytes.
        return {
            "at": self.captured_at, "jpeg": self.jpeg, "native_jpeg": self.native_jpeg,
            "generation": self.generation, "sequence": self.sequence,
        }


@dataclass(frozen=True, slots=True)
class GeometryFrame:
    generation: str
    frame_at: float
    observation_at: float | None
    revision: str
    tracking_ms: float
    people: int
    labels_header: str
    geometry_header: str
    static_geometry_header: str


def preview_delivery(frame, geometry, *, raw=False, geometry_grace=0.3):
    """Pure response selection: stale geometry NEVER chooses or blocks the JPEG.

    Existing visual_grace bounds how long positions may be displayed without a
    new geometry update. Identity locks themselves are not expired/reset here.
    """
    if frame is None or frame.age_ms() > 8000:
        return None
    now = time.time()
    same_connection = geometry is not None and geometry.generation == frame.generation
    geometry_age = max(0, now - geometry.frame_at) * 1000 if same_connection else None
    fresh = bool(
        same_connection and not raw and geometry.frame_at <= frame.captured_at
        and geometry_age <= geometry_grace * 1000
    )
    observation_at = geometry.observation_at if same_connection else None
    revision = f"{frame.revision}:g{geometry.revision if fresh else 'none'}:{int(raw)}"
    headers = {
        "X-Captured-At": str(frame.captured_at),
        "X-Frame-Revision": frame.revision,
        "X-Frame-Sequence": str(frame.sequence),
        "X-Frame-Generation": frame.generation,
        "X-Preview-Revision": revision,
        "X-Frame-Age-Ms": str(round(frame.age_ms(), 1)),
        "X-Geometry-Captured-At": str(geometry.frame_at) if same_connection else "",
        "X-Geometry-Age-Ms": str(round(geometry_age, 1)) if geometry_age is not None else "",
        "X-Geometry-Remaining-Ms": str(max(0, geometry_grace*1000-geometry_age)) if fresh else "0",
        "X-Analysis-Captured-At": str(observation_at) if observation_at is not None else "",
        "X-Analysis-Age-Ms": str(round(max(0, frame.captured_at-observation_at)*1000, 1))
        if observation_at is not None else "-1",
        "X-People-Count": str(geometry.people) if fresh else "",
        "X-Preview-Tracking-Ms": str(geometry.tracking_ms) if fresh else "0",
        "X-Overlay-State": "current" if fresh else "unavailable_or_stale",
        "X-Workledger-Labels": geometry.labels_header if fresh else _header([]),
        "X-Workledger-Geometry": geometry.geometry_header if fresh else (
            geometry.static_geometry_header if same_connection and not raw else _header({})
        ),
        "Cache-Control": "no-store",
    }
    return frame.jpeg, headers


class RawFrameDistributor:
    """A queue consumer, never another camera reader or inference pipeline."""

    def __init__(self, decoder, camera_id, summary_seconds=5.0):
        self.decoder = decoder
        self.camera_id = camera_id
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._closed = False
        self._frame = None
        self._geometry = None
        self._state = {"state": "connecting", "message": "Waiting for decoded frame"}
        self._generation = str(uuid4())
        self._sequence = 0
        self._geometry_sequence = 0
        self._geometry_epoch = 0
        self._geometry_key = None
        # Fixed-size history contains timing/counters only, never previous JPEGs.
        self._points = deque(maxlen=256)
        self._replacements = 0
        self._last_processing_ms = 0.0
        self._error_type = None
        self._summary = SummaryGate(summary_seconds)
        self.thread = threading.Thread(
            target=self._run, name=f"raw-frames-{camera_id[:8]}", daemon=True
        )

    def start(self):
        self.thread.start()

    def ingest(self, message):
        """Publish one decoder message. Public for deterministic, camera-free tests."""
        began = time.perf_counter()
        received = time.monotonic()
        status = {key: message[key] for key in (
            "state", "message", "decoded_fps", "source_width", "source_height", "source_fps"
        ) if key in message}
        metrics = dict(message.get("capture_metrics") or {})
        status["capture_metrics"] = metrics
        if "jpeg" not in message:
            with self._lock:
                if self._closed:
                    return
                self._state = status
                if message.get("state") != "online":
                    # Reconnect must never inherit another connection's boxes/JPEG.
                    self._generation = str(uuid4())
                    self._frame = self._geometry = None
                    self._geometry_epoch += 1
                    self._points.clear()
            return
        timestamp = float(message["at"])
        if not math.isfinite(timestamp) or not isinstance(message["jpeg"], bytes):
            raise ValueError("Invalid decoder frame")
        native = message.get("native_jpeg") or message["jpeg"]
        if not isinstance(native, bytes):
            raise ValueError("Invalid native frame")
        captured_tick = message.get("capture_monotonic")
        if captured_tick is None:
            captured_tick = received - max(0, time.time() - timestamp)
        if not math.isfinite(float(captured_tick)):
            raise ValueError("Invalid capture clock")
        with self._lock:
            if self._closed:
                return
            self._sequence += 1
            if self._frame is not None:
                self._replacements += 1
            self._frame = RawFrame(
                self._generation, self._sequence, timestamp, float(captured_tick),
                message["jpeg"], native,
            )
            self._state = {**status, "last_frame": timestamp}
            self._points.append((received, self._sequence,
                                 metrics.get("grabbed_since_connection"),
                                 metrics.get("retrieved_since_connection")))
            self._error_type = None
            self._last_processing_ms = (time.perf_counter() - began) * 1000
        if self._summary.ready():
            measured = self.status()
            stream_event(
                "raw_frames", "publication_summary", camera_id=self.camera_id,
                duration_ms=measured["raw_processing_ms"],
                frame_age_ms=measured["raw_frame_age_ms"],
                raw_publication_fps=measured["raw_publication_fps"],
                retrieved_fps=measured["retrieved_fps"],
                capture_fps=measured["capture_fps"],
                raw_replacements=measured["raw_replacements"],
            )

    def snapshot(self):
        with self._lock:
            return self._frame

    def read(self):
        """Coherent frame/status pair for existing runtime consumers."""
        with self._lock:
            state = dict(self._state)
            state["capture_metrics"] = dict(state.get("capture_metrics") or {})
            return self._frame, state

    def geometry(self):
        with self._lock:
            return self._geometry

    def view(self):
        """Atomic pair of immutable references; callers do not hold this lock."""
        with self._lock:
            return self._frame, self._geometry

    def invalidate_geometry(self):
        with self._lock:
            self._geometry = None
            self._geometry_epoch += 1

    def geometry_ticket(self):
        with self._lock:
            return self._generation, self._geometry_epoch

    def publish_geometry(self, frame, analysis, result, geometry, ticket=None):
        """Freeze display metadata only; do not publish or calculate attendance here."""
        static = {key: value for key, value in geometry.items() if key != "anchors"}
        labels_header = _header(result["labels"])
        geometry_header, static_header = _header(geometry), _header(static)
        with self._lock:
            if self._closed or frame.get("generation") != self._generation:
                return False
            if ticket is not None and ticket != (self._generation, self._geometry_epoch):
                # An admin correction may have invalidated labels after rendering
                # released preview.lock. Do not resurrect that in-flight result.
                return False
            key = (frame.get("sequence"), (analysis or {}).get("at"),
                   (analysis or {}).get("revision"), labels_header, geometry_header)
            if self._geometry is not None and self._geometry_key == key:
                # Re-reading a cached render is not a new geometry publication.
                return True
            self._geometry_key = key
            self._geometry_sequence += 1
            self._geometry = GeometryFrame(
                self._generation, frame["at"], (analysis or {}).get("at"),
                str(self._geometry_sequence), result["tracking_ms"], result["people"],
                labels_header, geometry_header, static_header,
            )
            return True

    def status(self):
        tick = time.monotonic()
        process = getattr(self.decoder, "process", None)
        decoder_alive = process.is_alive() if process is not None else None
        with self._lock:
            while self._points and tick - self._points[0][0] > 5:
                self._points.popleft()
            rates = [None, None, None]
            if len(self._points) > 1:
                first, last = self._points[0], self._points[-1]
                elapsed = last[0] - first[0]
                if elapsed > 0:
                    for index in range(1, 4):
                        if first[index] is not None and last[index] is not None:
                            delta = last[index] - first[index]
                            rates[index - 1] = round(delta / elapsed, 2) if delta >= 0 else None
            frame = self._frame
            return {
                "raw_worker_alive": self.thread.is_alive(),
                "decoder_process_alive": decoder_alive,
                "raw_sequence": frame.sequence if frame else None,
                "raw_frame_age_ms": frame.age_ms() if frame else None,
                "raw_publication_fps": rates[0], "capture_fps": rates[1],
                "retrieved_fps": rates[2], "raw_replacements": self._replacements,
                "raw_processing_ms": round(self._last_processing_ms, 3),
                "raw_error_type": self._error_type,
            }

    def _run(self):
        while not self._stop.is_set():
            try:
                # Sole queue consumer: runtime/HTTP must never call Decoder.poll().
                message = self.decoder.poll()
                if message is not None:
                    self.ingest(message)
                else:
                    process = getattr(self.decoder, "process", None)
                    if process is not None and not process.is_alive():
                        with self._lock:
                            changed = self._state.get("state") != "error"
                        if changed:
                            self.ingest({"state": "error", "message": "Decoder stopped; reconnect camera"})
                            stream_event("raw_frames", "decoder_stopped", level="ERROR",
                                         camera_id=self.camera_id)
            except Exception as error:
                kind = type(error).__name__
                with self._lock:
                    changed = self._error_type != kind
                    self._error_type = kind
                    self._frame = self._geometry = None
                    self._state = {"state": "error", "message": "Raw distribution unavailable"}
                    self._points.clear()
                if changed:
                    stream_event("raw_frames", "distribution_error", level="ERROR",
                                 camera_id=self.camera_id, error_type=kind)
            self._stop.wait(0.005)

    def close(self):
        # Invalidate first: even a late queue result cannot republish after stop.
        with self._lock:
            self._closed = True
            self._frame = self._geometry = None
        self._stop.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=2)
        if self.thread.is_alive():
            stream_event("raw_frames", "shutdown_timeout", level="ERROR", camera_id=self.camera_id)
