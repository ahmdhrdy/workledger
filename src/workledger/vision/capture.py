"""Killable RTSP decoder processes; bounded latest-frame buffers and reconnects."""

import multiprocessing as mp
import os
import queue
import threading
import time
from collections import deque

from .stream_logging import (
    SummaryGate,
    configure_producer,
    stream_event,
)


def _publish(output, value, metrics=None):
    if metrics is not None and "jpeg" in value:
        value["capture_metrics"] = dict(metrics)
    try:
        output.put_nowait(value)
    except queue.Full:
        try:
            removed = output.get_nowait()
            if metrics is not None and "jpeg" in removed:
                metrics["queue_overwrites_total"] += 1
        except queue.Empty:
            pass
        try:
            if metrics is not None and "jpeg" in value:
                value["capture_metrics"] = dict(metrics)
            output.put_nowait(value)
        except queue.Full:
            if metrics is not None and "jpeg" in value:
                metrics["publish_failures_total"] += 1
            pass


class LatestRTSPReader:
    """Only this daemon owns grab/retrieve; encoding cannot stop socket draining."""

    def __init__(self, capture, stop):
        self.capture, self.stop = capture, stop
        self.request = threading.Event()
        self.condition = threading.Condition()
        self.frame = None
        self.sequence = 0
        self.failed = False
        self.closed = threading.Event()
        self.grabs = deque()
        self.grabbed_total = self.retrieved_total = 0
        self.last_grab_ms = self.last_retrieve_ms = None
        self.last_retrieved_tick = None
        self.failure_stage = self.failure_type = None
        self.thread = threading.Thread(target=self.run, name="rtsp-latest-reader", daemon=True)
        self.thread.start()

    def run(self):
        try:
            while not self.stop.is_set() and not self.closed.is_set():
                self.failure_stage = "grab"
                grab_began = time.perf_counter()
                if not self.capture.grab():
                    raise RuntimeError("Stream interrupted")
                self.last_grab_ms = (time.perf_counter() - grab_began) * 1000
                tick = time.monotonic()
                self.grabbed_total += 1
                self.grabs.append(tick)
                while self.grabs and tick - self.grabs[0] >= 5:
                    self.grabs.popleft()
                if self.request.is_set():
                    self.request.clear()
                    self.failure_stage = "retrieve"
                    retrieve_began = time.perf_counter()
                    okay, frame = self.capture.retrieve()
                    if not okay:
                        raise RuntimeError("Frame conversion failed")
                    self.last_retrieve_ms = (time.perf_counter() - retrieve_began) * 1000
                    self.last_retrieved_tick = time.monotonic()
                    self.failure_stage = None
                    with self.condition:
                        self.retrieved_total += 1
                        self.frame = (time.time(), frame, len(self.grabs) / 5)
                        self.sequence += 1
                        self.condition.notify_all()
        except Exception as error:
            self.failure_type = type(error).__name__
            with self.condition:
                self.failed = True
                self.condition.notify_all()
        finally:
            self.capture.release()

    def latest(self, timeout=5):
        with self.condition:
            previous = self.sequence
            self.request.set()
            ready = self.condition.wait_for(
                lambda: self.sequence > previous or self.failed or self.stop.is_set(), timeout
            )
            if not ready or self.failed or self.stop.is_set():
                raise RuntimeError("RTSP reader unavailable")
            return self.frame

    def close(self):
        self.closed.set()
        self.thread.join(timeout=0.1)


def capture_process(config, output, stop, log_queue=None, camera_id=None,
                    log_level="INFO", summary_seconds=5.0):
    if log_queue is not None:
        log_queue.cancel_join_thread()
    configure_producer(log_queue, log_level)
    summary = SummaryGate(summary_seconds)
    attempt = 0
    published = 0
    # Native FFmpeg diagnostics can include URLs and passwords. They must never
    # reach the service console; expose only fixed, credential-free status codes.
    with open(os.devnull, "w") as sink:
        os.dup2(sink.fileno(), 2)
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
        os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
        import cv2

        from .onvif import rtsp_url
        from .timing import FrameCadence

        cv2.setNumThreads(1)

        backoff = 2
        metrics = {"queue_overwrites_total": 0, "publish_failures_total": 0}
        while not stop.is_set():
            capture = None
            reader = None
            try:
                _publish(output, {"state": "connecting", "at": time.time()})
                attempt += 1
                connection_began = time.perf_counter()
                stream_event("capture", "connection_attempt", camera_id=camera_id,
                             attempt=attempt, reconnects=max(0, attempt - 1))
                capture = cv2.VideoCapture(
                    rtsp_url(config),
                    cv2.CAP_FFMPEG,
                    [
                        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                        6000,
                        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                        4000,
                        cv2.CAP_PROP_N_THREADS,
                        int(config.get("decode_threads", 2)),
                    ],
                )
                if not capture.isOpened():
                    raise RuntimeError("Camera unavailable")
                stream_event("capture", "connected", camera_id=camera_id,
                             duration_ms=(time.perf_counter()-connection_began)*1000,
                             attempt=attempt)
                source_fps = capture.get(cv2.CAP_PROP_FPS)
                cadence = FrameCadence()
                reader = LatestRTSPReader(capture, stop)
                while not stop.is_set():
                    if not cadence.ready(time.monotonic(), min(config.get("live_fps", 15), 20)):
                        stop.wait(0.002)
                        continue
                    now, native, decoded_fps = reader.latest()
                    height, width = native.shape[:2]
                    frame = native
                    native_jpeg = None
                    if width > 1280:
                        okay, encoded_native = cv2.imencode(
                            ".jpg", native, [cv2.IMWRITE_JPEG_QUALITY, 95]
                        )
                        if not okay:
                            raise RuntimeError("Native frame conversion failed")
                        native_jpeg = encoded_native.tobytes()
                        frame = cv2.resize(native, (1280, round(height * 1280 / width)))

                    okay, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                    if okay:
                        metrics.update(
                            grabbed_since_connection=reader.grabbed_total,
                            retrieved_since_connection=reader.retrieved_total,
                            not_retrieved_since_connection=max(
                                0, reader.grabbed_total - reader.retrieved_total
                            ),
                        )
                        _publish(
                            output,
                            {
                                "state": "online",
                                "at": now,
                                # Same monotonic clock across local processes; no OSD time.
                                "capture_monotonic": reader.last_retrieved_tick,
                                "jpeg": jpeg.tobytes(),
                                "decoded_fps": round(decoded_fps, 1),
                                "native_jpeg": native_jpeg or jpeg.tobytes(),
                                "source_width": width,
                                "source_height": height,
                                "source_fps": source_fps,
                            },
                            metrics,
                        )
                        published += 1
                        if summary.ready():
                            stream_event(
                                "capture", "summary", camera_id=camera_id,
                                grabbed=reader.grabbed_total,
                                retrieved=reader.retrieved_total,
                                published=published,
                                queue_overwrites=metrics["queue_overwrites_total"],
                                queue_publish_failures=metrics["publish_failures_total"],
                                duration_ms=reader.last_grab_ms,
                                decode_ms=reader.last_retrieve_ms,
                                last_retrieve_age_ms=(
                                    (time.monotonic()-reader.last_retrieved_tick)*1000
                                    if reader.last_retrieved_tick is not None else None
                                ),
                            )
                        backoff = 2
            except Exception as error:
                stream_event(
                    "capture", "reconnecting", level="WARNING", camera_id=camera_id,
                    error_type=(reader.failure_type if reader and reader.failure_type
                                else type(error).__name__),
                    source=(reader.failure_stage if reader and reader.failure_stage
                            else "connection_or_frame_pipeline"),
                )
                _publish(
                    output,
                    {
                        "state": "reconnecting",
                        "at": time.time(),
                        "message": "Unable to read RTSP. Check address, credentials, RTSP service and Wi-Fi.",
                    },
                )
            finally:
                if reader is not None:
                    reader.close()
                if capture is not None and reader is None:
                    capture.release()
            stop.wait(backoff)
            backoff = min(30, backoff * 2)


class Decoder:
    def __init__(self, config, log_queue=None, camera_id=None,
                 log_level="INFO", summary_seconds=5.0):
        context = mp.get_context("spawn")
        self.output = context.Queue(maxsize=1)
        self.stop_event = context.Event()
        self.process = context.Process(
            target=capture_process,
            args=(config, self.output, self.stop_event, log_queue, camera_id,
                  log_level, summary_seconds),
            daemon=True
        )
        self.process.start()
        self.started = time.time()
        self.poll_discarded_frames = 0

    def poll(self):
        """Called only by RawFrameDistributor, never by HTTP/inference consumers."""
        latest = None
        while True:
            try:
                message = self.output.get_nowait()
                if latest is not None and "jpeg" in latest:
                    self.poll_discarded_frames += 1
                latest = message
                if "capture_metrics" in latest:
                    latest["capture_metrics"]["poll_discards_total"] = self.poll_discarded_frames
            except queue.Empty:
                return latest

    def close(self):
        self.stop_event.set()
        self.process.join(timeout=1)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=2)
        self.output.close()
        self.output.cancel_join_thread()