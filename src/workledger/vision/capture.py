"""Killable RTSP decoder processes; bounded latest-frame buffers and reconnects."""

import multiprocessing as mp
import os
import queue
import threading
import time
from collections import deque


def _publish(output, value):
    try:
        output.put_nowait(value)
    except queue.Full:
        try:
            output.get_nowait()
        except queue.Empty:
            pass
        try:
            output.put_nowait(value)
        except queue.Full:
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
        self.thread = threading.Thread(target=self.run, name="rtsp-latest-reader", daemon=True)
        self.thread.start()

    def run(self):
        try:
            while not self.stop.is_set() and not self.closed.is_set():
                if not self.capture.grab():
                    raise RuntimeError("Stream interrupted")
                tick = time.monotonic()
                self.grabs.append(tick)
                while self.grabs and tick - self.grabs[0] >= 5:
                    self.grabs.popleft()
                if self.request.is_set():
                    self.request.clear()
                    okay, frame = self.capture.retrieve()
                    if not okay:
                        raise RuntimeError("Frame conversion failed")
                    with self.condition:
                        self.frame = (time.time(), frame, len(self.grabs) / 5)
                        self.sequence += 1
                        self.condition.notify_all()
        except Exception:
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


def capture_process(config, output, stop):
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
        while not stop.is_set():
            capture = None
            reader = None
            try:
                _publish(output, {"state": "connecting", "at": time.time()})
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
                        _publish(
                            output,
                            {
                                "state": "online",
                                "at": now,
                                "jpeg": jpeg.tobytes(),
                                "decoded_fps": round(decoded_fps, 1),
                                "native_jpeg": native_jpeg or jpeg.tobytes(),
                                "source_width": width,
                                "source_height": height,
                                "source_fps": source_fps,
                            },
                        )
                        backoff = 2
            except Exception:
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
    def __init__(self, config):
        context = mp.get_context("spawn")
        self.output = context.Queue(maxsize=1)
        self.stop_event = context.Event()
        self.process = context.Process(
            target=capture_process, args=(config, self.output, self.stop_event), daemon=True
        )
        self.process.start()
        self.started = time.time()

    def poll(self):
        latest = None
        while True:
            try:
                latest = self.output.get_nowait()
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
