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


def preview_image(frame):
    import cv2

    height, width = frame.shape[:2]
    return cv2.resize(frame, (1280, round(height * 1280 / width))) if width > 1280 else frame


class LatestDecodedFrame:
    """One immutable native array reference; encoding cannot block the reader."""

    def __init__(self):
        self.lock = threading.Lock()
        self.value = None

    def put(self, value):
        with self.lock:
            self.value = value

    def get(self):
        with self.lock:
            return self.value


def drain_capture(capture, latest, stop, failed, live_fps):
    import time

    from .timing import FrameCadence

    cadence, decoded = FrameCadence(), deque()
    try:
        while not stop.is_set():
            if not capture.grab():
                break
            now, tick = time.time(), time.monotonic()
            decoded.append(tick)
            while decoded and tick - decoded[0] >= 5:
                decoded.popleft()
            if not cadence.ready(tick, live_fps):
                continue
            okay, frame = capture.retrieve()
            if not okay:
                break
            # OpenCV returns a new array; it is never mutated after publication.
            latest.put({"native": frame, "at": now, "decoded_fps": round(len(decoded) / 5, 1)})
    finally:
        failed.set()


def native_server(connection, latest, stop):
    try:
        while not stop.is_set():
            if connection.poll(0.1):
                connection.recv()
                connection.send(latest.get())
    except (EOFError, OSError):
        pass
    finally:
        connection.close()


def capture_process(config, output, stop, native_connection=None):
    # Avoid exposing RTSP credentials through native diagnostics.
    with open(os.devnull, "w") as sink:
        os.dup2(sink.fileno(), 2)
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
        os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
        import cv2

        from .onvif import rtsp_url

        cv2.setNumThreads(1)
        latest = LatestDecodedFrame()
        if native_connection is not None:
            threading.Thread(
                target=native_server, args=(native_connection, latest, stop), daemon=True
            ).start()
        backoff = 2
        fps = min(config.get("live_fps", 15), 15)
        while not stop.is_set():
            capture, reader = None, None
            reader_stop, failed = threading.Event(), threading.Event()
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
                reader = threading.Thread(
                    target=drain_capture,
                    args=(capture, latest, reader_stop, failed, fps),
                    daemon=True,
                )
                reader.start()
                published = None
                while not stop.is_set() and not failed.is_set():
                    packet = latest.get()
                    if packet and packet["at"] != published:
                        native = packet["native"]
                        height, width = native.shape[:2]
                        okay, jpeg = cv2.imencode(
                            ".jpg", preview_image(native), [cv2.IMWRITE_JPEG_QUALITY, 82]
                        )
                        if okay:
                            _publish(
                                output,
                                {
                                    "state": "online",
                                    "at": packet["at"],
                                    "jpeg": jpeg.tobytes(),
                                    "decoded_fps": packet["decoded_fps"],
                                    "source_width": width,
                                    "source_height": height,
                                    "source_fps": source_fps,
                                },
                            )
                            published, backoff = packet["at"], 2
                    stop.wait(1 / fps)
                if not stop.is_set():
                    raise RuntimeError("Stream interrupted")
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
                reader_stop.set()
                if reader is not None:
                    reader.join(timeout=4.5)
                if capture is not None and (reader is None or not reader.is_alive()):
                    capture.release()
                latest.put(None)
            stop.wait(backoff)
            backoff = min(30, backoff * 2)


class Decoder:
    def __init__(self, config):
        context = mp.get_context("spawn")
        self.output = context.Queue(maxsize=1)
        self.stop_event = context.Event()
        self.native_connection, native_child = context.Pipe()
        self.native_pending = False
        self.native_lock = threading.Lock()
        self.process = context.Process(
            target=capture_process,
            args=(config, self.output, self.stop_event, native_child),
            daemon=True,
        )
        self.process.start()
        native_child.close()
        self.started = time.time()

    def poll(self):
        latest = None
        while True:
            try:
                latest = self.output.get_nowait()
            except queue.Empty:
                return latest

    def native_frame(self, timeout=0.25):
        """At most one outstanding native-frame RPC; no native-image FIFO."""
        with self.native_lock:
            try:
                if not self.native_pending:
                    self.native_connection.send("latest")
                    self.native_pending = True
                if not self.native_connection.poll(timeout):
                    return None
                packet = self.native_connection.recv()
                self.native_pending = False
                if packet and time.time() - packet["at"] <= 3:
                    return packet
            except (EOFError, OSError):
                self.native_pending = False
            return None

    def close(self):
        self.stop_event.set()
        self.process.join(timeout=1)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=2)
        self.native_connection.close()
        self.output.close()
        self.output.cancel_join_thread()
