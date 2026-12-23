"""Nonblocking, sanitized camera-stream logging."""

import json
import logging
import math
import multiprocessing as mp
import queue
import sys
import time
from datetime import UTC, datetime
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from pathlib import Path

LOGGER_NAME = "workledger.stream"

ALLOWED_FIELDS = {
    "camera_id",
    "duration_ms",
    "frame_age_ms",
    "lock_wait_ms",
    "lock_hold_ms",
    "decode_ms",
    "resize_ms",
    "catchup_ms",
    "catchup_frames",
    "people_count",
    "label_count",
    "status",
    "source",
    "revision",
    "error_type",
    "attempt",
    "reconnects",
    "grabbed",
    "retrieved",
    "published",
    "queue_overwrites",
    "queue_publish_failures",
    "consumer_discards",
    "last_retrieve_age_ms",
    "preview_packet_age_ms",
    "producer_dropped_logs",
    "raw_publication_fps",
    "retrieved_fps",
    "capture_fps",
    "raw_replacements",
}
class StreamJSONFormatter(logging.Formatter):
    def format(self, record):
        result = {
            "timestamp": datetime.fromtimestamp(
                record.created, UTC
            ).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "component": record.component,
            "event": record.event,
            "pid": record.process,
            "thread": record.threadName,
        }
        result.update(record.stream_fields)
        return json.dumps(result, ensure_ascii=True, allow_nan=False)

class NonBlockingQueueHandler(QueueHandler):
    def __init__(self, output):
        super().__init__(output)
        self.dropped = 0

    def enqueue(self, record):
        record.stream_fields = {
            **record.stream_fields,
            "producer_dropped_logs": self.dropped,
        }
        try:
            self.queue.put_nowait(record)
        except Exception:
            # Logging must never interrupt capture or inference.
            self.dropped += 1


def configure_producer(output, level="INFO"):
    logger = logging.getLogger(LOGGER_NAME)

    # This logger is dedicated to stream diagnostics.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    logger.propagate = False
    logger.setLevel(level)

    if output is None:
        logger.addHandler(logging.NullHandler())
    else:
        logger.addHandler(NonBlockingQueueHandler(output))


def stream_event(component, event, *, level="INFO", **fields):
    try:
        logger = logging.getLogger(LOGGER_NAME)
        numeric_level = getattr(logging, level)
        if not logger.isEnabledFor(numeric_level):
            return

        safe = {}
        for key, value in fields.items():
            if key not in ALLOWED_FIELDS or value is None:
                continue

            if isinstance(value, bool):
                safe[key] = value
            elif isinstance(value, (int, float)):
                if math.isfinite(value):
                    safe[key] = value
            elif isinstance(value, str):
                safe[key] = value[:128]

        logger.log(
            numeric_level,
            event,
            extra={
                "component": component,
                "event": event,
                "stream_fields": safe,
            },
        )
    except Exception:
        # Observability must not change application behavior.
        pass

class SummaryGate:
    def __init__(self, interval=5.0):
        self.interval = interval
        self.next_at = 0.0

    def ready(self):
        now = time.monotonic()
        if now < self.next_at:
            return False
        self.next_at = now + self.interval
        return True

class StreamLogging:
    def __init__(self, settings):
        self.output = None
        self.listener = None
        self.handlers = []

        if not settings.stream_diagnostics:
            configure_producer(None)
            return

        folder = Path(settings.local_data_dir) / "logs"
        folder.mkdir(parents=True, exist_ok=True)

        context = mp.get_context("spawn")
        self.output = context.Queue(
            maxsize=settings.stream_log_queue_size
        )

        formatter = StreamJSONFormatter()

        terminal = logging.StreamHandler(sys.stdout)
        terminal.setFormatter(formatter)

        rotating = RotatingFileHandler(
            folder / "stream_debug.log",
            maxBytes=settings.stream_log_max_bytes,
            backupCount=settings.stream_log_backups,
            encoding="utf-8",
            delay=True,
        )
        rotating.setFormatter(formatter)

        self.handlers = [terminal, rotating]
        self.listener = QueueListener(
            self.output,
            *self.handlers,
            respect_handler_level=True,
        )
        self.listener.start()
        configure_producer(self.output, settings.stream_log_level)

    def close(self):
        if self.listener is None:
            return

        # Call only after camera/recognition producers have stopped.
        # QueueListener.stop() uses a nonblocking sentinel enqueue.
        deadline = time.monotonic() + 2.0
        while True:
            try:
                self.listener.stop()
                break
            except queue.Full:
                if time.monotonic() >= deadline:
                    return
                time.sleep(0.02)

        configure_producer(None)
        for handler in self.handlers:
            handler.close()

        self.output.close()
        self.output.cancel_join_thread()
