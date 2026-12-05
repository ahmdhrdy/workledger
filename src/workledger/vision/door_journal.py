"""Fsynced, encrypted retry spool. Never acknowledge uncommitted events as saved."""

import base64
import json
import os
from pathlib import Path
from uuid import UUID


class DoorJournal:
    def __init__(self, store):
        self.root = Path(store.directory) / "door-outbox"
        self.root.mkdir(parents=True, exist_ok=True)
        self.cipher = store.cipher
        self.errors = []

    def path(self, identifier):
        return self.root / (str(UUID(identifier)) + ".event")

    def put(self, event):
        value = dict(event)
        jpeg = value.pop("face_jpeg", None)
        if jpeg:
            value["face_jpeg_base64"] = base64.b64encode(jpeg).decode("ascii")
        sealed = self.cipher.encrypt(json.dumps(value).encode())
        target = self.path(event["id"])
        temporary = target.with_suffix(".tmp")
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(sealed)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        self._sync_directory()

    def _sync_directory(self):
        if os.name != "nt":
            descriptor = os.open(self.root, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)

    def remove(self, identifier):
        target = self.path(identifier)
        target.unlink(missing_ok=True)
        self._sync_directory()

    def load(self):
        self.errors = []
        events = []
        for path in self.root.glob("*.event"):
            try:
                if path.stat().st_size > 2_000_000:
                    raise ValueError("Oversized journal event")
                value = json.loads(self.cipher.decrypt(path.read_bytes()))
                if self.path(value["id"]) != path:
                    raise ValueError("Journal identity mismatch")
                encoded = value.pop("face_jpeg_base64", None)
                if encoded:
                    value["face_jpeg"] = base64.b64decode(encoded, validate=True)
                events.append(value)
            except Exception as error:
                # Keep unreadable files for key recovery/repair; never silently erase.
                self.errors.append(type(error).__name__)
        return sorted(events, key=lambda event: event["occurred_at"])
