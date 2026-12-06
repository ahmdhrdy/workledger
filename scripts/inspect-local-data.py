"""Read-only database inventory and explicitly requested private face exports.

Run from the repository root. Does not start models or create/modify databases.
"""

import argparse
import base64
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import UUID


def readonly(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def inventory(path):
    with readonly(path) as db:
        print(f"\n{path}: quick_check={db.execute('PRAGMA quick_check').fetchone()[0]}")
        for (name,) in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ):
            quoted = '"' + name.replace('"', '""') + '"'
            count = db.execute(f"SELECT count(*) FROM {quoted}").fetchone()[0]
            columns = ", ".join(row[1] for row in db.execute(f"PRAGMA table_info({quoted})"))
            print(f"  {name}: {count} rows; {columns}")


def export(args, root):
    from cryptography.fernet import Fernet

    cipher = Fernet((root / "vision/vault.key").read_bytes())
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(destination, 0o700)
    count = 0

    def save(identifier, kind, jpeg):
        nonlocal count
        # Stored labels/names never become paths. Only UUIDs and fixed suffixes.
        identifier = str(UUID(identifier))
        path = destination / f"{identifier}-{kind}.jpg"
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(jpeg)
        os.chmod(path, 0o600)
        count += 1

    if args.export_enrollments:
        with readonly(root / "vision/local.db") as db:
            rows = db.execute("SELECT id,employee,payload FROM templates")
            for identifier, employee, payload in rows:
                if args.employee_id and employee != args.employee_id:
                    continue
                value = json.loads(cipher.decrypt(payload))
                if not isinstance(value, dict):
                    # Bare-vector legacy samples have no review thumbnail.
                    continue
                metadata = value.get("metadata", {})
                if metadata.get("thumbnail"):
                    save(
                        identifier,
                        "original",
                        base64.b64decode(metadata["thumbnail"], validate=True),
                    )
                for augmentation in value.get("augmentations", []):
                    if augmentation.get("kind") == "horizontal_flip" and augmentation.get(
                        "thumbnail"
                    ):
                        save(
                            identifier,
                            "horizontal-flip",
                            base64.b64decode(augmentation["thumbnail"], validate=True),
                        )
    if args.export_crossings:
        with readonly(root / "workledger.db") as db:
            rows = db.execute("""SELECT e.crossing_id,e.jpeg,
                CASE WHEN r.event_id IS NOT NULL THEN r.employee_id ELSE d.employee_id END
                FROM door_face_evidence e JOIN door_crossings d ON d.id=e.crossing_id
                LEFT JOIN event_reviews r ON r.event_id=d.source_event_id""")
            for identifier, payload, employee in rows:
                if args.employee_id and employee != args.employee_id:
                    continue
                save(identifier, "doorway", cipher.decrypt(payload))
    print(f"Exported {count} private JPEG previews to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".local"))
    parser.add_argument("--employee-id", help="Employee UUID (not employee code)")
    parser.add_argument("--export-enrollments", action="store_true")
    parser.add_argument("--export-crossings", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.employee_id:
        args.employee_id = str(UUID(args.employee_id))
    root = args.root.resolve()
    inventory(root / "workledger.db")
    inventory(root / "vision/local.db")
    for backup in sorted((root / "backups").glob("*.db")):
        inventory(backup)
    if args.export_enrollments or args.export_crossings:
        if not args.output:
            parser.error("Export requires an explicit --output directory")
        export(args, root)


if __name__ == "__main__":
    main()
