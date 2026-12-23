"""Run raw-distribution regressions without opening the production database."""

import os
import sys
import tempfile

settings = {
    "WORKLEDGER_DATABASE_URL": "sqlite:///:memory:",
    "WORKLEDGER_MODE": "test",
    "WORKLEDGER_LOCAL_AI": "false",
}
previous = {key: os.environ.get(key) for key in settings}
os.environ.update(settings)
import workledger.main  # noqa: E402, F401

for key, value in previous.items():
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value

import pytest  # noqa: E402

if __name__ == "__main__":
    sys.exit(pytest.main([
        "-q", "-p", "no:cacheprovider",
        "--basetemp=" + tempfile.mkdtemp(prefix="workledger-read-check-"),
        "tests/test_raw_frames.py",
        "tests/test_raw_distribution_api.py",
        "tests/test_enrollment_read_counts.py",
    ]))
