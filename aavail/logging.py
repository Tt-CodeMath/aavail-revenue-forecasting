"""Append JSON Lines records; serialize writes inside this single-process app."""
import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

_lock = Lock()


def write_log(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {**record, "timestamp": datetime.now(timezone.utc).isoformat()}
    line = json.dumps(entry, allow_nan=False)
    with _lock, path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def read_log(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
