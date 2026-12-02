import pytest
from aavail.logging import read_log, write_log


def test_append_roundtrip(tmp_path):
    path = tmp_path / "logs/events.jsonl"
    write_log(path, {"country": "Việt Nam", "value": 1})
    write_log(path, {"value": 2})
    records = read_log(path)
    assert len(records) == 2
    assert records[0]["country"] == "Việt Nam"
    assert records[1]["value"] == 2
    assert records[0]["timestamp"].endswith("+00:00")


def test_nonfinite_log_rejected(tmp_path):
    with pytest.raises(ValueError):
        write_log(tmp_path / "events.jsonl", {"value": float("nan")})
