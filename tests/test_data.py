import json
from zipfile import ZipFile
import pandas as pd
import pytest
from aavail.data import daily, ingest


def record(**updates):
    return {"country": "A", "customer_id": None, "invoice": "C123", "total_price": 4,
            "StreamID": "s", "TimesViewed": 2, "year": 2019, "month": 1, "day": 1, **updates}


def test_zip_aliases_and_values(tmp_path):
    path = tmp_path / "data.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("nested/data.json", json.dumps([record(), record(day=3, total_price=-1)]))
    frame, manifest = ingest(path)
    assert frame.price.tolist() == [4, -1]
    assert len(manifest[0]["sha256"]) == 64
    result = daily(frame)
    assert result[result.country == "all"].revenue.tolist() == [4, 0, -1]
    assert result[result.country == "A"].revenue.sum() == 3


@pytest.mark.parametrize("updates", [{"day": 32}, {"total_price": None}, {"country": None}, {"bad": 1}])
def test_bad_records_fail(tmp_path, updates):
    (tmp_path / "data.json").write_text(json.dumps([record(**updates)]))
    with pytest.raises((ValueError, TypeError)):
        ingest(tmp_path)


def test_missing_and_empty_sources(tmp_path):
    with pytest.raises(FileNotFoundError):
        ingest(tmp_path / "missing")
    with pytest.raises(ValueError):
        ingest(tmp_path)


def test_all_includes_small_countries(tmp_path):
    rows = [record(), record(country="Small", total_price=2)]
    (tmp_path / "data.json").write_text(json.dumps(rows))
    frame, _ = ingest(tmp_path)
    result = daily(frame)
    assert result[result.country == "all"].revenue.iloc[0] == 6


def test_country_absent_from_delivery_has_zero_calendar(tmp_path):
    (tmp_path / "data.json").write_text(json.dumps([record(), record(day=3)]))
    frame, _ = ingest(tmp_path)
    result = daily(frame, countries=pd.Series(["Absent"]).to_numpy())
    assert result[result.country == "Absent"].revenue.tolist() == [0, 0, 0]
