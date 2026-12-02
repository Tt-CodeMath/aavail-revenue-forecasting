"""Read the original JSON files (or a ZIP) without changing transaction values."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ALIASES = {"StreamID": "stream_id", "TimesViewed": "times_viewed", "total_price": "price"}
REQUIRED = {"country", "customer_id", "invoice", "price", "stream_id", "times_viewed", "year", "month", "day"}


def ingest(source):
    """Return normalized transactions and a file-level provenance manifest.

    ZIP members are read directly, never extracted. Exact duplicates are reported
    but retained: the source has no unique line identifier proving they are errors.
    """
    source = Path(source)
    if source.is_file() and source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            payloads = [(n, archive.read(n)) for n in sorted(archive.namelist())
                        if n.endswith(".json") and not n.startswith("__MACOSX/")]
    elif source.is_dir():
        payloads = [(f.name, f.read_bytes()) for f in sorted(source.glob("*.json"))]
    else:
        raise FileNotFoundError(f"Data source not found: {source}")
    if not payloads:
        raise ValueError("No JSON files found")
    frames, manifest = [], []
    for name, raw in payloads:
        frame = pd.DataFrame(json.loads(raw)).rename(columns=ALIASES)
        if frame.columns.duplicated().any() or set(frame.columns) != REQUIRED:
            raise ValueError(f"Unexpected schema in {name}: {list(frame.columns)}")
        frame["date"] = pd.to_datetime(frame[["year", "month", "day"]], errors="raise")
        for col in ["price", "times_viewed"]:
            frame[col] = pd.to_numeric(frame[col], errors="raise")
            if not np.isfinite(frame[col]).all():
                raise ValueError(f"Missing or non-finite {col} in {name}")
        if frame.country.isna().any() or not frame.country.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
            raise ValueError(f"Invalid country in {name}")
        manifest.append({"file": name, "sha256": hashlib.sha256(raw).hexdigest(),
                         "rows": len(frame), "columns": list(frame.columns)})
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).sort_values("date"), manifest


def quality(frame):
    return {"rows": len(frame), "start": str(frame.date.min().date()),
            "end": str(frame.date.max().date()), "countries": int(frame.country.nunique()),
            "missing": {k: int(v) for k, v in frame.isna().sum().items()},
            "exact_duplicates": int(frame.duplicated().sum()),
            "negative_prices": int((frame.price < 0).sum()),
            "total_revenue": float(frame.price.sum())}


def daily(frame, countries=None):
    """One common observed calendar for every country, plus an independent total.

    Zero-filled days assume complete daily delivery. The first/last source dates
    are boundaries, not evidence that a partial calendar month is complete.
    """
    dates = pd.date_range(frame.date.min(), frame.date.max(), freq="D")
    result = []
    country_names = sorted(set(frame.country.unique()) | set([] if countries is None else countries))
    for country in ["all", *country_names]:
        subset = frame if country == "all" else frame[frame.country == country]
        grouped = subset.groupby("date").agg(revenue=("price", "sum"),
                  purchases=("price", "size"), views=("times_viewed", "sum"))
        grouped = grouped.reindex(dates, fill_value=0).rename_axis("date").reset_index()
        grouped["country"] = country
        result.append(grouped)
    return pd.concat(result, ignore_index=True)


def read_daily(path):
    return pd.read_csv(path, parse_dates=["date"])
