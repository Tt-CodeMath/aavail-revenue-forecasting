"""At origin d: features use dates < d; target covers d through d+29."""
import numpy as np
import pandas as pd

HORIZON = 30
LOOKBACK = 90


def features(series):
    series = series.sort_index()
    if not isinstance(series.index, pd.DatetimeIndex) or series.index.has_duplicates:
        raise ValueError("Expected a unique daily date index")
    if not series.index.equals(pd.date_range(series.index.min(), series.index.max(), freq="D")):
        raise ValueError("Daily calendar has gaps")
    # One extra origin lets the latest observed day predict the next 30 days.
    values = series.reindex(pd.date_range(series.index.min(), series.index.max() + pd.Timedelta(days=1)))
    past = values.shift(1)
    x = pd.DataFrame(index=values.index)
    for window in [7, 14, 30, 90]:
        x[f"revenue_{window}"] = past.rolling(window).sum()
    x["std_30"] = past.rolling(30).std()
    x["smooth_30"] = past.ewm(alpha=0.2, adjust=False).mean() * 30
    x["month_sin"] = np.sin(2 * np.pi * x.index.month / 12)
    x["month_cos"] = np.cos(2 * np.pi * x.index.month / 12)
    x["weekday"] = x.index.dayofweek
    y = values.rolling(HORIZON).sum().shift(-(HORIZON - 1))
    return x.dropna(), y.reindex(x.dropna().index)


def known_labels(x, y, cutoff):
    """A training label is eligible only after its entire horizon has arrived."""
    mask = y.notna() & (x.index + pd.Timedelta(days=HORIZON - 1) <= pd.Timestamp(cutoff))
    return x.loc[mask], y.loc[mask]
