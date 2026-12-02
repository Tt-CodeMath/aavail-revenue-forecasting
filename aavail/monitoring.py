"""Score only mature 30-day labels and summarize operational signals."""
import numpy as np
import pandas as pd
from .model import metrics


def monitor(predictions, truth, observed_through):
    observed_through = pd.Timestamp(observed_through)
    joined = []
    for row in predictions:
        start = pd.Timestamp(row["date"])
        end = start + pd.Timedelta(days=29)
        if end > observed_through:
            continue
        actuals = truth[(truth.country == row["country"]) & truth.date.between(start, end)]
        if actuals.date.nunique() != 30:
            continue
        joined.append({**row, "actual": float(actuals.revenue.sum())})
    scored = pd.DataFrame(joined)
    summaries = []
    if scored.empty:
        return scored, summaries
    for country, group in scored.groupby("country"):
        selected = metrics(group.actual, group.predicted_revenue)
        baseline = metrics(group.actual, group.baseline_revenue)
        summaries.append({"country": country, "mature_labels": len(group), **selected,
                          "baseline_mae": baseline["mae"], "baseline_wape": baseline["wape"],
                          "p95_latency_ms": float(np.percentile(group.latency_ms, 95)),
                          "alert_worse_than_baseline": selected["mae"] > baseline["mae"]})
    return scored, summaries


def drift_signal(reference, current):
    """Transparent mean-shift heuristic, not a statistical drift diagnosis."""
    scale = max(float(np.std(reference)), 1e-9)
    shift = abs(float(np.mean(current)) - float(np.mean(reference))) / scale
    return {"standardized_mean_shift": shift, "alert": shift > 2}
