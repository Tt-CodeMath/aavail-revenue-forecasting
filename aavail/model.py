"""Small per-country models with explicit information cutoffs."""
import os
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import features, known_labels

NAMES = ["naive", "smooth", "ridge", "random_forest", "gradient_boosting"]


def estimator(name):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10))
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=60, min_samples_leaf=5, random_state=42, n_jobs=1)
    if name == "gradient_boosting":
        return GradientBoostingRegressor(n_estimators=60, max_depth=2, min_samples_leaf=5, random_state=42)
    if name not in NAMES:
        raise ValueError(f"Unknown model: {name}")
    return None


def forecast(name, fitted, x):
    if name == "naive":
        return x.revenue_30.to_numpy()
    if name == "smooth":
        return x.smooth_30.to_numpy()
    return fitted.predict(x)


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    error = actual - predicted
    denominator = np.abs(actual).sum()
    return {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.mean(error ** 2))),
            "wape": float(np.abs(error).sum() / denominator) if denominator else None}


def compare(series):
    """Two expanding validation blocks; a final 60-origin untouched test block.

    Labels that cross a fold's first prediction date are purged. Models stay
    fixed within each block; newly observed history supplies later features.
    """
    x, y = features(series)
    end = series.index.max()
    test_start = end - pd.Timedelta(days=89)
    # A 29-day gap after each 60-origin block keeps its labels entirely
    # before the next block, including the final held-out test period.
    validation_starts = [test_start - pd.Timedelta(days=178), test_start - pd.Timedelta(days=89)]
    records, predictions = [], []
    for start in [*validation_starts, test_start]:
        split = "test" if start == test_start else "validation"
        train_x, train_y = known_labels(x, y, start - pd.Timedelta(days=1))
        if len(train_x) < 60:
            raise ValueError("Not enough history for three temporal evaluation blocks")
        mask = (x.index >= start) & (x.index < start + pd.Timedelta(days=60)) & y.notna()
        evaluation_x, actual = x.loc[mask], y.loc[mask]
        for name in NAMES:
            fitted = estimator(name)
            if fitted is not None:
                fitted.fit(train_x, train_y)
            predicted = forecast(name, fitted, evaluation_x)
            records.append({"model": name, "split": split, "fold_start": str(start.date()),
                            "train_label_end": str((train_x.index.max() + pd.Timedelta(days=29)).date()),
                            "n_train": len(train_x), "n_eval": len(actual), **metrics(actual, predicted)})
            for date, truth, pred in zip(evaluation_x.index, actual, predicted):
                predictions.append({"date": date, "model": name, "split": split,
                                    "actual": truth, "predicted": pred})
    scores = pd.DataFrame(records)
    # Test scores are never used to choose the model.
    selected = scores[scores.split == "validation"].groupby("model", sort=False).mae.mean().idxmin()
    return selected, scores, pd.DataFrame(predictions)


def train_bundle(daily, selections, cutoff=None):
    cutoff = pd.Timestamp(cutoff) if cutoff is not None else daily.date.max()
    available = daily[daily.date <= cutoff]
    if available.empty or available.date.max() != cutoff:
        raise ValueError("Training cutoff is outside observed data")
    models = {}
    for country, name in selections.items():
        series = available[available.country == country].set_index("date").revenue
        x, y = features(series)
        train_x, train_y = known_labels(x, y, cutoff)
        if len(train_x) < 30:
            raise ValueError(f"Insufficient training history for {country}")
        fitted = estimator(name)
        if fitted is not None:
            fitted.fit(train_x, train_y)
        models[country] = {"name": name, "estimator": fitted, "n_train": len(train_x),
                           "label_end": str((train_x.index.max() + pd.Timedelta(days=29)).date())}
    return {"version": uuid4().hex, "cutoff": str(cutoff.date()), "models": models}


def save_bundle(bundle, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    joblib.dump(bundle, temporary)
    os.replace(temporary, path)


def predict(bundle, daily, country, date):
    if country not in bundle["models"]:
        raise ValueError("Unsupported country")
    origin = pd.Timestamp(date)
    if origin <= pd.Timestamp(bundle["cutoff"]):
        raise ValueError("Date must follow model training cutoff; retrain with an earlier cutoff for historical forecasts")
    history = daily[(daily.country == country) & (daily.date < origin)]
    if history.empty or history.date.max() != origin - pd.Timedelta(days=1):
        raise ValueError("History must be observed through the day before the forecast date")
    x, _ = features(history.set_index("date").revenue)
    if origin not in x.index:
        raise ValueError("At least 90 observed calendar days are required")
    model = bundle["models"][country]
    value = float(forecast(model["name"], model["estimator"], x.loc[[origin]])[0])
    if not np.isfinite(value):
        raise ValueError("Prediction is not finite")
    return {"country": country, "date": str(origin.date()), "horizon_days": 30,
            "end_date": str((origin + pd.Timedelta(days=29)).date()), "predicted_revenue": value,
            "baseline_revenue": float(x.loc[origin, "revenue_30"]),
            "recent_revenue": float(x.loc[origin, "revenue_7"]),
            "model": model["name"], "model_version": bundle["version"], "training_cutoff": bundle["cutoff"]}
