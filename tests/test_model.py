import joblib
import numpy as np
import pandas as pd
import pytest
from aavail.features import features, known_labels
from aavail.model import compare, predict, save_bundle, train_bundle


def test_target_and_feature_boundaries():
    values = pd.Series(np.arange(1, 201), index=pd.date_range("2019-01-01", periods=200))
    x, y = features(values)
    origin = values.index[90]
    assert x.loc[origin, "revenue_30"] == sum(range(61, 91))
    assert y.loc[origin] == sum(range(91, 121))
    assert y.iloc[-30:].isna().all()
    assert x.index[-1] == values.index[-1] + pd.Timedelta(days=1)


def test_future_changes_cannot_change_features():
    values = pd.Series(np.arange(200, dtype=float), index=pd.date_range("2019-01-01", periods=200))
    first, _ = features(values)
    values.iloc[120:] = 999999
    changed, _ = features(values)
    pd.testing.assert_series_equal(first.iloc[30], changed.iloc[30])


def test_label_purge():
    values = pd.Series(1., index=pd.date_range("2019-01-01", periods=200))
    x, y = features(values)
    cutoff = pd.Timestamp("2019-06-01")
    tx, ty = known_labels(x, y, cutoff)
    assert (tx.index + pd.Timedelta(days=29) <= cutoff).all()
    assert ty.eq(30).all()


def test_training_roundtrip_and_predictions(history, tmp_path):
    bundle = train_bundle(history, {"all": "ridge", "A": "naive"})
    path = tmp_path / "model.joblib"
    save_bundle(bundle, path)
    loaded = joblib.load(path)
    date = history.date.max() + pd.Timedelta(days=1)
    assert predict(bundle, history, "all", date) == predict(loaded, history, "all", date)
    assert predict(bundle, history, "A", date)["predicted_revenue"] == pytest.approx(history[history.country == "A"].revenue.tail(30).sum())


@pytest.mark.parametrize("country,date", [("missing", "2020-01-01"), ("all", "2018-12-01"), ("all", "2025-01-01")])
def test_reject_unsafe_predictions(history, country, date):
    bundle = train_bundle(history, {"all": "naive"})
    with pytest.raises(ValueError):
        predict(bundle, history, country, date)


def test_past_prediction_ignores_future_history(history):
    cutoff = history.date.max() - pd.Timedelta(days=60)
    bundle = train_bundle(history, {"all": "ridge"}, cutoff)
    origin = cutoff + pd.Timedelta(days=1)
    expected = predict(bundle, history, "all", origin)
    changed = history.copy()
    changed.loc[changed.date >= origin, "revenue"] = 1e9
    assert predict(bundle, changed, "all", origin) == expected


def test_comparison_purges_every_fold(history):
    series = history[history.country == "all"].set_index("date").revenue
    name, scores, predictions = compare(series)
    assert name in set(scores.model)
    assert len(scores.model.unique()) == 5
    assert (pd.to_datetime(scores.train_label_end) < pd.to_datetime(scores.fold_start)).all()
    assert predictions.groupby(["split", "date"]).model.nunique().eq(5).all()
    validation = predictions[predictions.split == "validation"]
    test = predictions[predictions.split == "test"]
    assert validation.date.max() + pd.Timedelta(days=29) < test.date.min()


def test_calendar_gaps_rejected():
    series = pd.Series([1, 2], index=pd.to_datetime(["2019-01-01", "2019-01-03"]))
    with pytest.raises(ValueError):
        features(series)
