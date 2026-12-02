import pandas as pd
import pytest
from aavail.model import metrics
from aavail.monitoring import drift_signal, monitor


def test_metrics_hand_calculated():
    result = metrics([10, 20], [12, 16])
    assert result["mae"] == 3
    assert result["rmse"] == pytest.approx(10 ** 0.5)
    assert result["wape"] == 0.2
    assert metrics([0], [2])["wape"] is None


def test_only_mature_labels_are_scored():
    truth = pd.DataFrame({"country": "all", "date": pd.date_range("2019-01-01", periods=40), "revenue": 1})
    rows = [{"country": "all", "date": date, "predicted_revenue": 35,
             "baseline_revenue": 30, "latency_ms": 2} for date in ["2019-01-01", "2019-01-20"]]
    scored, report = monitor(rows, truth, "2019-02-09")
    assert len(scored) == 1
    assert report[0]["mae"] == 5
    assert report[0]["alert_worse_than_baseline"]
    incomplete = truth.drop(index=0)
    assert monitor(rows, incomplete, "2019-02-09")[0].empty


def test_mean_shift_signal():
    assert drift_signal([1, 2, 3], [1, 2, 3])["alert"] is False
    assert drift_signal([1, 2, 3], [10, 11, 12])["alert"] is True
