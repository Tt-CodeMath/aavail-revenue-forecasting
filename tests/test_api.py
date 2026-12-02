import pandas as pd
import pytest
from aavail.api import create_app


@pytest.mark.parametrize("country", ["all", "A"])
def test_predict(client, history, country):
    date = str((history.date.max() + pd.Timedelta(days=1)).date())
    response = client.post("/predict", json={"country": country, "date": date})
    assert response.status_code == 200
    assert response.json["horizon_days"] == 30
    assert response.json["country"] == country


@pytest.mark.parametrize("body", [None, [], {}, {"country": "all"},
    {"country": "all", "date": "2019-02-30"}, {"country": "all", "date": "2019-1-1"},
    {"country": "unknown", "date": "2019-05-16"}, {"country": 5, "date": "2019-05-16"}])
def test_invalid_requests(client, body):
    assert client.post("/predict", json=body).status_code == 400


def test_health_and_missing_model(tmp_path):
    client = create_app(tmp_path).test_client()
    assert client.get("/health").json["model_ready"] is False
    assert client.post("/predict", json={"country": "all", "date": "2019-01-01"}).status_code == 503


def test_train_and_logs(client, runtime):
    assert client.post("/train", json={}).status_code == 200
    assert client.get("/logfile?type=training").status_code == 200
    assert client.get("/logfile?type=../../model").status_code == 400
    assert client.get("/logfile?type=predictions").status_code == 404
    assert (runtime / "logs/training.jsonl").is_file()


def test_bad_training_request(client):
    assert client.post("/train", json=[]).status_code == 400
    assert client.post("/train", json={"cutoff": "2099-01-01"}).status_code == 400
    assert client.post("/train", json={"cutoff": []}).status_code == 400


def test_method(client):
    assert client.get("/predict").status_code == 405


def test_cache_refreshes_observations_and_models(client, runtime, history):
    origin = history.date.max() + pd.Timedelta(days=1)
    body = {"country": "A", "date": str(origin.date())}
    first = client.post("/predict", json=body).json
    changed = history.copy()
    changed.loc[(changed.country == "A") & (changed.date == history.date.max()), "revenue"] += 100
    changed.to_csv(runtime / "observed.csv", index=False)
    second = client.post("/predict", json=body).json
    assert second["predicted_revenue"] == pytest.approx(first["predicted_revenue"] + 100)
    client.post("/train", json={})
    third = client.post("/predict", json=body).json
    assert third["model_version"] != second["model_version"]
