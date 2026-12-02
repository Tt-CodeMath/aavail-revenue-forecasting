import json
import numpy as np
import pandas as pd
import pytest

from aavail.api import create_app
from aavail.model import save_bundle, train_bundle


@pytest.fixture
def history():
    dates = pd.date_range("2018-01-01", periods=500)
    frames = []
    for country, scale in [("A", 1), ("B", 2), ("all", 3)]:
        frames.append(pd.DataFrame({"date": dates, "country": country,
            "revenue": scale * (100 + np.arange(500) * 0.1 + 20 * np.sin(np.arange(500) / 7))}))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def runtime(tmp_path, history):
    root = tmp_path / "isolated-runtime"
    root.mkdir()
    history.to_csv(root / "observed.csv", index=False)
    (root / "selections.json").write_text(json.dumps({"all": "ridge", "A": "naive"}))
    bundle = train_bundle(history, {"all": "ridge", "A": "naive"})
    save_bundle(bundle, root / "model.joblib")
    return root


@pytest.fixture
def client(runtime):
    app = create_app(runtime)
    app.config["TESTING"] = True
    return app.test_client()
