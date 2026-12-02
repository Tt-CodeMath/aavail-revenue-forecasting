"""Replay production one day at a time through a real local HTTP API.

The truth table belongs to the evaluator. The server sees only observed.csv,
updated to dates strictly before each prediction origin. Weekly refits reuse
model choices frozen during training; future production labels stay hidden.
"""
import argparse
import json
import logging
from pathlib import Path
import shutil
from threading import Thread

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests
from werkzeug.serving import make_server

from aavail.api import create_app
from aavail.data import read_daily
from aavail.logging import read_log
from aavail.monitoring import drift_signal, monitor


def require_success(response):
    response.raise_for_status()
    return response.json()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain-every", type=int, default=7)
    parser.add_argument("--output", default="reports/simulation")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    runtime = output / "runtime"
    if runtime.exists():
        raise ValueError("Simulation runtime already exists; use a fresh --output directory")
    runtime.mkdir()
    train = read_daily("data/train_daily.csv")
    production = read_daily("data/production_daily.csv")
    truth = pd.concat([train, production], ignore_index=True)
    train.to_csv(runtime / "observed.csv", index=False)
    shutil.copyfile("reports/selections.json", runtime / "selections.json")
    app = create_app(runtime)
    server = make_server("127.0.0.1", 0, app)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    base = f"http://127.0.0.1:{server.server_port}"
    countries = list(json.loads((runtime / "selections.json").read_text()))
    results = []
    try:
        require_success(requests.post(base + "/train", json={}, timeout=120))
        for step, origin in enumerate(pd.date_range(production.date.min(), production.date.max() + pd.Timedelta(days=1))):
            # Write exactly the data that would have arrived by this morning.
            truth[truth.date < origin].to_csv(runtime / "observed.csv", index=False)
            if step and args.retrain_every > 0 and step % args.retrain_every == 0:
                require_success(requests.post(base + "/train", json={}, timeout=120))
            for country in countries:
                result = require_success(requests.post(base + "/predict", json={"country": country,
                    "date": str(origin.date())}, timeout=30))
                results.append(result)
            if step % 14 == 0:
                print(f"Replayed {origin.date()}: {len(results)} successful predictions", flush=True)
        # Verify the allowlisted log endpoint through HTTP as well.
        require = requests.get(base + "/logfile?type=predictions", timeout=30)
        require.raise_for_status()
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
    pd.DataFrame(results).to_csv(output / "predictions.csv", index=False)
    scored, summary = monitor(results, truth, production.date.max())
    scored.to_csv(output / "mature-predictions.csv", index=False)
    pd.DataFrame(summary).to_csv(output / "monitoring.csv", index=False)
    drift = []
    for country in countries:
        reference = train[train.country == country].revenue.tail(90)
        recent = production[production.country == country].revenue.tail(30)
        # A country missing from production has zero observed revenue on its calendar.
        if recent.empty:
            recent = pd.Series([0.] * 30)
        drift.append({"country": country, **drift_signal(reference, recent)})
    pd.DataFrame(drift).to_csv(output / "drift.csv", index=False)
    overview = {"http_predictions": len(results), "http_errors": 0, "mature_labels": len(scored),
        "pending_labels": len(results) - len(scored), "countries_including_all": len(countries),
        "retrain_every_days": args.retrain_every,
        "training_events": len(read_log(runtime / "logs/training.jsonl")),
        "observed_through": str(production.date.max().date()),
        "p95_latency_ms": float(pd.Series([r["latency_ms"] for r in results]).quantile(.95))}
    (output / "summary.json").write_text(json.dumps(overview, indent=2))
    fig, axes = plt.subplots(2, 1, figsize=(11, 8))
    for country, ax in zip(["all", "United Kingdom"], axes):
        group = scored[scored.country == country]
        dates = pd.to_datetime(group.date)
        ax.plot(dates, group.actual, label="Actual")
        ax.plot(dates, group.predicted_revenue, label="Selected model (weekly refit)")
        ax.plot(dates, group.baseline_revenue, label="Previous 30 days baseline")
        ax.set(title=f"Production replay: {country}", ylabel="30-day revenue")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "production-vs-baseline.png", dpi=150)
    plt.close(fig)
    print(json.dumps(overview, indent=2))


if __name__ == "__main__":
    main()
