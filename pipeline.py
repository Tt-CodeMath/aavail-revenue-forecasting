"""Run ingestion, EDA, temporal comparison and initial deployment training."""
import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from aavail.data import daily, ingest, quality
from aavail.logging import write_log
from aavail.model import compare, save_bundle, train_bundle


def plot_eda(transactions, timeseries, reports):
    total = timeseries[timeseries.country == "all"].set_index("date")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    total.revenue.plot(ax=axes[0, 0], title="Daily revenue (all countries)")
    total.revenue.resample("MS").sum().plot.bar(ax=axes[0, 1], title="Monthly revenue (boundary months are partial)")
    axes[0, 1].set_xticklabels([str(d.date())[:7] for d in total.revenue.resample("MS").sum().index], rotation=90)
    transactions.groupby("country").price.sum().nlargest(10).sort_values().plot.barh(ax=axes[1, 0], title="Top 10 countries by training revenue")
    axes[1, 1].scatter(total.purchases, total.revenue, alpha=0.45, s=12)
    axes[1, 1].set(xlabel="Transaction rows per day", ylabel="Daily revenue", title="Activity and revenue")
    fig.tight_layout()
    fig.savefig(reports / "eda.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/cs-train")
    parser.add_argument("--production", default="data/cs-production")
    args = parser.parse_args()
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    transactions, manifest = ingest(args.train)
    training = daily(transactions)
    training.to_csv("data/train_daily.csv", index=False)
    # Production is ingested for later replay, never passed into model selection.
    production, production_manifest = ingest(args.production)
    if production.date.min() <= transactions.date.max():
        raise ValueError("Training and production periods overlap")
    daily(production, countries=transactions.country.unique()).to_csv("data/production_daily.csv", index=False)
    (reports / "data-audit.json").write_text(json.dumps({"training": quality(transactions),
        "production": quality(production), "training_files": manifest,
        "production_files": production_manifest}, indent=2))
    plot_eda(transactions, training, reports)
    scores, predictions, selections = [], [], {}
    for country, group in training.groupby("country", sort=True):
        name, score, pred = compare(group.set_index("date").revenue)
        selections[country] = name
        score["country"], pred["country"] = country, country
        scores.append(score)
        predictions.append(pred)
        print(f"{country}: {name}", flush=True)
    scores = pd.concat(scores, ignore_index=True)
    predictions = pd.concat(predictions, ignore_index=True)
    scores.to_csv(reports / "model-comparison.csv", index=False)
    predictions.to_csv(reports / "evaluation-predictions.csv", index=False)
    (reports / "selections.json").write_text(json.dumps(selections, indent=2))
    fig, axes = plt.subplots(2, 1, figsize=(11, 8))
    for country, ax in zip(["all", "United Kingdom"], axes):
        subset = predictions[(predictions.country == country) & (predictions.split == "test")]
        selected = subset[subset.model == selections[country]].set_index("date")
        ax.plot(selected.index, selected.actual, label="Actual")
        ax.plot(selected.index, selected.predicted, label=f"Selected: {selections[country]}")
        naive = subset[subset.model == "naive"].set_index("date")
        ax.plot(naive.index, naive.predicted, label="Previous 30 days baseline")
        ax.set(title=f"{country}: held-out 30-day revenue", ylabel="Revenue")
        ax.legend()
    fig.tight_layout()
    fig.savefig(reports / "model-vs-baseline.png", dpi=150)
    plt.close(fig)
    runtime = Path("runtime")
    runtime.mkdir(exist_ok=True)
    training.to_csv(runtime / "observed.csv", index=False)
    shutil.copyfile(reports / "selections.json", runtime / "selections.json")
    bundle = train_bundle(training, selections)
    save_bundle(bundle, runtime / "model.joblib")
    write_log(runtime / "logs/training.jsonl", {"status": "success", "version": bundle["version"], "cutoff": bundle["cutoff"]})
    print("Training and reports complete. Production was excluded from model selection.")


if __name__ == "__main__":
    main()
