"""Flask app factory. Paths are injected so tests never touch live artifacts."""
import json
import re
from pathlib import Path
from threading import RLock
from time import perf_counter

import joblib
from flask import Flask, jsonify, request, send_file
from werkzeug.exceptions import BadRequest, UnsupportedMediaType

from .data import read_daily
from .logging import write_log
from .model import predict, save_bundle, train_bundle


def create_app(root="runtime"):
    app = Flask(__name__)
    root = Path(root).resolve()
    app.config["ROOT"] = root
    lock = RLock()
    cache = {}

    def load_current(filename, loader):
        # Reload only when a file changes. The replay updates observations daily;
        # repeatedly reading every country's model for each request is unnecessary.
        path = root / filename
        signature = (path.stat().st_mtime_ns, path.stat().st_size)
        if filename not in cache or cache[filename][0] != signature:
            cache[filename] = (signature, loader(path))
        return cache[filename][1]

    @app.get("/health")
    def health():
        return jsonify(status="ok", model_ready=(root / "model.joblib").exists())

    @app.post("/predict")
    def prediction():
        start = perf_counter()
        try:
            body = request.get_json()
            if not isinstance(body, dict) or not isinstance(body.get("country"), str):
                raise ValueError("country and date are required")
            if not isinstance(body.get("date"), str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", body["date"]):
                raise ValueError("date must use YYYY-MM-DD")
            with lock:
                bundle = load_current("model.joblib", joblib.load)
                observed = load_current("observed.csv", read_daily)
                result = predict(bundle, observed, body["country"], body["date"])
            result["latency_ms"] = (perf_counter() - start) * 1000
            write_log(root / "logs/predictions.jsonl", {"status": "success", **result})
            return jsonify(result)
        except FileNotFoundError:
            return jsonify(error="Model or observed data not ready"), 503
        except (ValueError, BadRequest, UnsupportedMediaType) as error:
            write_log(root / "logs/errors.jsonl", {"endpoint": "predict", "error": str(error)})
            return jsonify(error=str(error)), 400

    @app.post("/train")
    def train():
        start = perf_counter()
        try:
            body = request.get_json()
            if not isinstance(body, dict):
                raise ValueError("A JSON object is required")
            if body.get("cutoff") is not None and (not isinstance(body["cutoff"], str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", body["cutoff"])):
                raise ValueError("cutoff must use YYYY-MM-DD")
            with lock:
                selections = json.loads((root / "selections.json").read_text())
                bundle = train_bundle(read_daily(root / "observed.csv"), selections, body.get("cutoff"))
                save_bundle(bundle, root / "model.joblib")
            record = {"status": "success", "version": bundle["version"], "cutoff": bundle["cutoff"],
                      "models": {c: {k: v for k, v in m.items() if k != "estimator"}
                                 for c, m in bundle["models"].items()},
                      "latency_ms": (perf_counter() - start) * 1000}
            write_log(root / "logs/training.jsonl", record)
            return jsonify(record)
        except FileNotFoundError:
            return jsonify(error="Observed data or model selections not ready"), 503
        except (ValueError, BadRequest, UnsupportedMediaType) as error:
            write_log(root / "logs/errors.jsonl", {"endpoint": "train", "error": str(error)})
            return jsonify(error=str(error)), 400

    @app.get("/logfile")
    def logfile():
        kind = request.args.get("type", "predictions")
        if kind not in {"predictions", "training", "errors"}:
            return jsonify(error="Invalid log type"), 400
        path = root / "logs" / f"{kind}.jsonl"
        if not path.exists():
            return jsonify(error="Log file not found"), 404
        return send_file(path, as_attachment=True)

    return app
