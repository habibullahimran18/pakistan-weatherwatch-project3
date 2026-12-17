"""Pakistan WeatherWatch — Project 3 ML service (PyTorch + MLflow).

Serves real predictions from the existing trained PyTorch neural network
(models/weather_pytorch_model.pth + models/weather_preprocessor.joblib) and
real MLflow tracking data from the project's mlflow.db. No FastAPI, no
Random Forest, no fabricated values — every number comes from the actual
Project 3 artifacts.

Port: 8006 (fixed).
"""

from __future__ import annotations

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd

import mlflow_runtime as mlr
import runtime as rt

PORT = 8006

PREV_DAY_FIELDS = rt.PREVIOUS_DAY_COLUMNS  # exact 7 previous-day features
CITY_RE = re.compile(r"^[A-Za-z ]{2,40}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
NUM_RE = re.compile(r"^-?\d+(\.\d+)?$")


class Handler(BaseHTTPRequestHandler):
    server_version = "P3ML/1.0"

    # ---------- helpers ----------

    def _send(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, message, status=400):
        self._send({"error": message, "detail": message}, status)

    def log_message(self, fmt, *args):  # quieter logs
        print("[p3-ml]", fmt % args)

    def do_OPTIONS(self):
        self._send({"ok": True})

    # ---------- GET ----------

    def do_GET(self):
        path = self.path.split("?")[0]

        if path == "/health":
            try:
                bundle = rt.load_bundle()
                self._send({
                    "status": "ok",
                    "model_loaded": True,
                    "framework": "PyTorch",
                    "input_features": bundle["input_features"],
                })
            except Exception as exc:
                self._send({"status": "degraded", "model_loaded": False,
                            "reason": str(exc)}, 503)
            return

        if path == "/model-info":
            try:
                eval_data = rt.load_evaluation()
                train_start, train_end, test_start, test_end = (
                    rt.chronological_split_dates()
                )
                raw = rt.load_raw_dataset()
                df = rt.load_feature_dataset()
                bundle = rt.load_bundle()
                self._send({
                    "project": eval_data.get("project"),
                    "model": eval_data.get("model"),
                    "framework": "PyTorch",
                    "architecture": {
                        "type": "Feedforward Neural Network",
                        "layers": "15 → 64 (ReLU) → 32 (ReLU) → 1",
                        "input_features": bundle["input_features"],
                        "hidden_layer_1": 64,
                        "hidden_layer_2": 32,
                        "output": 1,
                        "activation": "ReLU",
                    },
                    "training": rt.TRAINING_CONFIG,
                    "metrics": {
                        "test_mae_c": eval_data.get("test_mae"),
                        "test_rmse_c": eval_data.get("test_rmse"),
                        "test_mse": eval_data.get("test_mse"),
                        "best_validation_mse": eval_data.get(
                            "best_validation_mse"
                        ),
                    },
                    "dataset": {
                        "original_records": int(len(raw)),
                        "usable_records": int(len(df)),
                        "records": eval_data.get("dataset_records"),
                        "test_records": eval_data.get("test_records"),
                        "cities": rt.CITIES,
                        "target": eval_data.get("target"),
                        "train_range": [train_start, train_end],
                        "test_range": [test_start, test_end],
                    },
                    "features": rt.FEATURE_COLUMNS,
                })
            except Exception as exc:
                self._error(f"Model info unavailable: {exc}", 503)
            return

        if path == "/latest-weather":
            try:
                self._send({"cities": rt.latest_previous_day_by_city()})
            except Exception as exc:
                self._error(f"Latest weather unavailable: {exc}", 503)
            return

        if path == "/mlflow":
            try:
                store = mlr.store_info()
                if not store["available"]:
                    self._send({
                        "available": False,
                        "message": (
                            "No local MLflow tracking store found — "
                            "run src/train.py to create one."
                        ),
                    })
                    return
                experiments = []
                for exp in mlr.get_experiments():
                    runs = mlr.get_runs(exp["experiment_id"])
                    for run in runs:
                        run["metric_history"] = mlr.get_run_metrics_history(
                            run["run_id"]
                        )
                    experiments.append({
                        **exp,
                        "runs": runs,
                        "logged_models": mlr.get_logged_models(
                            exp["experiment_id"]
                        ),
                    })
                self._send({"available": True, "store": store,
                            "experiments": experiments})
            except Exception as exc:
                self._error(f"MLflow data unavailable: {exc}", 503)
            return

        self._error("Not found", 404)

    # ---------- POST ----------

    def do_POST(self):
        path = self.path.split("?")[0]

        if path != "/predict":
            self._error("Not found", 404)
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            self._error("Invalid JSON body", 400)
            return

        city = str(payload.get("city", "")).strip()
        date = str(payload.get("date", "")).strip()
        previous_day = payload.get("previous_day") or {}

        if city not in rt.CITIES:
            self._error(
                f"Unknown city '{city}'. Expected one of {rt.CITIES}", 422
            )
            return
        if not DATE_RE.match(date):
            self._error("Invalid date — expected YYYY-MM-DD", 422)
            return
        missing = [
            f for f in PREV_DAY_FIELDS
            if f not in previous_day
            or not NUM_RE.match(str(previous_day[f]))
        ]
        if missing:
            self._error(
                f"Missing or non-numeric previous-day fields: {missing}", 422
            )
            return

        try:
            clean_prev = {
                f: float(previous_day[f]) for f in PREV_DAY_FIELDS
            }
            # sanity ranges — reject absurd values, keep genuine weather
            ranges = {
                "temperature_max": (-30, 60),
                "temperature_min": (-40, 50),
                "temperature_mean": (-35, 55),
                "precipitation": (0, 500),
                "rain": (0, 200),
                "wind_speed_max": (0, 250),
                "wind_gusts_max": (0, 350),
            }
            for f, (lo, hi) in ranges.items():
                v = clean_prev[f]
                if not (lo <= v <= hi):
                    self._error(
                        f"{f}={v} outside plausible range [{lo}, {hi}]", 422
                    )
                    return

            predicted = rt.predict_record(city, date, clean_prev)
            ts = pd.Timestamp(date)
            self._send({
                "city": city,
                "date": date,
                "predicted_max_temp_c": round(predicted, 2),
                "model": "PyTorch Neural Network (15 → 64 → 32 → 1)",
                "features_used": rt.FEATURE_COLUMNS,
                "previous_day": clean_prev,
                "disclaimer": (
                    "ML estimate from historical patterns — not a "
                    "guaranteed weather forecast."
                ),
            })
        except Exception as exc:
            self._error(f"Prediction failed: {exc}", 500)


def main():
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"[p3-ml] PyTorch ML service listening on port {PORT}")
    print("[p3-ml] Model:", rt.MODEL_PATH)
    print("[p3-ml] Preprocessor:", rt.PREPROCESSOR_PATH)
    print("[p3-ml] MLflow store:", mlr._tracking_uri())
    try:
        rt.load_bundle()  # warm the model up front; fail fast
        print("[p3-ml] Model + preprocessor loaded OK")
    except Exception as exc:
        print(f"[p3-ml] WARNING model not loaded yet: {exc}")
    server.serve_forever()


if __name__ == "__main__":
    main()
