"""Model runtime — loads the ACTUAL trained PyTorch model and preprocessor.

Nothing is retrained and nothing about the original pipeline changes. The
feature order, chronological split and preprocessing come straight from
src/data_loader.py so predictions match training exactly.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import joblib
import pandas as pd
import torch

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "weather_clean.csv"
MODEL_PATH = BASE_DIR / "models" / "weather_pytorch_model.pth"
PREPROCESSOR_PATH = BASE_DIR / "models" / "weather_preprocessor.joblib"
EVALUATION_PATH = BASE_DIR / "reports" / "ml_evaluation.json"

TARGET = "temperature_max"

PREVIOUS_DAY_COLUMNS = [
    "temperature_max",
    "temperature_min",
    "temperature_mean",
    "precipitation",
    "rain",
    "wind_speed_max",
    "wind_gusts_max",
]

NUMERIC_FEATURES = ["year", "month", "day"] + [
    f"previous_day_{column}" for column in PREVIOUS_DAY_COLUMNS
]
FEATURE_COLUMNS = NUMERIC_FEATURES + ["city"]

CITIES = ["Lahore", "Karachi", "Islamabad", "Peshawar", "Quetta"]

# Training configuration (src/train.py) — fixed constants, not invented.
TRAINING_CONFIG = {
    "framework": "PyTorch",
    "architecture": "Feedforward Neural Network",
    "input_features": 15,
    "hidden_layer_1": 64,
    "hidden_layer_2": 32,
    "output": 1,
    "activation": "ReLU",
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "loss_function": "Mean Squared Error (MSE)",
    "batch_size": 32,
    "maximum_epochs": 100,
    "early_stopping_patience": 10,
    "min_delta": 0.001,
    "validation_percentage": 10,
    "device": "CPU",
    "random_seed": 42,
}


class WeatherNeuralNetwork(torch.nn.Module):
    """15 -> 64 -> ReLU -> 32 -> ReLU -> 1 (same as src/model.py)."""

    def __init__(self, input_features: int):
        super().__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(input_features, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.network(x)


@lru_cache(maxsize=1)
def load_bundle():
    """Load model weights + preprocessor from models/. Raises on failure."""
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    input_features = len(NUMERIC_FEATURES) + len(CITIES)
    model = WeatherNeuralNetwork(input_features)
    state_dict = torch.load(
        MODEL_PATH,
        map_location=torch.device("cpu"),
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.eval()

    return {"model": model, "preprocessor": preprocessor,
            "input_features": input_features}


@lru_cache(maxsize=1)
def load_evaluation() -> dict:
    with open(EVALUATION_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=1)
def load_raw_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["city", "date"]).reset_index(drop=True)


@lru_cache(maxsize=1)
def load_feature_dataset() -> pd.DataFrame:
    """Rebuild the engineered dataset exactly as src/data_loader.py does."""
    df = load_raw_dataset().copy()
    for column in PREVIOUS_DAY_COLUMNS:
        df[f"previous_day_{column}"] = df.groupby("city")[column].shift(1)
    df = df.dropna().copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    return df.reset_index(drop=True)


def chronological_split_dates():
    """(train_start, train_end, test_start, test_end) from the 80/20 split."""
    df = load_feature_dataset()
    unique_dates = sorted(df["date"].unique())
    split_position = int(len(unique_dates) * 0.80)
    train_dates = unique_dates[:split_position]
    test_dates = unique_dates[split_position:]
    return (
        pd.Timestamp(train_dates[0]).strftime("%Y-%m-%d"),
        pd.Timestamp(train_dates[-1]).strftime("%Y-%m-%d"),
        pd.Timestamp(test_dates[0]).strftime("%Y-%m-%d"),
        pd.Timestamp(test_dates[-1]).strftime("%Y-%m-%d"),
    )


def latest_previous_day_by_city() -> dict:
    """Most recent previous-day feature values per city (real CSV data)."""
    df = load_feature_dataset()
    latest = {}
    for city in CITIES:
        row = df[df["city"] == city].iloc[-1]
        date = pd.Timestamp(row["date"])
        latest[city] = {
            "previous_date": date.strftime("%Y-%m-%d"),
            "previous_day": {
                col: round(float(row[f"previous_day_{col}"]), 4)
                for col in PREVIOUS_DAY_COLUMNS
            },
        }
    return latest


def build_input_record(city: str, date, previous_day: dict) -> pd.DataFrame:
    """One-row DataFrame with columns in the exact training order."""
    ts = pd.Timestamp(date)
    row = {"year": ts.year, "month": ts.month, "day": ts.day}
    for column in PREVIOUS_DAY_COLUMNS:
        row[f"previous_day_{column}"] = float(previous_day[column])
    row["city"] = city
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def predict_record(city: str, date, previous_day: dict) -> float:
    """Predict next-day maximum temperature for one record (°C)."""
    bundle = load_bundle()
    record = build_input_record(city, date, previous_day)
    features = bundle["preprocessor"].transform(record)
    tensor = torch.tensor(features, dtype=torch.float32)
    with torch.no_grad():
        prediction = bundle["model"](tensor)
    return float(prediction.item())


def predict_batch(records: pd.DataFrame):
    """Predict for many rows already shaped like FEATURE_COLUMNS."""
    import numpy as np

    bundle = load_bundle()
    features = bundle["preprocessor"].transform(records[FEATURE_COLUMNS])
    tensor = torch.tensor(features, dtype=torch.float32)
    with torch.no_grad():
        predictions = bundle["model"](tensor)
    return predictions.numpy().flatten()
