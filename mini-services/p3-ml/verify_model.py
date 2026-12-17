"""Verification: does mini-services/p3-ml/runtime.py produce the SAME
predictions as the ORIGINAL Project 3 pipeline (src/data_loader.py +
src/model.py + models/weather_pytorch_model.pth) for identical records?

Method:
1. Run the original pipeline exactly as src/predict.py does —
   load_and_prepare_data() builds the engineered dataset, chronological
   80/20 split, saved preprocessor, and the trained network.
2. Run runtime.py's predict_batch over the SAME test records.
3. Compare outputs element-by-element (max abs difference must be ~0).
4. Also verify the feature ORDER matches src/data_loader.py exactly.
"""

import sys
from pathlib import Path

import numpy as np
import torch

BASE = Path("/home/z/my-project/mini-services/p3-ml")
sys.path.insert(0, str(BASE))

# ---- 1. ORIGINAL pipeline (identical to src/predict.py) ----
from src.data_loader import (
    load_and_prepare_data,
    PREVIOUS_DAY_COLUMNS,
)
from src.model import WeatherNeuralNetwork

train_loader, test_loader, original_preprocessor, input_features = \
    load_and_prepare_data(batch_size=32)

original_model = WeatherNeuralNetwork(input_features)
original_model.load_state_dict(
    torch.load(BASE / "models" / "weather_pytorch_model.pth",
               map_location=torch.device("cpu"), weights_only=True)
)
original_model.eval()

# Collect the ENTIRE original test set predictions
orig_preds, orig_actuals = [], []
with torch.no_grad():
    for features, targets in test_loader:
        orig_preds.extend(original_model(features).numpy().flatten())
        orig_actuals.extend(targets.numpy().flatten())
orig_preds = np.array(orig_preds)

print("=== FEATURE ORDER VERIFICATION ===")
import runtime as rt
orig_numeric = ["year", "month", "day"] + [f"previous_day_{c}" for c in PREVIOUS_DAY_COLUMNS]
print("Original src/data_loader.py numeric features:")
print(" ", orig_numeric)
print("Original categorical: ['city']")
print("runtime.py FEATURE_COLUMNS:")
print(" ", rt.FEATURE_COLUMNS)
orig_order = orig_numeric + ["city"]
assert orig_order == rt.FEATURE_COLUMNS, "FEATURE ORDER MISMATCH!"
print("PASS — feature order identical to src/data_loader.py\n")

print("=== PREPROCESSOR VERIFICATION ===")
# The service's preprocessor must BE the saved original one
import joblib
saved_pre = joblib.load(BASE / "models" / "weather_preprocessor.joblib")
print("Saved preprocessor is the fitted ColumnTransformer from training:",
      type(saved_pre).__name__)
print("transformers:", [t[0] for t in saved_pre.transformers_])

print("\n=== TEST-SET PREDICTION COMPARISON ===")
# runtime.py path: rebuild engineered dataset + chronological test slice
df = rt.load_feature_dataset()
unique_dates = sorted(df["date"].unique())
split_position = int(len(unique_dates) * 0.80)
test_dates = unique_dates[split_position:]
test_df = df[df["date"].isin(test_dates)].copy()
print(f"Original pipeline test records : {len(orig_preds)}")
print(f"runtime.py test records       : {len(test_df)}")
assert len(orig_preds) == len(test_df), "test set sizes differ"

service_preds = rt.predict_batch(test_df)
service_preds = np.array(service_preds)

diff = np.abs(service_preds - orig_preds)
print(f"Max |service prediction - original prediction| : {diff.max():.10f} °C")
print(f"Mean |difference|                               : {diff.mean():.10f} °C")
assert diff.max() < 1e-6, "PREDICTIONS DIFFER!"

print("\nPASS — runtime.py reproduces the original Project 3 model EXACTLY")
print("(same weights, same preprocessor, same feature order, same split)")

print("\n=== SAMPLE RECORDS (original vs service) ===")
for i in [0, len(orig_preds)//4, len(orig_preds)//2, -1]:
    city = test_df.iloc[i]["city"]
    date = pd_ts = __import__("pandas").Timestamp(test_df.iloc[i]["date"]).strftime("%Y-%m-%d")
    print(f"  {city:10s} {date}  original={orig_preds[i]:8.3f} °C   service={service_preds[i]:8.3f} °C")
