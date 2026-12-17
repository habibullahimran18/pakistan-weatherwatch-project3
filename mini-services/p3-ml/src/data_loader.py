
from pathlib import Path

import pandas as pd
import torch

from torch.utils.data import DataLoader, TensorDataset
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "weather_clean.csv"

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


def load_and_prepare_data(batch_size=32):

    # 1. Load dataset
    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    # 2. Sort records by city and date
    df = df.sort_values(["city", "date"]).copy()

    # 3. Create previous-day weather features
    for column in PREVIOUS_DAY_COLUMNS:
        df[f"previous_day_{column}"] = (
            df.groupby("city")[column].shift(1)
        )

    # 4. Remove rows without previous-day information
    df = df.dropna().copy()

    # 5. Extract calendar features
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day

    # 6. Define input features
    numeric_features = [
        "year",
        "month",
        "day",
    ] + [
        f"previous_day_{column}"
        for column in PREVIOUS_DAY_COLUMNS
    ]

    categorical_features = ["city"]

    feature_columns = numeric_features + categorical_features

    X = df[feature_columns]
    y = df[TARGET]

    # 7. Chronological train/test split
    unique_dates = sorted(df["date"].unique())

    split_position = int(len(unique_dates) * 0.80)

    train_dates = unique_dates[:split_position]
    test_dates = unique_dates[split_position:]

    train_mask = df["date"].isin(train_dates)
    test_mask = df["date"].isin(test_dates)

    X_train = X.loc[train_mask]
    X_test = X.loc[test_mask]

    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]

    # 8. Preprocess features
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                numeric_features,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ],
        sparse_threshold=0,
    )

    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    # 9. Convert data into PyTorch tensors
    X_train = torch.tensor(
        X_train,
        dtype=torch.float32,
    )

    X_test = torch.tensor(
        X_test,
        dtype=torch.float32,
    )

    y_train = torch.tensor(
        y_train.to_numpy(),
        dtype=torch.float32,
    ).view(-1, 1)

    y_test = torch.tensor(
        y_test.to_numpy(),
        dtype=torch.float32,
    ).view(-1, 1)

    # 10. Create PyTorch DataLoaders
    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    print("DATA PREPARATION COMPLETED")
    print("--------------------------")
    print("Original records:", len(pd.read_csv(DATA_PATH)))
    print("Usable records:", len(df))
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Input features:", X_train.shape[1])
    print("Training batches:", len(train_loader))
    print("Testing batches:", len(test_loader))
    print("Training date range:",
          train_dates[0], "to", train_dates[-1])
    print("Testing date range:",
          test_dates[0], "to", test_dates[-1])

    return (
        train_loader,
        test_loader,
        preprocessor,
        X_train.shape[1],
    )


if __name__ == "__main__":
    load_and_prepare_data()
