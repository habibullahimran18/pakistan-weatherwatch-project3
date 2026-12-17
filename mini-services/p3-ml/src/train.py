
from pathlib import Path
import copy
import joblib
import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch

from torch.utils.data import DataLoader, TensorDataset

from src.data_loader import load_and_prepare_data
from src.model import WeatherNeuralNetwork


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

MLFLOW_DB = BASE_DIR / "mlflow.db"

mlflow.set_tracking_uri(
    f"sqlite:///{MLFLOW_DB.as_posix()}"
)

mlflow.set_experiment("Pakistan-WeatherWatch-PyTorch")


# --------------------------------------------------
# 2. TRAINING CONFIGURATION
# --------------------------------------------------

BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.001

PATIENCE = 10
MIN_DELTA = 0.001

DEVICE = torch.device("cpu")

torch.manual_seed(42)


# --------------------------------------------------
# 3. MODEL EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_model(model, data_loader, loss_function):

    model.eval()

    total_loss = 0.0
    predictions = []
    actual_values = []

    with torch.no_grad():

        for features, targets in data_loader:

            features = features.to(DEVICE)
            targets = targets.to(DEVICE)

            outputs = model(features)

            loss = loss_function(outputs, targets)

            total_loss += loss.item() * len(features)

            predictions.extend(
                outputs.cpu().numpy().flatten()
            )

            actual_values.extend(
                targets.cpu().numpy().flatten()
            )

    average_loss = total_loss / len(data_loader.dataset)

    return average_loss, predictions, actual_values


# --------------------------------------------------
# 4. CREATE VALIDATION DATASET
# --------------------------------------------------

def create_validation_loader(train_loader):

    features, targets = train_loader.dataset.tensors

    total_records = len(features)

    validation_size = int(total_records * 0.10)
    training_size = total_records - validation_size

    # Keep the latest 10% of training dates for validation
    train_dataset = TensorDataset(
        features[:training_size],
        targets[:training_size]
    )

    validation_dataset = TensorDataset(
        features[training_size:],
        targets[training_size:]
    )

    new_train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return new_train_loader, validation_loader


# --------------------------------------------------
# 5. MAIN TRAINING FUNCTION
# --------------------------------------------------

def train():

    train_loader, test_loader, preprocessor, input_features = (
        load_and_prepare_data(BATCH_SIZE)
    )

    # Create training and validation loaders
    train_loader, validation_loader = create_validation_loader(
        train_loader
    )

    # MLflow input example
    X_train, _ = train_loader.dataset.tensors
    input_example = X_train[:1].cpu().numpy()

    # Create neural network
    model = WeatherNeuralNetwork(input_features).to(DEVICE)

    loss_function = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Early stopping variables
    best_val_loss = float("inf")
    best_model_state = None
    patience_counter = 0

    # --------------------------------------------------
    # 6. START MLFLOW RUN
    # --------------------------------------------------

    with mlflow.start_run(
        run_name="weather-neural-network-improved"
    ):

        mlflow.log_params({
            "model": "Feedforward Neural Network",
            "input_features": input_features,
            "hidden_layer_1": 64,
            "hidden_layer_2": 32,
            "activation": "ReLU",
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "maximum_epochs": EPOCHS,
            "patience": PATIENCE,
            "validation_percentage": 10,
            "loss_function": "MSELoss",
            "random_seed": 42
        })

        print("\nTRAINING STARTED")
        print("----------------")
        print(f"Training records: {len(train_loader.dataset)}")
        print(f"Validation records: {len(validation_loader.dataset)}")
        print(f"Testing records: {len(test_loader.dataset)}")

        # --------------------------------------------------
        # 7. TRAINING LOOP WITH EARLY STOPPING
        # --------------------------------------------------

        for epoch in range(EPOCHS):

            model.train()

            total_loss = 0.0

            for features, targets in train_loader:

                features = features.to(DEVICE)
                targets = targets.to(DEVICE)

                optimizer.zero_grad()

                outputs = model(features)

                loss = loss_function(outputs, targets)

                loss.backward()

                optimizer.step()

                total_loss += loss.item() * len(features)

            train_loss = (
                total_loss / len(train_loader.dataset)
            )

            # Validation evaluation only
            val_loss, _, _ = evaluate_model(
                model,
                validation_loader,
                loss_function
            )

            mlflow.log_metric(
                "train_mse",
                train_loss,
                step=epoch
            )

            mlflow.log_metric(
                "validation_mse",
                val_loss,
                step=epoch
            )

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"Train MSE: {train_loss:.4f} "
                f"Validation MSE: {val_loss:.4f}"
            )

            # Check whether validation performance improved
            if val_loss < best_val_loss - MIN_DELTA:

                best_val_loss = val_loss

                best_model_state = copy.deepcopy(
                    model.state_dict()
                )

                patience_counter = 0

            else:

                patience_counter += 1

            # Early stopping
            if patience_counter >= PATIENCE:

                print(
                    f"\nEarly stopping at epoch {epoch + 1}"
                )

                break

        # --------------------------------------------------
        # 8. RESTORE BEST MODEL
        # --------------------------------------------------

        if best_model_state is None:
            raise RuntimeError("No valid model checkpoint was saved.")

        model.load_state_dict(best_model_state)

        mlflow.log_metric(
            "best_validation_mse",
            best_val_loss
        )

        # --------------------------------------------------
        # 9. FINAL TEST EVALUATION
        # --------------------------------------------------

        test_loss, predictions, actual_values = evaluate_model(
            model,
            test_loader,
            loss_function
        )

        mae = sum(
            abs(p - a)
            for p, a in zip(predictions, actual_values)
        ) / len(actual_values)

        rmse = test_loss ** 0.5

        mlflow.log_metrics({
            "test_mse": test_loss,
            "test_mae": mae,
            "test_rmse": rmse
        })

        # --------------------------------------------------
        # 10. SAVE BEST PYTORCH MODEL
        # --------------------------------------------------

        model_path = MODEL_DIR / "weather_pytorch_model.pth"

        torch.save(
            model.state_dict(),
            model_path
        )

        # --------------------------------------------------
        # 11. LOG MODEL IN MLFLOW
        # --------------------------------------------------

        mlflow.pytorch.log_model(
            model,
            name="weather-pytorch-model",
            input_example=input_example,
            serialization_format="pickle"
        )

        # --------------------------------------------------
        # 12. SAVE PREPROCESSOR
        # --------------------------------------------------

        preprocessor_path = (
            MODEL_DIR / "weather_preprocessor.joblib"
        )

        joblib.dump(
            preprocessor,
            preprocessor_path
        )

        mlflow.log_artifact(
            str(preprocessor_path)
        )

        # --------------------------------------------------
        # 13. DISPLAY FINAL RESULTS
        # --------------------------------------------------

        print("\nTRAINING COMPLETED")
        print("------------------")

        print(f"Best Validation MSE: {best_val_loss:.4f}")
        print(f"Test MAE: {mae:.4f} °C")
        print(f"Test RMSE: {rmse:.4f} °C")
        print(f"Test MSE: {test_loss:.4f}")

        print(f"Model saved at: {model_path}")
        print(f"Preprocessor saved at: {preprocessor_path}")


# --------------------------------------------------
# 14. RUN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":
    train()
