
from pathlib import Path

import torch

from src.data_loader import load_and_prepare_data
from src.model import WeatherNeuralNetwork


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "weather_pytorch_model.pth"

BATCH_SIZE = 32
DEVICE = torch.device("cpu")


# --------------------------------------------------
# 2. PREDICTION FUNCTION
# --------------------------------------------------

def predict():

    # Load prepared data
    train_loader, test_loader, preprocessor, input_features = (
        load_and_prepare_data(BATCH_SIZE)
    )

    # Create model
    model = WeatherNeuralNetwork(input_features).to(DEVICE)

    # Load trained model weights
    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    # Get one batch of test data
    features, actual_values = next(iter(test_loader))

    # Generate predictions
    with torch.no_grad():

        predictions = model(features.to(DEVICE))

    # Display results
    print("\nWEATHER TEMPERATURE PREDICTIONS")
    print("--------------------------------")

    for i in range(min(10, len(features))):

        predicted = predictions[i].item()
        actual = actual_values[i].item()

        print(
            f"Record {i + 1}: "
            f"Predicted = {predicted:.2f} °C | "
            f"Actual = {actual:.2f} °C"
        )


# --------------------------------------------------
# 3. RUN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":
    predict()
