from src.data_loader import load_data, init_db
from src.feature_engineering import extract_features_and_label
from src.model import train_model, save_model
import numpy as np
from pathlib import Path


def main():
    # Initialize database (creates if not exists, ensures correct schema)
    init_db()

    # Load data from SQLite
    X, y = [], []
    for user_info, transactions in load_data():
        features, label = extract_features_and_label(user_info, transactions)
        X.append(features)
        y.append(label)

    # Convert to numpy arrays
    X = np.array(X)
    y = np.array(y)

    # Ensure input dimension matches model expectation
    input_dim = X.shape[1] if X.size > 0 else 0 # Handle case with no data
    if input_dim == 0:
        print("No data loaded for training. Exiting.")
        return

    # Train model
    model, history = train_model(
        X=X,
        y=y,
        validation_split=0.2,
        epochs=100,
        batch_size=32
    )

    # Save model
    model_dir = Path("models/user_behavior_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    save_model(model, str(model_dir / "model.h5"))

    print("Training completed. Model saved to:", model_dir)


if __name__ == "__main__":
    main()


