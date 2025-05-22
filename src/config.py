import os
from pathlib import Path

# Project root directory
ROOT_DIR = Path(__file__).parent.parent

# Data directories
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"

# Model directories
MODEL_DIR = ROOT_DIR / "models" / "user_behavior_model"

# Create directories if they don't exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, FEATURES_DIR, MODEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Model hyperparameters
MODEL_CONFIG = {
    "input_dim": 50,  # Number of features
    "hidden_layers": [128, 64, 32],
    "output_dim": 3,  # Number of classes (churn/idle/active)
    "dropout_rate": 0.2,
    "learning_rate": 0.001,
    "batch_size": 32,
    "epochs": 100,
    "early_stopping_patience": 10
}

# Training configuration
TRAINING_CONFIG = {
    "validation_split": 0.2,
    "test_split": 0.1,
    "random_state": 42
}

# Feature engineering configuration
FEATURE_CONFIG = {
    "numerical_features": [
        "age",
        "account_balance",
        "transaction_frequency",
        "last_purchase_days"
    ],
    "categorical_features": [
        "gender",
        "location",
        "membership_type"
    ],
    "target_column": "user_status"  # churn/idle/active
}

# API configuration
API_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "model_version": "1.0.0"
}

