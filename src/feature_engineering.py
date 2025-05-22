import pandas as pd
from datetime import datetime, timedelta
from typing import List, Tuple
from dataclasses import dataclass
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from src.config import FEATURE_CONFIG
from itertools import product


@dataclass
class UserInfo:
    user_id: int
    age: int
    income: float
    account_balance: float
    risk_tolerance: str
    location: str
    membership_type: str
    gender: str


@dataclass
class Transaction:
    transaction_id: int
    user_id: int
    stock_symbol: str
    quantity: int
    price: float
    timestamp: datetime


def get_dummy_categorical_data():
    locations = ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix', 'Other']
    membership_types = ['basic', 'premium', 'vip', 'Other']
    risk_levels = ['low', 'medium', 'high', 'Other']
    genders = ['Male', 'Female', 'Other']
    # Define data and explicit column order
    data = {
        'location': locations,
        'membership_type': membership_types,
        'risk_tolerance': risk_levels,
        'gender': genders
    }
    column_order = ['location', 'membership_type', 'risk_tolerance', 'gender'] # Explicit order
    
    # Generate combinations of categories to fit the encoder robustly
    dummy_df_data = list(product(*[data[col] for col in column_order])) # Use ordered data
    dummy_df = pd.DataFrame(dummy_df_data, columns=column_order) # Use explicit order
    return dummy_df


# Initialize encoder (fit this on your full dataset or a representative sample)
# For this example, we'll fit it with dummy data based on expected values
# In a real-world scenario, you'd fit this during a data preprocessing step

# Fit the encoder on dummy data representing all possible categories with explicit order
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
dummy_categorical_df = get_dummy_categorical_data()
encoder.fit(dummy_categorical_df)


def categorize_user(transactions: List[Transaction], current_date: datetime = None) -> str:
    """Categorize user based on recent transaction activity."""
    if not transactions:
        return "Churned"

    current_date = current_date or datetime.now()
    last_txn_date = max(t.timestamp for t in transactions)
    if last_txn_date >= current_date - timedelta(days=30):
        return "Active"
    else:
        return "Idle"


def extract_features_and_label(
    user_info: UserInfo,
    transactions: List[Transaction],
    current_date: datetime = None
) -> Tuple[np.ndarray, int]:
    """Extract features and label for a single user."""
    # Numerical Features
    numerical_features = [
        user_info.age,
        user_info.income,
        user_info.account_balance,
    ]

    # Transaction-based numerical features
    if transactions:
        num_txns = len(transactions)
        total_spent = sum(t.price * t.quantity for t in transactions)
        # Calculate transaction frequency (transactions per day in the last year)
        one_year_ago = (current_date or datetime.now()) - timedelta(days=365)
        txns_last_year = [t for t in transactions if t.timestamp >= one_year_ago]
        transaction_frequency = len(txns_last_year) / 365 if txns_last_year else 0
        # Calculate days since last transaction
        last_txn_date = max(t.timestamp for t in transactions)
        days_since_last_transaction = ( (current_date or datetime.now()) - last_txn_date).days
    else:
        num_txns = 0
        total_spent = 0
        transaction_frequency = 0
        days_since_last_transaction = 365 # Assume churned if no transactions
        
    numerical_features.extend([
        total_spent,
        num_txns,
        transaction_frequency,
        days_since_last_transaction
    ])

    # Categorical Features
    categorical_data = {
        'location': [user_info.location],
        'membership_type': [user_info.membership_type],
        'risk_tolerance': [user_info.risk_tolerance],
        'gender': [user_info.gender] # Ensure consistent order with get_dummy_categorical_data
    }
    categorical_df = pd.DataFrame(categorical_data, columns=['location', 'membership_type', 'risk_tolerance', 'gender']) # Explicitly set columns

    # One-hot encode categorical features
    encoded_features = encoder.transform(categorical_df)

    # Combine all features
    all_features = np.concatenate([numerical_features, encoded_features[0]]).astype(np.float32)

    # Label
    label_name = categorize_user(transactions, current_date)
    label_map = {"Churned": 0, "Idle": 1, "Active": 2}
    label = label_map[label_name]

    return all_features, label


