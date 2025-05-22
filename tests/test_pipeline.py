import unittest
import os
import sqlite3
from datetime import datetime, timedelta

from src.data_loader import init_db, load_data, UserInfo, Transaction
from src.feature_engineering import (
    categorize_user,
    extract_features_and_label,
    encoder # Keep encoder for asserting feature dimension
)
import numpy as np # Keep numpy for array assertions

class TestPipeline(unittest.TestCase):
    def setUp(self):
        """Set up a temporary database for testing."""
        self.db_path = "data/raw/test_customer_behavior.db"
        # Ensure the directory exists
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        # Initialize the database with dummy data
        init_db(self.db_path)
        
        # Define a fixed current date for testing time-based features
        self.current_date = datetime(2024, 7, 26)

    def tearDown(self):
        """Remove the temporary database after testing."""
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_init_db(self):
        """Test that the database and tables are created."""
        self.assertTrue(os.path.exists(self.db_path))

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = cursor.fetchall()
        table_names = [tbl[0] for tbl in tables]
        self.assertIn('users', table_names)
        self.assertIn('transactions', table_names)
        conn.close()

    def test_load_data(self):
        """Test that data can be loaded from the database."""
        data_generator = load_data(self.db_path)
        first_user_data = next(data_generator, None)
        
        self.assertIsNotNone(first_user_data, "Should load at least one user")
        user_info, transactions = first_user_data

        self.assertIsInstance(user_info, UserInfo)
        self.assertIsInstance(transactions, list)
        
        if transactions:
            self.assertIsInstance(transactions[0], Transaction)

        try:
            for _ in load_data(self.db_path):
                pass
        except Exception as e:
            self.fail(f"load_data failed with exception: {e}")
            
    def test_categorize_user(self):
        """Test user categorization logic."""
        # Active user (last transaction within 30 days)
        active_txns = [
            Transaction(1, 1, 'AAPL', 10, 150.0,
                        self.current_date - timedelta(days=5))
        ]
        self.assertEqual(categorize_user(active_txns, self.current_date),
                         "Active")

        # Idle user (last transaction older than 30 days but exists)
        idle_txns = [
            Transaction(1, 1, 'AAPL', 10, 150.0,
                        self.current_date - timedelta(days=45))
        ]
        self.assertEqual(categorize_user(idle_txns, self.current_date),
                         "Idle")

        # Churned user (no transactions)
        churned_txns = []
        self.assertEqual(categorize_user(churned_txns, self.current_date),
                         "Churned")

    def test_extract_features_and_label(self):
        """Test feature extraction and labeling logic."""
        user_info = UserInfo(
            user_id=1,
            age=30,
            income=50000.0,
            account_balance=10000.0,
            risk_tolerance='medium',
            location='New York',
            membership_type='premium',
            gender='Female'
        )
        transactions = [
            Transaction(1, 1, 'AAPL', 10, 150.0,
                        self.current_date - timedelta(days=60)),
            Transaction(2, 1, 'GOOGL', 5, 2500.0,
                        self.current_date - timedelta(days=10)),
            Transaction(3, 1, 'MSFT', 20, 300.0,
                        self.current_date - timedelta(days=5)),
        ]

        features, label = extract_features_and_label(
            user_info, transactions, self.current_date)

        # Assertions for features
        self.assertIsInstance(features, np.ndarray)
        self.assertGreater(len(features), 0, "Features array should not be empty")
        # The exact size depends on one-hot encoding, so check against a 
        # reasonable minimum
        self.assertGreaterEqual(
            len(features), 7 + len(encoder.get_feature_names_out()),
            "Feature vector size mismatch")
        
        # Assertions for numerical feature values (approximate checks)
        self.assertAlmostEqual(features[0], user_info.age)
        self.assertAlmostEqual(features[1], user_info.income)
        self.assertAlmostEqual(features[2], user_info.account_balance)
        # Total spent: (10*150) + (5*2500) + (20*300) = 1500 + 12500 + 6000 = 20000
        self.assertAlmostEqual(features[3], 20000.0)
        # Number of transactions
        self.assertEqual(features[4], 3)
        # Transaction frequency (3 txns in last year) - approximately 3/365
        self.assertAlmostEqual(features[5], 3/365, places=4)
        # Days since last transaction (last txn was 5 days ago)
        self.assertEqual(features[6], 5)
        
        # Assertions for label (should be Active)
        self.assertEqual(label, 2) # 2 corresponds to 'Active'
        
        # Test with no transactions (Churned)
        features_churned, label_churned = extract_features_and_label(
            user_info, [], self.current_date)
        self.assertEqual(label_churned, 0) # 0 corresponds to 'Churned'
        # Check days since last transaction for churned user
        self.assertEqual(features_churned[6], 365)


# This allows running the tests directly from the file
if __name__ == '__main__':
    unittest.main()



