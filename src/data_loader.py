import sqlite3
import random
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import List, Tuple, Generator
import os
from pathlib import Path

@dataclass
class UserInfo:
    user_id: int
    age: int
    income: float
    account_balance: float
    risk_tolerance: str  # 'low', 'medium', 'high'
    location: str
    membership_type: str  # 'basic', 'premium', 'vip'
    gender: str

@dataclass
class Transaction:
    transaction_id: int
    user_id: int
    stock_symbol: str
    quantity: int
    price: float
    timestamp: datetime

def init_db(db_path: str = "data/raw/customer_behavior.db") -> None:
    """Initialize SQLite database with tables and dummy data."""
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Create tables
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS users (
        user_id INTEGER PRIMARY KEY,
        age INTEGER,
        income REAL,
        account_balance REAL,
        risk_tolerance TEXT,
        location TEXT,
        membership_type TEXT,
        gender TEXT
    )
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS transactions (
        transaction_id INTEGER PRIMARY KEY,
        user_id INTEGER,
        stock_symbol TEXT,
        quantity INTEGER,
        price REAL,
        timestamp DATETIME,
        FOREIGN KEY (user_id) REFERENCES users (user_id)
    )
    ''')

    # Generate and insert dummy data
    locations = ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix']
    membership_types = ['basic', 'premium', 'vip']
    risk_levels = ['low', 'medium', 'high']
    stock_symbols = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'META', 'TSLA', 'NVDA', 'JPM', 'V', 'WMT']
    genders = ['Male', 'Female', 'Other']

    # Insert dummy users
    for user_id in range(1, 101):  # Create 100 users
        cursor.execute('''
        INSERT OR REPLACE INTO users (user_id, age, income, account_balance, risk_tolerance, location, membership_type, gender)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            user_id,
            random.randint(18, 75),
            random.uniform(30000, 200000),
            random.uniform(1000, 50000),
            random.choice(risk_levels),
            random.choice(locations),
            random.choice(membership_types),
            random.choice(genders)
        ))

    # Insert dummy transactions
    transaction_id = 1
    for user_id in range(1, 101):
        # Generate 0-20 transactions per user
        num_transactions = random.randint(0, 20)
        for _ in range(num_transactions):
            timestamp = datetime.now() - timedelta(days=random.randint(0, 365))
            cursor.execute('''
            INSERT OR REPLACE INTO transactions 
            (transaction_id, user_id, stock_symbol, quantity, price, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                transaction_id,
                user_id,
                random.choice(stock_symbols),
                random.randint(1, 100),
                random.uniform(50, 2000),
                timestamp
            ))
            transaction_id += 1

    conn.commit()
    conn.close()

def load_data(db_path: str = "data/raw/customer_behavior.db") -> Generator[Tuple[UserInfo, List[Transaction]], None, None]:
    """Load data from SQLite database."""
    if not os.path.exists(db_path):
        init_db(db_path)

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Get all users
    cursor.execute('SELECT * FROM users')
    users = cursor.fetchall()

    for user in users:
        user_info = UserInfo(
            user_id=user[0],
            age=user[1],
            income=user[2],
            account_balance=user[3],
            risk_tolerance=user[4],
            location=user[5],
            membership_type=user[6],
            gender=user[7]
        )

        # Get transactions for this user
        cursor.execute('''
        SELECT * FROM transactions 
        WHERE user_id = ? 
        ORDER BY timestamp
        ''', (user[0],))
        transactions = cursor.fetchall()

        transaction_list = [
            Transaction(
                transaction_id=t[0],
                user_id=t[1],
                stock_symbol=t[2],
                quantity=t[3],
                price=t[4],
                timestamp=datetime.strptime(t[5], '%Y-%m-%d %H:%M:%S.%f')
            )
            for t in transactions
        ]

        yield user_info, transaction_list

    conn.close()

if __name__ == "__main__":
    # Initialize database with dummy data
    init_db()



