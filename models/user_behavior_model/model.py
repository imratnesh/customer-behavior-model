class UserInfo:
    def __init__(self, user_id, age, income, risk_tolerance, occupation):
        self.user_id = user_id
        self.age = age
        self.income = income
        self.risk_tolerance = risk_tolerance
        self.occupation = occupation


class UserStockPurchase:
    def __init__(self, user_id, stock_symbol, quantity, price, timestamp):
        self.user_id = user_id
        self.stock_symbol = stock_symbol
        self.quantity = quantity
        self.price = price
        self.timestamp = timestamp
