"""Creates a SYNTHETIC fraud dataset. Run: python generate_data.py"""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N, CUSTOMERS = 100_000, 5_000

cust = rng.integers(0, CUSTOMERS, N)
age = rng.integers(18, 76, CUSTOMERS)[cust]
start_age = rng.integers(1, 2000, CUSTOMERS)[cust]
spend = rng.normal(3.6, 0.5, CUSTOMERS)[cust]

day = np.sort(rng.integers(0, 365, N))
hour_p = np.array([1]*6 + [4]*6 + [6]*6 + [5]*4 + [2]*2, dtype=float)
hour = rng.choice(24, N, p=hour_p / hour_p.sum())
time = (pd.Timestamp("2025-01-01") + pd.to_timedelta(day, "D")
        + pd.to_timedelta(hour, "h") + pd.to_timedelta(rng.integers(0, 3600, N), "s"))

category = rng.choice(["grocery", "online", "electronics", "travel", "restaurant", "fuel"],
                      N, p=[.28, .22, .10, .08, .20, .12])
location = rng.choice(["Ahmedabad", "Mumbai", "Delhi", "Bengaluru", "Pune", "International"],
                      N, p=[.25, .22, .20, .18, .12, .03])
amount = np.round(rng.lognormal(spend, 0.7), 2)
failed = rng.poisson(0.15, N)

# Some transactions are attacks: they tend to have more failed attempts and bigger amounts
attack = rng.random(N) < 0.012
failed = failed + attack * rng.poisson(1.8, N)
amount = np.round(np.where(attack, amount * rng.lognormal(0.8, 0.6, N), amount), 2)

# Fraud is random with a probability driven by several signals, so classes overlap
logit = (-7.0 + 3.5 * attack + 0.7 * np.minimum(failed, 5)
         + 1.2 * (hour < 6) + 0.8 * np.isin(category, ["online", "electronics"])
         + 1.5 * (location == "International") + 0.7 * (np.log(amount) - spend)
         + 0.8 * (start_age + day < 90))
is_fraud = (rng.random(N) < 1 / (1 + np.exp(-logit))).astype(int)

df = pd.DataFrame({
    "CustomerID": cust, "Amount": amount, "TransactionTime": time,
    "MerchantCategory": category, "CustomerAge": age,
    "AccountAgeDays": start_age + day, "FailedAttempts": failed,
    "Location": location, "IsFraud": is_fraud,
}).sort_values("TransactionTime", ignore_index=True)

df.insert(0, "TransactionID", np.arange(1, N + 1))
df["PreviousTransactions"] = df.groupby("CustomerID").cumcount()

# Deliberate data-quality problems for the cleaning step
for col in ["Amount", "MerchantCategory", "CustomerAge"]:
    df.loc[rng.random(N) < 0.01, col] = np.nan
cut = int(N * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]
train = pd.concat([train, train.sample(300, random_state=1)]).sort_values("TransactionTime")

Path("data").mkdir(exist_ok=True)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
for name, part in [("train", train), ("test", test)]:
    print(name, part.shape, f"fraud: {part.IsFraud.mean():.2%}")
