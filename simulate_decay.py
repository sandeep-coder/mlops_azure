"""See model decay happen: train once, then watch accuracy fall month by month.

What this simulates
-------------------
We train the churn model on today's customers (data/churn.csv), exactly like
train.py. Then we pretend six months pass. Each month a competitor cuts prices,
so the world slowly changes:
  - our bills creep up and customers call support more often,
  - loyal long-term customers start leaving too (they get poached),
  - contracts no longer protect us as much.
Nobody retrains the model. We just keep using it and measure how often it's right.

Run:  python get_data.py   (once)
      python simulate_decay.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

MONTHS = 6
CUSTOMERS_PER_MONTH = 5000


def to_features(df: pd.DataFrame) -> pd.DataFrame:
    """Same feature preparation as train.py."""
    return pd.get_dummies(df.drop(columns="churned"), columns=["contract"], dtype=int)


def customers_in_month(month: int) -> pd.DataFrame:
    """New customers for a future month. drift goes from 0 (today) to 1 (month 6)."""
    drift = month / MONTHS
    rng = np.random.default_rng(100 + month)
    n = CUSTOMERS_PER_MONTH
    tenure = rng.integers(1, 73, n)
    monthly = (rng.uniform(20, 120, n) + 15 * drift).round(2)        # bills creep up
    calls = rng.poisson(1.5 + 0.5 * drift, n)                          # more support calls
    contract = rng.choice(["month-to-month", "one-year", "two-year"],
                          n, p=[0.55, 0.25, 0.20])
    score = ((-0.04 + 0.05 * drift) * tenure                           # loyal customers poached
             + 0.02 * monthly + 0.45 * calls
             + np.select([contract == "month-to-month", contract == "one-year"],
                         [1.0 - 1.0 * drift, -0.3], -1.2 + 1.0 * drift)  # contracts protect less
             - 1.2 - 0.4 * drift)
    churned = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)
    return pd.DataFrame({"tenure_months": tenure, "monthly_charges": monthly,
                         "support_calls": calls, "contract": contract, "churned": churned})


# 1. Train once on today's data (like train.py) -----------------------------
today = pd.read_csv("data/churn.csv")
model = LogisticRegression(max_iter=1000)
model.fit(to_features(today), today["churned"])

# 2. Use the same model, untouched, for six months --------------------------
print("Month | Accuracy | Real churn rate | Model expects")
print("------+----------+-----------------+--------------")
for month in range(MONTHS + 1):
    df = customers_in_month(month)
    predictions = model.predict(to_features(df))
    acc = accuracy_score(df["churned"], predictions)
    bar = "#" * round(acc * 40)
    print(f"{month:5} | {acc:8.3f} | {df['churned'].mean():15.0%} | "
          f"{predictions.mean():12.0%}  {bar}")

# 3. What MLOps would do: retrain on fresh data -----------------------------
latest = customers_in_month(MONTHS)
X_train, X_test, y_train, y_test = train_test_split(
    to_features(latest), latest["churned"], test_size=0.2, random_state=42,
    stratify=latest["churned"])
old_acc = accuracy_score(y_test, model.predict(X_test))
new_model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
new_acc = accuracy_score(y_test, new_model.predict(X_test))
print(f"\nMonth {MONTHS}, same test customers:")
print(f"  old model (never retrained): {old_acc:.3f}")
print(f"  retrained on fresh data:     {new_acc:.3f}")
