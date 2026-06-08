"""
model.py
Veloria Tech ML Intern Assignment – Task 2

Objective:
Predict the winner of India vs Australia ODI matches
using historical match data collected in Task 1.

Algorithm Used:
    Logistic Regression

Why Logistic Regression?
    - Works well on small datasets
    - Easy to interpret
    - Fast to train
    - Good baseline classification model

Evaluation Metrics:
    - Accuracy Score
    - F1 Score
    - Confusion Matrix

Run:
    pip install pandas numpy scikit-learn
    python model.py
"""

import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


# ==========================================================
# LOAD DATA
# ==========================================================

df = pd.read_csv("match_data.csv")

print("Loaded dataset:")
print(df.head())
print()

# ==========================================================
# DATA CLEANING
# ==========================================================

df.dropna(inplace=True)

df["top_score"] = pd.to_numeric(
    df["top_score"],
    errors="coerce"
)

df.dropna(inplace=True)

df["match_date"] = pd.to_datetime(
    df["match_date"],
    dayfirst=True
)

# Sort chronologically
# Important to avoid data leakage when creating features

df = df.sort_values(
    "match_date"
).reset_index(drop=True)

# ==========================================================
# FEATURE ENGINEERING
# ==========================================================

# ----------------------------------------------------------
# Feature 1: Home Advantage
# ----------------------------------------------------------

india_stadiums = [
    "Narendra Modi Stadium",
    "MA Chidambaram Stadium",
    "Wankhede Stadium",
    "M Chinnaswamy Stadium",
    "Holkar Cricket Stadium",
    "Eden Gardens",
    "Arun Jaitley Stadium",
    "Sawai Mansingh Stadium",
    "Rajiv Gandhi International Stadium",
    "Punjab Cricket Association",
    "Vidarbha Cricket Association",
    "Dr YS Rajasekhara Reddy",
    "Nehru Stadium",
    "Sher-I-Kashmir Stadium",
    "Green Park",
    "Reliance Stadium",
    "JSCA International Stadium",
    "Madhavrao Scindia Cricket Ground"
]


def is_india_home(venue):
    """
    Returns 1 if match was played in India.
    """
    venue = str(venue).lower()

    return int(
        any(
            stadium.lower() in venue
            for stadium in india_stadiums
        )
    )


df["home_team_india"] = df["venue"].apply(
    is_india_home
)

# ----------------------------------------------------------
# Feature 2: Recent Team Form
# ----------------------------------------------------------

def rolling_wins(winner_series, team, window=3):
    """
    Number of wins in previous N matches.
    """

    wins = (winner_series == team).astype(int)

    return (
        wins
        .rolling(window=window, min_periods=1)
        .sum()
        .shift(1)
        .fillna(0)
    )


df["india_form"] = rolling_wins(
    df["winner"],
    "India",
    window=3
)

df["aus_form"] = rolling_wins(
    df["winner"],
    "Australia",
    window=3
)

# ----------------------------------------------------------
# Feature 3: Previous Match Result
# ----------------------------------------------------------

df["prev_match_india_win"] = (
    df["winner"].shift(1) == "India"
).astype(int)

df["prev_match_india_win"] = (
    df["prev_match_india_win"]
    .fillna(0)
)

# ----------------------------------------------------------
# Feature 4: Head-to-Head Momentum
# ----------------------------------------------------------

df["india_h2h_wins_last5"] = 0

for i in range(len(df)):

    previous_matches = df.iloc[
        max(0, i - 5):i
    ]

    india_wins = (
        previous_matches["winner"]
        == "India"
    ).sum()

    df.loc[
        i,
        "india_h2h_wins_last5"
    ] = india_wins

# ----------------------------------------------------------
# Feature 5: Match Year
# ----------------------------------------------------------

df["match_year"] = (
    df["match_date"]
    .dt.year
)

# ----------------------------------------------------------
# Target Variable
# ----------------------------------------------------------

df["india_won"] = (
    df["winner"] == "India"
).astype(int)

# ==========================================================
# FEATURE MATRIX
# ==========================================================

FEATURES = [
    "home_team_india",
    "india_form",
    "aus_form",
    "prev_match_india_win",
    "india_h2h_wins_last5",
    "match_year"
]

X = df[FEATURES]

y = df["india_won"]

print("Features used:")
print(FEATURES)
print()

# ==========================================================
# FEATURE SCALING
# ==========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# ==========================================================
# MODEL
# ==========================================================

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

# ==========================================================
# CROSS VALIDATION
# ==========================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

y_pred = np.zeros(len(y))

for train_idx, test_idx in cv.split(X_scaled, y):

    X_train = X_scaled[train_idx]
    X_test = X_scaled[test_idx]

    y_train = y.iloc[train_idx]

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    y_pred[test_idx] = predictions

# ==========================================================
# EVALUATION
# ==========================================================

accuracy = accuracy_score(
    y,
    y_pred
)

f1 = f1_score(
    y,
    y_pred,
    average="weighted"
)

cm = confusion_matrix(
    y,
    y_pred
)

print("=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

print(f"Algorithm : Logistic Regression")
print(f"Matches    : {len(df)}")

print()
print(f"Accuracy   : {accuracy:.2%}")
print(f"F1 Score   : {f1:.4f}")

print()
print("Confusion Matrix")
print(cm)

# ==========================================================
# TRAIN FINAL MODEL
# ==========================================================

model.fit(X_scaled, y)

print()
print("=" * 60)
print("FEATURE COEFFICIENTS")
print("=" * 60)

for feature, coef in zip(
    FEATURES,
    model.coef_[0]
):
    print(
        f"{feature:25s} {coef:+.4f}"
    )

print()
print("Model training complete.")