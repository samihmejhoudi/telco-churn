import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from telco_churn.pipeline import build_pipeline, parse_features

CONTRACTS = ["Month-to-month", "One year", "Two year"]
INTERNET = ["DSL", "Fiber optic", "No"]
PAYMENTS = [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]


@pytest.fixture
def sample_features():
    """16 invented customers with the six agreed input columns (raw, like the CSV)."""
    n = 16
    tenure = [1, 2, 3, 5, 6, 8, 10, 12, 20, 24, 30, 36, 45, 55, 62, 70]
    monthly = [70.0 + (i % 5) * 8.5 for i in range(n)]
    return pd.DataFrame(
        {
            "tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": [str(round(t * m, 2)) for t, m in zip(tenure, monthly)],
            "Contract": [CONTRACTS[0] if t < 15 else CONTRACTS[1 + (t % 2)] for t in tenure],
            "InternetService": [INTERNET[i % 3] for i in range(n)],
            "PaymentMethod": [PAYMENTS[i % 4] for i in range(n)],
        }
    )


@pytest.fixture
def sample_target(sample_features):
    """Binary target, Churn = Yes encoded as 1. Short tenure -> churn (8 vs 8)."""
    return (sample_features["tenure"] < 15).astype(int)


@pytest.fixture
def fitted_pipeline(sample_features, sample_target):
    """The real pipeline builder, fitted on synthetic training data only."""
    pipe = build_pipeline(LogisticRegression(max_iter=1000))
    pipe.fit(parse_features(sample_features), sample_target)
    return pipe
