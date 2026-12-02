import pytest

from telco_churn.pipeline import parse_features


def test_missing_required_feature_is_rejected(sample_features):
    broken = sample_features.drop(columns=["Contract"])

    with pytest.raises(KeyError, match="Contract"):
        parse_features(broken)
