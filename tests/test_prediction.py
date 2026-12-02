import numpy as np

from telco_churn.pipeline import parse_features

UNSEEN_PAYMENT = "Crypto wallet"


def test_missing_number_and_unknown_category_still_predict(
    fitted_pipeline, sample_features
):
    assert UNSEEN_PAYMENT not in set(sample_features["PaymentMethod"])  # truly unseen

    varied = sample_features.copy()
    varied.loc[0, "tenure"] = np.nan  # missing number
    varied.loc[1, "TotalCharges"] = "  "  # blank text, like the raw CSV
    varied.loc[2, "PaymentMethod"] = UNSEEN_PAYMENT  # category absent from training

    predictions = fitted_pipeline.predict(parse_features(varied))

    assert len(predictions) == len(varied)
    assert set(predictions) <= {0, 1}
