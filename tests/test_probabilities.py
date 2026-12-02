import numpy as np

from telco_churn.pipeline import parse_features


def test_probability_contract(fitted_pipeline, sample_features, sample_target):
    X = parse_features(sample_features)
    probabilities = fitted_pipeline.predict_proba(X)

    assert probabilities.shape == (len(sample_features), 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)

    # positive class (Churn = Yes, label 1) is located through classes_, not by position
    positive_index = list(fitted_pipeline.classes_).index(1)
    scores = probabilities[:, positive_index]
    assert np.array_equal(scores, probabilities[:, 1])

    # meaning check: churners in the fixture must score higher than non-churners on average
    assert scores[sample_target == 1].mean() > scores[sample_target == 0].mean()
