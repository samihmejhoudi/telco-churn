import joblib
import numpy as np

from telco_churn.pipeline import parse_features


def test_reload_preserves_predictions(tmp_path, fitted_pipeline, sample_features):
    X = parse_features(sample_features)
    artifact = tmp_path / "pipeline.joblib"

    labels_before = fitted_pipeline.predict(X)
    proba_before = fitted_pipeline.predict_proba(X)

    joblib.dump(fitted_pipeline, artifact)
    reloaded = joblib.load(artifact)  # own trusted file, no refit

    assert np.array_equal(reloaded.predict(X), labels_before)
    assert np.allclose(reloaded.predict_proba(X), proba_before, atol=1e-9)
