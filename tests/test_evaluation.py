from telco_churn.evaluation import evaluate_model
from telco_churn.pipeline import parse_features


def test_evaluate_model_returns_valid_metrics(fitted_pipeline, sample_features, sample_target):
    metrics = evaluate_model(fitted_pipeline, parse_features(sample_features), sample_target)

    for name in ("average_precision", "precision", "recall", "f1"):
        assert 0.0 <= metrics[name] <= 1.0
    assert metrics["threshold"] == 0.5
    assert sum(sum(row) for row in metrics["confusion_matrix"]) == len(sample_features)


x = 1
