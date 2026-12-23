"""Matched experiments comparing marginal changes with changes in correlation."""

from dataclasses import dataclass

import numpy as np
from pyod.models.copod import COPOD
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

SHIFT = "Location shift"
REVERSAL = "Correlation reversal"
MODELS = ("COPOD", "Isolation Forest", "Mahalanobis")


class CopodModel:
    """Compatibility adapter for the original demonstration notebook."""

    def __init__(self, X_train, X_test):
        self.X_train = X_train
        self.X_test = X_test
        self.clf = COPOD()

    def train(self):
        self.clf.fit(self.X_train)
        return self.clf.decision_scores_

    def test(self):
        return self.clf.decision_function(self.X_test)

    def predict(self, test_df=None):
        return self.clf.predict(self.X_test if test_df is None else test_df)


@dataclass(frozen=True)
class Sample:
    train: np.ndarray
    normal: np.ndarray
    shifted: np.ndarray
    reversed_pair: np.ndarray


def generate(seed):
    """Share the same training data, normal test rows and anomaly draws across cases."""
    rng = np.random.default_rng(seed)
    points = rng.multivariate_normal([0, 0], [[1, 0.96], [0.96, 1]], size=3000)
    train, normal, anomalies = np.split(points, [2000, 2900])
    return Sample(train, normal, anomalies + 3, anomalies * [1, -1])


def rank(sample, seed):
    """Yield directional scores. Larger values indicate stronger anomaly evidence."""
    copod = COPOD().fit(sample.train)
    forest = IsolationForest(n_estimators=100, random_state=seed, n_jobs=1).fit(sample.train)
    covariance = LedoitWolf().fit(sample.train)
    for scenario, anomalous in ((SHIFT, sample.shifted), (REVERSAL, sample.reversed_pair)):
        batch = np.vstack((sample.normal, anomalous))
        # PyOD estimates empirical tails with the entire query batch included.
        # Keep the two scenarios separate and score each in a single call.
        yield (
            scenario,
            len(anomalous),
            {
                "COPOD": copod.decision_function(batch),
                "Isolation Forest": -forest.score_samples(batch),
                "Mahalanobis": covariance.mahalanobis(batch),
            },
        )


def evaluate(seed):
    sample = generate(seed)
    for scenario, n_anomalies, scores in rank(sample, seed):
        labels = np.repeat([0, 1], [len(sample.normal), n_anomalies])
        for model, values in scores.items():
            yield {
                "seed": seed,
                "scenario": scenario,
                "model": model,
                "average_precision": average_precision_score(labels, values),
                "roc_auc": roc_auc_score(labels, values),
            }
