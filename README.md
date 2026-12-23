# Anomaly detection · When the relationship changes

Two sensors usually rise together. A high reading on both may be unusual. An ordinary reading on each can also be unusual if the pair moves in opposite directions. **Does the same detector catch both?**

![Matched scatterplots of a location shift and a correlation reversal, with average precision over ten runs. COPOD leads on the shift and Mahalanobis distance leads on the reversal.](images/comparison.png)

[Explore the notebook](COPOD/copod_synthetic.ipynb) · [Experiment design](COPOD/) · [Per-seed results](docs/metrics.csv)

## What changes the ranking?

In these synthetic experiments, **COPOD** leads when anomalous values move into the tails of both features. **Mahalanobis distance** leads when anomalies break the correlation between features. The latter uses the covariance of the normal observations to measure how unusual a pair is.

Each run holds the training sample, normal test observations and anomaly rate fixed across both scenarios. The table shows mean average precision over ten seeds. Higher values indicate that more anomalies appear near the top of the ranking.

| Detector | Location shift | Correlation reversal |
| --- | ---: | ---: |
| COPOD | **0.902** | 0.110 |
| Isolation Forest | 0.844 | 0.279 |
| Mahalanobis distance | 0.801 | **0.739** |

## Reproduce the comparison

From the repository root with Python 3.12 and uv, run the following commands.

```sh
uv sync --locked
uv run --locked python benchmark.py
```

The script writes `results/comparison.png` and `results/metrics.csv`. Each row includes the seed, scenario, detector, average precision and ROC AUC. To explore the [notebook](COPOD/copod_synthetic.ipynb), run `uv sync --locked --group notebook` and select the project environment as the kernel.

## A second experiment with labeled data

The [categorical decision tree](Intrusion%20Detection%20Project/) learns from 11 discrete features. It evaluates the original test set and a separate validation scheme that holds out every copy of one feature pattern at a time. This gives rare patterns the same weight as common ones when averaging across folds.

```sh
uv run --locked python "Intrusion Detection Project/project.py"
uv run --locked python -m unittest discover -s tests
uv run --locked python -m unittest discover -s "Intrusion Detection Project"
```

## References

The ranking experiment uses [PyOD](https://github.com/yzhao062/pyod) for [COPOD](https://arxiv.org/abs/2009.09463) and scikit-learn for Isolation Forest and covariance estimation. For related work on measured process data, see [TLIGHT](https://github.com/emmanuelaboah/TLIGHT-SYSTEM).
