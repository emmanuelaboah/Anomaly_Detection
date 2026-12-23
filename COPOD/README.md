# Outlier ranking on paired samples

[Notebook](copod_synthetic.ipynb) · [Source](copod.py) · [Run instructions](../README.md)

## Data generation

For each seed from 0 through 9, draw 3,000 pairs from a zero-mean bivariate Gaussian with unit marginal variances and correlation 0.96. Reserve 2,000 pairs for training and 900 for normal test observations. Transform the remaining 100 pairs in two ways.

| Scenario | Transformation | What stays fixed |
| --- | --- | --- |
| Location shift | Add 3 to both coordinates | Covariance |
| Correlation reversal | Negate the second coordinate | Both marginal distributions in the population |

Each detector sees the same training data and two separate test batches. Each test batch contains 900 normal observations and 100 anomalies. The two scenarios share the same underlying draws. The chart shows the seed 0 sample and the minimum, mean and maximum average precision across the ten runs.

## Scoring

- **COPOD** uses PyOD's implementation of [Copula-Based Outlier Detection](https://arxiv.org/abs/2009.09463). Its empirical tail estimates include the current query batch alongside the training observations. We score each complete batch in one call, so the comparison describes batch scoring.
- **Isolation Forest** uses 100 trees and the run seed. Negating the sample scores makes larger values correspond to more unusual observations.
- **Mahalanobis distance** uses a Ledoit–Wolf covariance estimate fitted to the training observations and returns squared distances.

The labels are used for evaluation only. Average precision summarizes precision as recall increases. ROC AUC measures how often an anomalous example outranks a normal one, with half credit for ties. The [results file](../docs/metrics.csv) contains all 60 combinations of seed, scenario and model.
