# Categorical decision tree

The [implementation](project.py) splits 11 discrete features by information gain to distinguish the labels `normal` and `neptune`. Each branch uses a feature at most once. Unknown categories fall back to the local majority class, with ties resolved by the first sorted mode.

## Two views of the same data

| Evaluation | Unit | Correct | Total |
| --- | --- | ---: | ---: |
| Supplied test split | Row | 200 | 200 |
| Leave one feature pattern out | Training row | 798 | 800 |
| Leave one feature pattern out | Distinct training pattern | 30 | 32 |

The supplied test split contains 197 rows whose 11 features match a training row. The second evaluation uses the training table alone. It groups records by all features except the label, trains on 31 groups and evaluates the remaining group. Each group serves as the holdout once.

The 32 groups have consistent labels internally. Two infrequent patterns account for the two errors. Weighting every pattern equally therefore gives 93.75% accuracy, compared with 99.75% when every row has equal weight.

[Run instructions](../README.md) · [Data layout](Dataset/) · [Tests](test_tree.py)
