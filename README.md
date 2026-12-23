# Anomaly detection experiments

Compare three detectors on a location shift and a change in correlation. A second experiment trains a categorical decision tree and checks how well it handles feature patterns absent from training.

## Run the experiments

Use Python 3.12 and uv from the repository root.

```sh
uv sync --locked
uv run --locked python benchmark.py
uv run --locked python "Intrusion Detection Project/project.py"
```

The [ranking experiment](benchmark.py) writes a chart and a CSV of average precision and ROC AUC to `results/`. It scores each synthetic batch with [PyOD’s COPOD](https://arxiv.org/abs/2009.09463), Isolation Forest and squared Mahalanobis distance.

To run the [notebook](COPOD/copod_synthetic.ipynb), use `uv sync --locked --group notebook` and select the resulting environment as the kernel.

The [tree evaluation](Intrusion%20Detection%20Project/project.py) reports accuracy on the supplied split and separately holds out one distinct feature pattern at a time.

## Tests

```sh
uv run --locked python -m unittest discover -s tests
uv run --locked python -m unittest discover -s "Intrusion Detection Project"
```
