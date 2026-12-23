"""Run matched synthetic outlier-ranking experiments from the repository root."""

import argparse
from pathlib import Path

import pandas as pd

from COPOD.copod import evaluate, generate
from COPOD.utils import comparison_figure


def run():
    return pd.DataFrame(row for seed in range(10) for row in evaluate(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    results = run()
    results.to_csv(output / "metrics.csv", index=False, float_format="%.8f")
    comparison_figure(generate(0), results).savefig(output / "comparison.png", dpi=150)
    print(results.groupby(["scenario", "model"])[["average_precision", "roc_auc"]].mean())
