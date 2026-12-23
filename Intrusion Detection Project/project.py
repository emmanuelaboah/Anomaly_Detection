"""Categorical decision tree for the bundled two-class intrusion dataset."""

from math import log2
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent / "Dataset"


def load_data(split):
    if split not in ("train", "test"):
        raise ValueError("Choose train or test")
    lines = (DATA / "ids-attr.txt").read_text().splitlines()
    schema = {name: values for name, *values in (line.split() for line in lines if line.strip())}
    frame = pd.read_csv(DATA / f"ids-{split}.txt", sep=r"\s+", header=None)
    frame.columns = list(schema)
    if frame.isnull().any().any():
        raise ValueError("Incomplete records")
    for name, values in schema.items():
        if not frame[name].isin(values).all():
            raise ValueError(f"Unexpected category in {name}")
    return frame


def calculate_entropy(data):
    """Shannon entropy of class labels, in bits."""
    return -sum(p * log2(p) for p in data["class"].value_counts(normalize=True) if p)


def relative_entropy(data, attribute):
    """Conditional entropy H(class | attribute), in bits."""
    return sum(
        len(group) / len(data) * calculate_entropy(group) for _, group in data.groupby(attribute)
    )


def best_att(data):
    # Parent entropy is constant, so minimizing conditional entropy maximizes gain.
    return min(
        (name for name in data if name != "class"), key=lambda name: relative_entropy(data, name)
    )


def build_tree(data, tree=None):
    """Grow a categorical tree, consuming one feature per split."""
    if data.empty or "class" not in data:
        raise ValueError("Training requires at least one labeled record")
    if data.isna().any().any():
        raise ValueError("Missing categories are unsupported")
    majority = data["class"].mode().iloc[0]
    if data["class"].nunique() == 1 or len(data.columns) == 1:
        return majority
    attribute = best_att(data)
    branches = {
        value: build_tree(group.drop(columns=attribute)) for value, group in data.groupby(attribute)
    }
    # None cannot occur in the validated input. Use it for unseen categories.
    branches[None] = majority
    if tree is None:
        tree = {}
    tree[attribute] = branches
    return tree


# Keep the entry point used in the original project.
decisiion_Tree = build_tree


def predict(data, tree, default=1):
    while isinstance(tree, dict):
        attribute, branches = next(iter(tree.items()))
        tree = branches.get(data.get(attribute), branches.get(None, default))
    return tree


def test_accuracy(data, tree):
    if data.empty:
        raise ValueError("Evaluation requires at least one row")
    rows = data.drop(columns="class").to_dict(orient="records")
    return sum(
        predict(row, tree) == label for row, label in zip(rows, data["class"], strict=True)
    ) / len(rows)


def grouped_scores(data):
    """Hold out every copy of one feature vector at a time, ignoring its target."""
    features = [name for name in data if name != "class"]
    data = data.reset_index(drop=True)
    groups = data.groupby(features, sort=False).indices
    if len(groups) < 2:
        raise ValueError("Need at least two distinct feature vectors")
    for indices in groups.values():
        held = data.iloc[indices]
        model = build_tree(data.drop(index=indices))
        yield len(indices), test_accuracy(held, model)


if __name__ == "__main__":
    train, test = load_data("train"), load_data("test")
    model = build_tree(train)
    for name, split in (("Train", train), ("Test", test)):
        print(f"{name}: {test_accuracy(split, model):.1%} on {len(split)} rows")
    known = set(train.drop(columns="class").itertuples(index=False, name=None))
    inputs = test.drop(columns="class").itertuples(index=False, name=None)
    print(f"Test rows with a feature vector seen in training: {sum(x in known for x in inputs)}")

    folds = list(grouped_scores(train))
    correct = sum(round(size * score) for size, score in folds)
    print(f"Grouped validation: {correct}/{len(train)} rows across {len(folds)} held-out patterns")
    print(f"Mean accuracy across patterns: {sum(s for _, s in folds) / len(folds):.1%}")
