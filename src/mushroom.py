"""Local Mushroom data, a baseline, and a Lazy FCA candidate example."""

from functools import cache
from pathlib import Path
import re

import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "agaricus-lepiota.data"
COLUMNS = [
    "class", "cap-shape", "cap-surface", "cap-color", "bruises", "odor",
    "gill-attachment", "gill-spacing", "gill-size", "gill-color",
    "stalk-shape", "stalk-root", "stalk-surface-above-ring",
    "stalk-surface-below-ring", "stalk-color-above-ring",
    "stalk-color-below-ring", "veil-type", "veil-color",
    "ring-number", "ring-type", "spore-print-color", "population", "habitat",
]


def load_data(path=DATA_PATH):
    """Read the original file, preserving '?' as missing values."""
    data = pd.read_csv(path, header=None, na_values="?")
    if data.shape[1] != len(COLUMNS):
        raise ValueError(f"Expected {len(COLUMNS)} columns, got {data.shape[1]}")
    data.columns = COLUMNS
    return data


def prepare_data(data):
    """Return categorical features and labels: edible=0, poisonous=1."""
    X = data.drop(columns="class").fillna("unknown")
    y = data["class"].map({"e": 0, "p": 1})
    if y.isna().any():
        raise ValueError("Class must be either 'e' or 'p'")
    return X, y.astype(int)


def make_baseline():
    """Encode categories using training data and fit a depth-five tree."""
    return make_pipeline(
        OneHotEncoder(handle_unknown="ignore"),
        DecisionTreeClassifier(max_depth=5, random_state=42),
    )


def describe(row):
    """Represent an object as an immutable set of attribute=value tokens."""
    return frozenset(f"{name}={value}" for name, value in row.items())


@cache
def category_names():
    """Read category meanings from the original UCI description file."""
    text = DATA_PATH.with_suffix(".names").read_text(encoding="utf-8")
    section = text.split("7. Attribute Information", 1)[1].split("8. Missing", 1)[0]
    blocks = re.findall(
        r"^\s+\d+\.\s+([^:]+):\s*(.*?)(?=^\s+\d+\.\s+|\Z)",
        section,
        flags=re.MULTILINE | re.DOTALL,
    )
    result = {}
    for column, values in blocks:
        result[column.strip().rstrip("?")] = {
            code: name.strip()
            for name, code in re.findall(r"([a-z][a-z -]*)=([a-z?])", values)
        }
        result[column.strip().rstrip("?")]["unknown"] = "missing"
    return result


def decode_description(description):
    names = category_names()
    return {
        name: names.get(name, {}).get(str(value), str(value))
        for name, value in description.items()
    }


def inspect_candidate(X_train, y_train, query, source_position=0):
    """Build one local candidate and count its training evidence."""
    descriptions = [describe(row) for _, row in X_train.iterrows()]
    query_description = describe(query)
    source_description = descriptions[source_position]
    candidate_class = int(y_train.iloc[source_position])
    pattern = query_description & source_description

    covered_labels = [
        int(label)
        for description, label in zip(descriptions, y_train)
        if pattern <= description
    ]
    tp = covered_labels.count(candidate_class)
    fp = len(covered_labels) - tp
    class_size = int((y_train == candidate_class).sum())

    return {
        "class": candidate_class,
        "description": sorted(pattern),
        "description_size": len(pattern),
        "tp": tp,
        "fp": fp,
        "precision": tp / (tp + fp),
        "support": tp / class_size,
        "locality": len(pattern) / len(query_description),
    }
