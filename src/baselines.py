"""Additional ML baselines with train-fitted categorical encoding."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


BASELINE_LABELS = {
    "knn": "kNN, validation",
    "logistic_regression": "Logistic regression, validation",
    "random_forest": "Random Forest, validation",
}

# Grid order is also the deterministic tie-break for equal validation F1.
BASELINE_GRIDS = {
    "knn": {"n_neighbors": [1, 3, 5, 11], "weights": ["uniform", "distance"]},
    "logistic_regression": {"C": [0.1, 1.0, 10.0]},
    "random_forest": {"max_depth": [8, 16, None], "min_samples_leaf": [2, 1]},
}


def baseline_parameters(name):
    return list(ParameterGrid(BASELINE_GRIDS[name]))


def make_ml_baseline(name, parameters=None):
    parameters = parameters or {}
    if name == "knn":
        estimator = KNeighborsClassifier(
            algorithm="brute", metric="euclidean", n_jobs=1, **parameters
        )
    elif name == "logistic_regression":
        estimator = LogisticRegression(
            solver="lbfgs", l1_ratio=0.0, max_iter=2000, random_state=42, **parameters
        )
    elif name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=1, **parameters
        )
    else:
        raise ValueError(f"Unknown baseline: {name}")
    return make_pipeline(OneHotEncoder(handle_unknown="ignore"), estimator)
