"""Reproducible validation, held-out comparison, figures and explanations."""

from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split

from src.baselines import BASELINE_LABELS, baseline_parameters, make_ml_baseline
from src.lazy_fca import FCAConfig, FULL_POOL_CONFIG, RANKINGS, SELECTIONS, TopKLazyFCA
from src.mushroom import (
    DATA_PATH, PROJECT_ROOT, decode_description, load_data, make_baseline, prepare_data,
)


OUTPUT_DIR = PROJECT_ROOT / "output" / "mushroom" / "topk"
K_VALUES = (1, 3, 5, 10)


def classification_metrics(y, prediction):
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "f1": f1_score(y, prediction, zero_division=0),
        "accuracy": accuracy_score(y, prediction),
        "precision": precision_score(y, prediction, zero_division=0),
        "recall": recall_score(y, prediction, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def nearest_neighbor_audit(X_train, y_train, X_test, y_test):
    """Check all nearest training rows in categorical Hamming distance."""
    # Codes are used only for equality checks. Fit the vocabulary on train.
    train_columns, test_columns = [], []
    for column in X_train:
        codes, vocabulary = pd.factorize(X_train[column])
        train_columns.append(codes)
        test_columns.append(vocabulary.get_indexer(X_test[column]))
    train = np.column_stack(train_columns)
    queries = np.column_stack(test_columns)
    labels = y_train.to_numpy()
    rows = []
    for index, query, truth in zip(X_test.index, queries, y_test):
        distances = np.count_nonzero(train != query, axis=1)
        minimum = int(distances.min())
        nearest_labels = labels[distances == minimum]
        rows.append({
            "row_index": index,
            "distance": minimum,
            "nearest_count": len(nearest_labels),
            "same_class_count": int(np.count_nonzero(nearest_labels == truth)),
        })
    return pd.DataFrame(rows)


def configuration_row(table, config):
    k_mask = table["k"].isna() if config.k is None else table["k"] == config.k
    return table.loc[
        (table["ranking"] == config.ranking)
        & (table["selection"] == config.selection)
        & k_mask
    ].iloc[0]


def grid_table(result, configs, y):
    rows = []
    for config in configs:
        diagnostic = configuration_row(result.diagnostics, config).to_dict()
        diagnostic["k"] = config.k
        rows.append({**diagnostic, **classification_metrics(y, result.predictions[config])})
    return pd.DataFrame(rows)


def tree_conditions(model, X):
    encoded = model["onehotencoder"].transform(X)
    return np.asarray(model["decisiontreeclassifier"].decision_path(encoded).sum(axis=1)).ravel() - 1


def explain_tree(model, query):
    frame = query.to_frame().T
    encoder = model["onehotencoder"]
    tree = model["decisiontreeclassifier"]
    encoded = encoder.transform(frame)
    features = [
        (column, category)
        for column, categories in zip(encoder.feature_names_in_, encoder.categories_)
        for category in categories
    ]
    conditions = []
    for node in tree.decision_path(encoded).indices:
        feature = tree.tree_.feature[node]
        if feature < 0:
            continue
        column, category = features[feature]
        present = float(encoded[0, feature]) > tree.tree_.threshold[node]
        conditions.append({
            "attribute": str(column),
            "operator": "=" if present else "!=",
            "value": decode_description({column: category})[column],
        })
    return {"prediction": int(model.predict(frame)[0]), "conditions": conditions}


def make_explanations(model, config, tree, X_train, y_train, X_test, y_test, prediction, tree_prediction):
    # Include both correct classes, disagreements/errors, then deterministic fillers.
    indices = []
    def add(positions):
        for position in positions:
            if int(position) not in indices and len(indices) < 5:
                indices.append(int(position))

    truth = y_test.to_numpy()
    for label in (0, 1):
        add(np.flatnonzero((truth == label) & (prediction == label))[:1])
    add(np.flatnonzero(prediction != tree_prediction)[:2])
    add(np.flatnonzero(prediction != truth)[:2])
    add(np.flatnonzero(tree_prediction != truth)[:2])
    add(range(len(X_test)))
    cases = []
    for position in indices:
        query = X_test.iloc[position]
        explanation = model.explain(query, config)
        for candidate in explanation["candidates"]:
            candidate["decoded_description"] = decode_description(candidate["description"])
            candidate["interpretation"] = (
                f"Среди обучающих объектов с этим описанием совпали с классом "
                f"кандидата {candidate['tp']} из {candidate['tp'] + candidate['fp']}. "
                f"Вес голоса за класс {candidate['class']} равен {candidate['vote_weight']:.3f}."
            )
            for role in ("supporter", "opposer"):
                examples = []
                for index in candidate[f"{role}_indices"]:
                    source = X_train.loc[int(index)]
                    differences = {
                        column: {
                            "query": decode_description({column: query[column]})[column],
                            "example": decode_description({column: source[column]})[column],
                        }
                        for column in X_train.columns if source[column] != query[column]
                    }
                    examples.append({
                        "index": int(index), "class": int(y_train.loc[int(index)]),
                        "differences_from_query": differences,
                    })
                candidate[f"{role}_examples"] = examples
        cases.append({
            "test_position": position, "row_index": int(X_test.index[position]),
            "true_class": int(y_test.iloc[position]),
            "query": decode_description(query.to_dict()),
            "lazy_fca": explanation,
            "decision_tree": explain_tree(tree, query),
        })
    return cases


def save_figures(test_grid, comparison, output_dir, full_pool_comparison):
    # Render without a GUI; save standalone scientific figures in output_dir.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"precision": "Precision", "support": "Support", "lift": "Lift",
             "locality": "Locality", "hybrid": "Precision × locality", "random": "Random"}
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7), sharey=True)
    fixed_f1 = float(comparison.loc[comparison["model"] == "Tree, depth=5", "f1"].iloc[0])
    tuned_f1 = float(comparison.loc[comparison["model"] == "Tree, validation", "f1"].iloc[0])
    full_f1 = float(comparison.loc[comparison["model"] == "Lazy FCA, full pool", "f1"].iloc[0])
    for axis, selection in zip(axes, SELECTIONS):
        for ranking in RANKINGS:
            subset = test_grid.loc[(test_grid["mode"] == "topk") & (test_grid.selection == selection) & (test_grid.ranking == ranking)].sort_values("k")
            axis.plot(subset.k, subset.f1, marker="o", label=names[ranking], linewidth=1.6)
        axis.axhline(fixed_f1, color="black", linestyle="--", label="Tree, depth=5")
        axis.axhline(tuned_f1, color="gray", linestyle=":", label="Tree, validation")
        axis.axhline(full_f1, color="#b04a5a", linestyle="-.", label="Full candidate pool")
        axis.set(title=selection, xlabel="Total retained candidates k", xticks=K_VALUES)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Test F1 (poisonous = 1)")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    fig.suptitle("Mushroom: ranking and total top-k budget; one fixed test split")
    fig.tight_layout()
    fig.savefig(output_dir / "f1_vs_k.png", dpi=180)
    plt.close(fig)

    labels = {
        "Tree, depth=5": "Tree (depth=5)", "Tree, validation": "Tree (validation)",
        "kNN, validation": "kNN", "Logistic regression, validation": "Logistic regression",
        "Random Forest, validation": "Random Forest", "Lazy FCA, validation": "Lazy FCA",
        "Lazy FCA, full pool": "Lazy FCA (full pool)",
        "Random top-k": "Random top-k",
    }
    palette = {
        "Tree, depth=5": "#748cab", "Tree, validation": "#405a7a",
        "kNN, validation": "#8064ad", "Logistic regression, validation": "#d47838",
        "Random Forest, validation": "#547f31", "Lazy FCA, validation": "#138a72",
        "Lazy FCA, full pool": "#b04a5a",
        "Random top-k": "#d2a649",
    }
    positions = np.arange(len(comparison))
    colors = [palette[name] for name in comparison.model]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for axis, column, title in zip(
        axes, ("f1", "predict_seconds"),
        ("Test F1", "Prediction, seconds (log scale)"),
    ):
        values = comparison[column].to_numpy()
        bars = axis.barh(positions, values, color=colors)
        axis.set_title(title, fontsize=10)
        axis.grid(axis="x", alpha=0.2)
        if column == "predict_seconds":
            axis.set_xscale("log")
            axis.set_xlim(min(values) * 0.6, max(values) * 3)
        else:
            axis.set_xlim(0, 1.12)
        axis.bar_label(bars, labels=[f"{v:.6f}" if column == "f1" else f"{v:.3g}" for v in values], fontsize=8, padding=3)
    axes[0].set_yticks(positions, [labels[name] for name in comparison.model])
    axes[0].invert_yaxis()
    fig.suptitle("Mushroom: quality and prediction time on 1,625 held-out objects")
    fig.tight_layout()
    fig.savefig(output_dir / "comparison.png", dpi=180)
    plt.close(fig)

    # Condition counts have a direct local-rule interpretation for tree/FCA only.
    explained = comparison.loc[comparison.explanation_conditions_mean.notna()]
    fig, axis = plt.subplots(figsize=(8, 3.8))
    values = explained.explanation_conditions_mean.to_numpy()
    bars = axis.barh(
        [labels[name] for name in explained.model], values,
        color=[palette[name] for name in explained.model],
    )
    axis.invert_yaxis()
    axis.set_xscale("log")
    axis.set(xlabel="Mean conditions per object (log scale)", xlim=(min(values) * 0.6, max(values) * 3),
             title="Local explanation size: tree paths and retained FCA rules")
    axis.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=3)
    axis.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "explanation_complexity.png", dpi=180)
    plt.close(fig)

    labels = ["Full pool" if pd.isna(k) else f"k={int(k)}" for k in full_pool_comparison.k]
    colors = ["#b04a5a" if mode == "full_pool" else "#138a72" for mode in full_pool_comparison["mode"]]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for axis, column, title in zip(
        axes, ("f1", "retained_mean", "predict_seconds"),
        ("Test F1", "Retained candidates (mean, log scale)", "Prediction, seconds"),
    ):
        values = full_pool_comparison[column].to_numpy()
        bars = axis.bar(labels, values, color=colors)
        axis.set_title(title, fontsize=10)
        axis.grid(axis="y", alpha=0.2)
        if column == "retained_mean":
            axis.set_yscale("log")
            axis.set_ylim(0.5, max(values) * 4)
        elif column == "f1":
            axis.set_ylim(0, 1.17)
        else:
            axis.set_ylim(0, max(values) * 1.25)
        axis.bar_label(bars, labels=[f"{v:.6f}" if column == "f1" else f"{v:.3g}" for v in values], fontsize=8, padding=3)
    fig.suptitle("Top-k vs full unique pool: same candidates and precision × locality vote")
    fig.tight_layout()
    fig.savefig(output_dir / "topk_vs_full_pool.png", dpi=180)
    plt.close(fig)


def run_experiment(output_dir=OUTPUT_DIR, verbose=True):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    def say(message):
        if verbose:
            print(message, flush=True)
    def progress(stage):
        return lambda done, total, seconds: say(f"{stage}: {done}/{total}, {seconds:.1f} s")

    X, y = prepare_data(load_data())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=43
    )
    configs = [FCAConfig(ranking, selection, k) for ranking in RANKINGS for selection in SELECTIONS for k in K_VALUES]
    say(f"Inner train={len(X_fit)}, validation={len(X_val)}; final train={len(X_train)}, test={len(X_test)}")
    tuning_started = perf_counter()
    validation_model = TopKLazyFCA().fit(X_fit, y_fit)
    validation_predictions = validation_model.predict_grid(X_val, configs, progress("Validation"))
    validation_grid = grid_table(validation_predictions, configs, y_val)
    validation_grid.to_csv(output_dir / "validation_grid.csv", index=False)
    priority = {name: i for i, name in enumerate(("hybrid", "precision", "lift", "locality", "support"))}
    eligible = validation_grid.loc[validation_grid.ranking != "random"].copy()
    eligible["ranking_priority"] = eligible.ranking.map(priority)
    eligible["selection_priority"] = eligible.selection.map({"shared": 0, "per_class": 1})
    best = eligible.sort_values(["f1", "k", "selection_priority", "ranking_priority"], ascending=[False, True, True, True]).iloc[0]
    selected_config = FCAConfig(str(best.ranking), str(best.selection), int(best.k))
    fca_tuning_seconds = perf_counter() - tuning_started
    say(f"Selected on validation: {selected_config}, F1={best.f1:.6f}")

    tree_validation_rows = []
    tuning_started = perf_counter()
    for depth in (3, 5, 8, None):
        tree = make_baseline()
        tree.set_params(decisiontreeclassifier__max_depth=depth)
        tree.fit(X_fit, y_fit)
        tree_validation_rows.append({"max_depth": depth, **classification_metrics(y_val, tree.predict(X_val))})
    tree_tuning_seconds = perf_counter() - tuning_started
    # Shallower tree wins a validation F1 tie; None is treated as unbounded.
    best_tree = min(tree_validation_rows, key=lambda row: (-row["f1"], row["max_depth"] or float("inf")))
    selected_depth = best_tree["max_depth"]
    pd.DataFrame(tree_validation_rows).to_csv(output_dir / "tree_validation.csv", index=False)

    additional_validation_rows, selected_baselines = [], {}
    for name in BASELINE_LABELS:
        parameters_grid = baseline_parameters(name)
        say(f"Tuning {name}: {len(parameters_grid)} configurations")
        tuning_started = perf_counter()
        best_f1, best_parameters = -1.0, None
        for parameters in parameters_grid:
            baseline = make_ml_baseline(name, parameters)
            started = perf_counter()
            baseline.fit(X_fit, y_fit)
            fit_seconds = perf_counter() - started
            started = perf_counter()
            prediction = baseline.predict(X_val)
            predict_seconds = perf_counter() - started
            scores = classification_metrics(y_val, prediction)
            additional_validation_rows.append({
                "model": name, "parameters": json.dumps(parameters, sort_keys=True),
                **scores, "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
            })
            # Keep the first grid configuration on an exact validation F1 tie.
            if scores["f1"] > best_f1:
                best_f1, best_parameters = scores["f1"], parameters
        selected_baselines[name] = {
            "parameters": best_parameters, "validation_f1": best_f1,
            "tuning_seconds": perf_counter() - tuning_started,
        }
        say(f"Selected {name}: {best_parameters}, validation F1={best_f1:.6f}")
    pd.DataFrame(additional_validation_rows).to_csv(output_dir / "baseline_validation.csv", index=False)

    fit_started = perf_counter()
    model = TopKLazyFCA(**asdict(selected_config)).fit(X_train, y_train)
    fca_fit_seconds = perf_counter() - fit_started
    test_configs = [*configs, FULL_POOL_CONFIG]
    test_predictions = model.predict_grid(X_test, test_configs, progress("Test"))
    test_grid = grid_table(test_predictions, test_configs, y_test)
    test_grid.to_csv(output_dir / "test_grid.csv", index=False)

    comparison_rows, tree_models, tree_predictions = [], {}, {}
    for label, depth in (("Tree, depth=5", 5), ("Tree, validation", selected_depth)):
        tree = make_baseline()
        tree.set_params(decisiontreeclassifier__max_depth=depth)
        started = perf_counter()
        tree.fit(X_train, y_train)
        fit_seconds = perf_counter() - started
        started = perf_counter()
        prediction = tree.predict(X_test)
        predict_seconds = perf_counter() - started
        tree_models[label], tree_predictions[label] = tree, prediction
        comparison_rows.append({
            "model": label, "ranking": "", "selection": "", "k": None,
            "parameters": json.dumps({"max_depth": depth}, sort_keys=True),
            "tree_max_depth": depth, **classification_metrics(y_test, prediction),
            "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
            "retained_mean": None,
            "explanation_conditions_mean": float(tree_conditions(tree, X_test).mean()),
        })

    additional_predictions = {}
    for name, selected in selected_baselines.items():
        baseline = make_ml_baseline(name, selected["parameters"])
        started = perf_counter()
        baseline.fit(X_train, y_train)
        fit_seconds = perf_counter() - started
        started = perf_counter()
        prediction = baseline.predict(X_test)
        predict_seconds = perf_counter() - started
        additional_predictions[name] = prediction
        comparison_rows.append({
            "model": BASELINE_LABELS[name], "ranking": "", "selection": "", "k": None,
            "parameters": json.dumps(selected["parameters"], sort_keys=True),
            "tree_max_depth": None, **classification_metrics(y_test, prediction),
            "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
            "retained_mean": None, "explanation_conditions_mean": None,
        })

    random_config = FCAConfig("random", selected_config.selection, selected_config.k)
    budget_configs = [FCAConfig(selected_config.ranking, selected_config.selection, k) for k in K_VALUES]
    benchmark_configs = list(dict.fromkeys([selected_config, random_config, *budget_configs, FULL_POOL_CONFIG]))
    direct_benchmarks = {}
    for config in benchmark_configs:
        model.config = config
        started = perf_counter()
        prediction = model.predict(X_test)
        predict_seconds = perf_counter() - started
        np.testing.assert_array_equal(prediction, test_predictions.predictions[config])
        direct_benchmarks[config] = (prediction, predict_seconds)

    for label, config in (("Lazy FCA, validation", selected_config), ("Random top-k", random_config),
                          ("Lazy FCA, full pool", FULL_POOL_CONFIG)):
        prediction, predict_seconds = direct_benchmarks[config]
        diagnostic = configuration_row(test_grid, config)
        comparison_rows.append({
            "model": label, **asdict(config), "tree_max_depth": None,
            "mode": diagnostic["mode"],
            "parameters": json.dumps(asdict(config), sort_keys=True),
            **classification_metrics(y_test, prediction),
            "fit_seconds": fca_fit_seconds, "predict_seconds": predict_seconds,
            "retained_mean": float(diagnostic.retained_mean),
            "retained_fraction_mean": float(diagnostic.retained_fraction_mean),
            "explanation_conditions_mean": float(diagnostic.description_tokens_mean),
        })
    model.config = selected_config
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(output_dir / "comparison.csv", index=False)

    full_prediction = test_predictions.predictions[FULL_POOL_CONFIG]
    full_f1 = classification_metrics(y_test, full_prediction)["f1"]
    full_pool_rows = []
    for config in [*budget_configs, FULL_POOL_CONFIG]:
        diagnostic = configuration_row(test_grid, config).to_dict()
        prediction, predict_seconds = direct_benchmarks[config]
        metrics = classification_metrics(y_test, prediction)
        full_pool_rows.append({
            **diagnostic, **metrics, "predict_seconds": predict_seconds,
            "errors": metrics["fp"] + metrics["fn"],
            "f1_delta_vs_full_pool": metrics["f1"] - full_f1,
            "disagreements_vs_full_pool": int(np.count_nonzero(prediction != full_prediction)),
        })
    full_pool_comparison = pd.DataFrame(full_pool_rows)
    full_pool_comparison.to_csv(output_dir / "full_pool_comparison.csv", index=False)

    fca_prediction = test_predictions.predictions[selected_config]
    explanations = make_explanations(
        model, selected_config, tree_models["Tree, validation"], X_train, y_train,
        X_test, y_test, fca_prediction, tree_predictions["Tree, validation"],
    )
    for case in explanations:
        case["full_pool_prediction"] = int(full_prediction[case["test_position"]])
        case["full_pool_candidate_count"] = int(test_predictions.candidate_counts[case["test_position"]])
        case["additional_baseline_predictions"] = {
            name: int(prediction[case["test_position"]])
            for name, prediction in additional_predictions.items()
        }
    (output_dir / "explanations.json").write_text(json.dumps(explanations, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame({
        "row_index": X_test.index, "true_class": y_test.to_numpy(),
        "tree_depth5": tree_predictions["Tree, depth=5"],
        "tree_validation": tree_predictions["Tree, validation"],
        "lazy_fca": fca_prediction,
        "random_topk": test_predictions.predictions[random_config],
        "lazy_fca_full_pool": full_prediction,
        **additional_predictions,
    }).to_csv(output_dir / "predictions.csv", index=False)

    neighbors = nearest_neighbor_audit(X_train, y_train, X_test, y_test)
    neighbors.to_csv(output_dir / "nearest_neighbors.csv", index=False)

    summary = {
        "dataset": "UCI Mushroom (73)",
        "data_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        "split": {"outer_seed": 42, "inner_seed": 43, "inner_train": len(X_fit),
                  "validation": len(X_val), "final_train": len(X_train), "test": len(X_test)},
        "selected_fca": asdict(selected_config), "fca_validation_f1": float(best.f1),
        "selected_tree_max_depth": selected_depth,
        "tree_validation_f1": float(best_tree["f1"]),
        "additional_baselines": selected_baselines,
        "full_pool": {
            "definition": "Every unique (description, class) candidate, after the same deduplication as top-k; no ranking or pruning",
            "vote": "precision * locality, with the same tie-breaks as top-k",
            "f1": float(full_f1),
            "predict_seconds": direct_benchmarks[FULL_POOL_CONFIG][1],
            "retained_mean": float(test_predictions.candidate_counts.mean()),
            "topk_parameters_frozen_on_validation": True,
        },
        "fca_tuning_seconds": fca_tuning_seconds, "tree_tuning_seconds": tree_tuning_seconds,
        "test_grid_wall_seconds": test_predictions.wall_seconds,
        "unique_candidates_mean": float(test_predictions.candidate_counts.mean()),
        "candidate_counts_min": int(test_predictions.candidate_counts.min()),
        "candidate_counts_max": int(test_predictions.candidate_counts.max()),
        "versions": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "matplotlib")},
        "python_version": platform.python_version(),
        "timing_note": "comparison.csv contains direct wall-clock predict timings, excluding explanations and metrics; test_grid.csv sums reusable stage timings per configuration.",
        "selection_note": "FCA parameters, tree depth, kNN, logistic regression and Random Forest parameters are selected using validation only, then refit on the full outer training set. Test grid is descriptive, not used for parameter selection.",
        "per_class_budget": "floor(k/2) for each class; remaining places from the shared ranking; total <= k",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_figures(test_grid, comparison, output_dir, full_pool_comparison)
    say(comparison[["model", "f1", "precision", "recall", "predict_seconds", "explanation_conditions_mean"]].to_string(index=False))
    say(f"Saved results: {output_dir}")
    return summary, comparison
