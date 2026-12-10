"""Exact top-k Lazy FCA for categorical, set-valued object descriptions.

A query/source intersection is encoded by the positions where their categorical
values agree. Training extents use Python integer bitsets; this accelerates
coverage counting without sampling sources or approximating support.
"""

from dataclasses import dataclass
from functools import cache
import hashlib
from time import perf_counter

import numpy as np
import pandas as pd


RANKINGS = ("precision", "support", "lift", "locality", "hybrid", "random")
SELECTIONS = ("shared", "per_class")


@dataclass(frozen=True)
class FCAConfig:
    ranking: str = "hybrid"
    selection: str = "shared"
    k: int | None = 5

    def __post_init__(self):
        if self.ranking not in RANKINGS:
            raise ValueError(f"Unknown ranking: {self.ranking}")
        if self.selection not in SELECTIONS:
            raise ValueError(f"Unknown selection: {self.selection}")
        if self.k is None:
            if self.selection != "shared":
                raise ValueError("The full pool has no class quotas; use selection='shared'")
        elif not isinstance(self.k, int) or isinstance(self.k, bool) or self.k < 1:
            raise ValueError("k must be a positive integer, or None for the full pool")


FULL_POOL_CONFIG = FCAConfig(k=None)


@dataclass
class CandidatePool:
    masks: np.ndarray
    classes: np.ndarray
    source_positions: np.ndarray
    tp: np.ndarray
    fp: np.ndarray
    sizes: np.ndarray
    precision: np.ndarray
    support: np.ndarray
    locality: np.ndarray
    lift: np.ndarray
    query_codes: np.ndarray
    generated_count: int

    def __len__(self):
        return len(self.masks)


@dataclass
class GridPrediction:
    predictions: dict
    diagnostics: pd.DataFrame
    candidate_counts: np.ndarray
    wall_seconds: float


class TopKLazyFCA:
    """Binary Lazy FCA with a total retained-candidate budget k.

Ranking ties: precision, support, locality and class prior, descending; then
description mask and class, ascending. Voting always uses precision * locality,
so changing the ranking does not change the vote definition. Equal votes are
resolved by precision * support, then the training majority (class 0 if tied).

``per_class`` reserves floor(k/2) places for each class and fills the remaining
places from the shared ranking. Its total budget is k, rather than 2*k.
``k=None`` retains every unique (description, class) candidate, without ranking
or pruning. Duplicate source objects do not receive additional voting weight.
"""

    def __init__(self, ranking="hybrid", selection="shared", k=5, random_state=42):
        self.config = FCAConfig(ranking, selection, k)
        self.random_state = random_state

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame) or not X.columns.is_unique:
            raise ValueError("X must be a DataFrame with unique column names")
        if not 1 <= X.shape[1] <= 63:
            raise ValueError("The bitmask implementation supports 1 to 63 features")
        labels = np.asarray(y)
        if labels.ndim != 1 or len(labels) != len(X):
            raise ValueError("X and y must contain the same number of rows")
        if not np.array_equal(np.unique(labels), [0, 1]):
            raise ValueError("Training labels must contain both classes 0 and 1")

        self.feature_names_in_ = list(X.columns)
        self.n_features_in_ = X.shape[1]
        self.training_index_ = list(X.index)
        self.labels_ = labels.astype(np.int8)
        self.class_counts_ = np.bincount(self.labels_, minlength=2)
        self.class_priors_ = self.class_counts_ / len(labels)
        self.majority_class_ = int(np.argmax(self.class_counts_))
        self.vocabularies_ = [
            {value: i for i, value in enumerate(X[column].fillna("unknown").unique())}
            for column in self.feature_names_in_
        ]
        self.train_codes_ = self._encode(X)
        self.feature_weights_ = np.left_shift(
            np.uint64(1), np.arange(self.n_features_in_, dtype=np.uint64)
        )
        self.all_rows_ = (1 << len(X)) - 1
        self.positive_rows_ = self._bitset(self.labels_ == 1)
        self.feature_extents_ = [
            {
                code: self._bitset(self.train_codes_[:, column] == code)
                for code in vocabulary.values()
            }
            for column, vocabulary in enumerate(self.vocabularies_)
        ]
        return self

    @staticmethod
    def _bitset(values):
        return int.from_bytes(np.packbits(values, bitorder="little").tobytes(), "little")

    def _encode(self, X):
        if not hasattr(self, "vocabularies_"):
            raise RuntimeError("Call fit before generating candidates or predicting")
        if (
            not isinstance(X, pd.DataFrame)
            or not X.columns.is_unique
            or set(X.columns) != set(self.feature_names_in_)
        ):
            raise ValueError("Query columns must match the training columns")
        return np.column_stack([
            X[column].fillna("unknown").map(vocabulary).fillna(-1).to_numpy(dtype=np.int32)
            for column, vocabulary in zip(self.feature_names_in_, self.vocabularies_)
        ])

    def _candidate_pool_encoded(self, query_codes):
        matches = self.train_codes_ == query_codes
        row_masks = matches @ self.feature_weights_
        # A description with two source classes gives two different candidates.
        keys = (row_masks << np.uint64(1)) | self.labels_.astype(np.uint64)
        keys, sources = np.unique(keys, return_index=True)
        masks = keys >> np.uint64(1)
        classes = (keys & np.uint64(1)).astype(np.int8)
        unique_masks, inverse = np.unique(masks, return_inverse=True)
        feature_extents = [
            extent.get(int(code), 0)
            for extent, code in zip(self.feature_extents_, query_codes)
        ]

        @cache
        def extent(mask):
            if mask == 0:
                return self.all_rows_
            bit = mask & -mask
            return extent(mask ^ bit) & feature_extents[bit.bit_length() - 1]

        total = np.empty(len(unique_masks), dtype=np.int32)
        positives = np.empty(len(unique_masks), dtype=np.int32)
        for i, mask in enumerate(unique_masks):
            covered = extent(int(mask))
            total[i] = covered.bit_count()
            positives[i] = (covered & self.positive_rows_).bit_count()
        extent.cache_clear()

        covered = total[inverse]
        positives = positives[inverse]
        tp = np.where(classes == 1, positives, covered - positives)
        fp = covered - tp
        sizes = np.fromiter((int(mask).bit_count() for mask in masks), dtype=np.int16)
        precision = tp / covered
        support = tp / self.class_counts_[classes]
        locality = sizes / self.n_features_in_
        return CandidatePool(
            masks, classes, sources, tp, fp, sizes, precision, support, locality,
            precision / self.class_priors_[classes], query_codes, len(self.labels_),
        )

    def candidate_pool(self, query):
        return self._candidate_pool_encoded(self._encode(query.to_frame().T)[0])

    def _scores(self, pool, ranking):
        if ranking == "random":
            digest = hashlib.blake2b(pool.query_codes.tobytes(), digest_size=8).digest()
            seed = (int.from_bytes(digest, "little") + self.random_state) % (1 << 64)
            return np.random.default_rng(seed).random(len(pool))
        if ranking == "hybrid":
            return pool.precision * pool.locality
        return getattr(pool, ranking)

    def _rank(self, pool, ranking):
        scores = self._scores(pool, ranking)
        order = np.lexsort((
            pool.classes, pool.masks, -self.class_priors_[pool.classes],
            -pool.locality, -pool.support, -pool.precision, -scores,
        ))
        return order, scores

    @staticmethod
    def _select(pool, order, config):
        if config.k is None:
            return np.arange(len(pool))
        budget = min(config.k, len(pool))
        if config.selection == "shared":
            return order[:budget]
        chosen = np.zeros(len(pool), dtype=bool)
        for label in (0, 1):
            chosen[order[pool.classes[order] == label][:budget // 2]] = True
        available = order[~chosen[order]]
        chosen[available[:budget - int(chosen.sum())]] = True
        return order[chosen[order]]

    def _vote(self, pool, selected):
        classes = pool.classes[selected]
        weights = pool.precision[selected] * pool.locality[selected]
        votes = np.bincount(classes, weights=weights, minlength=2)
        tied = abs(votes[0] - votes[1]) <= 1e-12
        if not tied:
            return int(np.argmax(votes)), False, votes
        if weights.sum() == 0:
            return self.majority_class_, True, votes
        secondary = np.bincount(
            classes,
            weights=pool.precision[selected] * pool.support[selected],
            minlength=2,
        )
        if abs(secondary[0] - secondary[1]) > 1e-12:
            return int(np.argmax(secondary)), True, votes
        return self.majority_class_, True, votes

    def predict_grid(self, X, configs, progress=None):
        """Reuse exact pool statistics across configurations.

The diagnostic prediction time is the sum of pool generation, ranking, and
selection/voting stages for one configuration; a separate wall-clock benchmark
can be obtained by timing predict().
"""
        wall_start = perf_counter()
        configs = list(dict.fromkeys(configs))
        if not configs or len(X) == 0:
            raise ValueError("Provide at least one configuration and one query")
        rankings = list(dict.fromkeys(
            config.ranking for config in configs if config.k is not None
        ))
        started = perf_counter()
        encoded = self._encode(X)
        pool_seconds = perf_counter() - started
        ranking_seconds = dict.fromkeys(rankings, 0.0)
        selection_seconds = dict.fromkeys(configs, 0.0)
        predictions = {config: np.empty(len(X), dtype=np.int8) for config in configs}
        retained = dict.fromkeys(configs, 0)
        description_tokens = dict.fromkeys(configs, 0)
        retained_fractions = dict.fromkeys(configs, 0.0)
        ties = dict.fromkeys(configs, 0)
        candidate_counts = np.empty(len(X), dtype=np.int32)

        for row, query_codes in enumerate(encoded):
            started = perf_counter()
            pool = self._candidate_pool_encoded(query_codes)
            pool_seconds += perf_counter() - started
            candidate_counts[row] = len(pool)
            orders = {}
            for ranking in rankings:
                started = perf_counter()
                orders[ranking], _ = self._rank(pool, ranking)
                ranking_seconds[ranking] += perf_counter() - started
            for config in configs:
                started = perf_counter()
                selected = self._select(pool, orders.get(config.ranking), config)
                predicted, tied, _ = self._vote(pool, selected)
                selection_seconds[config] += perf_counter() - started
                predictions[config][row] = predicted
                retained[config] += len(selected)
                retained_fractions[config] += len(selected) / len(pool)
                description_tokens[config] += int(pool.sizes[selected].sum())
                ties[config] += tied
            if progress is not None and (row == 0 or (row + 1) % 100 == 0 or row + 1 == len(X)):
                progress(row + 1, len(X), perf_counter() - wall_start)

        diagnostics = []
        for config in configs:
            ranking_time = ranking_seconds[config.ranking] if config.k is not None else 0.0
            selection_time = selection_seconds[config]
            diagnostics.append({
                "mode": "full_pool" if config.k is None else "topk",
                "ranking": config.ranking, "selection": config.selection, "k": config.k,
                "generated_mean": len(self.labels_),
                "unique_candidates_mean": float(candidate_counts.mean()),
                "retained_mean": retained[config] / len(X),
                "retained_fraction_mean": retained_fractions[config] / len(X),
                "description_tokens_mean": description_tokens[config] / len(X),
                "candidate_length_mean": description_tokens[config] / retained[config],
                "vote_tie_rate": ties[config] / len(X),
                "candidate_seconds": pool_seconds,
                "ranking_seconds": ranking_time,
                "selection_vote_seconds": selection_time,
                "predict_seconds_estimate": pool_seconds + ranking_time + selection_time,
            })
        return GridPrediction(
            predictions, pd.DataFrame(diagnostics), candidate_counts,
            perf_counter() - wall_start,
        )

    def predict(self, X):
        result = self.predict_grid(X, [self.config])
        return result.predictions[self.config]

    def explain(self, query, config=None, examples=3):
        query = query.fillna("unknown")
        config = config or self.config
        pool = self.candidate_pool(query)
        if config.k is None:
            order, scores = None, pool.precision * pool.locality
        else:
            order, scores = self._rank(pool, config.ranking)
        selected = self._select(pool, order, config)
        prediction, tied, votes = self._vote(pool, selected)
        candidates = []
        for candidate in selected:
            mask = int(pool.masks[candidate])
            columns = [i for i in range(self.n_features_in_) if mask & (1 << i)]
            covered = np.all(
                self.train_codes_[:, columns] == pool.query_codes[columns], axis=1
            )
            label = int(pool.classes[candidate])
            supporters = np.flatnonzero(covered & (self.labels_ == label))[:examples]
            opposers = np.flatnonzero(covered & (self.labels_ != label))[:examples]
            tp, fp = int(pool.tp[candidate]), int(pool.fp[candidate])
            candidates.append({
                "class": label,
                "description": {
                    str(self.feature_names_in_[i]): str(query[self.feature_names_in_[i]])
                    for i in columns
                },
                "source_index": str(self.training_index_[pool.source_positions[candidate]]),
                "tp": tp, "fp": fp,
                "fn": int(self.class_counts_[label]) - tp,
                "tn": len(self.labels_) - int(self.class_counts_[label]) - fp,
                "precision": float(pool.precision[candidate]),
                "support": float(pool.support[candidate]),
                "locality": float(pool.locality[candidate]),
                "score": float(scores[candidate]),
                "vote_weight": float(pool.precision[candidate] * pool.locality[candidate]),
                "supporter_indices": [str(self.training_index_[i]) for i in supporters],
                "opposer_indices": [str(self.training_index_[i]) for i in opposers],
            })
        return {
            "mode": "full_pool" if config.k is None else "topk",
            "prediction": prediction,
            "ranking": config.ranking, "selection": config.selection, "k": config.k,
            "generated_count": len(self.labels_), "unique_count": len(pool),
            "retained_count": len(selected), "vote_tied": bool(tied),
            "votes": {str(label): float(votes[label]) for label in (0, 1)},
            "candidates": candidates,
        }
