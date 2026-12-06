"""Build and score ranking queries with a shared temporal cutoff."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


K = 10
VALIDATION_WINDOWS = ((0.45, 0.55), (0.60, 0.70), (0.75, 0.85))
TEST_START = 0.85


@dataclass(frozen=True)
class RankingWindow:
    train_items: np.ndarray
    train_timestamps: np.ndarray
    seen: np.ndarray
    positives: np.ndarray
    queries: np.ndarray
    targets: np.ndarray
    stats: dict


def benchmark_cutoffs(ratings: pd.DataFrame) -> dict[float, int]:
    timestamps = np.sort(ratings["timestamp"].to_numpy())
    return {
        fraction: int(timestamps[int(len(timestamps) * fraction)])
        for window in VALIDATION_WINDOWS for fraction in window
    }


def ranking_metrics(scores: np.ndarray, seen: np.ndarray, targets: np.ndarray) -> dict:
    """Return user-level NDCG/recall and coverage on a shared warm catalog."""
    scores = np.broadcast_to(scores, seen.shape)
    ranking = np.argsort(-np.where(seen, -np.inf, scores), axis=1, kind="stable")[:, :K]
    eligible = ~np.take_along_axis(seen, ranking, axis=1)
    hits = np.take_along_axis(targets, ranking, axis=1) & eligible
    discount = 1 / np.log2(np.arange(2, ranking.shape[1] + 2))
    relevant = targets.sum(axis=1)
    ideal = np.cumsum(discount)[np.minimum(relevant, ranking.shape[1]) - 1]
    return {
        "ndcg": (hits @ discount) / ideal,
        "recall": hits.sum(axis=1) / relevant,
        "coverage": float(np.unique(ranking[eligible]).size / scores.shape[1]),
    }


def prepare_window(ratings: pd.DataFrame, start: int, end: int | None) -> RankingWindow:
    """Use only the training catalog and histories available before the cutoff."""
    train = ratings[ratings["timestamp"] < start]
    future = ratings[ratings["timestamp"] >= start]
    if end is not None:
        future = future[future["timestamp"] < end]
    users = pd.Index(sorted(train["user"].unique()))
    items = pd.Index(sorted(train["item"].unique()))
    train_users = users.get_indexer(train["user"])
    train_items = items.get_indexer(train["item"])
    seen = np.zeros((len(users), len(items)), dtype=bool)
    seen[train_users, train_items] = True
    positives = np.zeros_like(seen)
    positive = train["rating"].to_numpy() >= 4
    positives[train_users[positive], train_items[positive]] = True

    positive_future = future[future["rating"] >= 4]
    future_users = users.get_indexer(positive_future["user"])
    future_items = items.get_indexer(positive_future["item"])
    warm = (future_users >= 0) & (future_items >= 0)
    future_users, future_items = future_users[warm], future_items[warm]
    targets = np.zeros_like(seen)
    targets[future_users, future_items] = ~seen[future_users, future_items]
    queries = targets.any(axis=1)
    if not queries.any():
        raise ValueError(f"No warm-start ranking queries at cutoff {start}.")
    stats = {
        "start": pd.to_datetime(start, unit="s", utc=True).isoformat(),
        "end_exclusive": pd.to_datetime(end, unit="s", utc=True).isoformat() if end is not None else None,
        "training_ratings": len(train),
        "evaluation_ratings": len(future),
        "warm_users": int(queries.sum()),
        "catalog_items": len(items),
        "excluded_positives": int(len(positive_future) - targets.sum()),
    }
    return RankingWindow(
        train_items=train_items,
        train_timestamps=train["timestamp"].to_numpy(),
        seen=seen,
        positives=positives,
        queries=queries,
        targets=targets[queries],
        stats=stats,
    )
