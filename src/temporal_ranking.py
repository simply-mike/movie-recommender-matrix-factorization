"""Compare top-k rankers on a globally time-ordered MovieLens 100K split."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn


from src.temporal_protocol import (
    TEST_START,
    VALIDATION_WINDOWS,
    benchmark_cutoffs,
    prepare_window,
    ranking_metrics,
)


VARIANTS = {
    "most_popular": "most_popular",
    "recent_popular": "recent_popular",
    "ease_30": "ease",
    "ease_100": "ease",
    "ease_300": "ease",
    "bpr_16": "bpr",
    "bpr_32": "bpr",
}


def bpr_scores(positives: np.ndarray, seen: np.ndarray, factors: int, seed: int) -> np.ndarray:
    """Train dot-product embeddings on positive/unobserved pairs."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    unseen = [np.flatnonzero(~row) for row in seen]
    users, items = np.where(positives & (~seen.all(axis=1))[:, None])
    user_embedding = nn.Embedding(seen.shape[0], factors)
    item_embedding = nn.Embedding(seen.shape[1], factors)
    nn.init.normal_(user_embedding.weight, std=0.05)
    nn.init.normal_(item_embedding.weight, std=0.05)
    optimizer = torch.optim.AdamW(
        [*user_embedding.parameters(), *item_embedding.parameters()], lr=0.01, weight_decay=0.01
    )
    for _ in range(25):
        order = rng.permutation(len(users))
        for start in range(0, len(order), 2048):
            batch = order[start : start + 2048]
            user_ids = users[batch]
            neg_ids = np.array([rng.choice(unseen[user]) for user in user_ids])
            user_vec = user_embedding(torch.from_numpy(user_ids))
            pos_vec = item_embedding(torch.from_numpy(items[batch]))
            neg_vec = item_embedding(torch.from_numpy(neg_ids))
            loss = -F.logsigmoid((user_vec * (pos_vec - neg_vec)).sum(dim=1)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        return (user_embedding.weight @ item_embedding.weight.T).numpy()


def evaluate_window(
    ratings: pd.DataFrame, start: int, end: int | None, variants: tuple[str, ...], seed: int
) -> tuple[dict, dict]:
    window = prepare_window(ratings, start, end)
    n_items = window.seen.shape[1]
    results = {}
    feedback = window.positives.astype(np.float64)
    gram = feedback.T @ feedback
    for variant in variants:
        family = VARIANTS[variant]
        if family == "most_popular":
            scores = np.bincount(window.train_items, minlength=n_items)
        elif family == "recent_popular":
            weights = np.exp2(-(start - window.train_timestamps) / (60 * 86400))
            scores = np.bincount(window.train_items, weights=weights, minlength=n_items)
        elif family == "ease":
            penalty = int(variant.split("_")[1])
            precision = np.linalg.inv(gram + penalty * np.eye(n_items))
            weights = -precision / np.diag(precision)
            np.fill_diagonal(weights, 0)
            scores = feedback[window.queries] @ weights
        else:
            scores = bpr_scores(window.positives, window.seen, int(variant.split("_")[1]), seed)[window.queries]
        results[variant] = ranking_metrics(scores, window.seen[window.queries], window.targets)
    return window.stats, results


def run_benchmark(ratings: pd.DataFrame, seed: int) -> dict:
    cutoffs = benchmark_cutoffs(ratings)
    validation = {variant: [] for variant in VARIANTS}
    windows = []
    for start, end in VALIDATION_WINDOWS:
        stats, results = evaluate_window(ratings, cutoffs[start], cutoffs[end], tuple(VARIANTS), seed)
        windows.append(stats)
        for variant, metrics in results.items():
            validation[variant].extend(metrics["ndcg"])
    validation_ndcg = {variant: float(np.mean(values)) for variant, values in validation.items()}
    selected = {
        family: max(
            (variant for variant, group in VARIANTS.items() if group == family),
            key=validation_ndcg.__getitem__,
        )
        for family in dict.fromkeys(VARIANTS.values())
    }
    baseline = max(
        (selected["most_popular"], selected["recent_popular"]), key=validation_ndcg.__getitem__
    )
    test_stats, test = evaluate_window(ratings, cutoffs[TEST_START], None, tuple(selected.values()), seed)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, test_stats["warm_users"], size=(5000, test_stats["warm_users"]))
    test_summary = {}
    for variant, scores in test.items():
        difference = scores["ndcg"] - test[baseline]["ndcg"]
        interval = np.quantile(difference[indices].mean(axis=1), [0.025, 0.975])
        test_summary[variant] = {
            "ndcg_at_10": float(scores["ndcg"].mean()),
            "recall_at_10": float(scores["recall"].mean()),
            "coverage_at_10": scores["coverage"],
            "ndcg_delta_vs_baseline": float(difference.mean()),
            "paired_bootstrap_95pct": interval.tolist(),
        }
    return {
        "seed": seed,
        "validation_windows": windows,
        "validation_ndcg_at_10": validation_ndcg,
        "selected_variants": selected,
        "comparison_baseline": baseline,
        "test_window": test_stats,
        "test": test_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", type=Path, default=Path("data/ml-100k/u.data"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.ratings.is_file():
        parser.error(f"{args.ratings} is missing. See data/README.md for MovieLens 100K.")
    torch.set_num_threads(1)
    ratings = pd.read_csv(args.ratings, sep="\t", names=["user", "item", "rating", "timestamp"])
    print(json.dumps(run_benchmark(ratings, args.seed), indent=2))


if __name__ == "__main__":
    main()
