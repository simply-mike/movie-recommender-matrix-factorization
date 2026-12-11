import argparse
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics.pairwise import cosine_similarity
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

TOP_K = 10
EXPERIMENTS = [
    ("mf_f16_reg1e-4_adam_bias0", 16, 1e-4, "adam", False),
    ("mf_f32_reg1e-4_adam_bias1", 32, 1e-4, "adam", True),
    ("mf_f64_reg1e-4_adam_bias1", 64, 1e-4, "adam", True),
    ("mf_f32_reg1e-3_adam_bias1", 32, 1e-3, "adam", True),
    ("mf_f32_reg1e-4_sgd_bias1", 32, 1e-4, "sgd", True),
]


def split_by_user_timestamp(ratings_df: pd.DataFrame):
    ratings_df = ratings_df.sort_values(["user_id", "timestamp"]).copy()
    train_parts = []
    val_parts = []
    test_parts = []
    for _, user_part in ratings_df.groupby("user_id"):
        if len(user_part) < 5:
            continue
        train_parts.append(user_part.iloc[:-2])
        val_parts.append(user_part.iloc[-2:-1])
        test_parts.append(user_part.iloc[-1:])
    train_df = pd.concat(train_parts).reset_index(drop=True)
    val_df = pd.concat(val_parts).reset_index(drop=True)
    test_df = pd.concat(test_parts).reset_index(drop=True)
    return train_df, val_df, test_df


def rmse_from_predictions(frame: pd.DataFrame, score_fn) -> float:
    predictions = []
    targets = []
    for row in frame.itertuples(index=False):
        predictions.append(score_fn(row.user_idx, row.item_idx))
        targets.append(row.rating)
    predictions = np.array(predictions, dtype=np.float32)
    targets = np.array(targets, dtype=np.float32)
    return float(np.sqrt(np.mean((predictions - targets) ** 2)))


def top_k_unseen(scores: np.ndarray, seen: set[int], top_k: int) -> np.ndarray:
    eligible = np.ones(scores.size, dtype=bool)
    eligible[list(seen)] = False
    candidates = np.flatnonzero(eligible)
    ordering = np.argsort(-scores[candidates], kind="stable")
    return candidates[ordering[:top_k]]


def ranking_metrics(
    score_all_items_fn, positives_dict, seen_dict, n_items, top_k: int = 10
) -> dict:
    precisions = []
    recalls = []
    average_precisions = []
    ndcgs = []
    recommended_items = set()

    for user_idx, positives in positives_dict.items():
        if not positives:
            continue
        scores = score_all_items_fn(user_idx)
        top_items = top_k_unseen(scores, seen_dict.get(user_idx, set()), top_k)
        recommended_items.update(top_items.tolist())

        hits = [1 if item in positives else 0 for item in top_items]
        hit_count = sum(hits)
        precisions.append(hit_count / top_k)
        recalls.append(hit_count / len(positives))

        running_hits = 0
        ap = 0.0
        dcg = 0.0
        for rank, hit in enumerate(hits, start=1):
            if hit:
                running_hits += 1
                ap += running_hits / rank
                dcg += 1.0 / math.log2(rank + 1)
        ideal_hits = min(len(positives), top_k)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        average_precisions.append(ap / max(1, min(len(positives), top_k)))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        f"precision@{top_k}": float(np.mean(precisions)),
        f"recall@{top_k}": float(np.mean(recalls)),
        f"map@{top_k}": float(np.mean(average_precisions)),
        f"ndcg@{top_k}": float(np.mean(ndcgs)),
        "coverage": float(len(recommended_items) / n_items),
    }


def fit_most_popular(train_frame: pd.DataFrame, n_items: int) -> dict:
    item_stats = train_frame.groupby("item_idx")["rating"].agg(["mean", "count"])
    item_mean = np.full(n_items, train_frame["rating"].mean(), dtype=np.float32)
    popularity = np.zeros(n_items, dtype=np.float32)
    item_mean[item_stats.index.to_numpy()] = item_stats["mean"].to_numpy(dtype=np.float32)
    popularity[item_stats.index.to_numpy()] = item_stats["count"].to_numpy(dtype=np.float32)
    return {"item_mean": item_mean, "popularity": popularity}


def popular_predict(model: dict, user_idx: int, item_idx: int) -> float:
    return float(model["item_mean"][item_idx])


def popular_score_all_items(model: dict, user_idx: int) -> np.ndarray:
    return model["popularity"].copy()


def fit_user_cf(matrix: np.ndarray) -> dict:
    user_sim = cosine_similarity(matrix)
    np.fill_diagonal(user_sim, 0.0)
    return {"matrix": matrix, "user_sim": user_sim}


def user_cf_score_all_items(model: dict, user_idx: int) -> np.ndarray:
    sims = model["user_sim"][user_idx]
    numerator = sims @ model["matrix"]
    denominator = np.abs(sims) @ (model["matrix"] > 0)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def user_cf_predict(model: dict, user_idx: int, item_idx: int) -> float:
    return float(user_cf_score_all_items(model, user_idx)[item_idx])


def fit_item_cf(matrix: np.ndarray) -> dict:
    item_sim = cosine_similarity(matrix.T)
    np.fill_diagonal(item_sim, 0.0)
    return {"matrix": matrix, "item_sim": item_sim}


def item_cf_score_all_items(model: dict, user_idx: int) -> np.ndarray:
    user_ratings = model["matrix"][user_idx]
    numerator = user_ratings @ model["item_sim"]
    denominator = (user_ratings > 0).astype(np.float32) @ np.abs(model["item_sim"])
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def item_cf_predict(model: dict, user_idx: int, item_idx: int) -> float:
    return float(item_cf_score_all_items(model, user_idx)[item_idx])


class MatrixFactorization(nn.Module):
    def __init__(self, n_users: int, n_items: int, n_factors: int, use_bias: bool = True) -> None:
        super().__init__()
        self.user_factors = nn.Embedding(n_users, n_factors)
        self.item_factors = nn.Embedding(n_items, n_factors)
        self.use_bias = use_bias
        if use_bias:
            self.user_bias = nn.Embedding(n_users, 1)
            self.item_bias = nn.Embedding(n_items, 1)
            self.global_bias = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.user_factors.weight, std=0.05)
        nn.init.normal_(self.item_factors.weight, std=0.05)

    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        dot = (self.user_factors(user_idx) * self.item_factors(item_idx)).sum(dim=1)
        if self.use_bias:
            dot = (
                dot
                + self.user_bias(user_idx).squeeze(1)
                + self.item_bias(item_idx).squeeze(1)
                + self.global_bias
            )
        return dot

    def predict_all_items(self, user_idx: int) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            user_vector = self.user_factors.weight[user_idx]
            scores = self.item_factors.weight @ user_vector
            if self.use_bias:
                scores = (
                    scores
                    + self.item_bias.weight.squeeze(1)
                    + self.user_bias.weight[user_idx, 0]
                    + self.global_bias
                )
            return scores.detach().cpu().numpy()


def evaluate_mf_rmse(
    model: MatrixFactorization, frame: pd.DataFrame, device: torch.device
) -> float:
    model.eval()
    users = torch.tensor(frame["user_idx"].to_numpy(), dtype=torch.long, device=device)
    items = torch.tensor(frame["item_idx"].to_numpy(), dtype=torch.long, device=device)
    targets = frame["rating"].to_numpy(dtype=np.float32)
    with torch.no_grad():
        predictions = model(users, items).detach().cpu().numpy()
    return float(np.sqrt(np.mean((predictions - targets) ** 2)))


def evaluate_baselines(baselines, ratings, positives, seen, n_items):
    rows = []
    for name, baseline, predict_fn, score_fn in baselines:
        rows.append(
            {
                "model": name,
                "rmse": rmse_from_predictions(
                    ratings, lambda user, item: predict_fn(baseline, user, item)
                ),
                **ranking_metrics(
                    lambda user: score_fn(baseline, user), positives, seen, n_items, TOP_K
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(f"ndcg@{TOP_K}", ascending=False)


def fit_factorization(
    experiment, loader, train_matrix, validation, positives, seen, logs, device, epochs
):
    name, factors, penalty, optimizer_name, use_bias = experiment
    n_users, n_items = train_matrix.shape
    model = MatrixFactorization(n_users, n_items, factors, use_bias).to(device)
    optimizer = (torch.optim.Adam if optimizer_name == "adam" else torch.optim.SGD)(
        model.parameters(), lr=5e-3
    )
    best_state = None
    best_score = -1.0
    history = []

    with SummaryWriter(str(logs / name)) as writer:
        for epoch in range(1, epochs + 1):
            model.train()
            losses = []
            for users, items, targets in loader:
                users, items, targets = users.to(device), items.to(device), targets.to(device)
                predictions = model(users, items)
                mse = torch.mean((predictions - targets) ** 2)
                regularization = penalty * (
                    model.user_factors(users).pow(2).mean()
                    + model.item_factors(items).pow(2).mean()
                )
                loss = mse + regularization
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())

            validation_rmse = evaluate_mf_rmse(model, validation, device)
            ranking = ranking_metrics(model.predict_all_items, positives, seen, n_items, TOP_K)
            row = {
                "experiment": name,
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "val_rmse": validation_rmse,
                **ranking,
            }
            history.append(row)
            writer.add_scalar("loss/train", row["train_loss"], epoch)
            writer.add_scalar("rmse/val", row["val_rmse"], epoch)
            for metric, value in ranking.items():
                writer.add_scalar(metric.replace("@", "_at_"), value, epoch)
            if ranking[f"ndcg@{TOP_K}"] > best_score:
                best_score = ranking[f"ndcg@{TOP_K}"]
                best_state = {
                    key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                }
                best_row = row
        writer.add_hparams(
            {"factors": factors, "penalty": penalty, "optimizer": optimizer_name, "bias": use_bias},
            {
                "hparam/validation_rmse": best_row["val_rmse"],
                "hparam/validation_ndcg_at_10": best_score,
            },
        )

    model.load_state_dict(best_state)
    return model, history, best_row


def example_recommendations(model, test_positives, seen_at_test, items, ratings_path):
    user = min(test_positives)
    scores = model.predict_all_items(user)
    top_items = top_k_unseen(scores, seen_at_test[user], TOP_K)
    result = pd.DataFrame({"item_id": items[top_items], "score": scores[top_items]})
    metadata = ratings_path.with_name("u.item")
    if metadata.is_file():
        movies = pd.read_csv(
            metadata,
            sep="|",
            header=None,
            usecols=[0, 1],
            names=["item_id", "title"],
            encoding="latin-1",
        )
        result = result.merge(movies, on="item_id", how="left", sort=False)
    return result


def run(ratings_path: Path, output: Path, logs: Path, epochs: int, seed: int) -> None:
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ratings = pd.read_csv(
        ratings_path,
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
    )
    users = pd.Index(sorted(ratings["user_id"].unique()))
    items = pd.Index(sorted(ratings["item_id"].unique()))
    ratings["user_idx"] = users.get_indexer(ratings["user_id"])
    ratings["item_idx"] = items.get_indexer(ratings["item_id"])
    train, validation, held_out = split_by_user_timestamp(ratings)
    matrix = np.zeros((len(users), len(items)), dtype=np.float32)
    matrix[train["user_idx"], train["item_idx"]] = train["rating"]
    seen = train.groupby("user_idx")["item_idx"].agg(set).to_dict()
    seen_at_test = pd.concat([train, validation]).groupby("user_idx")["item_idx"].agg(set).to_dict()
    validation_positives = (
        validation[validation["rating"] >= 4].groupby("user_idx")["item_idx"].agg(set).to_dict()
    )
    test_positives = (
        held_out[held_out["rating"] >= 4].groupby("user_idx")["item_idx"].agg(set).to_dict()
    )

    baselines = [
        (
            "most_popular",
            fit_most_popular(train, len(items)),
            popular_predict,
            popular_score_all_items,
        ),
        ("user_cf", fit_user_cf(matrix), user_cf_predict, user_cf_score_all_items),
        ("item_cf", fit_item_cf(matrix), item_cf_predict, item_cf_score_all_items),
    ]
    baseline_validation = evaluate_baselines(
        baselines, validation, validation_positives, seen, len(items)
    )
    loader = DataLoader(
        TensorDataset(
            torch.tensor(train["user_idx"].to_numpy(), dtype=torch.long),
            torch.tensor(train["item_idx"].to_numpy(), dtype=torch.long),
            torch.tensor(train["rating"].to_numpy(), dtype=torch.float32),
        ),
        batch_size=2048,
        shuffle=True,
    )

    best_model, best_name, best_score = None, None, -1.0
    histories, selected = [], []
    for experiment in EXPERIMENTS:
        model, history, best = fit_factorization(
            experiment, loader, matrix, validation, validation_positives, seen, logs, device, epochs
        )
        histories.extend(history)
        selected.append(best)
        if best[f"ndcg@{TOP_K}"] > best_score:
            best_model, best_name, best_score = model, experiment[0], best[f"ndcg@{TOP_K}"]

    baseline_test = evaluate_baselines(
        baselines, held_out, test_positives, seen_at_test, len(items)
    )
    model_test = {
        "model": best_name,
        "rmse": evaluate_mf_rmse(best_model, held_out, device),
        **ranking_metrics(
            best_model.predict_all_items, test_positives, seen_at_test, len(items), TOP_K
        ),
    }
    test = pd.concat([baseline_test, pd.DataFrame([model_test])], ignore_index=True)
    test = test.sort_values(f"ndcg@{TOP_K}", ascending=False)

    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(histories).to_csv(output / "rating_training_history.csv", index=False)
    pd.DataFrame(selected).to_csv(output / "rating_model_selection.csv", index=False)
    baseline_validation.to_csv(output / "rating_baseline_validation.csv", index=False)
    test.to_csv(output / "rating_test_metrics.csv", index=False)
    example_recommendations(best_model, test_positives, seen_at_test, items, ratings_path).to_csv(
        output / "rating_recommendations.csv", index=False
    )
    print(test.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce the MovieLens rating and per-user ranking comparison."
    )
    parser.add_argument("--ratings", type=Path, default=Path("data/ml-100k/u.data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/movie-recommender"))
    parser.add_argument("--logs", type=Path, default=Path("runs/movie-recommender/ratings"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    if not args.ratings.is_file():
        parser.error(f"{args.ratings} is missing. See data/README.md.")
    run(args.ratings, args.output, args.logs, args.epochs, args.seed)


if __name__ == "__main__":
    main()
