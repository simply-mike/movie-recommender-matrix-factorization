# Movie Recommender with Matrix Factorization

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![uv locked](https://img.shields.io/badge/uv-locked-6E56CF?style=flat-square&logo=uv&logoColor=white)
![Ruff 0.17.7](https://img.shields.io/badge/Ruff-0.17.7-316DCA?style=flat-square&logo=ruff&logoColor=white)
![PyTorch 2.15.0](https://img.shields.io/badge/PyTorch-2.15.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![scikit-learn 1.10.0](https://img.shields.io/badge/scikit--learn-1.10.0-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

## Overview

Top-10 recommendation benchmark for MovieLens 100K. It compares time-decayed
popularity, EASE, and BPR matrix factorization on a shared temporal split.

## Use cases

Use the benchmark to choose a candidate model for a personalized movie row
for returning users. Compare whether it surfaces future favorites higher in
the list and how much of the catalog it recommends across users. The test
measures recommendations for users and movies with prior rating history.

## Quick start

Requires Python 3.12 and uv. Run these commands from the repository root in a fresh clone.

```bash
uv sync --locked
curl -fL https://files.grouplens.org/datasets/movielens/ml-100k.zip -o data/ml-100k.zip
unzip data/ml-100k.zip -d data
uv run --locked python -m src.temporal_ranking --ratings data/ml-100k/u.data --seed 42
```

The command prints ranking metrics and paired confidence intervals as JSON.

## How it works

1. The [temporal protocol](src/temporal_protocol.py) sorts ratings by timestamp,
   treats ratings of at least four stars as positive feedback, and uses three
   earlier validation windows to tune model settings. The final test uses
   the last 15,000 ratings after fitting on the first 85,000.
2. The [benchmark](src/temporal_ranking.py) scores candidates three ways.
   The popularity baseline counts ratings with a 60-day half-life, giving
   more weight to recent activity.
   EASE learns linear item-to-item weights from co-occurring positive
   ratings. BPR learns user and movie embeddings by ranking positive
   movies above sampled unrated movies.
3. Each model ranks the same training catalog for each eligible test user
   after masking every movie the user already rated. NDCG@10 rewards putting
   relevant movies near the top, Recall@10 measures how many held-out favorites
   appear in the list, and catalog coverage counts the share of unique movies
   recommended across users.

## Results

| Model | Test NDCG@10 | Test Recall@10 | Catalog coverage |
| --- | ---: | ---: | ---: |
| Most Popular (time-decayed) | 0.1601 | 0.1235 | 4.67% |
| EASE | **0.1998** | **0.1508** | 13.27% |
| BPR | 0.1865 | 0.1465 | **16.40%** |

EASE led the ranking on 76 test users. Its paired 95% interval versus
time-decayed popularity includes zero. See the [benchmark report](reports/temporal-ranking.md)
for the full comparison and evaluation protocol.

## Checks

```bash
uv run --locked ruff check
uv run --locked python -m unittest discover -s tests -v
```

## Project structure

- [Temporal protocol](src/temporal_protocol.py) defines cutoffs, candidate sets, and ranking metrics.
- [Benchmark](src/temporal_ranking.py) trains and compares the models.
- [First iteration report](notebooks/matrix_factorization_recommender.ipynb) presents the rating-prediction and per-user ranking results. See the [reproduction command](reports/results.md#reproduce) for this benchmark.
