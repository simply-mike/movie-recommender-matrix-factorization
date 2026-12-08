# Movie Recommender with Matrix Factorization

## Overview

Top-10 recommendation benchmark for MovieLens 100K. It compares time-decayed
popularity, EASE, and BPR matrix factorization on a shared temporal split.

## Quick start

Requires Python 3.12. Run these commands from the repository root in a fresh clone.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
curl -fL https://files.grouplens.org/datasets/movielens/ml-100k.zip -o data/ml-100k.zip
unzip data/ml-100k.zip -d data
python -m src.temporal_ranking --ratings data/ml-100k/u.data --seed 42
```

The benchmark selects model settings across three earlier validation windows,
refits on the first 85,000 ratings, and evaluates the last 15,000. For each
test user, it ranks movies from the training catalog after masking movies the
user already rated. The command prints metrics and paired confidence intervals
as JSON.

## Results

| Model | Test NDCG@10 | Test Recall@10 | Catalog coverage |
| --- | ---: | ---: | ---: |
| Most Popular (time-decayed) | 0.1601 | 0.1235 | 4.67% |
| EASE | **0.1998** | **0.1508** | 13.27% |
| BPR | 0.1865 | 0.1465 | **16.40%** |

EASE led the ranking on 76 test users. Its paired 95% interval versus
time-decayed popularity includes zero. See the [benchmark report](reports/temporal-ranking.md)
for the full comparison and evaluation protocol.

## Project structure

- [Temporal protocol](src/temporal_protocol.py) defines cutoffs, candidate sets, and ranking metrics.
- [Benchmark](src/temporal_ranking.py) trains and compares the models.
- [First iteration notebook](notebooks/matrix_factorization_recommender.ipynb) contains the original rating-prediction and ranking experiments.
