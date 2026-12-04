# Movie Recommender with Matrix Factorization

## Overview

Notebook-based recommender for MovieLens 100K. It compares popularity and
user- and item-based collaborative filtering with a PyTorch matrix
factorization model. Evaluation covers rating RMSE and top-10 ranking quality.

## Quick start

Requires Python 3.12. Run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook notebooks/matrix_factorization_recommender.ipynb
```

Use the Python kernel from `.venv`. The notebook uses paths relative to the
repository root. If `%pwd` shows the `notebooks/` directory, run `%cd ..`
in a new first cell, then run the notebook in order. The notebook downloads
MovieLens 100K into `data/ml-100k/` on the first run.

## Usage

Run the notebook through the recommendations section to see a ranked movie list
for an example user. A saved run ranked *Titanic (1997)*, *Star Wars (1977)*,
and *The Full Monty (1997)* in its top three.

To inspect the training logs, run this from the repository root in the active
environment.

```bash
tensorboard --logdir runs/task8
```

## Results

Each user's last two interactions are held out in chronological order:
second-to-last for validation and last for test. This gives 98,114 training
ratings, 943 validation ratings, and 943 test ratings. The ranking metrics use
held-out ratings of at least four stars as relevant items. Test rankings
exclude items the user rated in either training or validation.

The model scores a user/movie pair with the dot product of their embeddings,
with optional user and item biases. The best validation ranking came from
16 latent factors with Adam, L2 regularization of `1e-4`, and no biases. It
achieved **0.1091 Recall@10**, **0.0529 NDCG@10**, and **1.2376 RMSE** on the
test split. Its test catalog coverage was **4.22%**. Most Popular had the
highest test NDCG@10 (**0.0629**) on the same candidate sets. See the
[full baseline and model comparison](reports/results.md).

## Project structure

| Path | Purpose |
| --- | --- |
| [`notebooks/matrix_factorization_recommender.ipynb`](notebooks/matrix_factorization_recommender.ipynb) | Data preparation, baselines, training, and recommendations |
| [`data/README.md`](data/README.md) | Dataset download and expected files |
| [`reports/results.md`](reports/results.md) | Rating and ranking metrics |
