# Data

This project uses MovieLens 100k.

Download the dataset from the repository root before running the temporal benchmark.

```bash
curl -fL https://files.grouplens.org/datasets/movielens/ml-100k.zip -o data/ml-100k.zip
unzip data/ml-100k.zip -d data
```

Expected local layout after download:

```text
data/
└── ml-100k/
    ├── u.data
    ├── u.item
    └── ...
```

The dataset itself should not be committed to git.

The [first iteration notebook](../notebooks/matrix_factorization_recommender.ipynb)
also downloads the dataset when its local copy is missing.
