# Temporal top-10 ranking

The benchmark evaluates recommendations at a shared point in time and trains
BPR directly on pairs of positive and unobserved items. The
[first iteration notebook](../notebooks/matrix_factorization_recommender.ipynb)
measures rating prediction and ranking on a per-user leave-two-out split.

## Protocol

- Validation uses three non-overlapping future windows at the 45–55%, 60–70%,
  and 75–85% timestamp percentiles. Each model sees only interactions before its
  window. EASE regularization and BPR embedding size are selected by mean
  validation NDCG@10 across user-window queries.
- The final test starts on 1998-03-27 at 22:07 UTC. Models are refit on the first
  85,000 ratings and evaluated on the last 15,000.
- Each query ranks the training catalog after masking movies the user rated
  before the cutoff. Held-out ratings of at least four stars are relevant.
  The test has 76 warm-start queries and 1,628 candidate catalog items before
  the per-user masks. The protocol excludes 7,205 positive test events outside
  the warm-start candidate sets.
- The comparison baseline is time-decayed popularity, selected on validation.
  The 95% interval bootstraps paired differences across test users with the
  selected models fixed.

## Reproduce

From the repository root with the project environment active:

```bash
python -m src.temporal_ranking --ratings data/ml-100k/u.data --seed 42
```

## Results

| Model | Validation NDCG@10 | Test NDCG@10 | Test Recall@10 | Test coverage | Δ NDCG@10 vs recent popularity (95% interval) |
| --- | ---: | ---: | ---: | ---: | --- |
| Most Popular | 0.1036 | 0.1345 | 0.0764 | 4.91% | -0.0255 [-0.0520, -0.0030] |
| Recent Popularity | 0.1107 | 0.1601 | 0.1235 | 4.67% | — |
| EASE, λ=300 | 0.1410 | **0.1998** | **0.1508** | 13.27% | +0.0398 [-0.0104, +0.0892] |
| BPR, 16 factors | 0.1325 | 0.1865 | 0.1465 | **16.40%** | +0.0265 [-0.0205, +0.0718] |

EASE led the test ranking and BPR reached the widest catalog coverage. Both
point estimates improved on recent popularity. Both paired intervals include
zero, so the 76-query test leaves the size and direction of the advantage
uncertain. These results concern users and movies with training history.
