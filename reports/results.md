# MovieLens 100K Results

The per-user temporal split leaves 98,114 ratings for training, 943 for
validation, and 943 for test. Ranking metrics treat ratings of at least four
stars as relevant. Validation excludes training items from recommendations.
Test excludes items from both training and validation. All models and
baselines use the same test queries and candidate sets.

## Reproduce

After installing the project and downloading MovieLens 100K, run this from
the repository root.

```bash
uv run --locked python -m src.rating_benchmark
```

The command writes metrics and a sample top-10 list to
`outputs/movie-recommender/` and TensorBoard logs to `runs/movie-recommender/ratings/`.

## Validation baselines

| Model | RMSE | Precision@10 | Recall@10 | MAP@10 | NDCG@10 | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Most Popular | 1.0641 | 0.0095 | 0.0953 | 0.0303 | 0.0450 | 0.0488 |
| User-CF | 1.0669 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0190 |
| Item-CF | 1.1108 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1629 |

## Matrix factorization selection

The run selects each configuration's best epoch and the final configuration by
validation NDCG@10. These results were regenerated with the Python CLI on CPU
using the default seed.

| Experiment | Epoch | RMSE | Precision@10 | Recall@10 | MAP@10 | NDCG@10 | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mf_f16_reg1e-4_adam_bias0` | 3 | 1.2299 | 0.0093 | 0.0933 | 0.0361 | **0.0492** | 0.0345 |
| `mf_f32_reg1e-4_adam_bias1` | 3 | 1.1934 | 0.0075 | 0.0751 | 0.0252 | 0.0366 | 0.0541 |
| `mf_f64_reg1e-4_adam_bias1` | 3 | 1.1256 | 0.0051 | 0.0507 | 0.0229 | 0.0293 | 0.0565 |
| `mf_f32_reg1e-3_adam_bias1` | 3 | 1.2187 | 0.0055 | 0.0548 | 0.0130 | 0.0228 | 0.0571 |
| `mf_f32_reg1e-4_sgd_bias1` | 1 | 2.8151 | 0.0004 | 0.0041 | 0.0024 | 0.0028 | 0.0089 |

## Test comparison

| Model | RMSE | Precision@10 | Recall@10 | MAP@10 | NDCG@10 | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Most Popular | 1.0979 | 0.0111 | 0.1111 | 0.0484 | **0.0629** | 0.0488 |
| Selected matrix factorization | 1.2373 | 0.0109 | 0.1091 | 0.0370 | 0.0535 | 0.0380 |
| User-CF | **1.0932** | 0.0002 | 0.0021 | 0.0005 | 0.0009 | 0.0166 |
| Item-CF | 1.1616 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1665 |

Most Popular led the test ranking. User-CF had the lowest test RMSE, with
almost no relevant hits in its top ten. The selected factorization model
recommended items from 3.80% of the catalog.
