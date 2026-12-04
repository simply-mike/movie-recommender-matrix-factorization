# MovieLens 100K Results

The per-user temporal split leaves 98,114 ratings for training, 943 for
validation, and 943 for test. Ranking metrics treat ratings of at least four
stars as relevant. Validation excludes training items from recommendations.
Test excludes items from both training and validation. All models and
baselines use the same test queries and candidate sets.

## Validation baselines

| Model | RMSE | Precision@10 | Recall@10 | MAP@10 | NDCG@10 | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Most Popular | 1.0641 | 0.0095 | 0.0953 | 0.0303 | 0.0450 | 0.0488 |
| User-CF | 1.0669 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0190 |
| Item-CF | 1.1108 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1629 |

## Matrix factorization selection

Select each configuration's best epoch and the final configuration by
validation NDCG@10. These are the saved validation results.

| Experiment | Epoch | RMSE | Precision@10 | Recall@10 | MAP@10 | NDCG@10 | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mf_f16_reg1e-4_adam_bias0` | 3 | 1.2265 | 0.0099 | 0.0994 | 0.0377 | **0.0522** | 0.0416 |
| `mf_f64_reg1e-4_adam_bias1` | 2 | 1.3886 | 0.0069 | 0.0690 | 0.0216 | 0.0323 | 0.0571 |
| `mf_f32_reg1e-3_adam_bias1` | 3 | 1.1981 | 0.0047 | 0.0467 | 0.0191 | 0.0255 | 0.0547 |
| `mf_f32_reg1e-4_adam_bias1` | 2 | 1.6090 | 0.0049 | 0.0487 | 0.0163 | 0.0238 | 0.0458 |
| `mf_f32_reg1e-4_sgd_bias1` | 1 | 2.6629 | 0.0002 | 0.0020 | 0.0003 | 0.0006 | 0.0101 |

## Test comparison

| Model | RMSE | Precision@10 | Recall@10 | MAP@10 | NDCG@10 | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Most Popular | 1.0979 | 0.0111 | 0.1111 | 0.0484 | **0.0629** | 0.0488 |
| Selected matrix factorization | 1.2376 | 0.0109 | 0.1091 | 0.0359 | 0.0529 | 0.0422 |
| User-CF | **1.0932** | 0.0002 | 0.0021 | 0.0005 | 0.0009 | 0.0166 |
| Item-CF | 1.1616 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1665 |

Most Popular led the test ranking. User-CF had the lowest test RMSE, with
almost no relevant hits in its top ten. The selected factorization model
recommended items from 4.22% of the catalog.
