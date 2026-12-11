# Source code

- [`temporal_protocol.py`](temporal_protocol.py) prepares time-based windows,
  builds candidate masks, and computes ranking metrics.
- [`temporal_ranking.py`](temporal_ranking.py) runs model selection and evaluates
  the selected rankers on the final holdout.
- [`rating_benchmark.py`](rating_benchmark.py) reproduces the first iteration’s
  rating prediction and ranking comparison.
