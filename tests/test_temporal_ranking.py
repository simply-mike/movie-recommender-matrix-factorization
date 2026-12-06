import unittest

import numpy as np
import pandas as pd

from src.temporal_protocol import prepare_window, ranking_metrics


class TemporalRankingTests(unittest.TestCase):
    def test_masked_items_cannot_inflate_coverage(self):
        seen = np.array([[True, True, False]])
        targets = np.array([[False, False, True]])
        result = ranking_metrics(np.array([9.0, 8.0, 0.0]), seen, targets)
        self.assertAlmostEqual(result["coverage"], 1 / 3)
        np.testing.assert_array_equal(result["ndcg"], [1.0])

    def test_future_interactions_do_not_expand_the_training_catalog(self):
        ratings = pd.DataFrame(
            [
                (1, 1, 4, 1),
                (2, 2, 4, 2),
                (1, 2, 5, 3),
                (1, 3, 5, 3),
                (3, 2, 5, 3),
                (1, 4, 5, 4),
            ],
            columns=["user", "item", "rating", "timestamp"],
        )
        window = prepare_window(ratings, start=3, end=4)
        stats = window.stats
        self.assertEqual(stats["training_ratings"], 2)
        self.assertEqual(stats["evaluation_ratings"], 3)
        self.assertEqual(stats["catalog_items"], 2)
        self.assertEqual(stats["excluded_positives"], 2)
        np.testing.assert_array_equal(window.targets, [[False, True]])
        np.testing.assert_array_equal(window.train_timestamps, [1, 2])
