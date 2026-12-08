import unittest
import numpy as np
import pandas as pd
from analytics import stats, anomalies


class TestStats(unittest.TestCase):
    def test_holm_properties(self):
        p = np.array([0.01, 0.04, 0.03, 0.5])
        adj = stats.holm(p)
        self.assertTrue((adj >= p).all())
        self.assertTrue((adj <= 1).all())
        self.assertAlmostEqual(adj[0], 0.04)

    def test_cohens_d_sign(self):
        self.assertGreater(stats.cohens_d([5, 6, 7, 8], [1, 2, 3, 4]), 0)

    def test_bootstrap_ci_contains_mean(self):
        x = np.random.default_rng(0).normal(10, 2, 500)
        lo, hi = stats.bootstrap_ci(x, n=500)
        self.assertTrue(lo < x.mean() < hi)

    def test_anomaly_detects_spike(self):
        idx = pd.date_range("2024-01-01", periods=120)
        s = pd.Series(100 + np.random.default_rng(0).normal(0, 2, 120), index=idx)
        s.iloc[60] = 1000
        out = anomalies.detect(s)
        self.assertTrue(out.loc[idx[60], "anomalia"])
        self.assertLessEqual(out["anomalia"].sum(), 3)
