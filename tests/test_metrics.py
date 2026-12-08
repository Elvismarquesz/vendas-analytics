import unittest
import numpy as np
from analytics import metrics
from helpers import make_df


class TestMetrics(unittest.TestCase):
    def setUp(self):
        self.df = make_df()

    def test_kpis_consistent(self):
        k = metrics.kpis(self.df)
        self.assertAlmostEqual(k["margem"], k["lucro"] / k["receita"])
        self.assertAlmostEqual(k["ticket_medio"] * k["pedidos"], k["receita"])

    def test_by_dim_shares_sum_to_one(self):
        self.assertAlmostEqual(metrics.by_dim(self.df, "categoria")["share"].sum(), 1.0)

    def test_abc_is_monotonic_and_complete(self):
        ab = metrics.abc(self.df, "produto")
        self.assertAlmostEqual(ab["cum_share"].iloc[-1], 1.0)
        self.assertEqual(ab["classe"].iloc[0], "A")
        self.assertTrue(ab["cum_share"].is_monotonic_increasing)

    def test_gini_bounds(self):
        self.assertAlmostEqual(metrics.gini([5, 5, 5, 5]), 0.0)
        self.assertGreater(metrics.gini([0, 0, 0, 100]), 0.7)

    def test_monthly_total_matches(self):
        self.assertAlmostEqual(metrics.monthly(self.df)["receita"].sum(), self.df["receita"].sum())
