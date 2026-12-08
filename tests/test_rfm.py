import unittest
from analytics import rfm
from helpers import make_df


class TestRFM(unittest.TestCase):
    def test_scores_in_range_and_segments_assigned(self):
        t = rfm.rfm_table(make_df(n_days=120))
        s = rfm.score(t)
        for c in "RFM":
            self.assertTrue(s[c].between(1, 5).all())
        self.assertFalse(s["segmento_rfm"].isna().any())

    def test_recency_is_non_negative(self):
        self.assertTrue((rfm.rfm_table(make_df())["recencia"] >= 0).all())

    def test_cluster_returns_valid_k(self):
        t = rfm.rfm_table(make_df(n_days=120))
        out, sil, k = rfm.cluster(t, k_range=range(2, 4))
        self.assertIn(k, (2, 3))
        self.assertEqual(len(out), len(t))
