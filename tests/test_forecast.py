import unittest
import numpy as np
import pandas as pd
from analytics import forecast


def toy_series(n=800):
    idx = pd.date_range("2023-01-01", periods=n, freq="D")
    rng = np.random.default_rng(1)
    y = 100 + 0.05 * np.arange(n) + 20 * (idx.dayofweek >= 5) + rng.normal(0, 3, n)
    return pd.Series(y, index=idx)


class TestForecast(unittest.TestCase):
    def test_wape_perfect_and_known(self):
        self.assertEqual(forecast.wape([1, 2, 3], [1, 2, 3]), 0.0)
        self.assertAlmostEqual(forecast.wape([10, 10], [8, 12]), 0.2)

    def test_features_shape(self):
        idx = pd.date_range("2024-01-01", periods=10)
        X = forecast.features(idx, idx[0])
        self.assertEqual(X.shape, (10, 1 + 7 + 12))

    def test_backtest_beats_noise_and_forecast_shape(self):
        s = toy_series()
        bt, preds = forecast.backtest(s, test_days=60)
        self.assertLess(bt["wape_diario"].min(), 0.15)
        yhat, fc = forecast.forecast(s, bt.loc[0, "modelo"], preds, horizon=30, n_boot=200)
        self.assertEqual(len(yhat), 30)
        self.assertTrue((fc["p10"] <= fc["p90"]).all())
