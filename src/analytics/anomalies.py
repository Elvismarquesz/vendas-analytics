"""Detecção de anomalias na receita diária (z-score robusto sobre o resíduo da mediana móvel)."""
from __future__ import annotations
import numpy as np
import pandas as pd


def detect(series: pd.Series, window: int = 28, threshold: float = 3.5) -> pd.DataFrame:
    base = series.rolling(window, center=True, min_periods=window // 4).median()
    resid = np.log1p(series) - np.log1p(base)
    mad = np.median(np.abs(resid - resid.median()))
    z = 0.6745 * (resid - resid.median()) / (mad if mad > 0 else 1.0)
    out = pd.DataFrame({"receita": series, "esperado": base, "z": z})
    out["anomalia"] = out["z"].abs() > threshold
    return out
