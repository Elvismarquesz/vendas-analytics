"""Previsão de receita diária com backtest temporal e intervalos por bootstrap de resíduos."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from .config import SEED


def daily_series(df: pd.DataFrame) -> pd.Series:
    s = df.groupby("data")["receita"].sum()
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"), fill_value=0.0)
    s.index.name = "data"
    return s


def features(idx: pd.DatetimeIndex, t0: pd.Timestamp) -> pd.DataFrame:
    X = pd.DataFrame(index=idx)
    X["t"] = (idx - t0).days / 365.0
    for d in range(7):
        X[f"dow_{d}"] = (idx.dayofweek == d).astype(float)
    for m in range(1, 13):
        X[f"m_{m}"] = (idx.month == m).astype(float)
    return X


def wape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.abs(y - yhat).sum() / np.abs(y).sum())


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


# ---------- modelos: cada um recebe (treino, índice futuro) e devolve um array ----------
def m_naive(train: pd.Series, idx) -> np.ndarray:
    """Sazonal ingênuo: mesmo dia da semana do ano anterior (lag 364)."""
    return train.reindex(idx - pd.Timedelta(days=364)).to_numpy()


def m_naive_growth(train: pd.Series, idx) -> np.ndarray:
    recent, prev = train.iloc[-182:].sum(), train.shift(364).iloc[-182:].sum()
    return m_naive(train, idx) * (recent / prev)


def m_ridge(train: pd.Series, idx) -> np.ndarray:
    t0 = train.index[0]
    model = Ridge(alpha=1.0).fit(features(train.index, t0), train.values)
    return model.predict(features(idx, t0))


def m_hybrid(train: pd.Series, idx) -> np.ndarray:
    """Ridge (tendência + sazonalidade) + Gradient Boosting sobre o resíduo."""
    t0 = train.index[0]
    Xtr = features(train.index, t0)
    ridge = Ridge(alpha=1.0).fit(Xtr, train.values)
    resid = train.values - ridge.predict(Xtr)
    cal = lambda i: np.c_[i.dayofweek, i.month, i.day]
    gb = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=120, random_state=SEED)
    gb.fit(cal(train.index), resid)
    return ridge.predict(features(idx, t0)) + gb.predict(cal(idx))


MODELS = {"Sazonal ingênuo": m_naive, "Ingênuo + crescimento": m_naive_growth,
          "Ridge (tendência+sazonal)": m_ridge, "Híbrido Ridge+GBM": m_hybrid}


def backtest(series: pd.Series, test_days: int = 92):
    train, test = series.iloc[:-test_days], series.iloc[-test_days:]
    rows, preds = [], {"real": test}
    for name, fn in MODELS.items():
        p = pd.Series(np.clip(fn(train, test.index), 0, None), index=test.index)
        preds[name] = p
        monthly_true, monthly_pred = test.resample("MS").sum(), p.resample("MS").sum()
        rows.append(dict(modelo=name, mae_diario=mae(test, p), wape_diario=wape(test, p),
                         wape_mensal=wape(monthly_true, monthly_pred),
                         vies=float((p.sum() - test.sum()) / test.sum())))
    res = pd.DataFrame(rows).sort_values("wape_mensal").reset_index(drop=True)
    return res, pd.DataFrame(preds)


def forecast(series: pd.Series, model: str, bt_preds: pd.DataFrame, horizon: int = 90,
             n_boot: int = 2000, seed: int = SEED):
    """Reajusta o modelo com todo o histórico e projeta `horizon` dias.
    Intervalo 80%: bootstrap dos resíduos do backtest (assume erros ~independentes — aproximação)."""
    idx = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    yhat = pd.Series(np.clip(MODELS[model](series, idx), 0, None), index=idx)
    resid = (bt_preds["real"] - bt_preds[model]).to_numpy()
    rng = np.random.default_rng(seed)
    sims = yhat.to_numpy() + rng.choice(resid, size=(n_boot, horizon), replace=True)
    sims = pd.DataFrame(np.clip(sims, 0, None).T, index=idx)
    msum = sims.resample("MS").sum()
    out = pd.DataFrame({"previsto": yhat.resample("MS").sum(),
                        "p10": msum.quantile(0.10, axis=1), "p90": msum.quantile(0.90, axis=1)})
    return yhat, out
