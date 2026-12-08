"""KPIs, séries mensais, curva ABC e medidas de concentração."""
from __future__ import annotations
import numpy as np
import pandas as pd


def kpis(df: pd.DataFrame) -> dict:
    receita, lucro = df["receita"].sum(), df["lucro"].sum()
    pedidos = df["id_venda"].nunique()
    return dict(receita=receita, lucro=lucro, margem=lucro / receita, pedidos=pedidos,
                ticket_medio=receita / pedidos, clientes=df["id_cliente"].nunique(),
                unidades=int(df["quantidade"].sum()), desconto_medio=df["desconto"].mean())


def monthly(df: pd.DataFrame) -> pd.DataFrame:
    g = (df.groupby("ano_mes")
           .agg(receita=("receita", "sum"), lucro=("lucro", "sum"), pedidos=("id_venda", "nunique"))
           .reset_index())
    g["margem"] = g["lucro"] / g["receita"]
    g["mes"] = g["ano_mes"].str[5:].astype(int)
    g["yoy"] = g["receita"].pct_change(12)
    g["mm3"] = g["receita"].rolling(3).mean()
    return g


def by_dim(df: pd.DataFrame, dim: str) -> pd.DataFrame:
    g = (df.groupby(dim)
           .agg(receita=("receita", "sum"), lucro=("lucro", "sum"), pedidos=("id_venda", "nunique"))
           .sort_values("receita", ascending=False).reset_index())
    g["margem"] = g["lucro"] / g["receita"]
    g["share"] = g["receita"] / g["receita"].sum()
    return g


def yoy_by_dim(df: pd.DataFrame, dim: str) -> pd.DataFrame:
    p = df.pivot_table(index=dim, columns="ano", values="receita", aggfunc="sum")
    anos = sorted(p.columns)
    p["crescimento"] = p[anos[-1]] / p[anos[0]] - 1
    return p.sort_values("crescimento", ascending=False).reset_index()


def abc(df: pd.DataFrame, dim: str = "produto", a: float = 0.80, b: float = 0.95) -> pd.DataFrame:
    """Classe A: itens que compõem os primeiros 80% da receita; B até 95%; C o restante."""
    g = df.groupby(dim)["receita"].sum().sort_values(ascending=False).reset_index()
    g["share"] = g["receita"] / g["receita"].sum()
    g["cum_share"] = g["share"].cumsum()
    before = g["cum_share"] - g["share"]
    g["classe"] = np.where(before < a, "A", np.where(before < b, "B", "C"))
    return g


def gini(values) -> float:
    x = np.sort(np.asarray(values, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    i = np.arange(1, n + 1)
    return float((2 * (i * x).sum()) / (n * x.sum()) - (n + 1) / n)


def lorenz(values) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(np.asarray(values, dtype=float))
    cum = np.insert(np.cumsum(x) / x.sum(), 0, 0)
    return np.linspace(0, 1, len(cum)), cum


def weekday_month(df: pd.DataFrame) -> pd.DataFrame:
    """Receita média diária por dia da semana x mês (normaliza o nº de dias de cada célula)."""
    d = df.groupby(["data"]).agg(receita=("receita", "sum")).reset_index()
    d["mes"], d["dow"] = d["data"].dt.month, d["data"].dt.dayofweek
    return d.pivot_table(index="dow", columns="mes", values="receita", aggfunc="mean")
