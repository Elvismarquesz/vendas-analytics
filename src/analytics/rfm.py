"""Segmentação de clientes: RFM (regras de negócio) + K-Means (data-driven)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from .config import SEED


def rfm_table(df: pd.DataFrame, ref_date: pd.Timestamp | None = None) -> pd.DataFrame:
    ref = ref_date or (df["data"].max() + pd.Timedelta(days=1))
    return (df.groupby("id_cliente")
              .agg(recencia=("data", lambda s: (ref - s.max()).days),
                   frequencia=("id_venda", "nunique"),
                   monetario=("receita", "sum")))


def _quintil(s: pd.Series, q: int, ascending: bool) -> pd.Series:
    labels = list(range(1, q + 1)) if ascending else list(range(q, 0, -1))
    return pd.qcut(s.rank(method="first"), q, labels=labels).astype(int)


def _segmento(r: int, fm: float) -> str:
    if r >= 4 and fm >= 4: return "Campeões"
    if r >= 3 and fm >= 3: return "Leais"
    if r >= 4: return "Promissores"
    if r <= 2 and fm >= 3: return "Em risco"
    if r <= 2: return "Hibernando"
    return "Precisam de atenção"


def score(rfm: pd.DataFrame, q: int = 5) -> pd.DataFrame:
    out = rfm.copy()
    out["R"] = _quintil(out["recencia"], q, ascending=False)   # menor recência = nota maior
    out["F"] = _quintil(out["frequencia"], q, ascending=True)
    out["M"] = _quintil(out["monetario"], q, ascending=True)
    out["segmento_rfm"] = [_segmento(r, (f + m) / 2) for r, f, m in zip(out["R"], out["F"], out["M"])]
    return out


def segment_summary(scored: pd.DataFrame) -> pd.DataFrame:
    g = (scored.groupby("segmento_rfm")
               .agg(clientes=("monetario", "size"), receita=("monetario", "sum"),
                    recencia_media=("recencia", "mean"), freq_media=("frequencia", "mean"))
               .sort_values("receita", ascending=False))
    g["pct_receita"] = g["receita"] / g["receita"].sum()
    return g.reset_index()


def cluster(rfm: pd.DataFrame, k_range=range(2, 7), seed: int = SEED):
    """K-Means em log-features padronizadas; k escolhido pelo maior silhouette."""
    X = StandardScaler().fit_transform(np.log1p(rfm[["recencia", "frequencia", "monetario"]]))
    sil = {k: silhouette_score(X, KMeans(k, n_init=10, random_state=seed).fit_predict(X)) for k in k_range}
    k = max(sil, key=sil.get)
    km = KMeans(k, n_init=10, random_state=seed).fit(X)
    out = rfm.copy()
    out["cluster"] = km.labels_
    order = out.groupby("cluster")["monetario"].mean().sort_values(ascending=False).index
    rename = {c: f"C{i + 1}" for i, c in enumerate(order)}          # C1 = maior valor
    out["cluster"] = out["cluster"].map(rename)
    coords = PCA(2, random_state=seed).fit_transform(X)
    out["pc1"], out["pc2"] = coords[:, 0], coords[:, 1]
    return out, sil, k
