"""Gráficos no tema preto & verde."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .config import C, SEQ

plt.rcParams.update({
    "figure.facecolor": C["bg"], "axes.facecolor": C["card"], "savefig.facecolor": C["bg"],
    "axes.edgecolor": C["grid"], "axes.labelcolor": C["muted"], "axes.titlecolor": C["text"],
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": C["muted"], "ytick.color": C["muted"], "text.color": C["text"],
    "grid.color": C["grid"], "axes.grid": True, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "legend.facecolor": C["card"], "legend.edgecolor": C["grid"], "legend.labelcolor": C["text"],
})
MESES = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
_k = lambda x, _=None: f"{x / 1e6:.1f} mi" if abs(x) >= 1e6 else f"{x / 1e3:.0f} mil"


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def monthly_revenue(m: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, (ano, g) in enumerate(m.assign(ano=m["ano_mes"].str[:4]).groupby("ano")):
        col = SEQ[[0, 1][i % 2]]
        ax.plot(g["mes"], g["receita"], marker="o", lw=2.4, color=col, label=ano)
        if i == 1:
            ax.fill_between(g["mes"], g["receita"], alpha=.15, color=col)
    ax.set_xticks(range(1, 13), MESES); ax.yaxis.set_major_formatter(_k)
    ax.set_title("Receita mensal — ano contra ano"); ax.legend()
    return _save(fig, path)


def category_bubble(cat: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.scatter(cat["receita"], cat["margem"] * 100, s=cat["pedidos"] / 6, c=SEQ[:len(cat)], alpha=.85, edgecolor=C["bg"], lw=1.5)
    for _, r in cat.iterrows():
        ax.annotate(r.iloc[0], (r["receita"], r["margem"] * 100), xytext=(8, 8), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Receita (R$)"); ax.set_ylabel("Margem (%)"); ax.xaxis.set_major_formatter(_k)
    ax.set_title("Categorias: volume × rentabilidade (tamanho = pedidos)")
    return _save(fig, path)


def pareto(abc: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    cores = abc["classe"].map({"A": C["green"], "B": C["amber"], "C": C["muted"]})
    ax.bar(range(len(abc)), abc["receita"], color=cores)
    ax.set_xticks(range(len(abc)), abc.iloc[:, 0], rotation=70, ha="right", fontsize=7); ax.yaxis.set_major_formatter(_k)
    ax2 = ax.twinx(); ax2.plot(range(len(abc)), abc["cum_share"] * 100, color=C["cyan"], lw=2); ax2.set_ylim(0, 105)
    ax2.axhline(80, color=C["red"], ls="--", lw=1); ax2.grid(False); ax2.spines["right"].set_visible(True)
    ax.set_title("Curva ABC de produtos (verde = A · âmbar = B · cinza = C)")
    return _save(fig, path)


def heatmap(h: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    im = ax.imshow(h.to_numpy(), aspect="auto", cmap=matplotlib.colors.LinearSegmentedColormap.from_list("bg", [C["card"], C["dgreen"], C["green"]]))
    ax.set_xticks(range(12), MESES); ax.set_yticks(range(7), ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]); ax.grid(False)
    fig.colorbar(im, ax=ax, format=_k, pad=.01)
    ax.set_title("Receita média diária: dia da semana × mês")
    return _save(fig, path)


def rfm_segments(summary: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].barh(summary["segmento_rfm"], summary["clientes"], color=C["cyan"]); axes[0].invert_yaxis(); axes[0].set_title("Clientes por segmento RFM")
    axes[1].barh(summary["segmento_rfm"], summary["pct_receita"] * 100, color=C["green"]); axes[1].invert_yaxis(); axes[1].set_title("% da receita")
    axes[1].set_yticklabels([])
    return _save(fig, path)


def clusters(cl: pd.DataFrame, sil: dict, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1.6, 1]})
    for i, (name, g) in enumerate(cl.groupby("cluster")):
        axes[0].scatter(g["pc1"], g["pc2"], s=22, color=SEQ[i % 6], alpha=.8, label=f"{name} (n={len(g)})")
    axes[0].legend(); axes[0].set_title("Clusters K-Means (projeção PCA)")
    axes[1].bar([str(k) for k in sil], list(sil.values()), color=[C["green"] if v == max(sil.values()) else C["muted"] for v in sil.values()])
    axes[1].set_title("Silhouette por k"); axes[1].set_xlabel("k")
    return _save(fig, path)


def lorenz(x, y, g, path: Path):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], ls="--", color=C["muted"]); ax.plot(x, y, color=C["green"], lw=2.5)
    ax.fill_between(x, x, y, color=C["green"], alpha=.12)
    ax.set_title(f"Curva de Lorenz de clientes (Gini = {g:.2f})"); ax.set_xlabel("% dos clientes"); ax.set_ylabel("% da receita")
    return _save(fig, path)


def backtest(preds: pd.DataFrame, best: str, path: Path):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    w = preds.resample("W").sum()
    ax.plot(w.index, w["real"], color=C["text"], lw=2.4, label="Real")
    for i, col in enumerate([c for c in preds.columns if c != "real"]):
        ax.plot(w.index, w[col], lw=2.4 if col == best else 1.2, color=SEQ[i], alpha=1 if col == best else .6, label=col)
    ax.yaxis.set_major_formatter(_k); ax.legend(fontsize=8); ax.set_title("Backtest (últimos 92 dias, soma semanal)")
    return _save(fig, path)


def forecast_plot(series: pd.Series, yhat: pd.Series, monthly: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    hist = series.resample("MS").sum()
    ax.plot(hist.index, hist.values, color=C["green"], lw=2.4, marker="o", label="Histórico")
    link = pd.concat([hist.iloc[[-1]], monthly["previsto"]])
    ax.plot(link.index, link.values, color=C["cyan"], lw=2.4, marker="o", ls="--", label="Previsão")
    ax.fill_between(monthly.index, monthly["p10"], monthly["p90"], color=C["cyan"], alpha=.2, label="Intervalo 80%")
    ax.yaxis.set_major_formatter(_k); ax.legend(); ax.set_title("Previsão de receita mensal (próximos 90 dias)")
    return _save(fig, path)


def anomalies(a: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(a.index, a["receita"], color=C["muted"], lw=.8, alpha=.8)
    ax.plot(a.index, a["esperado"], color=C["green"], lw=2, label="Mediana móvel 28d")
    p = a[a["anomalia"]]
    ax.scatter(p.index, p["receita"], color=C["red"], s=40, zorder=5, label=f"Anomalias ({len(p)})")
    ax.yaxis.set_major_formatter(_k); ax.legend(); ax.set_title("Receita diária e anomalias (z-score robusto)")
    return _save(fig, path)
