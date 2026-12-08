"""Testes de hipótese com tamanho de efeito, IC por bootstrap e correção de Holm."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from .config import SEED


def cohens_d(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp)


def cramers_v(table: pd.DataFrame) -> float:
    chi2 = stats.chi2_contingency(table)[0]
    n = table.to_numpy().sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


def bootstrap_ci(values, stat=np.mean, n: int = 2000, alpha: float = 0.05, seed: int = SEED):
    x = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.choice(x, size=len(x), replace=True)) for _ in range(n)])
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def holm(pvals) -> np.ndarray:
    """Correção de Holm-Bonferroni (controla FWER), mantendo a ordem original."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def run_hypotheses(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    rows = []
    # 1) Clientes corporativos têm ticket maior? (log da receita por pedido; Mann-Whitney)
    corp = df.loc[df["segmento"] == "Corporativo", "receita"]
    outros = df.loc[df["segmento"] != "Corporativo", "receita"]
    r = stats.mannwhitneyu(corp, outros, alternative="two-sided")
    rows.append(("Ticket Corporativo ≠ demais segmentos", "Mann-Whitney U", r.pvalue,
                 f"d(log)={cohens_d(np.log(corp), np.log(outros)):.2f}"))
    # 2) Fim de semana vende mais por dia?
    d = df.groupby("data").agg(receita=("receita", "sum"), fds=("fim_semana", "first"))
    r = stats.ttest_ind(d.loc[d["fds"], "receita"], d.loc[~d["fds"], "receita"], equal_var=False)
    rows.append(("Receita diária: fim de semana ≠ dia útil", "Welch t", r.pvalue,
                 f"d={cohens_d(d.loc[d['fds'], 'receita'], d.loc[~d['fds'], 'receita']):.2f}"))
    # 3) Desconto influencia a quantidade comprada?
    r = stats.spearmanr(df["desconto"], df["quantidade"])
    rows.append(("Desconto correlacionado à quantidade", "Spearman", r.pvalue, f"ρ={r.statistic:.3f}"))
    # 4) Canal é independente da região?
    tab = pd.crosstab(df["canal"], df["regiao"])
    r = stats.chi2_contingency(tab)
    rows.append(("Canal independente da região", "Qui-quadrado", r.pvalue, f"V de Cramér={cramers_v(tab):.3f}"))
    # 5) Receita diária cresceu entre o primeiro e o último ano?
    anos = sorted(d.index.year.unique())
    a, b = d.loc[d.index.year == anos[-1], "receita"], d.loc[d.index.year == anos[0], "receita"]
    r = stats.ttest_ind(a, b, equal_var=False)
    rows.append((f"Receita diária {anos[-1]} > {anos[0]}", "Welch t", r.pvalue, f"d={cohens_d(a, b):.2f}"))
    # 6) Novembro (Black Friday) tem desconto médio maior?
    nov = df.loc[df["mes"] == 11, "desconto"]
    res = df.loc[df["mes"] != 11, "desconto"]
    r = stats.ttest_ind(nov, res, equal_var=False)
    rows.append(("Desconto médio: novembro ≠ demais meses", "Welch t", r.pvalue, f"d={cohens_d(nov, res):.2f}"))

    out = pd.DataFrame(rows, columns=["hipotese", "teste", "p_valor", "efeito"])
    out["p_holm"] = holm(out["p_valor"])
    out["significativo"] = out["p_holm"] < alpha
    return out
