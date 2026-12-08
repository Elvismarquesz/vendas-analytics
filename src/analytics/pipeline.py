"""Orquestra a análise ponta a ponta e gera figuras + relatório em Markdown."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import anomalies, data, forecast, metrics, rfm, stats, viz
from .config import DATA_DIR, FIG_DIR, REPORTS_DIR

brl = lambda v: f"R$ {v:,.0f}".replace(",", ".")
pct = lambda v, d=1: f"{v * 100:.{d}f}%".replace(".", ",")


def md_table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "|".join("---" for _ in df.columns) + "|\n"
    body = "".join("| " + " | ".join(fmt.get(c, str)(v) for c, v in r.items()) + " |\n" for _, r in df.iterrows())
    return head + body


def run(data_dir: Path = DATA_DIR, fig_dir: Path = FIG_DIR, reports_dir: Path = REPORTS_DIR) -> dict:
    df = data.build_sales(data.load_raw(data_dir))
    fig_dir.mkdir(parents=True, exist_ok=True)
    R: dict = {}

    # 1) KPIs e negócio
    R["kpis"] = metrics.kpis(df)
    k_by_year = {int(a): metrics.kpis(g) for a, g in df.groupby("ano")}
    anos = sorted(k_by_year)
    R["crescimento"] = k_by_year[anos[-1]]["receita"] / k_by_year[anos[0]]["receita"] - 1
    m = metrics.monthly(df)
    cat, reg, canal = (metrics.by_dim(df, d) for d in ("categoria", "regiao", "canal"))
    ab = metrics.abc(df, "produto")
    n_a = int((ab["classe"] == "A").sum())
    cust = df.groupby("id_cliente")["receita"].sum()
    R["gini_clientes"] = metrics.gini(cust)
    lx, ly = metrics.lorenz(cust)

    # 2) Segmentação
    scored = rfm.score(rfm.rfm_table(df))
    seg = rfm.segment_summary(scored)
    cl, sil, k = rfm.cluster(rfm.rfm_table(df))
    prof = cl.groupby("cluster").agg(clientes=("monetario", "size"), recencia=("recencia", "mean"),
                                     frequencia=("frequencia", "mean"), monetario=("monetario", "mean")).reset_index()

    # 3) Previsão
    serie = forecast.daily_series(df)
    bt, preds = forecast.backtest(serie)
    best = bt.loc[0, "modelo"]
    yhat, fc = forecast.forecast(serie, best, preds)

    # 4) Estatística e anomalias
    hyp = stats.run_hypotheses(df)
    lo, hi = stats.bootstrap_ci(df.groupby("data")["receita"].sum().to_numpy())
    an = anomalies.detect(serie)

    # figuras
    viz.monthly_revenue(m, fig_dir / "01_receita_mensal.png")
    viz.category_bubble(cat, fig_dir / "02_categorias.png")
    viz.pareto(ab, fig_dir / "03_curva_abc.png")
    viz.heatmap(metrics.weekday_month(df), fig_dir / "04_heatmap_semana_mes.png")
    viz.rfm_segments(seg, fig_dir / "05_rfm.png")
    viz.clusters(cl, sil, fig_dir / "06_clusters.png")
    viz.lorenz(lx, ly, R["gini_clientes"], fig_dir / "07_lorenz.png")
    viz.backtest(preds, best, fig_dir / "08_backtest.png")
    viz.forecast_plot(serie, yhat, fc, fig_dir / "09_previsao.png")
    viz.anomalies(an, fig_dir / "10_anomalias.png")

    top_an = an[an["anomalia"]].sort_values("z", key=abs, ascending=False).head(5).reset_index()
    R.update(best_model=best, wape_mensal=float(bt.loc[0, "wape_mensal"]), k=int(k), n_a=n_a, n_prod=len(ab),
             n_anomalias=int(an["anomalia"].sum()), ic_receita_diaria=(lo, hi))
    R["_frames"] = dict(df=df, m=m, cat=cat, reg=reg, canal=canal, abc=ab, seg=seg, prof=prof, bt=bt, fc=fc, hyp=hyp, an=an)

    # relatório
    K = R["kpis"]
    rel = f"""# Relatório de Análise — Vendas E-commerce (2024–2025)

*Gerado automaticamente por `python -m analytics`.*

## 1. Resumo executivo
- **Receita total:** {brl(K['receita'])} · **Lucro:** {brl(K['lucro'])} · **Margem:** {pct(K['margem'])} · **Ticket médio:** {brl(K['ticket_medio'])}
- **Crescimento {anos[0]}→{anos[-1]}:** {pct(R['crescimento'])} em receita.
- **Concentração de produtos:** {n_a} de {len(ab)} produtos ({pct(n_a / len(ab), 0)}) respondem por 80% da receita (classe A).
- **Concentração de clientes:** Gini = {R['gini_clientes']:.2f}.
- **Previsão:** melhor modelo no backtest = *{best}* (WAPE mensal {pct(R['wape_mensal'])}).

## 2. Categorias
{md_table(cat, {'receita': brl, 'lucro': brl, 'margem': pct, 'share': pct, 'pedidos': str})}
## 3. Regiões
{md_table(reg, {'receita': brl, 'lucro': brl, 'margem': pct, 'share': pct, 'pedidos': str})}
## 4. Segmentação RFM
{md_table(seg, {'receita': brl, 'pct_receita': pct, 'recencia_media': lambda v: f'{v:.1f}', 'freq_media': lambda v: f'{v:.1f}'})}
K-Means escolheu **k = {k}** (silhouette = {sil[k]:.2f}):

{md_table(prof, {'recencia': lambda v: f'{v:.1f}', 'frequencia': lambda v: f'{v:.1f}', 'monetario': brl})}
## 5. Backtest de previsão (últimos 92 dias)
{md_table(bt, {'mae_diario': brl, 'wape_diario': pct, 'wape_mensal': pct, 'vies': pct})}
Previsão (próximos 90 dias, intervalo 80% por bootstrap de resíduos):

{md_table(fc.reset_index().rename(columns={'index': 'mes'}).assign(mes=lambda d: d.iloc[:, 0].dt.strftime('%Y-%m')), {'previsto': brl, 'p10': brl, 'p90': brl})}
## 6. Testes de hipótese (correção de Holm)
{md_table(hyp, {'p_valor': lambda v: f'{v:.2e}', 'p_holm': lambda v: f'{v:.2e}', 'significativo': lambda v: 'sim' if v else 'não'})}
IC 95% (bootstrap) da receita diária média: **{brl(lo)} – {brl(hi)}**.

## 7. Anomalias
{R['n_anomalias']} dias sinalizados (|z| > 3,5). Os 5 mais extremos:

{md_table(top_an.assign(data=lambda d: d['data'].dt.strftime('%Y-%m-%d')), {'receita': brl, 'esperado': brl, 'z': lambda v: f'{v:.1f}', 'anomalia': lambda v: 'sim'})}
"""
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "relatorio.md").write_text(rel, encoding="utf-8")
    slim = {k: v for k, v in R.items() if not k.startswith("_")}
    (reports_dir / "resultados.json").write_text(json.dumps(slim, default=float, ensure_ascii=False, indent=2), encoding="utf-8")
    return R
