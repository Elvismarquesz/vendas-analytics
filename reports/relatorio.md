# Relatório de Análise — Vendas E-commerce (2024–2025)

*Gerado automaticamente por `python -m analytics`.*

## 1. Resumo executivo
- **Receita total:** R$ 27.574.145 · **Lucro:** R$ 8.510.579 · **Margem:** 30,9% · **Ticket médio:** R$ 3.092
- **Crescimento 2024→2025:** 28,5% em receita.
- **Concentração de produtos:** 23 de 40 produtos (57%) respondem por 80% da receita (classe A).
- **Concentração de clientes:** Gini = 0.40.
- **Previsão:** melhor modelo no backtest = *Híbrido Ridge+GBM* (WAPE mensal 4,5%).

## 2. Categorias
| categoria | receita | lucro | pedidos | margem | share |
|---|---|---|---|---|---|
| Informática | R$ 10.838.562 | R$ 2.942.917 | 1140 | 27,2% | 39,3% |
| Eletrônicos | R$ 5.906.114 | R$ 1.271.354 | 1533 | 21,5% | 21,4% |
| Esporte | R$ 5.463.576 | R$ 2.126.262 | 1568 | 38,9% | 19,8% |
| Casa | R$ 3.239.066 | R$ 1.086.604 | 2224 | 33,5% | 11,7% |
| Moda | R$ 2.126.827 | R$ 1.083.441 | 2453 | 50,9% | 7,7% |

## 3. Regiões
| regiao | receita | lucro | pedidos | margem | share |
|---|---|---|---|---|---|
| Sudeste | R$ 12.040.312 | R$ 3.686.591 | 4087 | 30,6% | 43,7% |
| Nordeste | R$ 5.674.156 | R$ 1.753.067 | 1741 | 30,9% | 20,6% |
| Sul | R$ 5.604.050 | R$ 1.696.140 | 1791 | 30,3% | 20,3% |
| Centro-Oeste | R$ 2.846.135 | R$ 925.211 | 954 | 32,5% | 10,3% |
| Norte | R$ 1.409.493 | R$ 449.569 | 345 | 31,9% | 5,1% |

## 4. Segmentação RFM
| segmento_rfm | clientes | receita | recencia_media | freq_media | pct_receita |
|---|---|---|---|---|---|
| Em risco | 67 | R$ 8.790.015 | 27.1 | 31.6 | 31,9% |
| Leais | 67 | R$ 7.010.011 | 7.8 | 31.7 | 25,4% |
| Campeões | 43 | R$ 6.283.308 | 3.9 | 35.3 | 22,8% |
| Hibernando | 53 | R$ 2.317.227 | 36.1 | 25.2 | 8,4% |
| Promissores | 45 | R$ 2.125.757 | 4.1 | 26.3 | 7,7% |
| Precisam de atenção | 25 | R$ 1.047.828 | 11.2 | 25.6 | 3,8% |

K-Means escolheu **k = 6** (silhouette = 0.32):

| cluster | clientes | recencia | frequencia | monetario |
|---|---|---|---|---|
| C1 | 22 | 4.3 | 31.9 | R$ 252.341 |
| C2 | 37 | 22.2 | 28.7 | R$ 221.355 |
| C3 | 64 | 5.3 | 35.4 | R$ 71.029 |
| C4 | 85 | 28.7 | 30.6 | R$ 58.905 |
| C5 | 66 | 5.8 | 26.4 | R$ 48.893 |
| C6 | 26 | 30.6 | 20.7 | R$ 40.492 |

## 5. Backtest de previsão (últimos 92 dias)
| modelo | mae_diario | wape_diario | wape_mensal | vies |
|---|---|---|---|---|
| Híbrido Ridge+GBM | R$ 21.110 | 39,9% | 4,5% | -4,2% |
| Ridge (tendência+sazonal) | R$ 20.877 | 39,4% | 4,9% | -4,8% |
| Ingênuo + crescimento | R$ 29.548 | 55,8% | 6,1% | -0,3% |
| Sazonal ingênuo | R$ 27.489 | 51,9% | 21,1% | -21,1% |

Previsão (próximos 90 dias, intervalo 80% por bootstrap de resíduos):

| mes | previsto | p10 | p90 |
|---|---|---|---|
| 2026-01 | R$ 1.330.349 | R$ 1.197.518 | R$ 1.611.533 |
| 2026-02 | R$ 1.055.086 | R$ 937.559 | R$ 1.319.061 |
| 2026-03 | R$ 1.471.066 | R$ 1.336.980 | R$ 1.747.633 |

## 6. Testes de hipótese (correção de Holm)
| hipotese | teste | p_valor | efeito | p_holm | significativo |
|---|---|---|---|---|---|
| Ticket Corporativo ≠ demais segmentos | Mann-Whitney U | 4.46e-298 | d(log)=1.13 | 2.23e-297 | sim |
| Receita diária: fim de semana ≠ dia útil | Welch t | 1.14e-04 | d=0.35 | 3.43e-04 | sim |
| Desconto correlacionado à quantidade | Spearman | 3.55e-02 | ρ=-0.022 | 7.10e-02 | não |
| Canal independente da região | Qui-quadrado | 8.52e-01 | V de Cramér=0.016 | 8.52e-01 | não |
| Receita diária 2025 > 2024 | Welch t | 2.09e-06 | d=0.35 | 8.38e-06 | sim |
| Desconto médio: novembro ≠ demais meses | Welch t | 0.00e+00 | d=1.60 | 0.00e+00 | sim |

IC 95% (bootstrap) da receita diária média: **R$ 35.867 – R$ 39.706**.

## 7. Anomalias
3 dias sinalizados (|z| > 3,5). Os 5 mais extremos:

| data | receita | esperado | z | anomalia |
|---|---|---|---|---|
| 2024-09-17 | R$ 3.416 | R$ 31.974 | -4.1 | sim |
| 2024-01-08 | R$ 137.614 | R$ 17.836 | 3.7 | sim |
| 2024-01-30 | R$ 2.806 | R$ 20.380 | -3.6 | sim |

