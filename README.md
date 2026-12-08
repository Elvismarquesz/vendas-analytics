# 📈 Vendas Analytics — Análise de Dados de E-commerce com Python

![Python](https://img.shields.io/badge/python-3.10%2B-00E676?style=flat-square&logo=python&logoColor=black)
![pandas](https://img.shields.io/badge/pandas-scikit--learn-22D3EE?style=flat-square)
![tests](https://img.shields.io/badge/testes-19%20passando-00E676?style=flat-square)
![license](https://img.shields.io/badge/licença-MIT-FBBF24?style=flat-square)

Projeto de análise de ponta a ponta sobre ~8,9 mil pedidos de e-commerce (2024–2025): **qualidade de dados → KPIs → segmentação de clientes → previsão com backtest → testes de hipótese → detecção de anomalias**, tudo em um pacote Python testado, com relatório gerado automaticamente.

![Receita mensal](reports/figures/01_receita_mensal.png)

## 🎯 Principais resultados
| Pergunta de negócio | Resultado |
|---|---|
| Quanto a empresa cresceu? | Receita **+28,5%** de 2024 para 2025 (R$ 27,6 mi no total, margem de 30,9%) |
| Onde está o dinheiro? | **Informática** gera 39% da receita; **Moda** tem a maior margem (51%) com só 8% da receita |
| Há concentração de produtos? | 23 de 40 produtos (57%) formam a classe A (80% da receita) |
| Quem são os melhores clientes? | RFM: **Campeões + Leais** = 48% da receita; o segmento **"Em risco"** (67 clientes) vale 32% da receita e é a maior oportunidade de retenção |
| Dá para prever a receita? | Sim no nível mensal: **WAPE de 4,5%** no backtest (híbrido Ridge+GBM). No nível diário o erro é alto (~40%) — o ruído diário é intrínseco |
| Desconto aumenta a quantidade? | **Não** (ρ = −0,02, não significativo após Holm) — descontos de Black Friday reduzem margem sem evidência de ganho de volume por pedido |
| Canal depende da região? | Não (V de Cramér = 0,016) |

Relatório completo com todas as tabelas: [`reports/relatorio.md`](reports/relatorio.md)

## 🧪 O que o projeto demonstra
- **Engenharia de dados:** validação de schema, nulos, chaves duplicadas/órfãs e regras de negócio *antes* da análise (`data.py`)
- **Estatística aplicada:** Mann-Whitney, Welch, Spearman, qui-quadrado, tamanho de efeito (Cohen's d, V de Cramér), IC por bootstrap e **correção de múltiplas comparações (Holm)**
- **Machine learning com rigor:** K-Means com escolha de k por silhouette; previsão com **backtest temporal sem vazamento**, baselines sazonais e intervalos de previsão por bootstrap de resíduos
- **Negócio:** curva ABC, Gini/Lorenz, RFM com segmentos acionáveis, análise sazonal
- **Engenharia de software:** layout `src/`, CLI, testes (`unittest`/`pytest`), lint (ruff), CI no GitHub Actions, tipagem e docstrings

## 🖼️ Galeria
| | |
|---|---|
| ![ABC](reports/figures/03_curva_abc.png) | ![Categorias](reports/figures/02_categorias.png) |
| ![RFM](reports/figures/05_rfm.png) | ![Clusters](reports/figures/06_clusters.png) |
| ![Backtest](reports/figures/08_backtest.png) | ![Previsão](reports/figures/09_previsao.png) |
| ![Heatmap](reports/figures/04_heatmap_semana_mes.png) | ![Anomalias](reports/figures/10_anomalias.png) |

## 🚀 Como executar
```bash
git clone https://github.com/SEU_USUARIO/vendas-analytics && cd vendas-analytics
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
make install        # ou: pip install -r requirements-dev.txt && pip install -e .
make run            # gera figuras em reports/figures e o relatório em reports/relatorio.md
make test           # 19 testes
```
Notebook narrativo: `notebooks/analise_exploratoria.ipynb`.

## 🗂️ Estrutura
```
├── src/analytics/
│   ├── data.py         carga, validação de qualidade, enriquecimento
│   ├── metrics.py      KPIs, série mensal, curva ABC, Gini/Lorenz
│   ├── rfm.py          RFM por quintis + K-Means (silhouette, PCA)
│   ├── forecast.py     4 modelos, backtest temporal, bootstrap de intervalos
│   ├── stats.py        testes de hipótese, efeito, bootstrap, Holm
│   ├── anomalies.py    z-score robusto (MAD) sobre mediana móvel
│   ├── viz.py          gráficos no tema preto & verde
│   └── pipeline.py     orquestra tudo e escreve o relatório
├── tests/              19 testes unitários com dados sintéticos mínimos
├── data/               CSVs (fato + dimensões)
├── reports/            relatório e figuras geradas
└── .github/workflows/  CI (lint + testes + execução do pipeline)
```

## ⚠️ Limitações e decisões metodológicas
- **Os dados são sintéticos** (mesmo dataset do projeto Power BI do portfólio). Resultados como "desconto não afeta quantidade" refletem como os dados foram gerados, não o comportamento de um negócio real.
- O backtest usa **uma única janela de 92 dias** (inclui a Black Friday) e só 2 anos de histórico: serve para comparar modelos, mas não garante desempenho futuro. Em produção usaria validação em janelas deslizantes.
- Os intervalos de previsão assumem resíduos independentes (aproximação); tendem a ser um pouco estreitos.
- A silhouette do K-Means é moderada (~0,32) e quase plana entre k = 3 e 6: os clusters são úteis para descrição, mas não são grupos naturalmente bem separados.
- Detecção de anomalias com limiar fixo (|z| > 3,5); os 3 dias sinalizados merecem checagem manual antes de qualquer conclusão.

## 🔭 Próximos passos
Validação com janelas deslizantes, previsão por categoria (hierárquica), análise de coorte com dados reais de aquisição, dashboard Streamlit e deploy.

---
Feito por **SEU NOME** · [LinkedIn](https://linkedin.com/in/seu-perfil) · MIT License
