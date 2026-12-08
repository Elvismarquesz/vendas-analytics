import argparse
from pathlib import Path
from .config import DATA_DIR, FIG_DIR, REPORTS_DIR
from .pipeline import run


def main():
    p = argparse.ArgumentParser(prog="analytics", description="Executa a análise de vendas ponta a ponta.")
    p.add_argument("--data", type=Path, default=DATA_DIR, help="pasta com os CSVs")
    p.add_argument("--out", type=Path, default=REPORTS_DIR, help="pasta de saída dos relatórios")
    a = p.parse_args()
    R = run(a.data, a.out / "figures", a.out)
    print(f"Receita: R$ {R['kpis']['receita']:,.0f} | crescimento: {R['crescimento']:.1%} | "
          f"melhor modelo: {R['best_model']} (WAPE mensal {R['wape_mensal']:.1%}) | anomalias: {R['n_anomalias']}")
    print(f"Relatório em {a.out / 'relatorio.md'}")


if __name__ == "__main__":
    main()
