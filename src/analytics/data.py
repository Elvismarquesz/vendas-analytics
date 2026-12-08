"""Carga, validação de qualidade e enriquecimento dos dados."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from .config import DATA_DIR

SCHEMA = {
    "fato_vendas": ["id_venda", "data", "id_cliente", "id_produto", "quantidade",
                    "preco_unitario", "custo_unitario", "desconto", "canal", "vendedor"],
    "dim_produto": ["id_produto", "produto", "categoria", "preco", "custo"],
    "dim_cliente": ["id_cliente", "cliente", "segmento", "regiao", "estado"],
}


def load_raw(data_dir: str | Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    raw = {}
    for name in SCHEMA:
        parse = ["data"] if name == "fato_vendas" else None
        raw[name] = pd.read_csv(Path(data_dir) / f"{name}.csv", parse_dates=parse)
    return raw


def validate(raw: dict[str, pd.DataFrame]) -> list[str]:
    """Retorna a lista de problemas de qualidade encontrados (vazia = dados íntegros)."""
    issues: list[str] = []
    for name, cols in SCHEMA.items():
        missing = set(cols) - set(raw[name].columns)
        if missing:
            issues.append(f"{name}: colunas ausentes {sorted(missing)}")
    if issues:
        return issues
    f, p, c = raw["fato_vendas"], raw["dim_produto"], raw["dim_cliente"]
    for name, df in raw.items():
        n = int(df.isna().sum().sum())
        if n:
            issues.append(f"{name}: {n} valores nulos")
    if f["id_venda"].duplicated().any():
        issues.append("fato_vendas: id_venda duplicado")
    if p["id_produto"].duplicated().any() or c["id_cliente"].duplicated().any():
        issues.append("dimensões com chave duplicada")
    if (f["quantidade"] <= 0).any():
        issues.append("fato_vendas: quantidade <= 0")
    if ((f["desconto"] < 0) | (f["desconto"] >= 1)).any():
        issues.append("fato_vendas: desconto fora de [0, 1)")
    if (f["custo_unitario"] > f["preco_unitario"]).any():
        issues.append("fato_vendas: custo maior que preço (margem negativa)")
    if not f["id_produto"].isin(p["id_produto"]).all():
        issues.append("fato_vendas: id_produto órfão")
    if not f["id_cliente"].isin(c["id_cliente"]).all():
        issues.append("fato_vendas: id_cliente órfão")
    return issues


def build_sales(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Une fato e dimensões e cria as colunas financeiras e de calendário."""
    issues = validate(raw)
    if issues:
        raise ValueError("Falha na validação dos dados: " + "; ".join(issues))
    df = (raw["fato_vendas"]
          .merge(raw["dim_produto"][["id_produto", "produto", "categoria"]], on="id_produto", how="left", validate="m:1")
          .merge(raw["dim_cliente"][["id_cliente", "segmento", "regiao", "estado"]], on="id_cliente", how="left", validate="m:1"))
    df["receita_bruta"] = df["quantidade"] * df["preco_unitario"]
    df["receita"] = df["receita_bruta"] * (1 - df["desconto"])
    df["custo"] = df["quantidade"] * df["custo_unitario"]
    df["lucro"] = df["receita"] - df["custo"]
    df["ano"] = df["data"].dt.year
    df["mes"] = df["data"].dt.month
    df["ano_mes"] = df["data"].dt.strftime("%Y-%m")
    df["dia_semana"] = df["data"].dt.dayofweek
    df["fim_semana"] = df["dia_semana"] >= 5
    return df
