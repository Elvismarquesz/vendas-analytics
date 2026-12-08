import numpy as np
import pandas as pd
from analytics import data


def make_raw(n_days=60, seed=0):
    rng = np.random.default_rng(seed)
    prod = pd.DataFrame({"id_produto": [1, 2, 3], "produto": ["A", "B", "C"], "categoria": ["X", "X", "Y"],
                         "preco": [100.0, 50.0, 10.0], "custo": [60.0, 30.0, 5.0]})
    cli = pd.DataFrame({"id_cliente": range(1, 21), "cliente": [f"c{i}" for i in range(1, 21)],
                        "segmento": ["Varejo"] * 15 + ["Corporativo"] * 5, "regiao": ["Sul", "Sudeste"] * 10,
                        "estado": ["PR", "SP"] * 10})
    n = n_days * 5
    dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, n_days, n), unit="D")
    pid = rng.integers(1, 4, n)
    fato = pd.DataFrame({"id_venda": range(1, n + 1), "data": dates, "id_cliente": rng.integers(1, 21, n),
                         "id_produto": pid, "quantidade": rng.integers(1, 5, n),
                         "preco_unitario": prod.set_index("id_produto").loc[pid, "preco"].to_numpy(),
                         "custo_unitario": prod.set_index("id_produto").loc[pid, "custo"].to_numpy(),
                         "desconto": rng.choice([0, .1, .2], n), "canal": rng.choice(["App", "Loja"], n),
                         "vendedor": "v"})
    return {"fato_vendas": fato, "dim_produto": prod, "dim_cliente": cli}


def make_df(**kw):
    return data.build_sales(make_raw(**kw))
