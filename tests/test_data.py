import unittest
from analytics import data
from helpers import make_raw, make_df


class TestData(unittest.TestCase):
    def test_clean_data_has_no_issues(self):
        self.assertEqual(data.validate(make_raw()), [])

    def test_detects_orphan_and_duplicates(self):
        raw = make_raw()
        raw["fato_vendas"].loc[0, "id_produto"] = 999
        raw["fato_vendas"].loc[1, "id_venda"] = raw["fato_vendas"].loc[2, "id_venda"]
        issues = " ".join(data.validate(raw))
        self.assertIn("órfão", issues)
        self.assertIn("duplicado", issues)

    def test_build_sales_raises_on_invalid(self):
        raw = make_raw()
        raw["fato_vendas"].loc[0, "desconto"] = 1.5
        with self.assertRaises(ValueError):
            data.build_sales(raw)

    def test_financial_columns(self):
        df = make_df()
        self.assertTrue(((df.receita - df.custo) - df.lucro).abs().max() < 1e-9)
        self.assertTrue((df.receita <= df.receita_bruta + 1e-9).all())
