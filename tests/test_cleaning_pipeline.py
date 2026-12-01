"""
Automated Data Quality & Integrity Verification Tests for the E-Commerce Cleaning Pipeline.

Run with:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

import unittest
from pathlib import Path

import pandas as pd

from src.data_cleaning import clean_ecommerce_data
from src.generate_raw_data import generate_raw_ecommerce_dataset


ROOT_DIR = Path(__file__).resolve().parents[1]
CLEANED_PATH = ROOT_DIR / "data" / "cleaned" / "ecommerce_sales_cleaned.csv"


class TestEcommerceDataCleaning(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df_raw = generate_raw_ecommerce_dataset(n_clean_orders=600, seed=123)
        cls.df_clean, cls.audit = clean_ecommerce_data(cls.df_raw)

    def test_no_duplicate_order_ids(self) -> None:
        self.assertEqual(int(self.df_clean["order_id"].duplicated().sum()), 0)

    def test_no_unexpected_missing_values(self) -> None:
        non_rating_cols = [c for c in self.df_clean.columns if c != "customer_rating"]
        missing_total = int(self.df_clean[non_rating_cols].isna().sum().sum())
        self.assertEqual(missing_total, 0)
        # Verify is_rated accurately tracks customer_rating presence
        self.assertTrue((self.df_clean["is_rated"] == self.df_clean["customer_rating"].notna()).all())

    def test_canonical_categories_only(self) -> None:
        expected_regions = {"North America", "Europe", "Asia-Pacific", "Latin America"}
        expected_segments = {"Consumer", "Corporate", "Small Business"}
        expected_statuses = {"Completed", "Returned", "Cancelled"}
        self.assertTrue(set(self.df_clean["region"]).issubset(expected_regions))
        self.assertTrue(set(self.df_clean["customer_segment"]).issubset(expected_segments))
        self.assertTrue(set(self.df_clean["order_status"]).issubset(expected_statuses))

    def test_domain_and_outlier_bounds(self) -> None:
        self.assertTrue((self.df_clean["quantity"] >= 1).all())
        self.assertTrue((self.df_clean["quantity"] <= 15).all())
        self.assertTrue((self.df_clean["unit_price"] > 0).all())
        self.assertTrue(((self.df_clean["discount_pct"] >= 0.0) & (self.df_clean["discount_pct"] <= 0.80)).all())
        self.assertTrue(((self.df_clean["delivery_days"] >= 1) & (self.df_clean["delivery_days"] <= 25)).all())
        rated = self.df_clean["customer_rating"].dropna()
        self.assertTrue(((rated >= 1.0) & (rated <= 5.0)).all())

    def test_financial_identities(self) -> None:
        recomputed_gross = (self.df_clean["quantity"] * self.df_clean["unit_price"]).round(2)
        self.assertTrue((recomputed_gross - self.df_clean["gross_sales"]).abs().max() < 0.02)

        recomputed_net = (self.df_clean["gross_sales"] - self.df_clean["discount_amount"]).round(2)
        self.assertTrue((recomputed_net - self.df_clean["net_revenue"]).abs().max() < 0.02)

        non_completed = self.df_clean[self.df_clean["order_status"] != "Completed"]
        self.assertTrue((non_completed["realized_revenue"] == 0.0).all())


if __name__ == "__main__":
    unittest.main()

