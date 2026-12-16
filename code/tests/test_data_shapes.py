"""Integrity of the files the notebooks produce. Skipped until the pipeline has run."""

import json

import pandas as pd
import pytest

from src.load import INTERIM, PROCESSED, RAW, load_primary

STATS = PROCESSED.parent.parent / "report" / "stats"
needs_outputs = pytest.mark.skipif(not (PROCESSED / "movies_features.parquet").exists(),
                                   reason="run main.py first")


def test_raw_primary_file_shape_and_zero_coding():
    raw = load_primary(zero_to_nan=False)
    assert raw.shape == (10_000, 17)
    assert (raw["Budget"] == 0).sum() > 0  # TMDB's zero-for-unknown is really there


def test_zero_to_nan_loader_leaves_no_zero_financials():
    df = load_primary(zero_to_nan=True)
    assert (df["Budget"] == 0).sum() == 0
    assert (df["Worldwide_Revenue"] == 0).sum() == 0


@needs_outputs
def test_clean_file_reconciles_with_reported_row_counts():
    clean = pd.read_parquet(INTERIM / "movies_clean.parquet")
    stats = json.loads((STATS / "ch02_cleaning.json").read_text(encoding="utf-8"))
    assert len(clean) == stats["rows_out"] == stats["rows_in"] - stats["exact_duplicates_dropped"]
    usable = (clean["has_financials"] & ~clean["is_future"]).sum()
    assert usable == stats["usable_financial_sample"]


@needs_outputs
def test_financial_sample_has_positive_money_and_no_future_films():
    df = pd.read_parquet(PROCESSED / "movies_features.parquet")
    fin = df[df["has_financials"] & ~df["is_future"]]
    assert (fin["Budget"] >= 1000).all() and (fin["Worldwide_Revenue"] >= 1000).all()
    assert (fin["Release_Year"] <= 2025).all()
    assert fin["roi"].notna().all()


@needs_outputs
def test_no_exact_duplicate_rows_remain():
    df = pd.read_parquet(INTERIM / "movies_clean.parquet")
    raw_cols = [c for c in load_primary().columns if c in df.columns]
    assert not df[raw_cols].duplicated().any()


def test_cpi_series_covers_the_base_year():
    cpi = pd.read_csv(RAW / "cpi_cpiaucns_monthly.csv")
    assert cpi.iloc[:, 0].str.startswith("2025").sum() == 12
