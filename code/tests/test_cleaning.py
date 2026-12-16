"""Each cleaning rule in src/clean.py, on small tables with known answers."""

import numpy as np
import pandas as pd
import pytest

from src import clean


def frame(**cols):
    return pd.DataFrame(cols)


def test_floor_sets_tiny_financials_to_missing_and_keeps_real_ones():
    df = frame(Budget=[500.0, 999.0, 1000.0, 5e7], Worldwide_Revenue=[1.0, 2e6, 750.0, 9e7])
    out, counts = clean.floor_financials(df)
    assert counts == {"Budget": 2, "Worldwide_Revenue": 2}
    assert out["Budget"].isna().tolist() == [True, True, False, False]
    assert out["Worldwide_Revenue"].isna().tolist() == [True, False, True, False]


def test_floor_does_not_touch_existing_missing_values():
    df = frame(Budget=[np.nan, 2e6], Worldwide_Revenue=[3e6, np.nan])
    out, counts = clean.floor_financials(df)
    assert counts == {"Budget": 0, "Worldwide_Revenue": 0}
    assert out["Budget"].isna().sum() == 1


def test_exact_duplicates_dropped_but_same_title_different_film_kept():
    df = frame(Title=["Charade", "Charade", "War of the Buttons", "War of the Buttons"],
               Release_Year=[1963, 1963, 2011, 2011],
               Director=["Stanley Donen", "Stanley Donen", "Yann Samuell", "Christophe Barratier"])
    out, n = clean.drop_exact_duplicates(df)
    assert n == 1
    assert len(out) == 3
    assert (out["Title"] == "War of the Buttons").sum() == 2  # two different films, same title and year


def test_content_rating_strips_whitespace_and_merges_nr():
    df = frame(Content_Rating=["PG-13 ", "NR", "Unrated", "R"])
    out, counts = clean.clean_content_rating(df)
    assert out["Content_Rating"].tolist() == ["PG-13", "Unrated", "Unrated", "R"]
    assert counts == {"whitespace_fixed": 1, "nr_merged": 1}


def test_zero_runtime_becomes_missing():
    out, n = clean.clean_runtime(frame(Runtime_Mins=[0, 104, 367]))
    assert n == 1
    assert out["Runtime_Mins"].isna().tolist() == [True, False, False]


def test_future_films_flagged_not_dropped():
    df = frame(Release_Year=pd.array([2024, 2025, 2026, None], dtype="Int64"))
    out, n = clean.flag_future(df)
    assert n == 1
    assert len(out) == 4
    assert out["is_future"].tolist() == [False, False, True, False]


def test_deflation_uses_base_year_and_leaves_future_and_pre_cpi_missing():
    cpi = pd.Series({1975: 50.0, 2025: 300.0, 2026: 310.0})
    vals = pd.Series([7e6, 7e6, 7e6, 7e6])
    years = pd.Series([1975, 2025, 2026, 1900])
    out = clean.deflate(vals, years, cpi)
    assert out.iloc[0] == pytest.approx(42e6)
    assert out.iloc[1] == pytest.approx(7e6)
    assert np.isnan(out.iloc[2]) and np.isnan(out.iloc[3])


def test_country_names_normalised_inside_multilabel_strings():
    df = frame(Production_Country=["United States of America, France", "Japan", None])
    out, n = clean.normalise_countries(df)
    assert n == 1
    assert out["Production_Country"].iloc[0] == "United States, France"
