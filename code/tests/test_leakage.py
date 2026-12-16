"""Guards against information leaking from the future or from the outcome."""

import numpy as np
import pandas as pd

from src import features as F


def test_director_history_uses_only_strictly_earlier_films():
    df = pd.DataFrame({
        "Director": ["Nolan", "Nolan", "Nolan", "Other"],
        "Release_Date": pd.to_datetime(["2000-01-01", "2005-01-01", "2010-01-01", "2005-01-01"]),
        "Audience_Rating": [6.0, 8.0, 9.0, 5.0],
    })
    out = F.add_director_history(df)
    assert out["director_prior_film_count"].tolist() == [0, 1, 2, 0]
    assert np.isnan(out.loc[0, "director_mean_prior_rating"])
    assert out.loc[1, "director_mean_prior_rating"] == 6.0
    assert out.loc[2, "director_mean_prior_rating"] == 7.0  # mean of 6 and 8, never its own 9


def test_director_history_ignores_later_films_whatever_the_row_order():
    df = pd.DataFrame({
        "Director": ["A", "A"],
        "Release_Date": pd.to_datetime(["2020-01-01", "2010-01-01"]),
        "Audience_Rating": [9.0, 3.0],
    })
    out = F.add_director_history(df)
    assert out.loc[1, "director_prior_film_count"] == 0  # the 2010 film has no earlier film
    assert out.loc[0, "director_mean_prior_rating"] == 3.0


def test_post_release_engagement_never_a_predictor():
    predictors = F.NUMERIC_PREDICTORS + F.BINARY_PREDICTORS + F.CATEGORICAL_PREDICTORS
    for leaky in ["Total_Votes", "Popularity_Score", "roi", "profit", "is_profitable", "Revenue_2025usd"]:
        assert leaky not in predictors


def test_genre_count_is_not_a_predictor_because_it_equals_the_flag_sum():
    df = pd.DataFrame({"Genres": ["Action, Drama", "Comedy", None]})
    out = F.add_genre_features(df)
    flags = [c for c in out.columns if c.startswith("genre_") and c != "genre_count"]
    assert (out[flags].sum(axis=1) == out["genre_count"]).all()
    assert "genre_count" not in F.NUMERIC_PREDICTORS


def test_genre_flags_ignore_label_order():
    a = F.add_genre_features(pd.DataFrame({"Genres": ["Action, Adventure"]}))
    b = F.add_genre_features(pd.DataFrame({"Genres": ["Adventure, Action"]}))
    cols = [c for c in a.columns if c.startswith("genre_")]
    assert a[cols].equals(b[cols])


def test_roi_and_profitability_missing_when_financials_missing():
    df = pd.DataFrame({"Budget": [1e7, np.nan, 1e7], "Worldwide_Revenue": [3e7, 5e7, 5e6]})
    out = F.add_financial_features(df)
    assert out["roi"].iloc[0] == 3.0
    assert pd.isna(out["is_profitable"].iloc[1])
    assert bool(out["is_profitable"].iloc[0])
    assert not bool(out["is_profitable"].iloc[2])
