# %% [markdown]
# # 01 — Data audit
#
# First look at both raw files, exactly as stored. Nothing is cleaned or
# dropped here; the point is to measure every defect so that Chapter 2 can
# handle each one deliberately. All counts printed below are written to
# `report/stats/ch01_audit.json` and quoted in the report from there.
#
# **Datasets**
# - `movies_eda_checkpoint_2.csv` — primary, scraped from the TMDB API (has budget/revenue)
# - `top10K-TMDB-movies.csv` — secondary, from Kaggle (`ahsanaseer/top-rated-tmdb-movies-10k`)

# %%
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.load import load_primary, load_secondary
from src.reporting import fmt_int, write_stats, write_table

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

stats = {}

# %% [markdown]
# ## Primary dataset, as stored
#
# Loaded with `zero_to_nan=False`: budgets and revenues appear exactly as
# TMDB serves them, zeros included.

# %%
df = load_primary(zero_to_nan=False)
stats["primary_rows"], stats["primary_cols"] = df.shape
df.shape

# %%
df.info()

# %%
df.head()

# %%
df.describe(include="all").T

# %% [markdown]
# ## Missing values by column
#
# True nulls only — the zero-coded missing financials are counted separately below.
# `Release_Date` is stored as `M/D/YYYY` except for two 1890s Lumière shorts
# stored as ISO `YYYY-MM-DD`; the loader parses both, leaving 3 genuine nulls.

# %%
missing = pd.DataFrame(
    {
        "n_missing": df.isnull().sum(),
        "pct_missing": (df.isnull().mean() * 100).round(2),
    }
).sort_values("n_missing", ascending=False)
stats["primary_null_release_date"] = int(df["Release_Date"].isnull().sum())
stats["primary_null_genres"] = int(df["Genres"].isnull().sum())
stats["primary_null_production_company"] = int(df["Production_Company"].isnull().sum())
stats["primary_null_production_country"] = int(df["Production_Country"].isnull().sum())
missing

# %% [markdown]
# ## Zero-as-missing in the financial columns
#
# TMDB stores *unknown* budget or revenue as `0`, not null. Treating those
# zeros as real values would poison every financial statistic, so Chapter 2
# converts them to `NaN`. Here we just count them.

# %%
zero_budget = int((df["Budget"] == 0).sum())
zero_revenue = int((df["Worldwide_Revenue"] == 0).sum())
both_positive = int(((df["Budget"] > 0) & (df["Worldwide_Revenue"] > 0)).sum())
budget_only = int(((df["Budget"] > 0) & (df["Worldwide_Revenue"] == 0)).sum())

stats.update(
    zero_budget=zero_budget,
    zero_revenue=zero_revenue,
    both_financials_positive=both_positive,
    budget_but_zero_revenue=budget_only,
)
print(f"zero budget:               {zero_budget:>6,}")
print(f"zero revenue:              {zero_revenue:>6,}")
print(f"both budget & revenue > 0: {both_positive:>6,}")
print(f"budget > 0, revenue == 0:  {budget_only:>6,}")

# %% [markdown]
# How badly would the zeros bias a naive mean? Compare the mean budget over
# all rows against the mean over rows with a recorded (non-zero) budget.

# %%
mean_with_zeros = df["Budget"].mean()
mean_positive = df.loc[df["Budget"] > 0, "Budget"].mean()
stats["mean_budget_with_zeros"] = round(float(mean_with_zeros))
stats["mean_budget_positive_only"] = round(float(mean_positive))
print(f"mean budget incl. zeros: ${mean_with_zeros:>13,.0f}")
print(f"mean budget, budget > 0: ${mean_positive:>13,.0f}")
print(f"understatement:          {(1 - mean_with_zeros / mean_positive) * 100:.1f}%")

# %% [markdown]
# ## Implausible values
#
# Budgets or revenues between \$1 and \$999 are data-entry errors or figures
# recorded in thousands; a zero runtime is impossible for a released film.

# %%
tiny_budget = int(df["Budget"].between(1, 999).sum())
tiny_revenue = int(df["Worldwide_Revenue"].between(1, 999).sum())
zero_runtime = int((df["Runtime_Mins"] == 0).sum())
stats.update(
    budget_1_to_999=tiny_budget,
    revenue_1_to_999=tiny_revenue,
    zero_runtime=zero_runtime,
    runtime_max=int(df["Runtime_Mins"].max()),
    runtime_median=float(df["Runtime_Mins"].median()),
)
print(f"budget in [1, 999]:  {tiny_budget}")
print(f"revenue in [1, 999]: {tiny_revenue}")
print(f"runtime == 0:        {zero_runtime}")
df.loc[df["Budget"].between(1, 999), ["Title", "Release_Year", "Budget", "Worldwide_Revenue"]]

# %% [markdown]
# ## Unreleased and near-future films
#
# Revenue for films dated after 2025 is necessarily incomplete; Chapter 2
# excludes them from all revenue and ROI analysis.

# %%
future = int((df["Release_Year"] > 2025).sum())
stats["future_films"] = future
stats["year_min"] = int(df["Release_Year"].min())
stats["year_max"] = int(df["Release_Year"].max())
print(f"films with Release_Year > 2025: {future}")
df.loc[df["Release_Year"] > 2025, "Release_Year"].value_counts().sort_index()

# %% [markdown]
# ## Duplicates
#
# Exact duplicate rows are errors. Repeated titles are mostly legitimate
# remakes (different years), so deduplication must key on title **plus** year.

# %%
exact_dups = int(df.duplicated().sum())
title_dups = int(df["Title"].duplicated().sum())
title_year_dups = int(df.duplicated(subset=["Title", "Release_Year"]).sum())
stats.update(
    exact_duplicate_rows=exact_dups,
    duplicated_titles=title_dups,
    duplicated_title_year=title_year_dups,
)
print(f"exact duplicate rows:        {exact_dups}")
print(f"repeated titles:             {title_dups}")
print(f"repeated (title, year) pairs: {title_year_dups}")

# %%
# A few repeated titles, to show they are remakes, not errors
rep = df[df["Title"].duplicated(keep=False)].sort_values(["Title", "Release_Year"])
rep[["Title", "Release_Year", "Director"]].head(12)

# %% [markdown]
# ## Category hygiene
#
# `Content_Rating` has redundant levels: `Unrated` and `NR` mean the same
# thing, and one film carries a stray `"PG-13 "` with a trailing space.

# %%
cr = df["Content_Rating"].value_counts(dropna=False)
stats["content_rating_unrated"] = int(cr.get("Unrated", 0))
stats["content_rating_nr"] = int(cr.get("NR", 0))
stats["content_rating_stray_pg13"] = int((df["Content_Rating"] == "PG-13 ").sum())
cr

# %%
df["Original_Language"].value_counts().head(10)

# %%
stats["n_english"] = int((df["Original_Language"] == "en").sum())
stats["n_languages"] = int(df["Original_Language"].nunique())

# %% [markdown]
# ## Vote filter and rating range
#
# The minimum vote count tells us the dataset is already filtered to films
# with a real audience — survivorship that limits every conclusion.

# %%
stats["total_votes_min"] = int(df["Total_Votes"].min())
stats["audience_rating_min"] = float(df["Audience_Rating"].min())
stats["audience_rating_max"] = float(df["Audience_Rating"].max())
stats["audience_rating_median"] = float(df["Audience_Rating"].median())
df[["Total_Votes", "Audience_Rating", "Popularity_Score"]].describe()

# %% [markdown]
# ## Skew of the financial and engagement columns
#
# All far above zero — these variables need log scales for any readable plot.

# %%
num_cols = ["Budget", "Worldwide_Revenue", "Runtime_Mins", "Audience_Rating", "Total_Votes", "Popularity_Score"]
pd.DataFrame({"skew": df[num_cols].skew(), "kurtosis": df[num_cols].kurt()}).round(2)

# %% [markdown]
# ## Secondary dataset (Kaggle)

# %%
df2 = load_secondary()
stats["secondary_rows"], stats["secondary_cols"] = df2.shape
df2.info()

# %%
df2.head()

# %% [markdown]
# Overlap with the primary file, matched on exact title. This is the basis
# for the three permitted uses of this file: cross-source validation of
# ratings/popularity, recovering the TMDB `id` as a join key, and filling a
# handful of missing genres and overviews. The two files are **never**
# concatenated — they are overlapping samples of the same population.

# %%
overlap_exact = len(set(df["Title"]) & set(df2["title"]))
norm1 = set(df["Title"].str.strip().str.casefold().dropna())
norm2 = set(df2["title"].str.strip().str.casefold().dropna())
overlap_norm = len(norm1 & norm2)
stats["title_overlap_exact"] = overlap_exact
stats["title_overlap_normalised"] = overlap_norm
print(f"unique titles in primary:               {df['Title'].nunique():,}")
print(f"unique titles in secondary:             {df2['title'].nunique():,}")
print(f"titles in both (exact match):           {overlap_exact:,}")
print(f"titles in both (trimmed, case-folded):  {overlap_norm:,}")

# %% [markdown]
# ## Schema tables for the report (Chapter 1)

# %%
def schema(frame):
    return pd.DataFrame(
        {
            "column": frame.columns,
            "dtype": [str(t) for t in frame.dtypes],
            "non-null": [fmt_int(v) for v in frame.notnull().sum().values],
            "unique": [fmt_int(v) for v in frame.nunique().values],
        }
    )

write_table(schema(df), "tab1_1_primary_schema", align="llrr")
write_table(schema(df2), "tab1_2_secondary_schema", align="llrr")
schema(df)

# %% [markdown]
# ## Write the audit statistics

# %%
out = write_stats("ch01_audit", stats)
print(f"{len(stats)} statistics written to {out.relative_to(ROOT)}")
stats

# %% [markdown]
# ## Audit summary
#
# | Defect | Measured | Handled in |
# |---|---|---|
# | Zero-coded missing financials | see `zero_budget` / `zero_revenue` above; only `both_financials_positive` rows have both | Ch. 2 |
# | Implausible values | budgets/revenues in \$1–999, one zero runtime | Ch. 2 |
# | Future films | `future_films` rows dated after 2025 | Ch. 2 (excluded from revenue/ROI) |
# | Duplicates | exact duplicate rows; repeated titles are mostly remakes | Ch. 2 (dedupe on title + year) |
# | Category mess | `Unrated` vs `NR`, stray `"PG-13 "` | Ch. 2 |
# | Multi-label strings | Genres, companies, countries, actors | Ch. 2 / Ch. 4 |
# | Heavy right skew | all financial/engagement columns | log scales throughout |
# | Survivorship | minimum vote count ≫ 0 | limitations, Ch. 6 |
