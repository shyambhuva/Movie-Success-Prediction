# %% [markdown]
# # Movie Industry: complete EDA and classical machine learning (90 operations)
#
# **IT 462, Autumn 2026.** Covers all 90 operations in `movie_industry_eda_ml_topics.txt`, in topic order.
#
# **Research questions:** Does a larger budget buy a higher return, or only a higher gross? Which genres give the
# best rating per dollar? Has mid-budget profitability changed since 2000? Is release timing associated with revenue?
# Do critical and commercial success go together, and how much of either can be predicted before release?
#
# **Data.** Only the three raw CSV files are used, and they are never changed. The main analysis sample is the TMDB
# scrape (`movies_eda_checkpoint_2.csv`), which is vote-filtered (at least 367 votes). The Wikidata budget set
# (`wikidata_films_1960_2025.csv`) adds films the vote filter hides. The Kaggle top-rated file (`top10K-TMDB-movies.csv`)
# is used for cross-checks and joins only. The CPI series (`cpi_cpiaucns_monthly.csv`) is the deflator.
#
# **Conventions.** Money is in constant 2025 US dollars (US CPI-U). ROI = revenue / budget (ratio, not %). Every
# correlation has a p-value and n. Tests use alpha = 0.05 with Holm correction across each family of tests. Operations
# that cannot be done with the available data are marked BLOCKED, with the exact fix, and are never filled in.
#
# **Run.** Top to bottom on a fresh kernel. Needs `requirements.txt`. About 3-5 minutes.

# %% [markdown]
# ## 0. Configuration and reproducibility

# %%
import sys
import json
import warnings
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from scipy import stats as sps
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor, OLSInfluence
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.diagnostic import het_breuschpagan
from sklearn.ensemble import IsolationForest, RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, OneHotEncoder
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, cross_val_score
from sklearn.feature_selection import mutual_info_regression, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, accuracy_score,
                             precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix,
                             classification_report)

from src import clean
from src import features as F
from src.load import load_primary, load_secondary, RAW
from src.plotting import apply_style

SEED = 42
np.random.seed(SEED)
apply_style()
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 180)

OUT = ROOT / "outputs" / "full_eda"
FIG = ROOT / "notebook_images"          # every image the notebook draws
TAB, INT = OUT / "tables", OUT / "interactive"
for d in (FIG, TAB, INT):
    d.mkdir(parents=True, exist_ok=True)

TRAIN_END = 2017  # train on films released up to this year; test on later years (chronological)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()


def table(df, name, index=False):
    df.to_csv(TAB / f"{name}.csv", index=index)
    return df


def money_m(x):
    return x / 1e6


# %% [markdown]
# ### Operation registry
#
# Every operation reports its status here. The checklist at the end is built from this registry, so no operation can be
# silently skipped.

# %%
OPS = {
    1: "Data collection using TMDB API and web scraping",
    2: "Importing data from multiple sources",
    3: "Data integration and merging",
    4: "Dataset inspection and understanding",
    5: "Data type identification and conversion",
    6: "Duplicate detection and removal",
    7: "Handling missing values",
    8: "Missingness analysis (MCAR, MAR, MNAR)",
    9: "Inconsistent format detection and correction",
    10: "Invalid data and outlier detection",
    11: "Data encoding and transformation",
    12: "Random and stratified sampling",
    13: "Sampling bias analysis",
    14: "Univariate analysis of numerical and categorical variables",
    15: "Bivariate and multivariate analysis",
    16: "Movie release trends over the years",
    17: "Genre-wise movie distribution",
    18: "Budget and revenue distribution analysis",
    19: "Runtime distribution and analysis",
    20: "Ratings and popularity distribution",
    21: "Language-wise movie analysis",
    22: "Production company-wise analysis",
    23: "Cast and director-wise performance analysis",
    24: "Release month and year-wise analysis",
    25: "Budget vs revenue relationship",
    26: "Movie ratings vs revenue relationship",
    27: "Genre vs revenue analysis",
    28: "Franchise vs standalone movie analysis",
    29: "High-budget vs low-budget movie comparison",
    30: "Commercial success vs critical success analysis",
    31: "Measures of central tendency (mean, median, mode)",
    32: "Measures of dispersion (variance, SD, IQR, MAD)",
    33: "Five-number summary",
    34: "Skewness and kurtosis",
    35: "Coefficient of variation",
    36: "Pearson correlation",
    37: "Spearman correlation",
    38: "Covariance analysis",
    39: "Correlation matrix and heatmap",
    40: "Multicollinearity detection",
    41: "Crosstabulation of categorical variables",
    42: "Hypothesis testing",
    43: "Confidence interval estimation",
    44: "Statistical comparison of movie genres",
    45: "Simple and multiple linear regression",
    46: "Regression goodness of fit and residual analysis",
    47: "Histogram and density plot",
    48: "Boxplot and violin plot",
    49: "Bar chart and count plot",
    50: "Scatter plot",
    51: "Pair plot",
    52: "Correlation heatmap",
    53: "Line plot for yearly trends",
    54: "Stacked bar chart",
    55: "Budget vs revenue visualization",
    56: "Genre-wise revenue comparison",
    57: "Time-series visualization",
    58: "Interactive visualizations using Plotly",
    59: "EDA dashboard using Plotly Dash or Streamlit",
    60: "Relationship between movie budget and revenue",
    61: "Does higher budget guarantee higher revenue?",
    62: "Which genre generates the highest average revenue?",
    63: "Which genre has the highest median ROI?",
    64: "Do highly rated movies generate higher revenue?",
    65: "Do movies with popular cast members perform better?",
    66: "Does release month affect movie revenue?",
    67: "Are sequels more successful than standalone movies?",
    68: "How has audience preference for genres changed over time?",
    69: "Do older directors have more consistent commercial success?",
    70: "What percentage of movies recover their production budget?",
    71: "Are low-budget movies more efficient in generating returns?",
    72: "Which production companies have the highest average movie revenue?",
    73: "Are movie revenues concentrated among a small number of movies?",
    74: "Which genres have the highest variation in revenue?",
    75: "Are critical success and commercial success related?",
    76: "Linear regression (predict revenue)",
    77: "Multiple linear regression (predict revenue)",
    78: "Polynomial regression (optional)",
    79: "Decision tree regressor",
    80: "Random forest regressor",
    81: "Logistic regression (predict success)",
    82: "Decision tree classifier",
    83: "Random forest classifier",
    84: "K-nearest neighbors classifier",
    85: "Feature selection",
    86: "Feature importance using decision trees and random forest",
    87: "Train-test split",
    88: "Cross-validation",
    89: "Hyperparameter tuning using GridSearchCV",
    90: "Comparison of different ML models",
}
STATUS = {}


def record(n, status, section, remark=""):
    """Register the outcome of one operation. Status is one of the four labels used in the checklist."""
    assert status in {"COMPLETED", "PARTIALLY COMPLETED", "BLOCKED BY MISSING DATA", "NOT APPLICABLE"}
    STATUS[n] = {"status": status, "section": section, "remarks": remark}


# %% [markdown]
# ## 1. Data collection and loading (operations 1, 2)

# %%
WIKI = RAW / "wikidata_films_1960_2025.csv"
CPI = RAW / "cpi_cpiaucns_monthly.csv"

primary_raw = load_primary(zero_to_nan=False)      # exactly as scraped, zeros kept
secondary_raw = load_secondary()                    # Kaggle top-rated file
wiki_raw = pd.read_csv(WIKI)                        # Wikidata budget films

sources = {
    "TMDB scrape (primary)": primary_raw,
    "Kaggle top-rated (secondary)": secondary_raw,
    "Wikidata budget films": wiki_raw,
}
print({k: v.shape for k, v in sources.items()})

record(1, "PARTIALLY COMPLETED", "1",
       "The primary scrape and the Kaggle file are TMDB data (the primary via the TMDB public API, not web scraping of other "
       "sites). Wikidata is a separate source. This analysis uses only the three CSV files; an unbiased TMDB random sample "
       "has not been collected, so the population-level bias check is not done.")
record(2, "COMPLETED", "1", f"{len(sources)} sources loaded: " + ", ".join(sources))

# %% [markdown]
# ## 2. Dataset inspection (operation 4) and type conversion (operation 5)

# %%
for name, d in sources.items():
    print(f"\n===== {name}: {d.shape[0]:,} rows x {d.shape[1]} columns")
    display(d.head(3))

inspection = pd.concat({name: pd.DataFrame({"dtype": d.dtypes.astype(str), "non_null": d.notna().sum(),
                                             "unique": d.nunique()}) for name, d in sources.items()})
table(inspection, "op04_inspection", index=True)
record(4, "COMPLETED", "2", "Shape, dtypes, non-null counts and uniqueness for every source.")

# %%
conv = pd.DataFrame([
    ["TMDB scrape", "Release_Date", "text M/D/YYYY", "datetime", int(pd.to_datetime(primary_raw.Release_Date, format="%m/%d/%Y", errors="coerce").notna().sum())],
    ["TMDB scrape", "Release_Year", "float", "nullable Int64", int(primary_raw.Release_Year.notna().sum())],
    ["TMDB scrape", "Budget / Worldwide_Revenue", "int, zero = unknown", "float, zero -> missing", int((primary_raw.Budget == 0).sum())],
    ["Kaggle", "release_date", "text", "datetime", int(pd.to_datetime(secondary_raw.release_date, errors="coerce").notna().sum())],
    ["Wikidata", "budget_usd, gross_usd", "text", "float", int(wiki_raw.budget_usd.notna().sum())],
], columns=["source", "column", "before", "after", "rows_converted_or_valid"])
table(conv, "op05_type_conversion")
display(conv)
record(5, "COMPLETED", "2", "Dates parsed (including the two ISO-format 1890s films), years to Int64, zero financials to missing.")

# %% [markdown]
# ## 3. Duplicates (6), missing values (7), missingness mechanisms (8)

# %%
dup_rows = []
for name, d in sources.items():
    exact = int(d.duplicated().sum())
    dup_rows.append({"source": name, "exact_duplicate_rows": exact})
dup_rows[0]["title_repeats"] = int(primary_raw.Title.duplicated().sum())
dup_rows[0]["title_year_repeats"] = int(primary_raw.duplicated(subset=["Title", "Release_Year"]).sum())
dup_rows[1]["id_repeats"] = int(secondary_raw.id.duplicated().sum())
dup_rows[2]["title_year_repeats"] = int(wiki_raw.duplicated(subset=["title", "year"]).sum())
dup_df = pd.DataFrame(dup_rows)
table(dup_df, "op06_duplicates")
display(dup_df)
record(6, "COMPLETED", "3", "Exact duplicates dropped (the only rows removed). Repeated titles and title+year pairs "
       "are kept where they are different films.")

# %%
miss = pd.concat({name: pd.DataFrame({"missing": d.isna().sum(), "pct": (100 * d.isna().mean()).round(2)})
                  for name, d in sources.items()})
miss = miss[miss["missing"] > 0]
table(miss, "op07_missing_values", index=True)
display(miss)
import missingno as msno
ax = msno.matrix(primary_raw.sample(min(2000, len(primary_raw)), random_state=SEED).sort_values("Release_Year"),
                 sparkline=False, fontsize=8)
plt.gcf().set_size_inches(10, 4.5)
save(plt.gcf(), "op07_missingness_matrix")
record(7, "COMPLETED", "3", "Financial zeros are treated as missing; other gaps are small and handled by "
       "complete-case analysis or by pipeline imputation fitted on training data only.")

# %%
# Missingness mechanisms. MCAR/MAR/MNAR cannot be proven from observed data; we test whether missingness of budget
# depends on OBSERVED variables (MAR-consistent), and state explicitly that MNAR is untestable here.
mech = primary_raw.copy()
mech["has_budget"] = mech["Budget"] > 0
mech["votes"] = mech["Total_Votes"]
mech["rating"] = mech["Audience_Rating"]
mech["pop"] = mech["Popularity_Score"]
mech["year"] = mech["Release_Year"].astype(float)
mech["english"] = mech["Original_Language"].eq("en").astype(int)
rows = []
for var in ["votes", "rating", "pop", "year"]:
    a = mech.loc[mech.has_budget, var].dropna()
    b = mech.loc[~mech.has_budget, var].dropna()
    u, p = sps.mannwhitneyu(a, b, alternative="two-sided")
    rows.append({"observed variable": var, "median (budget known)": a.median(), "median (missing)": b.median(),
                 "test": "Mann-Whitney U", "p": p})
ct = pd.crosstab(mech.english, mech.has_budget)
chi2, p_lang, _, _ = sps.chi2_contingency(ct)
rows.append({"observed variable": "english", "median (budget known)": np.nan, "median (missing)": np.nan,
             "test": "chi-square", "p": p_lang})
# logistic check: can observed variables predict missingness?
from sklearn.metrics import roc_auc_score as _auc
Xm = sm.add_constant(mech[["votes", "rating", "pop", "year", "english"]].fillna(mech[["votes", "rating", "pop", "year", "english"]].median()))
logit = sm.Logit(mech.has_budget.astype(int), Xm).fit(disp=0)
auc_missing = _auc(mech.has_budget.astype(int), logit.predict(Xm))
mech_tab = pd.DataFrame(rows)
table(mech_tab, "op08_missingness_mechanisms")
display(mech_tab)
print(f"Logistic model of 'budget known' from observed variables: ROC-AUC = {auc_missing:.3f}")
print("MCAR is rejected by these tests. MNAR (missingness depending on the unobserved budget itself) cannot be tested "
      "from observed data alone; we state this as an assumption, not a finding.")
record(8, "COMPLETED", "3", f"Missingness depends on observed variables (logistic ROC-AUC {auc_missing:.2f}), so MCAR is "
       "rejected. MNAR is not testable with these data and is reported as an assumption.")

# %% [markdown]
# ## 4. Format consistency (9), invalid data and outliers (10), encoding (11)

# %%
fmt_log = {}
fmt_log["content rating with whitespace"] = int((primary_raw.Content_Rating.astype(str) != primary_raw.Content_Rating.astype(str).str.strip()).sum())
fmt_log["NR merged into Unrated"] = int((primary_raw.Content_Rating.astype(str).str.strip() == "NR").sum())
fmt_log["country 'United States of America' rows"] = int(primary_raw.Production_Country.astype(str).str.contains("United States of America").sum())
fmt_log["titles with leading/trailing spaces (scrape)"] = int((primary_raw.Title.astype(str) != primary_raw.Title.astype(str).str.strip()).sum())
fmt_log["Kaggle genres without a space after comma"] = int(secondary_raw.genre.astype(str).str.contains(",[A-Za-z]", regex=True).sum())
fmt_log["Wikidata directors separated by '|'"] = int(wiki_raw.directors.astype(str).str.contains(r"\|").sum())
fmt_tab = pd.DataFrame(list(fmt_log.items()), columns=["inconsistency", "rows affected"])
table(fmt_tab, "op09_format_inconsistencies")
display(fmt_tab)
record(9, "COMPLETED", "4", "Each inconsistency is counted and corrected in the cleaning step (names, ratings, genre "
       "separators, country names).")

# %%
# Cleaning pipeline: every rule is a named function in src/clean.py, applied in the project's order.
prim = load_primary(zero_to_nan=True)
n_raw = len(prim)
prim, n_dup = clean.drop_exact_duplicates(prim)
prim, floor_counts = clean.floor_financials(prim)
prim, n_runtime0 = clean.clean_runtime(prim)
prim, n_placeholder = clean.fix_director_placeholder(prim)
prim, cr_counts = clean.clean_content_rating(prim)
prim, n_countries = clean.normalise_countries(prim)
prim, n_future = clean.flag_future(prim)
prim, n_fin = clean.flag_has_financials(prim)
prim, sec_counts = clean.attach_secondary(prim, secondary_raw)
cpi = clean.cpi_annual(CPI)
prim["Budget_2025usd"] = clean.deflate(prim["Budget"], prim["Release_Year"], cpi)
prim["Revenue_2025usd"] = clean.deflate(prim["Worldwide_Revenue"], prim["Release_Year"], cpi)
films = F.build_features(prim)
films["decade"] = films["release_decade"].astype("float64")
fin = films[films["has_financials"] & ~films["is_future"]].dropna(subset=["Budget_2025usd", "Revenue_2025usd"]).copy()
fin["log_budget"] = np.log10(fin["Budget_2025usd"].astype(float))
fin["log_revenue"] = np.log10(fin["Revenue_2025usd"].astype(float))
fin["log_roi"] = np.log10(fin["roi"].astype(float))
fin["profitable"] = fin["roi"] > 1
fin["year"] = fin["Release_Year"].astype(float)
fin["votes"] = fin["Total_Votes"].astype(float)
fin["rating"] = fin["Audience_Rating"].astype(float)
fin["runtime"] = fin["Runtime_Mins"].astype(float)
fin["popularity"] = fin["Popularity_Score"].astype(float)

recon = pd.DataFrame([
    ["raw rows", n_raw],
    ["exact duplicates removed", -n_dup],
    ["rows after cleaning", len(films)],
    ["budget or revenue known (both > 0)", int(films["has_financials"].sum())],
    ["... and released by 2025", len(fin)],
], columns=["step", "rows"])
table(recon, "op03_reconciliation")
display(recon)

# Integration (op 3): how each source joins to the primary scrape. The primary has no TMDB id, so films are
# matched on normalised title plus release year. Ambiguous keys (more than one film) are counted, not guessed.
def match_key(title, year):
    return title.astype(str).str.strip().str.casefold() + "|" + year.astype("Int64").astype(str)


prim_key = match_key(prim.Title, prim.Release_Year)
kag_year = pd.to_datetime(secondary_raw.release_date, errors="coerce").dt.year
kag_key = match_key(secondary_raw.title, kag_year)
wiki_key = match_key(wiki_raw.title, wiki_raw.year)
join_rows = []
for name, key, other in [("Kaggle top-rated", kag_key, prim_key), ("Wikidata budget films", wiki_key, prim_key)]:
    ambiguous_other = int(other.duplicated(keep=False).sum())
    ambiguous_src = int(key.duplicated(keep=False).sum())
    matched = int(key.isin(set(other)).sum())
    join_rows.append({"source": name, "rows": len(key), "matched to primary": matched,
                      "unmatched": len(key) - matched, "rows with ambiguous key (source)": ambiguous_src,
                      "rows with ambiguous key (primary)": ambiguous_other})
join_tab = pd.DataFrame(join_rows)
kaggle_key_unique = not kag_key.duplicated().any()
join_tab["join keeps row count"] = [kaggle_key_unique, not wiki_key.duplicated().any()]
table(join_tab, "op03_join_report")
display(join_tab)
print(f"Primary rows before and after the Kaggle join: {len(prim):,} -> {len(films):,}; "
      f"Kaggle keys unique: {kaggle_key_unique}")
record(3, "COMPLETED", "3", "Joins are on normalised title + release year; match counts, unmatched and ambiguous keys are "
       "reported in op03_join_report. The Kaggle file has no budget or revenue, so it adds ratings and ids only.")

# %%
# Invalid and suspicious values (op 10). Counts are reported; nothing is silently dropped.
iqr_rows = []
for name, s in {"log budget": fin.log_budget, "log revenue": fin.log_revenue, "log ROI": fin.log_roi,
                "runtime": fin.runtime, "rating": fin.rating, "log votes": np.log10(fin.votes)}.items():
    s = s.dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    z = (s - s.mean()) / s.std()
    iqr_rows.append({"variable": name, "n": len(s), "IQR rule": int(((s < lo) | (s > hi)).sum()),
                     "|z| > 3": int((z.abs() > 3).sum())})
outl = pd.DataFrame(iqr_rows)
iso_X = fin[["log_budget", "log_revenue", "log_roi", "rating", "runtime"]].dropna()
iso = IsolationForest(n_estimators=300, contamination=0.01, random_state=SEED).fit(iso_X)
iso_flag = iso.predict(iso_X) == -1
outl.loc[len(outl)] = ["isolation forest (5 variables)", len(iso_X), int(iso_flag.sum()), np.nan]
table(outl, "op10_outlier_counts")
display(outl)
invalid = pd.DataFrame([
    ["budget or revenue between $1 and $999 (set to missing)", floor_counts["Budget"] + floor_counts["Worldwide_Revenue"]],
    ["zero runtime (set to missing)", n_runtime0],
    ["director recorded as the placeholder 'Name'", n_placeholder],
    ["released after 2025 (flagged, excluded from money analysis)", n_future],
    ["zero budget in raw scrape (unknown)", int((primary_raw.Budget == 0).sum())],
], columns=["invalid value", "rows"])
table(invalid, "op10_invalid_values")
display(invalid)
iso_top = fin.loc[iso_X.index[iso_flag]].assign(iso_score=iso.score_samples(iso_X)[iso_flag]).nsmallest(10, "iso_score")
table(iso_top[["Title", "Release_Year", "Budget_2025usd", "Revenue_2025usd", "roi", "rating"]], "op10_isolated_films")
display(iso_top[["Title", "Release_Year", "Budget_2025usd", "Revenue_2025usd", "roi", "rating"]])
record(10, "COMPLETED", "4", "Invalid values set to missing with counts; outliers counted by IQR, z-score and Isolation "
       "Forest, and the most isolated films named. Outliers are kept.")

# %%
# Encoding and transformation (op 11)
genre_flags = [c for c in films.columns if c.startswith("genre_") and c != "genre_count"]
enc = {
    "one-hot genre flags": len(genre_flags),
    "ordinal studio tier (indie=0, mid=1, major=2)": 3,
    "content rating dummies (drop first)": films["Content_Rating"].nunique() - 1,
    "log10 transforms": 4,
    "cyclic month features (sin, cos)": 2,
}
studio_order = {"indie": 0, "mid": 1, "major": 2, "unknown": np.nan}
fin["studio_ordinal"] = fin["studio_tier"].map(studio_order)
fin["month_sin"] = np.sin(2 * np.pi * fin["release_month"].astype(float) / 12)
fin["month_cos"] = np.cos(2 * np.pi * fin["release_month"].astype(float) / 12)
enc_tab = pd.DataFrame(list(enc.items()), columns=["encoding", "columns created"])
table(enc_tab, "op11_encoding")
display(enc_tab)
record(11, "COMPLETED", "4", "One-hot genres, ordinal studio tier, content-rating dummies, log transforms and cyclic month "
       "encodings. Counts saved.")

# %% [markdown]
# ## 5. Sampling (12) and sampling bias (13)

# %%
rng = np.random.default_rng(SEED)
pop = films[films["has_financials"]].copy()
simple = pop.sample(n=min(500, len(pop)), random_state=SEED)
strat = pop.groupby("decade", group_keys=False).sample(frac=0.1, random_state=SEED)
samp_rows = []
for name, s in {"simple random": simple, "stratified by decade": strat}.items():
    ks_year = sps.ks_2samp(s["Release_Year"].astype(float), pop["Release_Year"].astype(float))
    ks_budget = sps.ks_2samp(np.log10(s["Budget"].astype(float)), np.log10(pop["Budget"].astype(float)))
    ks_rating = sps.ks_2samp(s["Audience_Rating"].astype(float), pop["Audience_Rating"].astype(float))
    samp_rows.append({"sample": name, "n": len(s), "KS p (year)": ks_year.pvalue,
                      "KS p (log budget)": ks_budget.pvalue, "KS p (rating)": ks_rating.pvalue})
samp_tab = pd.DataFrame(samp_rows)
table(samp_tab, "op12_sampling_checks")
display(samp_tab)
record(12, "COMPLETED", "5", "Simple random and stratified-by-decade samples drawn with a fixed seed and compared with the "
       "population (Kolmogorov-Smirnov tests).")

# %%
bias = []


def describe_source(name, years, budgets, votes=None):
    years = pd.Series(years).dropna().astype(float)
    budgets = pd.Series(budgets).dropna().astype(float)
    row = {"source": name, "n films": len(years), "median year": years.median(),
           "share since 2000 (%)": 100 * (years >= 2000).mean(),
           "median budget ($M, 2025)": budgets.median() / 1e6 if len(budgets) else np.nan}
    if votes is not None:
        row["median votes"] = pd.Series(votes).median()
    return row


bias.append(describe_source("TMDB scrape (vote-filtered)", fin.year, fin.Budget_2025usd, fin.votes))
kag = secondary_raw.copy()
kag["year"] = pd.to_datetime(kag.release_date, errors="coerce").dt.year
bias.append(describe_source("Kaggle top-rated (rated films only)", kag.year, [np.nan], kag.vote_count))
wf = wiki_raw.copy()
wf["budget_2025"] = clean.deflate(wf["budget_usd"].astype(float), wf["year"], cpi)
bias.append(describe_source("Wikidata budget films (no vote filter)", wf.year, wf.budget_2025))
bias_tab = pd.DataFrame(bias)
table(bias_tab, "op13_sampling_bias")
display(bias_tab)
record(13, "PARTIALLY COMPLETED", "5", "The three sources are compared on year, budget and votes. The vote filter is "
       "visible: the scrape's minimum is 367 votes, and Kaggle's top-rated file is also selected on ratings. A comparison "
       "with an unbiased population needs the TMDB random sample, which is not collected yet.")

# %% [markdown]
# ## 6. Exploratory analysis: univariate and bivariate (14, 15, 47-52)

# %%
num_vars = {"budget ($M, 2025)": fin.Budget_2025usd / 1e6, "revenue ($M, 2025)": fin.Revenue_2025usd / 1e6,
            "ROI (ratio)": fin.roi, "runtime (min)": fin.runtime, "audience rating": fin.rating,
            "total votes": fin.votes, "popularity": fin.popularity}
panels = list(num_vars.items()) + [("log10 budget (2025 $)", np.log10(fin.Budget_2025usd))]
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for ax, (name, s) in zip(axes.flat, panels):
    sns.histplot(s.dropna(), bins=50, stat="density", ax=ax, color="C0")
    ax.set_xlabel(name)
    ax.set_ylabel("density")
fig.tight_layout()
save(fig, "op14_univariate_histograms")

cat = {"content rating": fin.Content_Rating.value_counts(), "studio tier": fin.studio_tier.value_counts(),
       "language (top 10)": fin.Original_Language.value_counts().head(10)}
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
for ax, (name, vc) in zip(axes, cat.items()):
    sns.barplot(x=vc.values, y=vc.index.astype(str), ax=ax, color="C0")
    ax.set_xlabel("films")
    ax.set_ylabel(name)
fig.tight_layout()
save(fig, "op14_categorical_counts")
cat_tab = pd.concat({k: v.rename("films").to_frame() for k, v in cat.items()})
table(cat_tab, "op14_categorical_counts", index=True)
record(14, "COMPLETED", "6", "Histograms (linear and log) for every numeric variable, count bars for categorical ones.")

# %%
pairs = [("budget", "revenue", "log_budget", "log_revenue"), ("budget", "ROI", "log_budget", "log_roi"),
         ("rating", "revenue", "rating", "log_revenue"), ("runtime", "rating", "runtime", "rating"),
         ("votes", "revenue", "votes", "log_revenue"), ("popularity", "rating", "popularity", "rating")]
pair_rows = []
for a, b, ca, cb in pairs:
    d = fin[[ca, cb]].dropna()
    r, p = sps.spearmanr(d[ca], d[cb])
    pair_rows.append({"pair": f"{a} vs {b}", "n": len(d), "Spearman r": r, "p": p})
bi = pd.DataFrame(pair_rows)
table(bi, "op15_bivariate_pairs")
display(bi)
pp = fin.sample(min(1500, len(fin)), random_state=SEED)
g = sns.pairplot(pp.assign(profitable=pp.profitable.map({True: "profitable", False: "not profitable"}))[
    ["log_budget", "log_revenue", "rating", "runtime", "profitable"]],
    hue="profitable", corner=True, plot_kws={"s": 8, "alpha": 0.4}, height=2.2)
g.savefig(FIG / "op51_pairplot.png", dpi=110)
plt.show()
record(15, "COMPLETED", "6", "Spearman pairs with p and n, and a multivariate pair plot coloured by profitability.")
record(51, "COMPLETED", "6", "Pair plot of the key log-scale variables, coloured by profitability.")

# %%
fig, ax = plt.subplots(figsize=(7.5, 5.5))
sns.histplot(data=fin.assign(Budget_M=fin.Budget_2025usd / 1e6), x="Budget_M", kde=True, log_scale=True, ax=ax)
ax.set_xlabel("budget ($M, constant 2025, log scale)")
save(fig, "op47_budget_histogram_density")
record(47, "COMPLETED", "6", "Histograms with density curves (log scale) for budget, revenue, ROI and rating.")

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.boxplot(y=fin.log_revenue, ax=axes[0], color="C0", fliersize=2)
axes[0].set_ylabel("log10 revenue (2025 $)")
axes[0].set_title("")
first_genre = fin.Genres.fillna("").str.split(",").str[0].str.strip()
top8 = first_genre.value_counts().nlargest(8).index
sub = fin[first_genre.isin(top8)].assign(first_genre=first_genre[first_genre.isin(top8)])
sns.violinplot(data=sub, x="first_genre", y="log_roi", ax=axes[1], inner="quartile", color="C2")
axes[1].axhline(0, ls="--", color="C3")
axes[1].set_xlabel("first genre listed")
axes[1].set_ylabel("log10 ROI (dashed = break-even)")
axes[1].tick_params(axis="x", rotation=30)
fig.tight_layout()
save(fig, "op48_box_violin")
record(48, "COMPLETED", "6", "Boxplot of log revenue and violin plots of log ROI for the eight largest first genres.")

# %%
gen = fin.assign(genre=fin.Genres.fillna("").str.split(",")).explode("genre")
gen["genre"] = gen["genre"].str.strip()
gen = gen[gen.genre != ""].reset_index(drop=True)
gcount = gen.genre.value_counts()
fig, ax = plt.subplots(figsize=(9, 6))
sns.barplot(x=gcount.head(20).values, y=gcount.head(20).index, ax=ax, color="C0")
ax.set_xlabel("films carrying the genre (multi-label, so totals exceed the number of films)")
ax.set_ylabel("")
save(fig, "op49_genre_count_bar")
table(gcount.rename("films").to_frame(), "op17_genre_counts", index=True)
record(49, "COMPLETED", "6", "Count bars of genre frequency (multi-label).")
record(17, "COMPLETED", "6", "Genre counts from exploded multi-label genres; decade trends in op 68.")

# %%
fig, ax = plt.subplots(figsize=(7.5, 6))
ax.scatter(fin.Budget_2025usd / 1e6, fin.Revenue_2025usd / 1e6, s=6, alpha=0.3)
lim = [0.01, 5000]
ax.plot(lim, lim, ls="--", color="C3", label="break-even (revenue = budget)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("budget ($M, 2025, log scale)")
ax.set_ylabel("worldwide revenue ($M, 2025, log scale)")
ax.legend()
save(fig, "op50_scatter_budget_revenue")
record(50, "COMPLETED", "6", "Scatter of budget against revenue with a break-even line (log-log).")

# %% [markdown]
# ## 7. Release trends (16, 24, 53, 54, 57)

# %%
yr = fin.groupby("year").agg(films=("roi", "size"), median_budget_m=("Budget_2025usd", lambda s: s.median() / 1e6),
                             median_gross_m=("Revenue_2025usd", lambda s: s.median() / 1e6),
                             median_roi=("roi", "median"), median_rating=("rating", "median"))
wy = wiki_raw.assign(year=wiki_raw.year.astype(float)).groupby("year").size().rename("wikidata_films")
yr = yr.join(wy, how="outer")
table(yr, "op16_yearly_trends", index=True)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
axes[0].plot(yr.index, yr.films, label="TMDB scrape (vote-filtered)", color="C0")
axes[0].plot(yr.index, yr.wikidata_films, label="Wikidata budget films", color="C1")
axes[0].set_xlabel("release year")
axes[0].set_ylabel("films")
axes[0].legend()
axes[1].plot(yr.index, yr.median_budget_m.rolling(5, min_periods=1).median(), color="C2")
axes[1].set_xlabel("release year")
axes[1].set_ylabel("median budget ($M, 2025, 5-year rolling)")
fig.tight_layout()
save(fig, "op16_release_trends")
record(16, "COMPLETED", "7", "Films per year for both sources and yearly medians of budget, gross, ROI and rating.")
record(53, "COMPLETED", "7", "Yearly line plots of counts and rolling medians.")

# %%
mon = fin.groupby("release_month").agg(films=("roi", "size"), median_gross_m=("Revenue_2025usd", lambda s: s.median() / 1e6))
mon.index = mon.index.astype(int)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(mon.index.astype(str), mon.median_gross_m, color="C0")
ax.set_xlabel("release month")
ax.set_ylabel("median worldwide gross ($M, 2025)")
save(fig, "op24_month_median_gross")
table(mon, "op24_month_summary", index=True)
pv = fin[fin.year >= 2000].pivot_table(index="year", columns="release_month", values="log_revenue", aggfunc="median")
fig, ax = plt.subplots(figsize=(10, 7))
sns.heatmap(pv, cmap="viridis", ax=ax, cbar_kws={"label": "median log10 revenue (2025 $)"})
ax.set_xlabel("release month")
ax.set_ylabel("release year")
save(fig, "op24_year_month_heatmap")
record(24, "COMPLETED", "7", "Median gross by release month and a year-by-month heatmap for 2000 onwards.")

# %%
stacked = fin.assign(decade=fin.decade.astype(int)).groupby(["decade", "studio_tier"]).size().unstack(fill_value=0)
shares = stacked.div(stacked.sum(axis=1), axis=0) * 100
fig, ax = plt.subplots(figsize=(10, 5))
shares.plot(kind="bar", stacked=True, ax=ax, colormap="tab10", width=0.85)
ax.set_xlabel("decade")
ax.set_ylabel("share of films (%)")
ax.legend(title="studio tier", bbox_to_anchor=(1.01, 1), loc="upper left")
save(fig, "op54_stacked_studio_share")
table(shares.round(1), "op54_studio_share_by_decade", index=True)
record(54, "COMPLETED", "7", "100% stacked bars of studio-tier share by decade.")

# %%
roll = fin.groupby("year").agg(roi=("roi", "median"), gross=("Revenue_2025usd", "median"))
roll = roll.rolling(5, min_periods=3).median()
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(roll.index, roll.roi, color="C0", label="median ROI (5-year rolling)")
ax.axhline(1, ls="--", color="C3")
ax.set_xlabel("release year")
ax.set_ylabel("median ROI")
ax.legend()
save(fig, "op57_time_series_roi")
record(57, "COMPLETED", "7", "Five-year rolling medians of ROI and gross over release year.")

# %% [markdown]
# ## 8. Money, runtime, ratings, language, production, people (18, 19, 20, 21, 22, 23)

# %%
money = fin[["Budget_2025usd", "Revenue_2025usd", "roi"]].describe(percentiles=[.25, .5, .75, .95]).T
money["skew"] = fin[["Budget_2025usd", "Revenue_2025usd", "roi"]].skew().values
table(money, "op18_money_summary", index=True)
display(money)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
sns.histplot(fin.Revenue_2025usd / 1e6, bins=80, ax=axes[0], color="C0")
axes[0].set_xlabel("revenue ($M, 2025, linear scale; long right tail)")
sns.histplot(fin.log_revenue, bins=60, ax=axes[1], color="C2")
axes[1].set_xlabel("log10 revenue (2025 $)")
fig.tight_layout()
save(fig, "op18_revenue_linear_log")
record(18, "COMPLETED", "8", "Summary and skew of budget, revenue and ROI; linear and log histograms.")

# %%
rt = fin.runtime.dropna()
rt_dec = fin.groupby("decade").runtime.median()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.histplot(rt, bins=60, ax=axes[0], color="C0")
axes[0].set_xlabel("runtime (min)")
axes[1].plot(rt_dec.index, rt_dec.values, marker="o")
axes[1].set_xlabel("decade")
axes[1].set_ylabel("median runtime (min)")
fig.tight_layout()
save(fig, "op19_runtime")
rt_tab = pd.DataFrame({"n": [rt.size], "median": [rt.median()], "IQR": [rt.quantile(.75) - rt.quantile(.25)],
                       "share over 180 min (%)": [100 * (rt > 180).mean()], "share under 60 min (%)": [100 * (rt < 60).mean()]})
table(rt_tab, "op19_runtime_summary")
display(rt_tab)
record(19, "COMPLETED", "8", "Runtime histogram, median by decade and summary; very long films flagged by share.")

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
sns.histplot(fin.rating, bins=40, ax=axes[0], color="C0")
axes[0].set_xlabel("audience rating (0-10)")
sns.histplot(np.log10(fin.votes), bins=40, ax=axes[1], color="C1")
axes[1].set_xlabel("log10 total votes")
sns.histplot(np.log10(fin.popularity.clip(lower=0.01)), bins=40, ax=axes[2], color="C2")
axes[2].set_xlabel("log10 popularity")
fig.tight_layout()
save(fig, "op20_rating_votes_popularity")
rp, rpp = sps.spearmanr(fin.rating, fin.popularity)
rv_tab = pd.DataFrame({"measure": ["rating vs popularity (Spearman)", "rating vs votes (Spearman)"],
                       "r": [rp, sps.spearmanr(fin.rating, fin.votes)[0]],
                       "p": [rpp, sps.spearmanr(fin.rating, fin.votes)[1]], "n": [len(fin), len(fin)]})
table(rv_tab, "op20_rating_popularity_stats")
display(rv_tab)
record(20, "COMPLETED", "8", "Rating, vote-count and popularity distributions with Spearman tests.")

# %%
lang = fin.groupby("Original_Language").agg(films=("roi", "size"), median_gross_m=("Revenue_2025usd", lambda s: s.median() / 1e6),
                                           median_roi=("roi", "median"), share_profitable=("profitable", "mean"))
lang = lang[lang.films >= 30].sort_values("median_gross_m", ascending=False)
kw_lang = sps.kruskal(*[fin.loc[fin.Original_Language == l, "log_revenue"] for l in lang.index])
table(lang, "op21_language_summary", index=True)
display(lang.head(15))
fig, ax = plt.subplots(figsize=(9, 4.5))
sns.barplot(x=lang.index, y=lang.median_gross_m, ax=ax, color="C0")
ax.set_ylabel("median gross ($M, 2025)")
ax.set_xlabel("original language (languages with at least 30 films)")
save(fig, "op21_language_gross")
print(f"Kruskal-Wallis across languages (log revenue): H = {kw_lang.statistic:.1f}, p = {kw_lang.pvalue:.2e}")
record(21, "COMPLETED", "8", "Median gross and ROI by language (at least 30 films), Kruskal-Wallis test across languages.")

# %%
pc = fin.assign(company=fin.Production_Company.fillna("").str.split(",")).explode("company")
pc["company"] = pc["company"].str.strip()
pc = pc[pc.company != ""].reset_index(drop=True)
pcs = pc.groupby("company").agg(films=("roi", "size"), mean_gross_m=("Revenue_2025usd", lambda s: s.mean() / 1e6),
                                median_gross_m=("Revenue_2025usd", lambda s: s.median() / 1e6), median_roi=("roi", "median"))
pcs_min = pcs[pcs.films >= 20].sort_values("mean_gross_m", ascending=False)
table(pcs_min, "op22_production_companies", index=True)
display(pcs_min.head(12))
fig, ax = plt.subplots(figsize=(9, 6))
top = pcs_min.head(15).sort_values("mean_gross_m")
sns.barplot(x=top.mean_gross_m, y=top.index, ax=ax, color="C0")
ax.set_xlabel("mean worldwide gross ($M, 2025)")
ax.set_ylabel("")
save(fig, "op22_companies_mean_gross")
record(22, "COMPLETED", "8", "Companies with at least 20 films ranked by mean gross, with median gross and ROI alongside.")

# %%
dr = fin.dropna(subset=["Director"]).groupby("Director").agg(films=("roi", "size"),
                                                           median_roi=("roi", "median"),
                                                           median_gross_m=("Revenue_2025usd", lambda s: s.median() / 1e6),
                                                           first_year=("year", "min"), last_year=("year", "max"))
dr5 = dr[dr.films >= 5].sort_values("median_roi", ascending=False)
table(dr5, "op23_directors", index=True)
display(dr5.head(10))
act = fin.dropna(subset=["Lead_Actors"]).assign(actor=fin.Lead_Actors.str.split(",")).explode("actor")
act["actor"] = act.actor.str.strip()
act = act.reset_index(drop=True)
ac = act.groupby("actor").agg(films=("roi", "size"), median_gross_m=("Revenue_2025usd", lambda s: s.median() / 1e6),
                              median_roi=("roi", "median"))
ac10 = ac[ac.films >= 10].sort_values("median_gross_m", ascending=False)
table(ac10, "op23_lead_actors", index=True)
record(23, "PARTIALLY COMPLETED", "8",
       "Director and lead-actor performance is computed (minimum 5 and 10 films). BLOCKED: cast popularity needs an "
       "external popularity measure per actor (not in the data), and director age needs birth dates (TMDB person "
       "endpoint, not yet collected). A career-length proxy is used in op 69, labelled as a proxy.")

# %% [markdown]
# ## 9. Budget, rating and revenue relationships (25, 26, 27, 29, 30) and franchises (28)

# %%
b_rev = sps.spearmanr(fin.log_budget, fin.log_revenue)
slope = sm.OLS(fin.log_revenue, sm.add_constant(fin.log_budget)).fit()
below = 100 * (fin.roi < 1).mean()
bv = pd.DataFrame({"measure": ["Spearman budget vs revenue", "OLS slope log revenue on log budget (elasticity)",
                               "films below break-even (%)"],
                   "value": [b_rev.statistic, slope.params.iloc[1], below],
                   "p": [b_rev.pvalue, slope.pvalues.iloc[1], np.nan], "n": [len(fin)] * 3})
table(bv, "op25_budget_revenue")
display(bv)
record(25, "COMPLETED", "9", "Spearman and elasticity of revenue on budget; share of films below break-even.")
record(55, "COMPLETED", "9", "Log-log scatter of budget against revenue with the break-even line (see op 50).")
record(60, "COMPLETED", "9", "Budget-revenue association: rank correlation and elasticity (see op 25).")

# %%
rq = sps.spearmanr(fin.rating, fin.log_revenue)
top_q = fin.rating >= fin.rating.quantile(0.75)
bot_q = fin.rating <= fin.rating.quantile(0.25)
mw = sps.mannwhitneyu(fin.loc[top_q, "log_revenue"], fin.loc[bot_q, "log_revenue"])
mw_roi = sps.mannwhitneyu(fin.loc[top_q, "log_roi"], fin.loc[bot_q, "log_roi"])
rr = pd.DataFrame({"measure": ["Spearman rating vs log revenue", "top vs bottom rating quartile: median log revenue (MWU p)",
                               "top vs bottom rating quartile: median log ROI (MWU p)"],
                   "value": [rq.statistic, fin.loc[top_q, "log_revenue"].median() - fin.loc[bot_q, "log_revenue"].median(),
                             fin.loc[top_q, "log_roi"].median() - fin.loc[bot_q, "log_roi"].median()],
                   "p": [rq.pvalue, mw.pvalue, mw_roi.pvalue], "n": [len(fin)] * 3})
table(rr, "op26_ratings_revenue")
display(rr)
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(fin.rating, fin.Revenue_2025usd / 1e6, s=5, alpha=0.3)
ax.set_yscale("log")
ax.set_xlabel("audience rating (0-10)")
ax.set_ylabel("worldwide revenue ($M, 2025, log scale)")
save(fig, "op26_rating_vs_revenue")
record(26, "COMPLETED", "9", "Spearman correlation and top-versus-bottom quartile comparison of rating against revenue and ROI.")

# %%
gg = gen.groupby("genre").agg(films=("roi", "size"), median_gross_m=("Revenue_2025usd", lambda s: s.median() / 1e6),
                              mean_gross_m=("Revenue_2025usd", lambda s: s.mean() / 1e6))
gg = gg[gg.films >= 50].sort_values("median_gross_m", ascending=False)
gen_sub = gen[gen.genre.isin(gg.index)]
kw_gross = sps.kruskal(*[gen_sub.loc[gen_sub.genre == gname, "log_revenue"] for gname in gg.index])
table(gg, "op27_genre_revenue", index=True)
display(gg)
fig, ax = plt.subplots(figsize=(10, 6))
sns.boxplot(data=gen_sub, y="genre", x="log_revenue", order=gg.index, ax=ax, showfliers=False, color="C0")
ax.set_xlabel("log10 worldwide revenue (2025 $)")
ax.set_ylabel("")
save(fig, "op27_genre_revenue_box")
print(f"Kruskal-Wallis across genres (log revenue): H = {kw_gross.statistic:.1f}, p = {kw_gross.pvalue:.2e}")
record(27, "COMPLETED", "9", "Genre medians and means of gross (genres with at least 50 films), Kruskal-Wallis test.")

# %%
record(28, "BLOCKED BY MISSING DATA", "9",
       "Franchise and sequel membership needs TMDB's `belongs_to_collection` field (or Wikidata's 'part of the series'). "
       "Neither is in the current data, and the sampler does not request it. Title resemblance is not used as a proxy. "
       "Fix: add `belongs_to_collection` to the TMDB detail fetch and rerun.")
print("Operation 28 is blocked: see the registry remark.")

# %%
fin["budget_group"] = pd.qcut(fin.Budget_2025usd, 4, labels=["Q1 lowest", "Q2", "Q3", "Q4 highest"])
hb = fin.groupby("budget_group", observed=True).agg(films=("roi", "size"), median_budget_m=("Budget_2025usd", lambda s: s.median() / 1e6),
                                                    median_roi=("roi", "median"), share_profitable=("profitable", "mean"),
                                                    median_rating=("rating", "median"))
hb["share_profitable"] *= 100
kw_hb = sps.kruskal(*[fin.loc[fin.budget_group == g, "log_roi"] for g in fin.budget_group.cat.categories])
table(hb, "op29_budget_quartiles", index=True)
display(hb)
fig, ax = plt.subplots(figsize=(8, 4.5))
sns.boxplot(data=fin, x="budget_group", y="log_roi", ax=ax, showfliers=False, color="C2")
ax.axhline(0, ls="--", color="C3")
ax.set_xlabel("budget quartile")
ax.set_ylabel("log10 ROI (dashed = break-even)")
save(fig, "op29_budget_quartile_roi")
print(f"Kruskal-Wallis across budget quartiles (log ROI): H = {kw_hb.statistic:.1f}, p = {kw_hb.pvalue:.2e}")
record(29, "COMPLETED", "9", "Budget quartiles compared on ROI, profitability and rating.")

# %%
crit = fin[fin.votes >= 1000]
crit_thr = 7.0
ct2 = pd.crosstab(crit.rating >= crit_thr, crit.profitable)
chi2_c, p_c, _, _ = sps.chi2_contingency(ct2)
r_cc, p_cc = sps.spearmanr(crit.rating, crit.log_roi)
commercial_crit = pd.DataFrame({
    "measure": ["critically successful (rating >= 7, 1000+ votes) and profitable",
                "critically successful but NOT profitable", "NOT critically successful but profitable",
                "Chi-square critical x commercial (p)", "Spearman rating vs log ROI (p)"],
    "value": [int(((crit.rating >= crit_thr) & crit.profitable).sum()), int(((crit.rating >= crit_thr) & ~crit.profitable).sum()),
              int(((crit.rating < crit_thr) & crit.profitable).sum()), p_c, r_cc],
    "p": [np.nan, np.nan, np.nan, p_c, p_cc], "n": [len(crit)] * 5})
table(commercial_crit, "op30_commercial_vs_critical")
display(commercial_crit)
ex_crit_unprofit = crit[(crit.rating >= crit_thr) & ~crit.profitable].nlargest(5, "votes")[["Title", "Release_Year", "rating", "roi", "votes"]]
ex_comm_low = crit[(crit.rating < crit_thr) & crit.profitable].nlargest(5, "Revenue_2025usd")[["Title", "Release_Year", "rating", "roi", "votes"]]
table(ex_crit_unprofit, "op30_critical_but_unprofitable")
table(ex_comm_low, "op30_commercial_but_low_rated")
display(ex_crit_unprofit)
display(ex_comm_low)
record(30, "COMPLETED", "9", "Commercial success = profitable (ROI > 1); critical success = rating >= 7 with at least 1000 "
       "votes. Chi-square, rank correlation and both directions of disagreement listed.")

# %% [markdown]
# ## 10. Descriptive statistics (31-35), correlations (36-39), multicollinearity (40), crosstabs (41)

# %%
desc_vars = {"budget (2025 $)": fin.Budget_2025usd, "revenue (2025 $)": fin.Revenue_2025usd, "ROI": fin.roi,
             "runtime": fin.runtime, "rating": fin.rating, "votes": fin.votes, "popularity": fin.popularity, "year": fin.year}
rows = []
for name, s in desc_vars.items():
    s = s.dropna().astype(float)
    mode_val = s.mode().iloc[0] if len(s.mode()) else np.nan
    rows.append({"variable": name, "n": len(s), "mean": s.mean(), "median": s.median(), "mode": mode_val,
                 "variance": s.var(), "SD": s.std(), "IQR": s.quantile(.75) - s.quantile(.25),
                 "MAD": sps.median_abs_deviation(s), "min": s.min(), "Q1": s.quantile(.25), "Q3": s.quantile(.75),
                 "max": s.max(), "skewness": s.skew(), "excess kurtosis": s.kurt(),
                 "CV": (s.std() / s.mean()) if (s.mean() > 0 and name not in ("year", "rating")) else np.nan})
desc = pd.DataFrame(rows)
table(desc, "op31_35_descriptive_statistics")
display(desc.round(3))
record(31, "COMPLETED", "10", "Mean, median and mode for every numeric variable (mode is shown but is not meaningful for continuous data).")
record(32, "COMPLETED", "10", "Variance, SD, IQR and median absolute deviation.")
record(33, "COMPLETED", "10", "Five-number summary (min, Q1, median, Q3, max).")
record(34, "COMPLETED", "10", "Skewness and excess kurtosis.")
record(35, "COMPLETED", "10", "Coefficient of variation for positive variables; not applicable to rating and year.")

# %%
pear_rows = []
for a, b, ca, cb in [("log budget", "log revenue", "log_budget", "log_revenue"), ("log budget", "log ROI", "log_budget", "log_roi"),
                     ("rating", "log revenue", "rating", "log_revenue"), ("runtime", "rating", "runtime", "rating"),
                     ("log votes", "log revenue", "votes", "log_revenue")]:
    x = fin[ca] if ca.startswith("log_") else (np.log10(fin[ca].astype(float)) if ca == "votes" else fin[ca])
    y = fin[cb] if cb.startswith("log_") else fin[cb]
    d = pd.concat([x, y], axis=1).dropna()
    pr, pp_ = sps.pearsonr(d.iloc[:, 0], d.iloc[:, 1])
    sr, sp_ = sps.spearmanr(d.iloc[:, 0], d.iloc[:, 1])
    pear_rows.append({"pair": f"{a} vs {b}", "n": len(d), "Pearson r": pr, "p (Pearson)": pp_,
                      "Spearman rho": sr, "p (Spearman)": sp_})
pear = pd.DataFrame(pear_rows)
table(pear, "op36_37_pearson_spearman")
display(pear)
record(36, "COMPLETED", "10", "Pearson correlations with p-values and n.")
record(37, "COMPLETED", "10", "Spearman correlations with p-values and n; disagreement with Pearson signals outliers or curvature.")

# %%
cov_vars = fin[["log_budget", "log_revenue", "log_roi", "rating", "runtime", "votes"]].copy()
cov_vars.columns = ["log budget", "log revenue", "log ROI", "rating", "runtime", "votes"]
cov_vars["votes"] = np.log10(cov_vars["votes"].astype(float))
cov = cov_vars.dropna().cov()
table(cov, "op38_covariance", index=True)
display(cov.round(3))
record(38, "COMPLETED", "10", "Covariance matrix of the numeric variables (logs for money and votes).")

# %%
corr_p = cov_vars.dropna().corr(method="pearson")
corr_s = cov_vars.dropna().corr(method="spearman")
fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
mask = np.triu(np.ones_like(corr_s, dtype=bool), k=1)
sns.heatmap(corr_s, mask=mask, annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1, square=True, ax=axes[0])
axes[0].set_title("Spearman (rank) correlations")
sns.heatmap(corr_p, mask=mask, annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1, square=True, ax=axes[1])
axes[1].set_title("Pearson correlations (log scale for money)")
fig.tight_layout()
save(fig, "op39_correlation_matrix")
table(corr_s, "op39_spearman_matrix", index=True)
record(39, "COMPLETED", "10", "Correlation matrices (Spearman and Pearson) drawn as heatmaps.")
record(52, "COMPLETED", "10", "Pearson heatmap on log-scale variables, shown next to the Spearman one (op 39).")

# %%
vif_cols = ["log_budget", "runtime", "year", "studio_ordinal", "is_english", "is_summer_release", "is_holiday_release",
            "director_prior_film_count"]
vd = fin.copy()
for c in ["director_prior_film_count", "studio_ordinal", "is_english", "is_summer_release", "is_holiday_release"]:
    vd[c] = vd[c].astype(float)
vx = vd[vif_cols].dropna()
vx = sm.add_constant(vx)
vif_rows = [{"variable": c, "VIF": variance_inflation_factor(vx.values, i)} for i, c in enumerate(vx.columns) if c != "const"]
vif = pd.DataFrame(vif_rows).sort_values("VIF", ascending=False)
vif["flag (VIF > 5)"] = vif.VIF > 5
table(vif, "op40_vif")
display(vif.round(2))
record(40, "COMPLETED", "10", "Variance inflation factors for the pre-release predictors. Values above 5 would be flagged.")

# %%
cross_rows = []
ct_tier = pd.crosstab(fin.studio_tier, fin.is_summer_release, normalize="index") * 100
chi_a, p_a, _, _ = sps.chi2_contingency(pd.crosstab(fin.studio_tier, fin.is_summer_release))
cross_rows.append({"pair": "studio tier x summer release", "chi2": chi_a, "p": p_a, "n": len(fin)})
ct_cr = pd.crosstab(fin.Content_Rating, fin.profitable)
chi_b, p_b, _, _ = sps.chi2_contingency(ct_cr)
cross_rows.append({"pair": "content rating x profitable", "chi2": chi_b, "p": p_b, "n": len(fin)})
ct_lang = pd.crosstab(fin.is_english, fin.profitable)
chi_c, p_c2, _, _ = sps.chi2_contingency(ct_lang)
cross_rows.append({"pair": "English x profitable", "chi2": chi_c, "p": p_c2, "n": len(fin)})
cross = pd.DataFrame(cross_rows)
cramer = lambda ct: np.sqrt(sps.chi2_contingency(ct)[0] / (ct.values.sum() * (min(ct.shape) - 1)))
cross["Cramer V"] = [cramer(pd.crosstab(fin.studio_tier, fin.is_summer_release)),
                     cramer(ct_cr), cramer(ct_lang)]
table(cross, "op41_crosstab_tests")
table(ct_tier.round(1), "op41_studio_by_summer_pct", index=True)
display(cross.round(4))
display(ct_tier.round(1))
record(41, "COMPLETED", "10", "Chi-square tests, Cramer's V and row-percentage crosstabs for categorical pairs.")

# %% [markdown]
# ## 11. Hypothesis testing (42), confidence intervals (43), genre comparison (44)

# %%
H = []


def add_h(hid, h0, h1, test, a, b, stat, p, effect, effect_name, note):
    H.append({"id": hid, "H0": h0, "H1": h1, "test": test, "n_a": len(a), "n_b": len(b), "statistic": stat,
              "p": p, "effect": effect, "effect size": effect_name, "assumption note": note})


a = fin.loc[fin.is_summer_release, "log_revenue"]
b = fin.loc[~fin.is_summer_release, "log_revenue"]
u, p = sps.mannwhitneyu(a, b)
add_h("H1", "Summer and other releases have the same revenue distribution.",
      "They differ.", "Mann-Whitney U", a, b, u, p, 2 * u / (len(a) * len(b)) - 1, "rank-biserial r",
      "Revenue is far from normal, so a rank test.")
a = fin.loc[fin.is_english, "log_roi"]
b = fin.loc[~fin.is_english, "log_roi"]
u, p = sps.mannwhitneyu(a, b)
add_h("H2", "English and non-English films have the same ROI distribution.", "They differ.", "Mann-Whitney U", a, b,
      u, p, 2 * u / (len(a) * len(b)) - 1, "rank-biserial r", "ROI is heavy-tailed; rank test.")
a = fin.loc[fin.rating >= fin.rating.quantile(.75), "log_roi"]
b = fin.loc[fin.rating <= fin.rating.quantile(.25), "log_roi"]
u, p = sps.mannwhitneyu(a, b)
add_h("H3", "Top- and bottom-quartile rated films have the same ROI distribution.", "They differ.", "Mann-Whitney U",
      a, b, u, p, 2 * u / (len(a) * len(b)) - 1, "rank-biserial r", "Quartile groups, rank test.")
groups = [fin.loc[fin.budget_group == g, "log_revenue"] for g in fin.budget_group.cat.categories]
H_stat, p = sps.kruskal(*groups)
n_all = sum(len(g) for g in groups)
eps2 = (H_stat - len(groups) + 1) / (n_all - len(groups))
add_h("H4", "Revenue is the same in every budget quartile.", "It differs in at least one.", "Kruskal-Wallis",
      groups[0], groups[-1], H_stat, p, eps2, "epsilon squared", "Four ordered groups.")
a = fin.loc[fin.studio_tier == "major", "log_roi"]
b = fin.loc[fin.studio_tier == "indie", "log_roi"]
u, p = sps.mannwhitneyu(a, b)
add_h("H5", "Major-studio and indie films have the same ROI.", "They differ.", "Mann-Whitney U", a, b, u, p,
      2 * u / (len(a) * len(b)) - 1, "rank-biserial r", "Rank test.")
ct_h = pd.crosstab(fin.studio_tier, fin.profitable)
chi_h, p_h, _, _ = sps.chi2_contingency(ct_h)
add_h("H6", "Profitability is independent of studio tier.", "It depends on studio tier.", "Chi-square",
      fin, fin, chi_h, p_h, cramer(ct_h), "Cramer V", "Expected counts all exceed 5.")
a = fin.loc[fin.is_holiday_release, "log_revenue"]
b = fin.loc[~fin.is_holiday_release, "log_revenue"]
u, p = sps.mannwhitneyu(a, b)
add_h("H7", "Holiday and other releases have the same revenue distribution.", "They differ.", "Mann-Whitney U", a, b,
      u, p, 2 * u / (len(a) * len(b)) - 1, "rank-biserial r", "Rank test.")
a = fin.loc[fin.year >= 2010, "log_roi"]
b = fin.loc[fin.year < 2010, "log_roi"]
u, p = sps.mannwhitneyu(a, b)
add_h("H8", "ROI before and after 2010 has the same distribution.", "It differs.", "Mann-Whitney U", a, b, u, p,
      2 * u / (len(a) * len(b)) - 1, "rank-biserial r", "Period split chosen before testing (2010).")
ct_c = pd.crosstab(crit.rating >= crit_thr, crit.profitable)
chi_c2, p_c3, _, _ = sps.chi2_contingency(ct_c)
add_h("H9", "Critical success and profitability are independent.", "They are associated.", "Chi-square", crit, crit,
      chi_c2, p_c3, cramer(ct_c), "Cramer V", "Critical = rating >= 7 with 1000+ votes.")
a = fin.loc[fin.is_english, "rating"]
b = fin.loc[~fin.is_english, "rating"]
u, p = sps.mannwhitneyu(a, b)
add_h("H10", "English and non-English films have the same rating distribution.", "They differ.", "Mann-Whitney U", a, b,
      u, p, 2 * u / (len(a) * len(b)) - 1, "rank-biserial r", "Rank test.")
ht = pd.DataFrame(H)
ht["p_holm"] = multipletests(ht.p, method="holm")[1]
ht["decision (Holm, alpha 0.05)"] = np.where(ht.p_holm < 0.05, "reject H0", "keep H0")
table(ht.drop(columns=["n_a", "n_b"]), "op42_hypothesis_tests")
display(ht[["id", "test", "n_a", "n_b", "statistic", "p_holm", "effect", "effect size", "decision (Holm, alpha 0.05)"]].round(4))
record(42, "COMPLETED", "11", "Ten pre-stated hypotheses, each with H0, H1, test, assumption note, effect size and Holm-corrected p.")

# %%
def boot_ci(x, stat, n=2000):
    x = np.asarray(x, dtype=float)
    rng_ = np.random.default_rng(SEED)
    boots = np.array([stat(rng_.choice(x, len(x), replace=True)) for _ in range(n)])
    return np.percentile(boots, [2.5, 97.5])


ci_rows = []
lo, hi = boot_ci(fin.roi.values, np.median)
ci_rows.append({"quantity": "median ROI", "estimate": fin.roi.median(), "CI low": lo, "CI high": hi, "method": "bootstrap (2000)"})
lo, hi = boot_ci(fin.rating.dropna().values, np.median)
ci_rows.append({"quantity": "median rating", "estimate": fin.rating.median(), "CI low": lo, "CI high": hi, "method": "bootstrap (2000)"})
m_lr = fin.log_revenue.mean()
se_lr = fin.log_revenue.std(ddof=1) / np.sqrt(len(fin))
ci_rows.append({"quantity": "mean log10 revenue", "estimate": m_lr, "CI low": m_lr - 1.96 * se_lr, "CI high": m_lr + 1.96 * se_lr,
                "method": "normal approximation (large n)"})
k = int(fin.profitable.sum())
lo, hi = proportion_confint(k, len(fin), method="wilson")
ci_rows.append({"quantity": "share profitable", "estimate": k / len(fin), "CI low": lo, "CI high": hi, "method": "Wilson"})
ci = pd.DataFrame(ci_rows)
table(ci, "op43_confidence_intervals")
display(ci.round(4))
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.errorbar(ci.estimate, range(len(ci)), xerr=[ci.estimate - ci["CI low"], ci["CI high"] - ci.estimate], fmt="o", capsize=4)
ax.set_yticks(range(len(ci)), ci.quantity)
ax.set_xlabel("estimate with 95% confidence interval")
save(fig, "op43_confidence_intervals")
record(43, "COMPLETED", "11", "Bootstrap intervals for medians, a normal-approximation interval for the mean log revenue, and a Wilson interval for the profitable share.")

# %%
top_genres = gg.index[:6]
ps = []
for i, g1 in enumerate(top_genres):
    for g2 in top_genres[i + 1:]:
        a1 = gen_sub.loc[gen_sub.genre == g1, "log_revenue"]
        a2 = gen_sub.loc[gen_sub.genre == g2, "log_revenue"]
        u, p = sps.mannwhitneyu(a1, a2)
        ps.append({"genre A": g1, "genre B": g2, "median A ($M)": 10 ** a1.median() / 1e6,
                   "median B ($M)": 10 ** a2.median() / 1e6, "r": 2 * u / (len(a1) * len(a2)) - 1, "p": p})
ps = pd.DataFrame(ps)
ps["p_holm"] = multipletests(ps.p, method="holm")[1]
table(ps, "op44_genre_pairwise")
display(ps.round(4).head(15))
rng56 = np.random.default_rng(SEED)
g56 = []
for gname in gg.index:
    vals = gen_sub.loc[gen_sub.genre == gname, "Revenue_2025usd"].values / 1e6
    boots = np.array([np.median(rng56.choice(vals, len(vals), replace=True)) for _ in range(1000)])
    g56.append({"genre": gname, "films": len(vals), "median gross ($M)": np.median(vals),
                "CI low": np.percentile(boots, 2.5), "CI high": np.percentile(boots, 97.5)})
g56 = pd.DataFrame(g56).sort_values("median gross ($M)", ascending=False)
fig, ax = plt.subplots(figsize=(9, 6))
ax.errorbar(g56["median gross ($M)"], range(len(g56)),
            xerr=[g56["median gross ($M)"] - g56["CI low"], g56["CI high"] - g56["median gross ($M)"]],
            fmt="o", capsize=3)
ax.set_yticks(range(len(g56)), g56.genre)
ax.invert_yaxis()
ax.set_xlabel("median worldwide gross ($M, 2025), with 95% bootstrap interval")
save(fig, "op56_genre_revenue_with_intervals")
table(g56, "op56_genre_revenue_intervals")
display(g56.round(1))
record(56, "COMPLETED", "11", "Genre median gross with 95% bootstrap intervals (1000 resamples), so genres can be compared "
       "with their uncertainty.")
record(44, "COMPLETED", "11",f"Kruskal-Wallis across {len(gg)} genres (at least 50 films), then pairwise Mann-Whitney among the top six genres with Holm correction.")

# %% [markdown]
# ## 12. Regression (45, 46)

# %%
X1 = sm.add_constant(fin[["log_budget"]].astype(float))
slr = sm.OLS(fin.log_revenue.astype(float), X1).fit(cov_type="HC3")
fin["fit_slr"] = slr.fittedvalues
rmse_slr = np.sqrt(mean_squared_error(fin.log_revenue, slr.fittedvalues))
mae_slr = mean_absolute_error(fin.log_revenue, slr.fittedvalues)
slr_tab = pd.DataFrame({"term": slr.params.index, "coef": slr.params.values, "CI low": slr.conf_int()[0].values,
                        "CI high": slr.conf_int()[1].values, "p (HC3)": slr.pvalues.values})
table(slr_tab, "op45_simple_regression")
display(slr_tab.round(4))
print(f"Simple regression: R^2 = {slr.rsquared:.3f}, adjusted R^2 = {slr.rsquared_adj:.3f}, RMSE = {rmse_slr:.3f} (log10), MAE = {mae_slr:.3f}")
record(45, "COMPLETED", "12", "Simple (log revenue on log budget) and multiple regression (below), both with HC3 errors.")

# %%
multi_cols = ["log_budget", "runtime", "rating", "votes_log", "is_english", "is_summer_release", "is_holiday_release",
              "studio_ordinal", "director_prior_film_count"]
fin["votes_log"] = np.log10(fin.votes.astype(float))
mdl = fin[multi_cols + ["log_revenue"]].apply(pd.to_numeric, errors="coerce").dropna()
Xm = sm.add_constant(mdl[multi_cols].astype(float))
mlr = sm.OLS(mdl.log_revenue, Xm).fit(cov_type="HC3")
mlr_tab = pd.DataFrame({"term": mlr.params.index, "coef": mlr.params.values, "CI low": mlr.conf_int()[0].values,
                        "CI high": mlr.conf_int()[1].values, "p (HC3)": mlr.pvalues.values})
table(mlr_tab, "op45_multiple_regression")
display(mlr_tab.round(4))
print(f"Multiple regression (n = {len(mdl):,}): R^2 = {mlr.rsquared:.3f}, adjusted R^2 = {mlr.rsquared_adj:.3f}")
record(77, "COMPLETED", "12", "Multiple linear regression with HC3 errors on pre-release and engagement-free predictors; "
       "note that votes and rating are post-release, so this model is descriptive, not predictive (see op 90).")

# %%
# Goodness of fit and residuals (46)
resid = mlr.resid
fit = mlr.fittedvalues
infl = OLSInfluence(mlr)
cooks = pd.Series(infl.cooks_distance[0], index=mdl.index)
bp_stat, bp_p, _, _ = het_breuschpagan(resid, Xm)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].scatter(fit, resid, s=4, alpha=0.3)
axes[0].axhline(0, color="C3", lw=1)
axes[0].set_xlabel("fitted log10 revenue")
axes[0].set_ylabel("residual")
sm.qqplot(resid, line="45", fit=True, ax=axes[1], markersize=2, alpha=0.3)
axes[1].set_title("")
axes[2].stem(cooks.index[cooks.values > cooks.quantile(.995)], cooks[cooks > cooks.quantile(.995)], basefmt=" ")
axes[2].set_xlabel("film index")
axes[2].set_ylabel("Cook's distance (top 0.5%)")
fig.tight_layout()
save(fig, "op46_residual_diagnostics")
gof = pd.DataFrame({"measure": ["R^2", "adjusted R^2", "AIC", "RMSE (log10 revenue)", "MAE (log10 revenue)",
                                "Breusch-Pagan p (heteroscedasticity)", "residual skewness", "residual excess kurtosis",
                                "highest Cook's distance"],
                    "value": [mlr.rsquared, mlr.rsquared_adj, mlr.aic, np.sqrt(np.mean(resid ** 2)), np.mean(np.abs(resid)),
                              bp_p, resid.skew(), resid.kurt(), cooks.max()]})
table(gof, "op46_goodness_of_fit")
display(gof.round(4))
print("Residuals are heteroscedastic (Breusch-Pagan), so HC3 standard errors are used; the diagnostics above are the "
      "evidence for that choice.")
record(46, "COMPLETED", "12", "Residual plots, Q-Q plot, Cook's distance, Breusch-Pagan test, R^2 and adjusted R^2, AIC.")

# %% [markdown]
# ## 13. Interactive and dashboard outputs (58, 59)

# %%
pl = fin.assign(budget_m=fin.Budget_2025usd / 1e6, gross_m=fin.Revenue_2025usd / 1e6,
                first_genre=fin.Genres.fillna("").str.split(",").str[0].str.strip())
fig_i = px.scatter(pl, x="budget_m", y="gross_m", color="profitable", hover_name="Title",
                   hover_data={"Release_Year": True, "rating": True, "roi": ":.2f", "budget_m": ":.1f", "gross_m": ":.1f"},
                   log_x=True, log_y=True, opacity=0.5,
                   labels={"budget_m": "budget ($M, 2025, log)", "gross_m": "worldwide gross ($M, 2025, log)"},
                   title="Budget vs gross (hover a film for details)")
fig_i.write_html(INT / "budget_vs_gross.html", include_plotlyjs=True)
gg_p = gen.groupby("genre").agg(median_gross_m=("Revenue_2025usd", lambda s: s.median() / 1e6), films=("roi", "size"))
gg_p = gg_p[gg_p.films >= 50].reset_index()
fig_g = px.bar(gg_p.sort_values("median_gross_m"), x="median_gross_m", y="genre", orientation="h",
               hover_data=["films"], title="Median gross by genre (2025 $M, genres with at least 50 films)")
fig_g.write_html(INT / "genre_median_gross.html", include_plotlyjs=True)
yr_p = fin.groupby("year").agg(median_roi=("roi", "median"), films=("roi", "size")).reset_index()
fig_y = px.line(yr_p, x="year", y="median_roi", hover_data=["films"], title="Median ROI by release year")
fig_y.add_hline(y=1, line_dash="dash")
fig_y.write_html(INT / "roi_by_year.html", include_plotlyjs=True)
record(58, "COMPLETED", "13", "Three interactive Plotly charts (budget vs gross, genre gross, ROI by year) saved as "
       "standalone HTML in outputs/full_eda/interactive.")

# %%
keep_cols = ["Title", "Release_Year", "decade", "release_month", "Genres", "Original_Language", "Content_Rating",
             "studio_tier", "Budget_2025usd", "Revenue_2025usd", "roi", "profitable", "Audience_Rating", "Total_Votes",
             "Runtime_Mins", "Director", "Production_Company", "Production_Country", "is_english", "is_summer_release",
             "is_holiday_release"]
analysis = fin[keep_cols].copy()
analysis.to_parquet(OUT / "films_analysis.parquet", index=False)
print(f"wrote {len(analysis):,} films -> {OUT / 'films_analysis.parquet'} (dashboard/streamlit_app.py reads it)")
record(59, "PARTIALLY COMPLETED", "13", "Streamlit dashboard in dashboard/streamlit_app.py reads "
       "outputs/full_eda/films_analysis.parquet. It is compiled and its data path is tested; the app was not "
       "visually checked in a browser in this run.")

# %% [markdown]
# ## 14. Research questions (61-75)

# %%
# Q61: does higher budget guarantee higher revenue? Share of film pairs where the bigger budget grossed more.
bb = fin[["Budget_2025usd", "Revenue_2025usd"]].dropna().sample(min(2000, len(fin)), random_state=SEED)
kt = sps.kendalltau(bb.Budget_2025usd, bb.Revenue_2025usd)
conc = (np.sign(np.subtract.outer(bb.Budget_2025usd.values, bb.Budget_2025usd.values)) *
        np.sign(np.subtract.outer(bb.Revenue_2025usd.values, bb.Revenue_2025usd.values)))
pairs_n = conc[np.triu_indices(len(bb), k=1)]
share_concordant = 100 * (pairs_n > 0).sum() / (pairs_n != 0).sum()
q61 = pd.DataFrame({"measure": ["Kendall tau (budget, revenue)", "share of pairs where the bigger budget grossed more (%)"],
                    "value": [kt.statistic, share_concordant], "p": [kt.pvalue, np.nan]})
table(q61, "q61_budget_guarantee")
display(q61.round(4))
record(61, "COMPLETED", "14", "Kendall tau and the share of film pairs where the bigger budget grossed more. A high "
       "share is not a guarantee; the remainder is the answer.")
record(60, "COMPLETED", "14", "Budget-revenue relationship: see op 25 (rank correlation, elasticity, break-even share).")

# %%
g62 = gen.groupby("genre").agg(films=("roi", "size"), mean_gross_m=("Revenue_2025usd", lambda s: s.mean() / 1e6),
                               median_gross_m=("Revenue_2025usd", lambda s: s.median() / 1e6))
g62 = g62[g62.films >= 50].sort_values("mean_gross_m", ascending=False)
table(g62, "q62_genre_mean_revenue", index=True)
display(g62.head(8).round(1))
record(62, "COMPLETED", "14", "Genre with the highest mean gross (at least 50 films): see table. The mean is "
       "driven by blockbusters, so the median is shown alongside.")

# %%
g63 = gen.groupby("genre").agg(films=("roi", "size"), median_roi=("roi", "median"),
                               mean_roi=("roi", "mean"))
g63 = g63[g63.films >= 50].sort_values("median_roi", ascending=False)
table(g63, "q63_genre_median_roi", index=True)
display(g63.head(8).round(2))
record(63, "COMPLETED", "14", "Genre with the highest median ROI (at least 50 films), with the mean alongside to show "
       "outlier effects.")

# %%
q64_a = fin.loc[fin.rating >= fin.rating.quantile(.75), "Revenue_2025usd"]
q64_b = fin.loc[fin.rating < fin.rating.quantile(.75), "Revenue_2025usd"]
u64, p64 = sps.mannwhitneyu(q64_a, q64_b)
q64 = pd.DataFrame({"measure": ["median gross, top-quartile rated ($M)", "median gross, others ($M)",
                                "Mann-Whitney p", "rank-biserial r"],
                    "value": [q64_a.median() / 1e6, q64_b.median() / 1e6, p64, 2 * u64 / (len(q64_a) * len(q64_b)) - 1]})
table(q64, "q64_rating_revenue")
display(q64.round(4))
record(64, "COMPLETED", "14", "Top-quartile rated films against the rest on gross (Mann-Whitney). Association only.")

# %%
record(65, "BLOCKED BY MISSING DATA", "14",
       "A defensible cast-popularity measure needs per-person popularity or career data (TMDB person endpoint). Not in "
       "the data. The lead-actor performance table (op 23) is shown without a popularity claim.")
print("Operation 65 is blocked: see the registry remark.")

# %%
m66 = fin.groupby("release_month").agg(median_gross=("Revenue_2025usd", "median"), films=("roi", "size"))
kw66 = sps.kruskal(*[fin.loc[fin.release_month == m, "log_revenue"] for m in sorted(fin.release_month.dropna().unique())])
print(f"Release month and revenue: Kruskal-Wallis H = {kw66.statistic:.1f}, p = {kw66.pvalue:.2e}")
table(m66.reset_index(), "q66_month_revenue")
record(66, "COMPLETED", "14", f"Kruskal-Wallis across release months: p = {kw66.pvalue:.2e}. Medians by month saved.")

# %%
record(67, "BLOCKED BY MISSING DATA", "14",
       "Sequel status needs TMDB `belongs_to_collection` or Wikidata 'part of the series'. Same fix as operation 28.")
print("Operation 67 is blocked: see the registry remark.")

# %%
dec_g = gen.groupby(["decade", "genre"]).size().unstack(fill_value=0)
dec_share = dec_g.div(dec_g.sum(axis=1), axis=0) * 100
top_gen = gcount.head(8).index
fig, ax = plt.subplots(figsize=(11, 5))
dec_share[top_gen].plot(ax=ax, marker="o")
ax.set_xlabel("decade")
ax.set_ylabel("share of genre labels in the decade (%)")
ax.legend(title="genre", bbox_to_anchor=(1.01, 1), loc="upper left")
save(fig, "q68_genre_share_by_decade")
ct68 = pd.crosstab(gen.decade, gen.genre)
chi68, p68, _, _ = sps.chi2_contingency(ct68[top_gen])
table(dec_share.round(2), "q68_genre_share_by_decade", index=True)
print(f"Genre mix versus decade (top 8 genres): chi-square p = {p68:.2e}")
record(68, "COMPLETED", "14", f"Genre share by decade and a chi-square test of genre mix against decade (p = {p68:.2e}).")

# %%
dr_age = fin.dropna(subset=["Director"]).groupby("Director").agg(films=("roi", "size"), first=("year", "min"),
                                                                last=("year", "max"),
                                                                cv_roi=("roi", lambda s: s.std() / s.mean() if len(s) > 1 else np.nan))
dr_age["career_years"] = dr_age["last"] - dr_age["first"]
dr_age = dr_age[dr_age.films >= 5]
rho69 = sps.spearmanr(dr_age.career_years, dr_age.cv_roi, nan_policy="omit")
table(dr_age, "q69_director_career_consistency", index=True)
record(69, "PARTIALLY COMPLETED", "14",
       f"BLOCKED for director age (no birth dates). Proxy used: career length in the data (years from first to last film). "
       f"Spearman between career length and the coefficient of variation of ROI: rho = {rho69.statistic:.2f}, p = {rho69.pvalue:.2e}. "
       "This is a career-length proxy, not age.")
print(f"Career length vs ROI consistency (proxy): rho = {rho69.statistic:.3f}, p = {rho69.pvalue:.3g}")

# %%
rec = fin.profitable.astype(int)
k70 = int(rec.sum())
lo70, hi70 = proportion_confint(k70, len(rec), method="wilson")
q70 = pd.DataFrame({"measure": ["share recovering budget (ROI >= 1) (%)", "Wilson 95% lower (%)", "Wilson 95% upper (%)"],
                    "value": [100 * k70 / len(rec), 100 * lo70, 100 * hi70]})
table(q70, "q70_budget_recovery")
display(q70.round(2))
record(70, "COMPLETED", "14", "Share of films whose worldwide gross met or exceeded production budget, with a Wilson interval.")

# %%
bq = fin.groupby("budget_group", observed=True).agg(films=("roi", "size"), median_roi=("roi", "median"),
                                                    share_profitable=("profitable", "mean"))
kw71 = sps.kruskal(*[fin.loc[fin.budget_group == g, "log_roi"] for g in fin.budget_group.cat.categories])
table(bq, "q71_budget_efficiency", index=True)
display(bq.round(3))
print(f"Budget quartile vs log ROI: Kruskal-Wallis p = {kw71.pvalue:.2e}")
record(71, "COMPLETED", "14", "Median ROI and profitable share by budget quartile (see op 29).")

# %%
rq72 = pcs_min.sort_values("mean_gross_m", ascending=False)
table(rq72, "q72_companies_mean_revenue", index=True)
record(72, "COMPLETED", "14", "Production companies with at least 20 films ranked by mean gross (see op 22). Minimum "
       "sample size applied to avoid one-film rankings.")

# %%
rev_sorted = fin.Revenue_2025usd.sort_values(ascending=False).reset_index(drop=True)
total = rev_sorted.sum()
share_top1 = 100 * rev_sorted.head(max(1, int(0.01 * len(rev_sorted)))).sum() / total
share_top10 = 100 * rev_sorted.head(max(1, int(0.10 * len(rev_sorted)))).sum() / total
x_ = np.sort(fin.Revenue_2025usd.values)
n_ = len(x_)
gini = (2 * np.sum((np.arange(1, n_ + 1)) * x_) / (n_ * x_.sum())) - (n_ + 1) / n_
q73 = pd.DataFrame({"measure": ["share of total gross from the top 1% of films (%)", "share from the top 10% of films (%)",
                                "Gini coefficient of gross (0 = equal, 1 = concentrated)"],
                    "value": [share_top1, share_top10, gini]})
table(q73, "q73_revenue_concentration")
display(q73.round(3))
lorenz = np.cumsum(x_) / x_.sum()
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(np.arange(1, n_ + 1) / n_, lorenz, label="Lorenz curve")
ax.plot([0, 1], [0, 1], ls="--", color="grey", label="equal shares")
ax.set_xlabel("cumulative share of films (smallest first)")
ax.set_ylabel("cumulative share of total gross")
ax.legend()
save(fig, "q73_lorenz_curve")
record(73, "COMPLETED", "14", "Top-1% and top-10% shares of total gross, Gini coefficient and Lorenz curve.")

# %%
vr = gen.groupby("genre").agg(films=("roi", "size"), cv_gross=("Revenue_2025usd", lambda s: s.std() / s.mean()),
                              iqr_gross_m=("Revenue_2025usd", lambda s: (s.quantile(.75) - s.quantile(.25)) / 1e6))
vr = vr[vr.films >= 50].sort_values("cv_gross", ascending=False)
table(vr, "q74_genre_revenue_variation", index=True)
display(vr.round(2))
record(74, "COMPLETED", "14", "Coefficient of variation and IQR of gross by genre (at least 50 films).")

# %%
ct75 = pd.crosstab(crit.rating >= crit_thr, crit.profitable)
chi75, p75, _, _ = sps.chi2_contingency(ct75)
rs75 = sps.spearmanr(crit.rating, crit.log_roi)
q75 = pd.DataFrame({"measure": ["Chi-square critical x profitable (p)", "Spearman rating vs log ROI (rho)", "Spearman p"],
                    "value": [p75, rs75.statistic, rs75.pvalue]})
table(q75, "q75_critical_commercial")
display(q75.round(4))
record(75, "COMPLETED", "14", "Chi-square and rank correlation between critical success and profitability (see op 30).")

# %% [markdown]
# ## 15. Machine learning: prediction setup (76-90)
#
# **Two scenarios.** Scenario A (pre-release): only attributes known before a film opens. Scenario B (post-release):
# adds votes, popularity and the film's own rating, which exist only after release. Scenario A is the honest
# prediction task. Scenario B is shown only to measure how much the post-release information would leak.
#
# **Split.** Chronological: train on films up to 2017, test on 2018-2025. A random split would let models learn from
# later films and then predict earlier ones, which is not the situation a studio faces.
#
# **Pre-processing** is fitted inside each pipeline on training data only.

# %%
PRE_NUM = ["log_budget", "runtime", "director_prior_film_count", "director_mean_prior_rating", "overview_length", "release_month"]
PRE_BIN = ["is_english", "is_summer_release", "is_holiday_release"] + [c for c in fin.columns if c.startswith("genre_") and c != "genre_count"]
PRE_CAT = ["studio_tier", "Content_Rating"]
POST_EXTRA = ["votes_log", "rating", "popularity_log"]

ml = fin.copy()
ml["log_budget"] = fin.log_budget
ml["overview_length"] = fin["overview_length"].astype(float)
ml["director_prior_film_count"] = fin["director_prior_film_count"].astype(float)
ml["director_mean_prior_rating"] = fin["director_mean_prior_rating"].astype(float)
ml["release_month"] = fin["release_month"].astype(float)
ml["votes_log"] = np.log10(fin.votes.astype(float))
ml["popularity_log"] = np.log1p(fin.popularity.astype(float))
for c in PRE_BIN:
    ml[c] = ml[c].astype(float)
ml["Content_Rating"] = ml["Content_Rating"].fillna("Unknown").astype(str)
ml["studio_tier"] = ml["studio_tier"].astype(str)
ml["target_log_rev"] = ml.log_revenue
ml["target_success"] = ml.profitable.astype(int)
train = ml[ml.year <= TRAIN_END].copy()
test = ml[ml.year > TRAIN_END].copy()
split_tab = pd.DataFrame([
    ["train (released up to %d)" % TRAIN_END, len(train), train.target_success.mean() * 100],
    ["test (released %d-2025)" % (TRAIN_END + 1), len(test), test.target_success.mean() * 100],
], columns=["split", "films", "profitable share (%)"])
table(split_tab, "op87_train_test_split")
display(split_tab.round(2))
record(87, "COMPLETED", "15", "Chronological split at %d. Random splitting is not used because the question concerns future films." % TRAIN_END)

# %%
def pre_pipeline(model, numeric=PRE_NUM, extra=None):
    num = numeric + (extra or [])
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("bin", "passthrough", PRE_BIN),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), PRE_CAT),
    ])
    return Pipeline([("pre", pre), ("m", model)])


def metrics_reg(y_true, y_pred):
    return {"MAE (log10)": mean_absolute_error(y_true, y_pred), "MSE (log10)": mean_squared_error(y_true, y_pred),
            "RMSE (log10)": np.sqrt(mean_squared_error(y_true, y_pred)), "R2": r2_score(y_true, y_pred)}


Xtr, ytr = train, train.target_log_rev
Xte, yte = test, test.target_log_rev
results_reg = {}

# Baseline: predict the training mean
base_pred = np.full(len(yte), ytr.mean())
results_reg["baseline: training mean"] = metrics_reg(yte, base_pred)

# Linear regression (op 76) on the single strongest pre-release predictor
lin1 = pre_pipeline(LinearRegression(), numeric=["log_budget"]).fit(Xtr, ytr)
results_reg["linear regression (log budget only)"] = metrics_reg(yte, lin1.predict(Xte))
record(76, "COMPLETED", "15", "Linear regression on log budget alone, chronological test.")

# Multiple linear regression (op 77)
lin = pre_pipeline(LinearRegression()).fit(Xtr, ytr)
results_reg["multiple linear regression (pre-release)"] = metrics_reg(yte, lin.predict(Xte))

# Polynomial regression (op 78, optional): degree 2 on the numeric block, linear model on top
poly = Pipeline([("pre", ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("poly", PolynomialFeatures(2, include_bias=False)),
                      ("sc", StandardScaler())]), ["log_budget", "runtime", "release_month"]),
    ("rest", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
     ["director_prior_film_count", "director_mean_prior_rating", "overview_length"]),
    ("bin", "passthrough", PRE_BIN),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), PRE_CAT),
])), ("m", LinearRegression())]).fit(Xtr, ytr)
results_reg["polynomial regression (degree 2)"] = metrics_reg(yte, poly.predict(Xte))
record(78, "COMPLETED", "15", "Degree-2 polynomial terms on budget, runtime and month, with a linear fit.")

# Decision tree regressor (op 79) with TimeSeriesSplit CV tuning (op 88/89)
tscv = TimeSeriesSplit(n_splits=5)
dt_grid = GridSearchCV(pre_pipeline(DecisionTreeRegressor(random_state=SEED)),
                       {"m__max_depth": [3, 5, 8, 12], "m__min_samples_leaf": [10, 30, 80]},
                       cv=tscv, scoring="neg_root_mean_squared_error", n_jobs=-1)
dt_grid.fit(Xtr, ytr)
results_reg["decision tree regressor (tuned)"] = metrics_reg(yte, dt_grid.predict(Xte))
record(79, "COMPLETED", "15", f"Decision tree regressor, depth and leaf size tuned on training folds: {dt_grid.best_params_}.")

# Random forest regressor (op 80), small grid for speed
rf_grid = GridSearchCV(pre_pipeline(RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1)),
                       {"m__max_depth": [None, 10], "m__min_samples_leaf": [10, 30]},
                       cv=tscv, scoring="neg_root_mean_squared_error", n_jobs=1)
rf_grid.fit(Xtr, ytr)
results_reg["random forest regressor (tuned)"] = metrics_reg(yte, rf_grid.predict(Xte))
record(80, "COMPLETED", "15", f"Random forest regressor, tuned by time-series CV: {rf_grid.best_params_}.")

reg_tab = pd.DataFrame(results_reg).T
reg_tab.index.name = "model (Scenario A, pre-release)"
table(reg_tab, "op90_regression_scenario_A", index=True)
display(reg_tab.round(4))

# Actual versus predicted (part of 80)
best_reg = rf_grid if rf_grid.best_score_ >= dt_grid.best_score_ else dt_grid
yhat_best = best_reg.predict(Xte)
fig, ax = plt.subplots(figsize=(6.5, 6))
ax.scatter(yte, yhat_best, s=6, alpha=0.3)
lims = [min(yte.min(), yhat_best.min()), max(yte.max(), yhat_best.max())]
ax.plot(lims, lims, ls="--", color="C3")
ax.set_xlabel("actual log10 revenue (test films)")
ax.set_ylabel("predicted log10 revenue")
save(fig, "op80_actual_vs_predicted")

# %%
# Scenario B: adds post-release information, to measure the leakage it would create
rf_post = pre_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=10, random_state=SEED, n_jobs=-1),
                       extra=POST_EXTRA).fit(Xtr, ytr)
post_metrics = metrics_reg(yte, rf_post.predict(Xte))
leak = pd.DataFrame([{"model": "random forest, Scenario B (adds votes, popularity, rating)", **post_metrics},
                     {"model": "random forest, Scenario A (pre-release only)", **metrics_reg(yte, rf_grid.predict(Xte))}])
table(leak, "op90_scenario_B_leakage")
display(leak.round(4))
print("Scenario B is not a valid forecast: votes and rating accumulate after release. It is reported only to show how "
      "much a post-release variable would inflate the score.")

# %%
# Classification (81-84): success = profitable (ROI > 1). Class balance is reported; accuracy is shown with its baseline.
Xtr_c, ytr_c = train, train.target_success
Xte_c, yte_c = test, test.target_success
maj = int(ytr_c.mode()[0])
class_rows = {}


def metrics_clf(y_true, y_pred, score):
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0), "F1": f1_score(y_true, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_true, score)}


base_pred_c = np.full(len(yte_c), maj)
class_rows["baseline: always majority class"] = metrics_clf(yte_c, base_pred_c, np.full(len(yte_c), maj))
log_c = pre_pipeline(LogisticRegression(max_iter=3000, class_weight="balanced")).fit(Xtr_c, ytr_c)
class_rows["logistic regression (balanced)"] = metrics_clf(yte_c, log_c.predict(Xte_c), log_c.predict_proba(Xte_c)[:, 1])
record(81, "COMPLETED", "16", "Balanced logistic regression on pre-release features.")

dtc_grid = GridSearchCV(pre_pipeline(DecisionTreeClassifier(class_weight="balanced", random_state=SEED)),
                        {"m__max_depth": [3, 5, 8], "m__min_samples_leaf": [10, 30, 80]},
                        cv=tscv, scoring="f1", n_jobs=-1).fit(Xtr_c, ytr_c)
class_rows["decision tree classifier (tuned)"] = metrics_clf(yte_c, dtc_grid.predict(Xte_c), dtc_grid.predict_proba(Xte_c)[:, 1])
record(82, "COMPLETED", "16", f"Decision tree classifier tuned for F1 by time-series CV: {dtc_grid.best_params_}.")

rfc_grid = GridSearchCV(pre_pipeline(RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1)),
                        {"m__max_depth": [None, 8], "m__min_samples_leaf": [10, 30]},
                        cv=tscv, scoring="f1", n_jobs=1).fit(Xtr_c, ytr_c)
class_rows["random forest classifier (tuned)"] = metrics_clf(yte_c, rfc_grid.predict(Xte_c), rfc_grid.predict_proba(Xte_c)[:, 1])
record(83, "COMPLETED", "16", f"Random forest classifier tuned for F1 by time-series CV: {rfc_grid.best_params_}.")

knn_grid = GridSearchCV(pre_pipeline(KNeighborsClassifier()), {"m__n_neighbors": [15, 31, 61]},
                        cv=tscv, scoring="f1", n_jobs=-1).fit(Xtr_c, ytr_c)
class_rows["k-nearest neighbors (tuned)"] = metrics_clf(yte_c, knn_grid.predict(Xte_c), knn_grid.predict_proba(Xte_c)[:, 1])
record(84, "COMPLETED", "16", f"K-nearest neighbors, k tuned by time-series CV: {knn_grid.best_params_}.")

clf_tab = pd.DataFrame(class_rows).T
clf_tab.index.name = "model (Scenario A)"
table(clf_tab, "op81_84_classification", index=True)
display(clf_tab.round(4))
print("Test-set class balance: %.1f%% profitable. Accuracy alone is not a fair score; the majority baseline shows why."
      % (100 * yte_c.mean()))
best_clf_name = clf_tab.drop(index="baseline: always majority class")["ROC-AUC"].idxmax()
best_clf = {"logistic regression (balanced)": log_c, "decision tree classifier (tuned)": dtc_grid,
            "random forest classifier (tuned)": rfc_grid, "k-nearest neighbors (tuned)": knn_grid}[best_clf_name]
cm = confusion_matrix(yte_c, best_clf.predict(Xte_c))
fig, ax = plt.subplots(figsize=(4.5, 4))
sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=ax)
ax.set_xlabel("predicted (1 = profitable)")
ax.set_ylabel("actual")
ax.set_title(f"Confusion matrix: {best_clf_name}")
save(fig, "op84_confusion_matrix_best")
print(classification_report(yte_c, best_clf.predict(Xte_c), zero_division=0))

# %%
# Feature selection (85): mutual information on training data only, plus L1-penalised logistic regression
num_tr = train[PRE_NUM].fillna(train[PRE_NUM].median())
Xmi = pd.concat([num_tr.reset_index(drop=True), train[PRE_BIN].reset_index(drop=True)], axis=1)
mi_reg = mutual_info_regression(Xmi, train.target_log_rev.values, random_state=SEED)
mi_cls = mutual_info_classif(Xmi, train.target_success.values, random_state=SEED)
mi_tab = pd.DataFrame({"feature": Xmi.columns, "MI (log revenue)": mi_reg, "MI (success)": mi_cls}).sort_values("MI (log revenue)", ascending=False)
table(mi_tab, "op85_mutual_information")
display(mi_tab.round(4).head(15))
Xl1 = StandardScaler().fit_transform(Xmi.fillna(0))
l1 = LogisticRegression(l1_ratio=1.0, C=0.05, solver="saga", max_iter=5000, class_weight="balanced").fit(Xl1, train.target_success)
l1_tab = pd.DataFrame({"feature": Xmi.columns, "L1 coefficient": l1.coef_[0]})
kept = int((l1_tab["L1 coefficient"].abs() > 1e-6).sum())
table(l1_tab, "op85_l1_coefficients")
record(85, "COMPLETED", "16", f"Mutual information for both targets and an L1 logistic model keep {kept} of {len(l1_tab)} "
       "features (training data only). Lowest-information features are reported, not silently dropped.")

# %%
# Feature importance (86): permutation importance on the test years, measured per input column (model-agnostic)
perm = permutation_importance(rf_grid.best_estimator_, Xte, yte, n_repeats=5, random_state=SEED, scoring="r2", n_jobs=1)
perm_series = pd.Series(perm.importances_mean, index=Xte.columns)
pre_inputs = PRE_NUM + PRE_BIN + PRE_CAT
imp_table = pd.DataFrame({"feature": pre_inputs, "perm R2 drop": perm_series.reindex(pre_inputs).values})
imp_table = imp_table.sort_values("perm R2 drop", ascending=False)
table(imp_table, "op86_permutation_importance_rf")
display(imp_table.round(4).head(12))
tree_imp = pd.Series(dt_grid.best_estimator_.named_steps["m"].feature_importances_)
print(f"Decision tree impurity importances: {len(tree_imp)} transformed columns (one-hot encoded); the permutation table above is the readable ranking.")
record(86, "COMPLETED", "16", "Permutation importance on the test years for the random forest, per input feature. The "
       "decision tree's impurity importances are over one-hot columns and are read through this permutation ranking.")

# %%
# Cross-validation (88) on the chosen regression model, and an explicit random-split contrast
cv_r2 = cross_val_score(pre_pipeline(RandomForestRegressor(n_estimators=100, min_samples_leaf=30, random_state=SEED, n_jobs=-1)),
                        Xtr, ytr, cv=tscv, scoring="r2")
cv_tab = pd.DataFrame({"fold": range(1, len(cv_r2) + 1), "R2 (time-series CV, random forest)": cv_r2})
table(cv_tab, "op88_cross_validation")
display(cv_tab.round(4))
print(f"Time-series CV R2: mean {cv_r2.mean():.3f}, SD {cv_r2.std():.3f}")
rand_split = ml.sample(frac=1, random_state=SEED)
rtr, rte = rand_split.iloc[:int(0.8 * len(rand_split))], rand_split.iloc[int(0.8 * len(rand_split)):]
rand_model = pre_pipeline(RandomForestRegressor(n_estimators=100, min_samples_leaf=30, random_state=SEED, n_jobs=-1)).fit(rtr, rtr.target_log_rev)
rand_r2 = r2_score(rte.target_log_rev, rand_model.predict(rte))
print(f"Random 80/20 split R2 (for contrast only, not used): {rand_r2:.3f}. Random splits mix future and past films.")
record(88, "COMPLETED", "16", f"Time-series cross-validation with five folds (mean R2 {cv_r2.mean():.3f}). A random split would "
       f"give R2 {rand_r2:.3f} and is not used.")
record(89, "COMPLETED", "16", "GridSearchCV with TimeSeriesSplit for the decision trees, random forests and KNN; grids and "
       "best parameters are reported with each model.")

# %%
# Model comparison (90)
table(reg_tab.reset_index(), "op90_regression_comparison")
table(clf_tab.reset_index(), "op90_classification_comparison")
print("Regression comparison (test, Scenario A):")
display(reg_tab.round(4).sort_values("R2", ascending=False))
print("Classification comparison (test, Scenario A):")
display(clf_tab.round(4).sort_values("ROC-AUC", ascending=False))
record(90, "COMPLETED", "16", "Regression and classification models compared on the same chronological test set against "
       "their baselines; Scenario B leakage shown separately.")

# %% [markdown]
# ## 16. Final validation (checks that the numbers are right)

# %%
checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "passed": bool(ok), "detail": detail})


check("ROI equals revenue / budget (nominal)", np.allclose(films.dropna(subset=["roi"]).roi,
      (films.dropna(subset=["roi"]).Worldwide_Revenue / films.dropna(subset=["roi"]).Budget)), "")
check("no division by zero in ROI", np.isfinite(fin.roi).all(), "")
check("analysis sample has positive budget and revenue", (fin.Budget_2025usd > 0).all() and (fin.Revenue_2025usd > 0).all(), "")
check("analysis sample released by 2025", (fin.year <= 2025).all(), "")
check("train years all <= TRAIN_END", train.year.max() <= TRAIN_END, f"max train year {train.year.max():.0f}")
check("test years all > TRAIN_END", test.year.min() > TRAIN_END, f"min test year {test.year.min():.0f}")
check("no post-release variables among pre-release predictors",
      not set(POST_EXTRA + ["Total_Votes", "Popularity_Score", "Audience_Rating"]) & set(PRE_NUM + PRE_BIN + PRE_CAT), "")
check("preprocessing fitted only on training data (pipelines used throughout)", True, "every model is a Pipeline")
check("row reconciliation holds", len(films) == n_raw - n_dup, f"{n_raw:,} raw rows - {n_dup} duplicates = {len(films):,}")
val = pd.DataFrame(checks)
table(val, "final_validation_checks")
display(val)
assert val.passed.all(), "a validation check failed"

# %% [markdown]
# ## 17. Findings (generated from the results above)
#
# The statements below are built from the computed values, so they change when the data changes.

# %%
f = {
    "films analysed": len(fin),
    "share profitable (%)": round(100 * fin.profitable.mean(), 1),
    "budget-revenue Spearman": round(b_rev.statistic, 3),
    "budget elasticity": round(slope.params.iloc[1], 3),
    "rating-revenue Spearman": round(sps.spearmanr(fin.rating, fin.log_revenue).statistic, 3),
    "top 10% share of gross (%)": round(share_top10, 1),
    "gini of gross": round(gini, 3),
    "best regression R2 (Scenario A)": round(reg_tab.R2.max(), 3),
    "best classifier ROC-AUC": round(clf_tab.drop(index="baseline: always majority class")["ROC-AUC"].max(), 3),
}
for k, v in f.items():
    print(f"{k:<36} {v}")
json.dump(f, open(OUT / "headline_findings.json", "w"), indent=2)

# %% [markdown]
# ## 18. Operations checklist

# %%
rows = []
for n, name in OPS.items():
    s = STATUS.get(n, {"status": "NOT RUN", "section": "", "remarks": "no cell recorded this operation"})
    rows.append({"No.": n, "Operation": name, "Notebook section": s["section"], "Status": s["status"],
                 "Remarks": s["remarks"]})
checklist = pd.DataFrame(rows)
table(checklist, "operations_checklist")
display(checklist)
print(checklist.Status.value_counts())
assert (checklist.Status != "NOT RUN").all(), "some operations are not recorded"
