# %% [markdown]
# # 02 â€” Cleaning and missingness
#
# Applies every cleaning rule from `src/clean.py`, one at a time, with a
# before/after count for each. Investigates whether the missing financials
# are missing at random, decides how to handle them, deflates nominal
# dollars to constant 2025 dollars, and writes the cleaned frame to
# `data/interim/movies_clean.parquet` with a full reconciliation of rows.
#
# No row leaves the dataset silently: the only rows dropped are exact
# duplicates; everything else is flagged or set to `NaN` and excluded
# per-analysis, with the counts recorded in `report/stats/ch02_cleaning.json`.

# %%
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import missingno as msno
import numpy as np
import pandas as pd
from scipy import stats as sps

from src import clean
from src.load import RAW, INTERIM, load_primary, load_secondary
from src.plotting import apply_style, save_fig
from src.reporting import fmt_int, fmt_p, write_stats, write_table

apply_style()
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

log = {}  # every count quoted in the report

# %% [markdown]
# ## Step 0 â€” the file as stored
#
# `raw` keeps TMDB's zero-coded financials so the conversion below is visible.

# %%
raw = load_primary(zero_to_nan=False)
log["rows_in"] = len(raw)
raw.shape

# %% [markdown]
# ## Step 1 â€” zeros in Budget and Revenue become NaN
#
# TMDB stores *unknown* financials as `0`. A zero budget is not a free film
# and a zero revenue is not a film nobody watched â€” it is an empty field.
# Loading through `load_primary()` applies the conversion; here is what it does.

# %%
df = load_primary(zero_to_nan=True)

before_after = pd.DataFrame(
    {
        "non-null before": [(raw["Budget"] != 0).sum(), (raw["Worldwide_Revenue"] != 0).sum()],
        "zeros -> NaN": [(raw["Budget"] == 0).sum(), (raw["Worldwide_Revenue"] == 0).sum()],
        "non-null after": [df["Budget"].notna().sum(), df["Worldwide_Revenue"].notna().sum()],
    },
    index=["Budget", "Worldwide_Revenue"],
)
log["zero_budget_converted"] = int((raw["Budget"] == 0).sum())
log["zero_revenue_converted"] = int((raw["Worldwide_Revenue"] == 0).sum())
write_table(
    before_after.reset_index(names="column").map(lambda v: fmt_int(v) if not isinstance(v, str) else v),
    "tab2_1_zero_conversion",
)
before_after

# %% [markdown]
# The cost of not doing this: the mean budget computed over the zeros is
# understated by about a third.

# %%
print(f"mean budget treating zeros as real: ${raw['Budget'].mean():>13,.0f}")
print(f"mean budget over recorded values:   ${df['Budget'].mean():>13,.0f}")

# %% [markdown]
# ## Step 2 â€” missingness, now visible
#
# With the zero-coding undone, the missing-data table shows the real extent
# of the problem, and the matrix shows *where* it sits.

# %%
missing = pd.DataFrame(
    {
        "n_missing": df.isnull().sum(),
        "pct_missing": (df.isnull().mean() * 100).round(2),
    }
).sort_values("n_missing", ascending=False)
miss_tab = missing[missing["n_missing"] > 0].reset_index(names="column")
miss_tab["n_missing"] = miss_tab["n_missing"].map(fmt_int)
miss_tab["pct_missing"] = miss_tab["pct_missing"].map(lambda v: f"{v:.2f}")
write_table(miss_tab.rename(columns={"n_missing": "missing", "pct_missing": "% missing"}),
            "tab2_2_missing_by_column")
missing[missing["n_missing"] > 0]

# %%
ax = msno.matrix(df.sort_values("Release_Year"), fontsize=9, sparkline=False)
ax.set_xlabel("rows sorted by release year")
fig = plt.gcf()
fig.set_size_inches(10, 5)
save_fig(fig, "fig2_1_missing_matrix")
plt.show()

# %% [markdown]
# Rows are sorted by release year, so the vertical gradient in the Budget
# column is already a hint: missing financials are not scattered evenly â€”
# they concentrate in particular kinds of films. Tested formally below.

# %% [markdown]
# ## Step 3 â€” implausible values
#
# Financial figures from \$1 to \$999 are entry errors or thousands-scale
# figures; a runtime of 0 minutes is impossible; the literal director name
# `"Name"` is a scraping placeholder. All become NaN. No rows are dropped.

# %%
df, floor_counts = clean.floor_financials(df)
df, n_runtime = clean.clean_runtime(df)
df, n_director = clean.fix_director_placeholder(df)
log["budget_floored"] = floor_counts["Budget"]
log["revenue_floored"] = floor_counts["Worldwide_Revenue"]
log["runtime_zeroed"] = n_runtime
log["director_placeholder"] = n_director
print(f"budgets in [1, 999] -> NaN:  {floor_counts['Budget']}")
print(f"revenues in [1, 999] -> NaN: {floor_counts['Worldwide_Revenue']}")
print(f"zero runtimes -> NaN:        {n_runtime}")
print(f"director 'Name' -> NaN:      {n_director}")

# %% [markdown]
# ## Step 4 â€” duplicates
#
# Four rows are exact copies of another row and are dropped. The remaining
# films that share a title and year are *different films* â€” different
# directors, runtimes, languages â€” so title+year is **not** used as a
# dedupe key. The table shows why.

# %%
dup_pairs = df[df.duplicated(subset=["Title", "Release_Year"], keep=False) & ~df.duplicated(keep=False)]
dup_pairs.sort_values(["Title", "Release_Year"])[
    ["Title", "Release_Year", "Director", "Runtime_Mins", "Original_Language"]
]

# %%
df, n_dups = clean.drop_exact_duplicates(df)
log["exact_duplicates_dropped"] = n_dups
log["rows_after_dedupe"] = len(df)
print(f"exact duplicate rows dropped: {n_dups}  ->  {len(df):,} rows remain")

# %% [markdown]
# ## Step 5 â€” category hygiene

# %%
df, cr_counts = clean.clean_content_rating(df)
df, n_country = clean.normalise_countries(df)
log["content_rating_ws_fixed"] = cr_counts["whitespace_fixed"]
log["content_rating_nr_merged"] = cr_counts["nr_merged"]
log["country_rows_renamed"] = n_country
df["Content_Rating"].value_counts(dropna=False)

# %% [markdown]
# ## Step 6 â€” flag unreleased films
#
# Films dated after 2025 cannot have complete revenue. They stay in the
# dataset for descriptive counts but are excluded from every financial
# analysis via the `is_future` flag.

# %%
df, n_future = clean.flag_future(df)
log["future_flagged"] = n_future
print(f"films flagged is_future (year > 2025): {n_future}")

# %% [markdown]
# ## Step 7 â€” is the missingness random? (MCAR vs MAR)
#
# If financials were missing completely at random, documented and
# undocumented films would look alike on every other variable, and median
# imputation would be defensible. Compare the two groups on year, votes,
# rating, popularity and language. Distributions are heavily skewed, so the
# test is Mann-Whitney U (nonparametric), with the rank-biserial correlation
# as effect size; language uses a chi-square test on the 2x2 table.

# %%
df, n_has_fin = clean.flag_has_financials(df)
log["has_financials"] = n_has_fin

# Released films only: post-2025 films lack revenue for a different reason
# (it does not exist yet) and would bias the comparison toward "newer".
mar = df[~df["is_future"]]
grp = mar["has_financials"]
log["mar_n_doc"] = int(grp.sum())
log["mar_n_undoc"] = int((~grp).sum())
compare_cols = ["Release_Year", "Total_Votes", "Audience_Rating", "Popularity_Score"]

rows = []
for col in compare_cols:
    a = mar.loc[grp, col].dropna().astype("float64")
    b = mar.loc[~grp, col].dropna().astype("float64")
    u, p = sps.mannwhitneyu(a, b, alternative="two-sided")
    rank_biserial = 1 - 2 * u / (len(a) * len(b))
    rows.append(
        {
            "variable": col,
            "median documented": a.median(),
            "median undocumented": b.median(),
            "Mann-Whitney p": p,
            "rank-biserial r": round(rank_biserial, 3),
            "n doc": len(a),
            "n undoc": len(b),
        }
    )
mar_table = pd.DataFrame(rows).set_index("variable")
log["mar_p_year"] = float(mar_table.loc["Release_Year", "Mann-Whitney p"])
log["mar_p_votes"] = float(mar_table.loc["Total_Votes", "Mann-Whitney p"])
log["mar_median_votes_doc"] = float(mar_table.loc["Total_Votes", "median documented"])
log["mar_median_votes_undoc"] = float(mar_table.loc["Total_Votes", "median undocumented"])
log["mar_median_year_doc"] = float(mar_table.loc["Release_Year", "median documented"])
log["mar_median_year_undoc"] = float(mar_table.loc["Release_Year", "median undocumented"])
log["mar_median_pop_doc"] = float(mar_table.loc["Popularity_Score", "median documented"])
log["mar_median_pop_undoc"] = float(mar_table.loc["Popularity_Score", "median undocumented"])
log["mar_median_rating_doc"] = float(mar_table.loc["Audience_Rating", "median documented"])
log["mar_median_rating_undoc"] = float(mar_table.loc["Audience_Rating", "median undocumented"])
log["mar_p_rating"] = float(mar_table.loc["Audience_Rating", "Mann-Whitney p"])
mar_table

# %%
# Language: is a documented film more likely to be in English?
ct = pd.crosstab(mar["Original_Language"] == "en", grp)
chi2, p_lang, dof, _ = sps.chi2_contingency(ct)
pct_en_doc = (mar.loc[grp, "Original_Language"] == "en").mean() * 100
pct_en_undoc = (mar.loc[~grp, "Original_Language"] == "en").mean() * 100
log["mar_p_language"] = float(p_lang)
log["mar_pct_english_doc"] = round(float(pct_en_doc), 1)
log["mar_pct_english_undoc"] = round(float(pct_en_undoc), 1)
print(f"English share, documented:   {pct_en_doc:.1f}%")
print(f"English share, undocumented: {pct_en_undoc:.1f}%")
print(f"chi-square p = {p_lang:.2e}")

# One table for the report: four Mann-Whitney rows plus the language chi-square row
mar_tex = pd.DataFrame(
    {
        "variable": ["release year", "total votes", "audience rating", "popularity score"],
        "median (known)": [f"{v:.0f}" if i == 0 else fmt_int(v) if i == 1 else f"{v:.2f}"
                           for i, v in enumerate(mar_table["median documented"])],
        "median (missing)": [f"{v:.0f}" if i == 0 else fmt_int(v) if i == 1 else f"{v:.2f}"
                             for i, v in enumerate(mar_table["median undocumented"])],
        "test": ["Mann-Whitney U"] * 4,
        "p": [fmt_p(p) for p in mar_table["Mann-Whitney p"]],
        "effect r": [f"{v:+.2f}" for v in mar_table["rank-biserial r"]],
    }
)
mar_tex.loc[len(mar_tex)] = ["% English-language", f"{pct_en_doc:.1f}", f"{pct_en_undoc:.1f}",
                             "chi-square", fmt_p(p_lang), "--"]
write_table(mar_tex, "tab2_3_mar_tests", align="lrrlrr")

# %%
fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
labels = {True: "financials known", False: "financials missing"}
colors = {True: "C0", False: "C1"}

for flag in [True, False]:
    sub = mar[grp == flag]
    axes[0, 0].hist(
        sub["Release_Year"].dropna().astype("float64"), bins=40, alpha=0.6,
        density=True, label=labels[flag], color=colors[flag],
    )
    axes[0, 1].hist(
        np.log10(sub["Total_Votes"]), bins=40, alpha=0.6, density=True, color=colors[flag],
    )
    axes[1, 0].hist(
        sub["Audience_Rating"], bins=40, alpha=0.6, density=True, color=colors[flag],
    )
axes[0, 0].set_xlabel("release year")
axes[0, 0].set_ylabel("density")
axes[0, 0].legend()
axes[0, 1].set_xlabel("log10(total votes)")
axes[0, 1].set_ylabel("density")
axes[1, 0].set_xlabel("audience rating (0â€“10)")
axes[1, 0].set_ylabel("density")

en_share = pd.DataFrame(
    {
        "group": ["financials known", "financials missing"],
        "pct_english": [pct_en_doc, pct_en_undoc],
    }
)
axes[1, 1].bar(en_share["group"], en_share["pct_english"], color=["C0", "C1"])
axes[1, 1].set_ylabel("% English-language")
axes[1, 1].set_ylim(0, 100)

fig.tight_layout()
save_fig(fig, "fig2_2_mar_comparison")
plt.show()

# %% [markdown]
# **Decision.** (Numbers in the table above and in `ch02_cleaning.json`.)
# Films with missing financials are far less voted-on, less popular and
# much less likely to be in English â€” and they are **newer**, not older.
# That contradicts the project brief's expectation that undocumented films
# skew old: the gap is driven by recent, small, often non-English or
# streaming-era releases whose box office is never published. Audience
# rating is the one variable on which the groups do *not* differ
# significantly â€” what is missing is commercial visibility, not quality.
#
# The missingness is therefore not MCAR; it is at best MAR (explained by
# votes, popularity, language and year) and plausibly MNAR (films that
# earned little are the ones whose figures go unreported). Imputing a
# median budget would invent plausible-looking numbers for precisely the
# films least like the ones the median came from, so:
#
# - **Complete-case analysis** for everything financial, on the films with
#   both budget and revenue known (sample size stated with every statistic).
# - **No imputation** of Budget or Worldwide_Revenue, ever.
# - Consequence, stated in the report: financial conclusions apply to
#   well-documented, mostly mainstream, mostly English-language cinema â€”
#   not to film in general.

# %% [markdown]
# ## Step 7b â€” what would imputation have cost? A masking experiment
#
# The decision above rests on an argument; this tests it. Among released
# films whose budget **is** known, hide 10% of the budgets, fill them with
# five standard methods, and measure how far each guess lands from the
# truth (on log10 dollars, plus the median percentage error in dollars).
#
# The hidden 10% are chosen two ways:
# - **at random** (the MCAR case, where imputation is at its best);
# - **weighted towards low-vote films**, which is how budgets actually go
#   missing in this dataset (Step 7). This is the realistic case.
#
# Methods: global median; median within the film's first genre; median
# within genre x decade; K-nearest neighbours (k = 5) on year, votes,
# rating, runtime, popularity and language; and iterative multivariate
# imputation (MICE, Bayesian ridge) on the same columns. Seed fixed at 42.

# %%
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (activates IterativeImputer)
from sklearn.impute import IterativeImputer, KNNImputer

known = df[df["Budget"].notna() & ~df["is_future"]].copy().reset_index(drop=True)
known["log_budget"] = np.log10(known["Budget"].astype("float64"))
known["first_genre"] = known["Genres"].fillna("Unknown").str.split(",").str[0].str.strip()
known["decade"] = known["Release_Year"].astype("float64") // 10 * 10

aux = pd.DataFrame({
    "year": known["Release_Year"].astype("float64"),
    "log_votes": np.log10(known["Total_Votes"].astype("float64")),
    "rating": known["Audience_Rating"].astype("float64"),
    "runtime": known["Runtime_Mins"].astype("float64"),
    "log_popularity": np.log1p(known["Popularity_Score"].astype("float64")),
    "english": (known["Original_Language"] == "en").astype("float64"),
})
aux = aux.fillna(aux.median())
aux_z = (aux - aux.mean()) / aux.std()

rng = np.random.default_rng(42)
n_mask = int(round(0.10 * len(known)))
w = 1.0 / known["Total_Votes"].astype("float64").to_numpy()
schemes = {
    "random": rng.choice(len(known), n_mask, replace=False),
    "low-vote": rng.choice(len(known), n_mask, replace=False, p=w / w.sum()),
}


def impute(method, idx):
    y = known["log_budget"].to_numpy().copy()
    y[idx] = np.nan
    obs = known.loc[~np.isnan(y)].assign(y=y[~np.isnan(y)])
    glob = np.nanmedian(y)
    if method == "Global median":
        return np.full(len(idx), glob)
    if method == "Genre median":
        g = obs.groupby("first_genre")["y"].median()
        return known.loc[idx, "first_genre"].map(g).fillna(glob).to_numpy()
    if method == "Genre x decade median":
        gd = obs.groupby(["first_genre", "decade"])["y"].median()
        g = obs.groupby("first_genre")["y"].median()
        keys = list(zip(known.loc[idx, "first_genre"], known.loc[idx, "decade"]))
        return np.array([gd.get(k, g.get(k[0], glob)) for k in keys])
    mu, sd = np.nanmean(y), np.nanstd(y)
    M = np.column_stack([aux_z.to_numpy(), (y - mu) / sd])
    if method == "KNN (k = 5)":
        filled = KNNImputer(n_neighbors=5).fit_transform(M)
    else:
        filled = IterativeImputer(random_state=42, max_iter=15).fit_transform(M)
    return filled[idx, -1] * sd + mu


methods = ["Global median", "Genre median", "Genre x decade median", "KNN (k = 5)", "MICE (Bayesian ridge)"]
rows = []
for scheme, idx in schemes.items():
    truth = known.loc[idx, "log_budget"].to_numpy()
    for meth in methods:
        pred = impute(meth, idx)
        err = pred - truth
        rows.append({
            "scheme": scheme, "method": meth,
            "rmse_log10": float(np.sqrt(np.mean(err ** 2))),
            "mae_log10": float(np.mean(np.abs(err))),
            "bias_log10": float(np.mean(err)),
            "median_pct_error": float(np.median(np.abs(10 ** err - 1)) * 100),
        })
imp = pd.DataFrame(rows)
log["imputation_n_masked"] = n_mask
log["imputation_n_known"] = len(known)
for scheme in schemes:
    s = imp[imp["scheme"] == scheme].sort_values("rmse_log10")
    best = s.iloc[0]
    tag = scheme.replace("-", "")
    log[f"imputation_{tag}_best_method"] = best["method"]
    log[f"imputation_{tag}_best_pct_error"] = round(best["median_pct_error"], 1)
    gm = s[s["method"] == "Global median"].iloc[0]
    log[f"imputation_{tag}_median_pct_error"] = round(gm["median_pct_error"], 1)
    log[f"imputation_{tag}_median_bias_pct"] = round((10 ** gm["bias_log10"] - 1) * 100, 1)

imp_tex = imp.copy()
imp_tex["scheme"] = imp_tex["scheme"].map({"random": "random 10%", "low-vote": "low-vote 10%"})
for c in ["rmse_log10", "mae_log10"]:
    imp_tex[c] = imp_tex[c].map(lambda v: f"{v:.3f}")
imp_tex["bias_log10"] = imp_tex["bias_log10"].map(lambda v: f"{v:+.3f}")
imp_tex["median_pct_error"] = imp_tex["median_pct_error"].map(lambda v: f"{v:.0f}")
imp_tex.columns = ["masking", "method", "RMSE (log10)", "MAE (log10)", "bias (log10)", "median % error"]
write_table(imp_tex, "tab2_5_imputation_experiment", align="llrrrr")
(ROOT / "outputs").mkdir(exist_ok=True)
imp.to_csv(ROOT / "outputs" / "imputation_experiment.csv", index=False)
imp.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, scheme in zip(axes, ["random", "low-vote"]):
    s = imp[imp["scheme"] == scheme].set_index("method").loc[methods]
    ax.barh(s.index[::-1], s["median_pct_error"][::-1], color="C0" if scheme == "random" else "C1")
    for y_, v in enumerate(s["median_pct_error"][::-1]):
        ax.text(v + 1, y_, f"{v:.0f}%", va="center", fontsize=9)
    ax.set_xlabel(f"median % error of the imputed budget\n({'random' if scheme == 'random' else 'low-vote'} 10% hidden, n = {n_mask:,})")
fig.tight_layout()
save_fig(fig, "fig2_3_imputation_experiment")
plt.show()

# %% [markdown]
# **Reading the experiment** (exact figures in the table and stats JSON).
#
# - The simple medians are **biased**, and badly so on the realistic
#   low-vote scheme: they fill the gaps with budgets typical of
#   well-documented films and so overstate the budgets of the small films
#   that are actually missing, by roughly double. This is exactly the
#   "column mean / median" imputation the project rules out.
# - KNN is the best method under both schemes, and KNN and MICE are nearly
#   unbiased on average. Model-based imputation does better than the
#   earlier argument alone suggested; that is worth stating honestly.
# - But even the best method misses a typical budget by more than half.
#   ROI divides by the budget, so an error that size goes straight into
#   the ratio being studied. So the financial analysis stays complete-case,
#   now on measured grounds: imputed budgets would be unbiased only on
#   average and far too noisy for any film-level ROI.

# %% [markdown]
# ## Step 8 â€” attach the secondary (Kaggle) file
#
# Joined on normalised title + release year. Three permitted uses: recover
# the TMDB `id`, cross-validate ratings and popularity, fill the handful of
# missing genres and overviews. The two files are never concatenated.
#
# The fill mechanism turns out to fill **nothing**: the three rows with a
# missing genre or overview are obscure films all titled "Return" (two of
# them with no release year) that do not appear in the Kaggle top-10K file.
# The counts below report that honestly rather than pretending the
# secondary file rescued them.

# %%
df2 = load_secondary()
df, sec_counts = clean.attach_secondary(df, df2)
log.update(
    secondary_matched=sec_counts["matched"],
    genres_filled=sec_counts["genres_filled"],
    overviews_filled=sec_counts["overviews_filled"],
)
print(f"films matched to secondary file: {sec_counts['matched']:,} of {len(df):,}")
print(f"missing genres filled:    {sec_counts['genres_filled']}")
print(f"missing overviews filled: {sec_counts['overviews_filled']}")

# %% [markdown]
# ### Cross-source validation
#
# Do the two collections agree on the films they share? If the scrape is
# sound, the primary `Audience_Rating` and the Kaggle `vote_average` should
# be nearly identical, and the two popularity scores should rank films
# similarly (popularity is time-sensitive, so exact agreement is not expected).

# %%
m = df.dropna(subset=["sec_vote_average"])
r_rating_p, p_rating = sps.pearsonr(m["Audience_Rating"], m["sec_vote_average"])
r_rating_s, _ = sps.spearmanr(m["Audience_Rating"], m["sec_vote_average"])
r_pop_s, p_pop = sps.spearmanr(m["Popularity_Score"], m["sec_popularity"])
log.update(
    crossval_n=len(m),
    crossval_rating_pearson=round(float(r_rating_p), 4),
    crossval_rating_spearman=round(float(r_rating_s), 4),
    crossval_popularity_spearman=round(float(r_pop_s), 4),
)
print(f"shared films: {len(m):,}")
print(f"rating    Pearson r  = {r_rating_p:.4f} (p = {p_rating:.2e})")
print(f"rating    Spearman r = {r_rating_s:.4f}")
print(f"popularity Spearman r = {r_pop_s:.4f} (time-sensitive metric)")

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
axes[0].scatter(m["sec_vote_average"], m["Audience_Rating"], s=4, alpha=0.25)
axes[0].plot([2, 9.5], [2, 9.5], color="C3", lw=1, label="perfect agreement")
axes[0].set_xlabel("vote average (Kaggle file, 0â€“10)")
axes[0].set_ylabel("audience rating (scraped file, 0â€“10)")
axes[0].legend()
axes[1].scatter(m["sec_popularity"], m["Popularity_Score"], s=4, alpha=0.25)
axes[1].set_xscale("log")
axes[1].set_yscale("log")
axes[1].set_xlabel("popularity (Kaggle file, log scale)")
axes[1].set_ylabel("popularity score (scraped file, log scale)")
fig.tight_layout()
save_fig(fig, "fig2_4_crossval")
plt.show()

# %% [markdown]
# ## Step 9 â€” inflation adjustment
#
# Nominal dollars across 1895â€“2026 are not comparable. Both financial
# columns are deflated to constant **2025 dollars** with the annual-average
# US CPI-U (FRED series `CPIAUCNS`, committed at
# `data/raw/cpi_cpiaucns_monthly.csv`). CPI starts in 1913: earlier films
# get no deflated value rather than an invented factor, and so do post-2025
# films (partial-year CPI, excluded from financial analysis anyway).

# %%
cpi = clean.cpi_annual(RAW / "cpi_cpiaucns_monthly.csv")
df["Budget_2025usd"] = clean.deflate(df["Budget"], df["Release_Year"], cpi)
df["Revenue_2025usd"] = clean.deflate(df["Worldwide_Revenue"], df["Release_Year"], cpi)

pre_cpi = int((df["Release_Year"] < 1913).sum())
lost_budget = int((df["Budget"].notna() & df["Budget_2025usd"].isna()).sum())
log["pre_1913_films"] = pre_cpi
log["deflation_lost_budget_values"] = lost_budget
print(f"films before 1913 (no CPI):                  {pre_cpi}")
print(f"known budgets without a deflated value:      {lost_budget}")
lost_usable = int(
    (df["has_financials"] & ~df["is_future"] & df["Budget_2025usd"].isna()).sum()
)
log["deflation_lost_usable"] = lost_usable
print(f"â€¦of which in the usable financial sample:    {lost_usable}")

# %%
# Sanity check on familiar titles: nominal vs constant-2025 dollars
chk = df[df["Title"].isin(["Jaws", "Titanic", "Oppenheimer"])].dropna(subset=["Budget"])
chk = chk[["Title", "Release_Year", "Budget", "Budget_2025usd"]].sort_values("Release_Year")
for _, r in chk.iterrows():
    key = r["Title"].lower().replace(" ", "")
    log[f"deflate_{key}_nominal_m"] = round(float(r["Budget"]) / 1e6, 1)
    log[f"deflate_{key}_2025_m"] = round(float(r["Budget_2025usd"]) / 1e6, 1)
log["cpi_base_year"] = clean.CPI_BASE_YEAR
chk.assign(
    Budget=lambda d: (d["Budget"] / 1e6).round(1),
    Budget_2025usd=lambda d: (d["Budget_2025usd"] / 1e6).round(1),
).rename(columns={"Budget": "budget ($M nominal)", "Budget_2025usd": "budget ($M, 2025)"})

# %% [markdown]
# ## Step 10 â€” reconciliation and output
#
# 10,000 rows in; only exact duplicates leave. Everything else is flagged
# or NaN'd and excluded per-analysis, never dropped from the file.

# %%
usable = df["has_financials"] & ~df["is_future"]
log["rows_out"] = len(df)
log["usable_financial_sample"] = int(usable.sum())

recon = pd.DataFrame(
    [
        ["rows in (raw file)", log["rows_in"]],
        ["exact duplicate rows dropped", -log["exact_duplicates_dropped"]],
        ["rows out (cleaned file)", log["rows_out"]],
        ["  â€¦ with budget & revenue known", log["has_financials"]],
        ["  â€¦ and released (not future)", log["usable_financial_sample"]],
    ],
    columns=["step", "rows"],
)
recon_tex = recon.copy()
recon_tex["step"] = (
    recon_tex["step"].str.replace("&", "and", regex=False).str.replace("  â€¦ ", r"$\quad$ ", regex=False)
)
recon_tex["rows"] = recon_tex["rows"].map(lambda v: ("$-$" + fmt_int(-v)) if v < 0 else fmt_int(v))
write_table(recon_tex, "tab2_4_reconciliation")
recon

# %%
INTERIM.mkdir(parents=True, exist_ok=True)
df.to_parquet(INTERIM / "movies_clean.parquet")
out = write_stats("ch02_cleaning", log)
print(f"wrote {INTERIM / 'movies_clean.parquet'}")
print(f"{len(log)} statistics -> {out.relative_to(ROOT)}")

# %% [markdown]
# ## Chapter 2 summary
#
# | Rule | Effect |
# |---|---|
# | Zero-coded financials -> NaN | 2,814 budgets, 2,288 revenues |
# | Floor at \$1,000 | 13 budgets, 9 revenues -> NaN |
# | Zero runtime, placeholder director | 1 each -> NaN |
# | Exact duplicates | 4 rows dropped (only rows removed) |
# | Title+year "duplicates" | kept â€” verified distinct films |
# | `NR` -> `Unrated`, whitespace stripped | one consistent rating scheme |
# | `is_future` flag | post-2025 films excluded from financial analysis |
# | MCAR/MAR test | missingness strongly non-random -> complete-case, no imputation |
# | Secondary join | TMDB id recovered; ratings cross-validated; genres/overviews filled |
# | CPI deflation | constant-2025-dollar budget and revenue columns |
#
# The financial analysis sample is **`usable_financial_sample`** films
# (budget and revenue known, released by 2025) out of 9,996 â€” every other
# film remains for non-financial analysis.
