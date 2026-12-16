# %% [markdown]
# # 03 — Univariate visualisation
#
# Distributions of every analysis variable, one at a time. Financial
# variables are shown on linear **and** log scales — the linear panel exists
# precisely to show the skew that makes the log panel necessary. Financial
# plots use the complete-case sample (budget and revenue known, released by
# 2025); everything else uses all 9,996 cleaned films. Sample sizes are
# printed on every panel and written to `report/stats/ch03_univariate.json`.

# %%
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.load import load_interim
from src.plotting import apply_style, save_fig
from scipy import stats as sps
from sklearn.ensemble import IsolationForest

from src.reporting import fmt_int, fmt_p, write_stats, write_table

apply_style()
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

stats = {}

df = load_interim("movies_clean")
fin = df[df["has_financials"] & ~df["is_future"]].copy()
stats["n_all"] = len(df)
stats["n_financial"] = len(fin)
print(f"all films: {len(df):,}   financial sample: {len(fin):,}")

# %% [markdown]
# ## Budget and revenue — linear and log
#
# The linear panels are deliberately kept: they show that both variables
# span four orders of magnitude and pile up against zero, which is why every
# later financial plot uses a log scale.

# %%
budget = fin["Budget"].astype("float64")
revenue = fin["Worldwide_Revenue"].astype("float64")
stats["budget_skew"] = round(float(budget.skew()), 2)
stats["revenue_skew"] = round(float(revenue.skew()), 2)
stats["budget_median"] = float(budget.median())
stats["revenue_median"] = float(revenue.median())

fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
axes[0, 0].hist(budget / 1e6, bins=60, color="C0")
axes[0, 0].set_xlabel("budget ($M, nominal, linear scale)")
axes[0, 0].set_ylabel("films")
axes[0, 1].hist(np.log10(budget), bins=60, color="C0")
axes[0, 1].set_xlabel("budget (log10 dollars)")
axes[0, 1].set_ylabel("films")
axes[1, 0].hist(revenue / 1e6, bins=60, color="C2")
axes[1, 0].set_xlabel("worldwide revenue ($M, nominal, linear scale)")
axes[1, 0].set_ylabel("films")
axes[1, 1].hist(np.log10(revenue), bins=60, color="C2")
axes[1, 1].set_xlabel("worldwide revenue (log10 dollars)")
axes[1, 1].set_ylabel("films")
for ax in axes.flat:
    ax.annotate(f"n = {len(fin):,}", xy=(0.97, 0.92), xycoords="axes fraction", ha="right", fontsize=9)
fig.tight_layout()
save_fig(fig, "fig3_1_budget_revenue_dist")
plt.show()
print(f"skewness: budget {stats['budget_skew']}, revenue {stats['revenue_skew']} (log panels are near-symmetric)")

# %% [markdown]
# ## Runtime, audience rating, release year

# %%
runtime = df["Runtime_Mins"].dropna().astype("float64")
rating = df["Audience_Rating"].dropna().astype("float64")
years = df["Release_Year"].dropna().astype("float64")
stats["runtime_skew"] = round(float(runtime.skew()), 2)
stats["rating_skew"] = round(float(rating.skew()), 2)
stats["rating_mean"] = round(float(rating.mean()), 2)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
axes[0].hist(runtime, bins=60, color="C0")
axes[0].set_xlabel("runtime (minutes)")
axes[0].set_ylabel("films")
axes[1].hist(rating, bins=40, color="C1")
axes[1].set_xlabel("audience rating (0–10)")
axes[1].set_ylabel("films")
axes[2].hist(years, bins=np.arange(1895, 2030, 5), color="C4")
axes[2].set_xlabel("release year")
axes[2].set_ylabel("films")
for ax, n in zip(axes, [len(runtime), len(rating), len(years)]):
    ax.annotate(f"n = {n:,}", xy=(0.03, 0.92), xycoords="axes fraction", fontsize=9)
fig.tight_layout()
save_fig(fig, "fig3_2_runtime_rating_year_dist")
plt.show()

# %% [markdown]
# Runtime is mildly right-skewed around a ~104-minute median, with a long
# documentary/epic tail. Ratings are near-symmetric around the mid-6s — the
# vote filter (min 367 votes) has already removed the worst-rated obscure
# films. The year histogram shows the collection is heavily weighted to
# post-1990 cinema; whatever we conclude is mostly about the modern industry.

# %% [markdown]
# ## Films per year, with and without known financials
#
# Shows both the growth of the collection and where the financial
# complete-case sample actually comes from.

# %%
per_year = df.groupby(df["Release_Year"].astype("float64"))["Title"].count()
per_year_fin = fin.groupby(fin["Release_Year"].astype("float64"))["Title"].count()

fig, ax = plt.subplots(figsize=(9, 4))
ax.fill_between(per_year.index, per_year.values, color="C0", alpha=0.35, label="all films")
ax.fill_between(per_year_fin.index, per_year_fin.values, color="C0", alpha=0.9, label="budget & revenue known")
ax.set_xlabel("release year")
ax.set_ylabel("films in dataset")
ax.set_xlim(1895, 2026)
ax.legend()
save_fig(fig, "fig3_3_films_per_year")
stats["pct_films_since_1990"] = round(float((df["Release_Year"] >= 1990).mean()) * 100, 1)
stats["pct_fin_since_1990"] = round(float((fin["Release_Year"] >= 1990).mean()) * 100, 1)
plt.show()

# %% [markdown]
# ## Genre and language frequency
#
# Genres are multi-label, so films are **exploded**: a film tagged
# "Action, Adventure" counts once under each genre, and the bars sum to more
# than the number of films. The label order in the raw string is ignored.

# %%
genres = (
    df["Genres"].dropna().str.split(",").explode().str.strip().value_counts()
)
stats["n_genres"] = len(genres)
stats["top_genre"] = genres.index[0]
stats["top_genre_count"] = int(genres.iloc[0])

lang = df["Original_Language"].value_counts()
top_lang = lang.head(10)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
axes[0].barh(genres.index[::-1], genres.values[::-1], color="C0")
axes[0].set_xlabel("films carrying the genre (multi-label)")
axes[1].barh(top_lang.index[::-1], top_lang.values[::-1], color="C2")
axes[1].set_xlabel("films (top 10 of "f"{len(lang)} languages)")
axes[1].set_xscale("log")
axes[1].set_xlabel(f"films (log scale; top 10 of {len(lang)} languages)")
fig.tight_layout()
save_fig(fig, "fig3_4_genre_language_freq")
stats["second_language"] = str(lang.index[1])
stats["second_language_count"] = int(lang.iloc[1])
stats["english_to_second_ratio"] = round(float(lang.iloc[0] / lang.iloc[1]), 1)
stats["n_genre_combinations_raw"] = int(df["Genres"].nunique())
plt.show()

# %% [markdown]
# Drama dominates, as it does in every large film collection; the language
# panel needs a log scale because English outnumbers the second language
# (French) by more than ten to one (exact ratio in the stats JSON) — a
# visual reminder of how Anglophone this sample is.

# %% [markdown]
# ## Content rating

# %%
cr = df["Content_Rating"].value_counts(dropna=False)
fig, ax = plt.subplots(figsize=(7, 3.8))
labels = [str(x) for x in cr.index]
ax.bar(labels, cr.values, color="C0")
ax.set_xlabel("content rating (NR merged into Unrated)")
ax.set_ylabel("films")
save_fig(fig, "fig3_5_content_rating")
plt.show()
stats["top_content_rating"] = str(cr.index[0])
stats["top_content_rating_count"] = int(cr.iloc[0])
stats["runtime_median"] = float(runtime.median())
cr

# %% [markdown]
# ## Normality: raw against log scale
#
# Skewness, excess kurtosis and D'Agostino's K² normality test for each
# numeric variable, raw and log-transformed. With thousands of films any
# test rejects strict normality, so the useful reading is how far the log
# transform moves skewness towards 0. Q-Q plots show the same visually.

# %%
fin["roi"] = fin["Worldwide_Revenue"].astype("float64") / fin["Budget"].astype("float64")
num = {
    "budget": fin["Budget"].astype("float64"),
    "revenue": fin["Worldwide_Revenue"].astype("float64"),
    "ROI": fin["roi"],
    "total votes": df["Total_Votes"].astype("float64"),
    "runtime": runtime,
    "audience rating": rating,
}
norm_rows = []
for name, s in num.items():
    s = s.dropna()
    variants = [("raw", s)]
    if name not in ("runtime", "audience rating"):
        variants.append(("log", np.log10(s[s > 0])))
    for scale, v in variants:
        k2, p = sps.normaltest(v)
        norm_rows.append({"variable": name, "scale": scale, "n": len(v),
                          "skew": float(sps.skew(v)), "kurtosis": float(sps.kurtosis(v)),
                          "K2": float(k2), "p": float(p)})
norm = pd.DataFrame(norm_rows)
for _, r in norm.iterrows():
    key = r["variable"].replace(" ", "_").lower()
    stats[f"skew_{key}_{r['scale']}"] = round(r["skew"], 2)
norm_tex = pd.DataFrame({
    "variable": norm["variable"], "scale": norm["scale"], "n": norm["n"].map(fmt_int),
    "skewness": norm["skew"].map(lambda v: f"{v:.2f}"),
    "excess kurtosis": norm["kurtosis"].map(lambda v: f"{v:.1f}"),
    "D'Agostino p": norm["p"].map(fmt_p),
})
write_table(norm_tex, "tab3_5_normality", align="llrrrr")
norm.round(3)

# %%
fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
for col, (name, s) in enumerate([("budget", num["budget"]), ("revenue", num["revenue"]), ("ROI", num["ROI"])]):
    s = s.dropna()
    for row, (scale, v) in enumerate([("raw", s), ("log10", np.log10(s[s > 0]))]):
        ax = axes[row, col]
        sps.probplot((v - v.mean()) / v.std(), dist="norm", plot=ax)
        ax.get_lines()[0].set_markersize(2)
        ax.get_lines()[0].set_alpha(0.4)
        ax.get_lines()[1].set_color("C3")
        ax.set_title("")
        ax.set_xlabel("theoretical normal quantiles")
        ax.set_ylabel(f"{name} ({scale}), standardised")
fig.tight_layout()
save_fig(fig, "fig3_14_qq_raw_vs_log")
plt.show()

# %% [markdown]
# **Reading it.** The log transform pulls skewness from strongly positive
# (extremely so for ROI) to a moderate *negative* value: it slightly
# overcorrects, because a tail of tiny-budget and tiny-gross films becomes
# a long left tail on the log scale. The log scale is still far closer to
# symmetric than the raw scale, which is why plots and models use it, but
# normality-based tests stay off the table: the analysis uses rank-based
# tests throughout.

# %% [markdown]
# ## Outlier detection
#
# Three rules, as the course toolkit sets out: the IQR rule (beyond 1.5 IQR
# of the quartiles, the right rule for skewed data, applied on the log
# scale where the bulk is roughly symmetric), |z| > 3 on the log scale, and
# a multivariate Isolation Forest on log budget, log revenue, log ROI,
# rating and runtime (1% contamination). Outliers are **counted and named,
# never dropped**: the extremes are real films and part of the story.

# %%
logs = {
    "log budget": np.log10(fin["Budget"].astype("float64")),
    "log revenue": np.log10(fin["Worldwide_Revenue"].astype("float64")),
    "log ROI": np.log10(fin["roi"]),
    "runtime": fin["Runtime_Mins"].astype("float64"),
    "audience rating": fin["Audience_Rating"].astype("float64"),
}
out_rows = []
for name, s in logs.items():
    s = s.dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    n_iqr = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
    n_z = int((np.abs((s - s.mean()) / s.std()) > 3).sum())
    out_rows.append({"variable": name, "n": len(s), "IQR rule": n_iqr, "|z| > 3": n_z})
outl = pd.DataFrame(out_rows)
outl["IQR %"] = (100 * outl["IQR rule"] / outl["n"]).round(1)
for _, r in outl.iterrows():
    stats[f"outliers_iqr_{r['variable'].replace(' ', '_').lower()}"] = int(r["IQR rule"])

iso_X = pd.DataFrame(logs).dropna()
iso = IsolationForest(n_estimators=300, contamination=0.01, random_state=42).fit(iso_X)
iso_X = iso_X.assign(score=iso.score_samples(iso_X), flag=iso.predict(iso_X) == -1)
stats["isolation_forest_n_flagged"] = int(iso_X["flag"].sum())
flagged = fin.loc[iso_X.index[iso_X["flag"]]].assign(score=iso_X.loc[iso_X["flag"], "score"]).sort_values("score")
top_iso = flagged.head(10)
iso_tex = pd.DataFrame({
    "film": [f"{t} ({int(y)})" for t, y in zip(top_iso["Title"], top_iso["Release_Year"])],
    "budget (\\$M)": (top_iso["Budget"].astype("float64") / 1e6).map(lambda v: f"{v:,.2f}"),
    "gross (\\$M)": (top_iso["Worldwide_Revenue"].astype("float64") / 1e6).map(lambda v: f"{v:,.2f}"),
    "ROI": top_iso["roi"].map(lambda v: f"{v:,.3g}"),
    "rating": top_iso["Audience_Rating"].map(lambda v: f"{v:.1f}"),
})
write_table(pd.DataFrame({"variable": outl["variable"], "n": outl["n"].map(fmt_int),
                          "IQR rule": outl["IQR rule"].map(fmt_int), "IQR %": outl["IQR %"].map(lambda v: f"{v:.1f}"),
                          "|z| > 3": outl["|z| > 3"].map(fmt_int)}), "tab3_6_outlier_counts")
write_table(iso_tex, "tab3_7_isolation_forest", align="lrrrr")
outl

# %%
fig, ax = plt.subplots(figsize=(8, 5.2))
norm_pts = iso_X[~iso_X["flag"]]
out_pts = iso_X[iso_X["flag"]]
ax.scatter(norm_pts["log budget"], norm_pts["log revenue"], s=4, alpha=0.2, color="C0", label="typical")
ax.scatter(out_pts["log budget"], out_pts["log revenue"], s=16, color="C3", label=f"Isolation Forest outlier (n = {len(out_pts)})")
for i in top_iso.index[:5]:
    ax.annotate(f'{fin.loc[i, "Title"]}', (iso_X.loc[i, "log budget"], iso_X.loc[i, "log revenue"]),
                xytext=(5, 3), textcoords="offset points", fontsize=8)
ax.set_xlabel("budget (log10 $, nominal)")
ax.set_ylabel("worldwide revenue (log10 $, nominal)")
ax.legend(loc="lower right")
save_fig(fig, "fig3_15_isolation_forest")
plt.show()
top_iso[["Title", "Release_Year", "Budget", "Worldwide_Revenue", "roi", "Audience_Rating"]]

# %% [markdown]
# **Reading it.** The most isolated films are mostly data-quality cases,
# not market extremes: streaming originals whose recorded "revenue" is a
# token figure, a made-for-TV film, silent-era and early films with tiny
# recorded money, and a short. This is the same caveat the report makes
# about TMDB's financial columns, found here independently by an
# unsupervised method. They stay in the data and are named in the report.

# %%
out = write_stats("ch03_univariate", stats)
print(f"{len(stats)} statistics written to {out.relative_to(ROOT)}")
stats
