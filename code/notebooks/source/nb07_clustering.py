# %% [markdown]
# # 07 — Unsupervised structure: genre profiles and film archetypes
#
# The supervised models in notebook 06 ask what predicts success. This
# notebook asks a different question with no target at all: **does the
# data fall into natural groups?** Two levels:
#
# 1. **Genre profiles.** Each genre is described by the typical film it
#    contains (budget, gross, return, rating, runtime, language, release
#    window, studio). Do genres form a few coherent families?
# 2. **Film archetypes.** Each film by its own numbers. Are there distinct
#    kinds of film, such as blockbusters, micro-budget breakouts and flops?
#
# Method, as the course toolkit sets out: standardise, PCA for a 2-D view,
# K-Means for k = 2..6 judged by silhouette and Davies-Bouldin, Ward
# hierarchical clustering as an independent check (agreement by adjusted
# Rand index), and a bootstrap to test whether the groups are stable or an
# accident of this sample. All statistics go to
# `report/stats/ch05_clustering.json`.

# %%
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.load import load_processed
from src.plotting import apply_style, save_fig
from src.reporting import fmt_int, fmt_money_m, write_stats, write_table

apply_style()
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

stats = {}
df = load_processed("movies_features")
fin = df[df["has_financials"] & ~df["is_future"]].dropna(subset=["Budget_2025usd", "Revenue_2025usd"]).copy()
fin["log_budget"] = np.log10(fin["Budget_2025usd"].astype("float64"))
fin["log_gross"] = np.log10(fin["Revenue_2025usd"].astype("float64"))
fin["log_roi"] = np.log10(fin["roi"].astype("float64"))
fin["log_votes"] = np.log10(fin["Total_Votes"].astype("float64"))
stats["n_films"] = len(fin)
print(f"financial sample: {len(fin):,} films")

# %% [markdown]
# ## Part 1 — Genre profiles
#
# Films are split into their genres (multi-label), and each genre with at
# least 50 documented films is summarised by medians and shares.

# %%
g = fin.assign(genre=fin["Genres"].str.split(",")).explode("genre")
g["genre"] = g["genre"].str.strip()
keep = g["genre"].value_counts()
keep = keep[keep >= 50].index
g = g[g["genre"].isin(keep)]


def profile(frame):
    return frame.groupby("genre").agg(
        log_budget=("log_budget", "median"),
        log_gross=("log_gross", "median"),
        log_roi=("log_roi", "median"),
        rating=("Audience_Rating", "median"),
        runtime=("Runtime_Mins", "median"),
        pct_english=("is_english", "mean"),
        pct_summer=("is_summer_release", "mean"),
        pct_major=("studio_tier", lambda s: (s == "major").mean()),
        pct_profitable=("roi", lambda s: (s > 1).mean()),
    )


prof = profile(g)
feat_labels = {"log_budget": "budget", "log_gross": "gross", "log_roi": "ROI", "rating": "rating",
               "runtime": "runtime", "pct_english": "% English", "pct_summer": "% summer",
               "pct_major": "% major studio", "pct_profitable": "% profitable"}
Z = StandardScaler().fit_transform(prof)
stats["n_genres"] = len(prof)
prof.round(2)

# %% [markdown]
# ### Choosing k

# %%
ks = range(2, 7)
metrics = []
for k in ks:
    km = KMeans(n_clusters=k, n_init=50, random_state=0).fit(Z)
    metrics.append({"k": k, "silhouette": silhouette_score(Z, km.labels_),
                    "davies_bouldin": davies_bouldin_score(Z, km.labels_), "inertia": km.inertia_,
                    "smallest_cluster": int(np.bincount(km.labels_).min())})
metrics = pd.DataFrame(metrics)
write_table(pd.DataFrame({
    "k": metrics["k"].map(str),
    "silhouette": metrics["silhouette"].map(lambda v: f"{v:.3f}"),
    "Davies-Bouldin": metrics["davies_bouldin"].map(lambda v: f"{v:.3f}"),
    "within-cluster SS": metrics["inertia"].map(lambda v: f"{v:.1f}"),
    "smallest cluster": metrics["smallest_cluster"].map(str),
}), "tab5_5_genre_k_selection", align="rrrrr")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].plot(metrics["k"], metrics["silhouette"], marker="o", color="C0")
axes[0].set_xlabel("number of clusters k")
axes[0].set_ylabel("silhouette (higher is better)")
axes[1].plot(metrics["k"], metrics["davies_bouldin"], marker="o", color="C1")
axes[1].set_xlabel("number of clusters k")
axes[1].set_ylabel("Davies-Bouldin (lower is better)")
fig.tight_layout()
save_fig(fig, "fig5_7_genre_k_selection")
plt.show()
metrics.round(3)

# %% [markdown]
# The silhouette's best k can be one that just isolates a single odd genre.
# The rule used here, fixed before looking at the clusters: take the k with
# the best silhouette **among those whose smallest cluster has at least two
# genres**, so every cluster is a family rather than a lone outlier.

# %%
ok = metrics[metrics["smallest_cluster"] >= 2]
K = int(ok.loc[ok["silhouette"].idxmax(), "k"])
best_overall = int(metrics.loc[metrics["silhouette"].idxmax(), "k"])
stats["genre_k"] = K
stats["genre_k_best_silhouette_any"] = best_overall
stats["genre_silhouette"] = round(float(ok["silhouette"].max()), 3)
stats["genre_davies_bouldin"] = round(float(ok.loc[ok["silhouette"].idxmax(), "davies_bouldin"]), 3)

km = KMeans(n_clusters=K, n_init=50, random_state=0).fit(Z)
ward = AgglomerativeClustering(n_clusters=K, linkage="ward").fit(Z)
stats["genre_kmeans_ward_ari"] = round(float(adjusted_rand_score(km.labels_, ward.labels_)), 3)

# Name clusters by rank on median gross, so names follow the data
prof["cluster_raw"] = km.labels_
rank = prof.groupby("cluster_raw")["log_gross"].mean().sort_values(ascending=False)
letter = {c: chr(ord("A") + i) for i, c in enumerate(rank.index)}
prof["cluster"] = prof["cluster_raw"].map(letter)
print(f"k = {K}; K-Means vs Ward ARI = {stats['genre_kmeans_ward_ari']}")
prof.sort_values(["cluster", "log_gross"], ascending=[True, False])[["cluster", "log_budget", "log_gross", "log_roi", "rating"]].round(2)

# %% [markdown]
# ### PCA biplot and dendrogram

# %%
pca = PCA(n_components=2).fit(Z)
P = pca.transform(Z)
ev = pca.explained_variance_ratio_
stats["genre_pc1_var"] = round(float(ev[0]) * 100, 1)
stats["genre_pc2_var"] = round(float(ev[1]) * 100, 1)
load = pd.DataFrame(pca.components_.T, index=[feat_labels[c] for c in prof.columns[:9]], columns=["PC1", "PC2"])
top1 = load["PC1"].abs().sort_values(ascending=False).index[:3].tolist()
top2 = load["PC2"].abs().sort_values(ascending=False).index[:3].tolist()
stats["genre_pc1_top"] = ", ".join(top1)
stats["genre_pc2_top"] = ", ".join(top2)

fig, ax = plt.subplots(figsize=(8.5, 6.2))
colors = {c: f"C{i}" for i, c in enumerate(sorted(prof["cluster"].unique()))}
for c in sorted(prof["cluster"].unique()):
    m = prof["cluster"].to_numpy() == c
    ax.scatter(P[m, 0], P[m, 1], s=60, color=colors[c], label=f"cluster {c}", zorder=3)
for i, name in enumerate(prof.index):
    ax.annotate(name, (P[i, 0], P[i, 1]), xytext=(5, 4), textcoords="offset points", fontsize=8)
scale = np.abs(P).max() * 0.85
for feat, (l1, l2) in load.iterrows():
    ax.arrow(0, 0, l1 * scale, l2 * scale, color="grey", alpha=0.5, width=0.004, head_width=0.08, length_includes_head=True)
    ax.text(l1 * scale * 1.1, l2 * scale * 1.1, feat, color="grey", fontsize=8, ha="center")
ax.axhline(0, color="grey", lw=0.6)
ax.axvline(0, color="grey", lw=0.6)
ax.set_xlabel(f"PC1 ({ev[0] * 100:.1f}% of variance; top: {', '.join(top1)})")
ax.set_ylabel(f"PC2 ({ev[1] * 100:.1f}%; top: {', '.join(top2)})")
ax.legend(loc="best", fontsize=9)
save_fig(fig, "fig5_8_genre_pca_biplot")
plt.show()

fig, ax = plt.subplots(figsize=(9, 4.2))
L = linkage(Z, method="ward")
dendrogram(L, labels=list(prof.index), leaf_rotation=60, ax=ax, color_threshold=L[-(K - 1), 2])
ax.set_ylabel("Ward linkage distance (standardised profiles)")
save_fig(fig, "fig5_9_genre_dendrogram")
plt.show()
load.round(2)

# %% [markdown]
# ### What each cluster looks like
#
# A heatmap of the standardised cluster means replaces the usual radar
# chart: it shows the same profile, but every cell can be compared to every
# other on one colour scale, which a radar's circular axes make hard.

# %%
zdf = pd.DataFrame(Z, index=prof.index, columns=[feat_labels[c] for c in prof.columns[:9]])
zdf["cluster"] = prof["cluster"]
cmeans = zdf.groupby("cluster").mean()
fig, ax = plt.subplots(figsize=(9.5, 0.9 + 0.6 * K))
sns.heatmap(cmeans, annot=True, fmt="+.1f", cmap="vlag", center=0, cbar_kws={"label": "standardised mean (z)"}, ax=ax)
ax.set_ylabel("cluster")
ax.set_xlabel(None)
save_fig(fig, "fig5_10_genre_cluster_profiles")
plt.show()

members = prof.groupby("cluster").apply(lambda d: ", ".join(d.sort_values("log_gross", ascending=False).index), include_groups=False)
ctab = prof.groupby("cluster").agg(
    genres=("log_gross", "size"), budget=("log_budget", "median"), gross=("log_gross", "median"),
    roi=("log_roi", "median"), rating=("rating", "median"))
write_table(pd.DataFrame({
    "cluster": ctab.index,
    "members": [members[c] for c in ctab.index],
    "median budget (\\$M)": (10 ** ctab["budget"]).map(fmt_money_m),
    "median gross (\\$M)": (10 ** ctab["gross"]).map(fmt_money_m),
    "median ROI": (10 ** ctab["roi"]).map(lambda v: f"{v:.2f}"),
    "median rating": ctab["rating"].map(lambda v: f"{v:.2f}"),
}), "tab5_6_genre_clusters", align="lp{6.5cm}rrrr")
for c in ctab.index:
    stats[f"genre_cluster_{c.lower()}_members"] = members[c]
(ROOT / "outputs").mkdir(exist_ok=True)
prof.reset_index()[["genre", "cluster", "log_budget", "log_gross", "log_roi", "rating", "pct_profitable"]].to_csv(
    ROOT / "outputs" / "genre_clusters.csv", index=False)
cmeans.round(2)

# %% [markdown]
# ### Is the grouping stable?
#
# Bootstrap: resample the films *within each genre* 200 times, rebuild the
# genre profiles, re-cluster with the same k, and compare each clustering
# with the original by adjusted Rand index (1 = identical, 0 = chance).

# %%
rng = np.random.default_rng(0)
aris = []
scaler = StandardScaler()
gr = g.reset_index(drop=True)
idx_by_genre = list(gr.groupby("genre").indices.values())
for b in range(200):
    pos = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in idx_by_genre])
    pb = profile(gr.iloc[pos]).loc[prof.index]
    lab = KMeans(n_clusters=K, n_init=20, random_state=b).fit_predict(scaler.fit_transform(pb))
    aris.append(adjusted_rand_score(km.labels_, lab))
aris = np.array(aris)
stats["genre_boot_ari_mean"] = round(float(aris.mean()), 3)
stats["genre_boot_ari_p5"] = round(float(np.percentile(aris, 5)), 3)
stats["genre_boot_share_identical"] = round(float((aris > 0.999).mean() * 100), 1)
write_table(pd.DataFrame({
    "check": ["K-Means vs Ward (ARI)", "bootstrap mean ARI (200 resamples)", "bootstrap 5th percentile ARI",
              "% of resamples reproducing the exact partition"],
    "value": [f"{stats['genre_kmeans_ward_ari']:.3f}", f"{stats['genre_boot_ari_mean']:.3f}",
              f"{stats['genre_boot_ari_p5']:.3f}", f"{stats['genre_boot_share_identical']:.1f}"],
}), "tab5_7_genre_stability", align="lr")
print(f"bootstrap ARI: mean {aris.mean():.3f}, 5th pct {np.percentile(aris, 5):.3f}")

# %% [markdown]
# **Reading Part 1** (figures in the stats JSON and tables).
#
# - Three families: **A** the spectacle and family genres (largest budgets
#   and grosses), **B** War and History (the best-rated genres, with the
#   lowest return), and **C** the character-driven genres in between.
# - PC1 is mostly about the release window, profitability and runtime;
#   PC2 about language, rating and budget, so a genre's audience and
#   release pattern separate genres as much as its money does.
# - **Stability is moderate, and we say so.** K-Means and Ward agree only
#   partly, and the bootstrap reproduces the exact partition in a minority
#   of resamples: the core members of each family are stable, the
#   borderline genres move between clusters. With 17 genres this is a
#   descriptive grouping, not a strong statistical result.

# %% [markdown]
# ## Part 2 — Film archetypes
#
# Now each film is a point: log budget, log gross, log ROI, rating, runtime
# and log votes, standardised. (Votes are post-release, which is fine here:
# this is description, not prediction.) k is chosen by silhouette on a
# fixed random sample of 3,000 films for speed, then fitted on all films.

# %%
cols = ["log_budget", "log_gross", "log_roi", "Audience_Rating", "Runtime_Mins", "log_votes"]
F = fin[cols].astype("float64").dropna()
Fz = StandardScaler().fit_transform(F)
samp = np.random.default_rng(1).choice(len(Fz), 3000, replace=False)
fk = []
for k in range(2, 8):
    lab = KMeans(n_clusters=k, n_init=20, random_state=0).fit_predict(Fz)
    fk.append({"k": k, "silhouette": silhouette_score(Fz[samp], lab[samp]),
               "davies_bouldin": davies_bouldin_score(Fz, lab)})
fk = pd.DataFrame(fk)
KF = int(fk.loc[fk["silhouette"].idxmax(), "k"])
if KF == 2:  # two groups only split big from small; report the next-best k >= 3 as well
    KF = int(fk[fk["k"] >= 3].sort_values("silhouette", ascending=False).iloc[0]["k"])
    stats["film_k_note"] = "k = 2 had the best silhouette but only splits large from small films; the best k >= 3 is used"
else:
    stats["film_k_note"] = "best silhouette"
stats["film_k"] = KF
stats["film_silhouette"] = round(float(fk.loc[fk["k"] == KF, "silhouette"].iloc[0]), 3)
fkm = KMeans(n_clusters=KF, n_init=50, random_state=0).fit(Fz)
F = F.assign(arch=fkm.labels_)
arch = fin.loc[F.index].assign(arch=fkm.labels_)
order_a = arch.groupby("arch")["log_gross"].median().sort_values(ascending=False).index
amap = {a: f"{i + 1}" for i, a in enumerate(order_a)}
arch["archetype"] = arch["arch"].map(amap)
summ = arch.groupby("archetype").agg(
    films=("roi", "size"), budget=("Budget_2025usd", "median"), gross=("Revenue_2025usd", "median"),
    roi=("roi", "median"), pct_profitable=("roi", lambda s: (s > 1).mean() * 100),
    rating=("Audience_Rating", "median"), runtime=("Runtime_Mins", "median"), votes=("Total_Votes", "median"),
    year=("Release_Year", "median"))
top_genre = arch.assign(genre=arch["Genres"].str.split(",")).explode("genre")
top_genre["genre"] = top_genre["genre"].str.strip()
tg = top_genre.groupby("archetype")["genre"].agg(lambda s: ", ".join(s.value_counts().index[:3]))
example = arch.sort_values("Total_Votes", ascending=False).groupby("archetype")["Title"].first()
write_table(pd.DataFrame({
    "archetype": summ.index, "films": summ["films"].map(fmt_int),
    "budget (\\$M)": summ["budget"].map(fmt_money_m), "gross (\\$M)": summ["gross"].map(fmt_money_m),
    "ROI": summ["roi"].map(lambda v: f"{v:.2f}"), "% profitable": summ["pct_profitable"].map(lambda v: f"{v:.0f}"),
    "rating": summ["rating"].map(lambda v: f"{v:.1f}"), "top genres": [tg[a] for a in summ.index],
    "best-known film": [example[a] for a in summ.index],
}), "tab5_8_film_archetypes", align="lrrrrrrp{3.2cm}p{2.6cm}")
arch[["Title", "Release_Year", "archetype"]].to_csv(ROOT / "outputs" / "film_archetypes.csv", index=False)
for a, r in summ.iterrows():
    stats[f"arch{a}_films"] = int(r["films"])
    stats[f"arch{a}_roi"] = round(float(r["roi"]), 2)
    stats[f"arch{a}_pct_profitable"] = round(float(r["pct_profitable"]), 1)
    stats[f"arch{a}_example"] = example[a]
summ.round(2)

# %%
P2 = PCA(n_components=2).fit(Fz)
pts = P2.transform(Fz)
fig, ax = plt.subplots(figsize=(8.5, 5.8))
for a in sorted(arch["archetype"].unique()):
    m = (arch["archetype"] == a).to_numpy()
    ax.scatter(pts[m, 0], pts[m, 1], s=4, alpha=0.35, label=f"archetype {a} (n = {m.sum():,})")
ax.set_xlabel(f"PC1 ({P2.explained_variance_ratio_[0] * 100:.1f}% of variance)")
ax.set_ylabel(f"PC2 ({P2.explained_variance_ratio_[1] * 100:.1f}%)")
leg = ax.legend(markerscale=4, fontsize=9)
save_fig(fig, "fig5_11_film_archetypes")
plt.show()
stats["film_pc12_var"] = round(float(P2.explained_variance_ratio_[:2].sum() * 100), 1)
fk.round(3)

# %% [markdown]
# **Reading Part 2.** The archetypes, ordered by median gross: big-budget
# **blockbusters** that nearly all make money; **mid-budget
# underperformers** with the lowest ratings; **prestige mid-budget films**
# with high ratings but modest returns; **low-budget breakouts** with the
# highest ROI of all; and **flops** that almost never recoup their budget.
# Two cautions. The silhouette is weak, so these are regions of a
# continuum, not separate species of film. And the flop archetype collects
# the streaming originals whose recorded "revenue" is a token figure, the
# same data issue flagged in Chapter 3, so part of that cluster is a data
# artefact rather than box-office failure.

# %%
out = write_stats("ch05_clustering", stats)
print(f"{len(stats)} statistics -> {out.relative_to(ROOT)}")
stats
