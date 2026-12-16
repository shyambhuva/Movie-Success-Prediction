"""Export the data behind the project dashboard, from the project's own outputs.

    python dashboard/export_data.py     (run after the notebooks; main.py does both)

Writes JSON files to dashboard/data/:
- films.json           one row per film in the financial sample (budget and revenue
                       known, released by 2025), constant-2025 dollars, with its
                       archetype (notebook 07) and its genre family
- missingness.json     documented vs undocumented films (notebook 02)
- imputation.json      the masking experiment (notebook 02)
- tests.json           the ten pre-stated hypothesis tests (notebook 04)
- models.json          held-out R^2 for every regression model and target (notebook 06)
- classifiers.json     the profitability benchmark (notebook 06)
- genre_families.json  genre clusters and their profiles (notebook 07)
- archetypes.json      film archetype summaries (notebook 07)
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.load import load_processed
from src.reporting import read_stats

OUT = ROOT / "dashboard" / "data"
OUTPUTS = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if hasattr(v, "item"):
        return clean(v.item())
    return v


def dump(name, rows):
    rows = [{k: clean(v) for k, v in r.items()} for r in rows]
    (OUT / name).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return len(rows)


# ---- films, with archetype and genre family
df = load_processed("movies_features")
fin = df[df["has_financials"] & ~df["is_future"]].dropna(subset=["Budget_2025usd", "Revenue_2025usd"])
arch = pd.read_csv(OUTPUTS / "film_archetypes.csv")
arch_key = {(t, int(y)): str(a) for t, y, a in zip(arch["Title"], arch["Release_Year"], arch["archetype"])}
fam = pd.read_csv(OUTPUTS / "genre_clusters.csv")
family_of = dict(zip(fam["genre"], fam["cluster"]))

films = []
for _, r in fin.iterrows():
    genres = [g.strip() for g in str(r["Genres"]).split(",") if g.strip()] if isinstance(r["Genres"], str) else []
    month = r["release_month"]
    films.append({
        "title": str(r["Title"]),
        "year": int(r["Release_Year"]),
        "decade": int(r["Release_Year"]) // 10 * 10,
        "month": None if pd.isna(month) else int(month),
        "genres": "|".join(genres),
        "budget_2025": round(float(r["Budget_2025usd"])),
        "revenue_2025": round(float(r["Revenue_2025usd"])),
        "roi": round(float(r["roi"]), 4),
        "rating": round(float(r["Audience_Rating"]), 2),
        "english": bool(r["is_english"]),
        "studio_tier": str(r["studio_tier"]),
        "content_rating": None if pd.isna(r["Content_Rating"]) else str(r["Content_Rating"]),
        "archetype": arch_key.get((str(r["Title"]), int(r["Release_Year"]))),
    })
n_films = dump("films.json", films)

# ---- missingness (notebook 02)
c = read_stats("ch02_cleaning")
dump("missingness.json", [
    {"measure": "Median release year", "known": c["mar_median_year_doc"], "missing": c["mar_median_year_undoc"], "p": c["mar_p_year"]},
    {"measure": "Median total votes", "known": c["mar_median_votes_doc"], "missing": c["mar_median_votes_undoc"], "p": c["mar_p_votes"]},
    {"measure": "Median popularity", "known": round(c["mar_median_pop_doc"], 2), "missing": round(c["mar_median_pop_undoc"], 2), "p": None},
    {"measure": "Median audience rating", "known": round(c["mar_median_rating_doc"], 2), "missing": round(c["mar_median_rating_undoc"], 2), "p": c["mar_p_rating"]},
    {"measure": "% English-language", "known": c["mar_pct_english_doc"], "missing": c["mar_pct_english_undoc"], "p": c["mar_p_language"]},
])

# ---- imputation experiment (notebook 02)
imp = pd.read_csv(OUTPUTS / "imputation_experiment.csv")
dump("imputation.json", [{
    "masking": "random" if r.scheme == "random" else "low-vote (realistic)",
    "method": r.method,
    "median_pct_error": round(r.median_pct_error, 1),
    "bias_pct": round((10 ** r.bias_log10 - 1) * 100, 1),
    "rmse_log10": round(r.rmse_log10, 3),
} for r in imp.itertuples()])

# ---- hypothesis tests (notebook 04)
ht = pd.read_csv(OUTPUTS / "hypothesis_tests.csv")
dump("tests.json", [{
    "id": f"H{i + 1}",
    "hypothesis": r.hypothesis.split(" ", 1)[1],
    "test": r.test,
    "groups": r.groups,
    "n": r.n,
    "variable": r.variable,
    "median_a": None if pd.isna(r.median_a) else round(r.median_a / 1e6, 1) if r.variable == "gross" else round(r.median_a, 2),
    "median_b": None if pd.isna(r.median_b) else round(r.median_b / 1e6, 1) if r.variable == "gross" else round(r.median_b, 2),
    "effect": round(r.effect, 3),
    "effect_name": "rank-biserial r" if r.effect_name == "r" else "epsilon squared",
    "p_holm": float(r.p_holm),
    "decision": "rejected" if r.reject else "not rejected",
} for i, r in enumerate(ht.itertuples())])

# ---- models (notebook 06)
m = read_stats("ch05_modelling")
reg = pd.read_csv(OUTPUTS / "regression_benchmark.csv")
dump("models.json", [{
    "model": r.model, "target": r.target, "test_r2": round(r.test_R2, 3), "test_rmse": round(r.test_RMSE, 3),
    "n_test": m["n_test"], "test_years": f"{m['split_year'] + 1}-2025",
} for r in reg.itertuples()])
clf = pd.read_csv(OUTPUTS / "classification_benchmark.csv")
dump("classifiers.json", [{
    "model": r.model, "baseline": "baseline" in r.model,
    "precision": round(r.precision, 3), "recall": round(r.recall, 3), "f1": round(r.F1, 3),
    "roc_auc": round(getattr(r, "_6"), 3), "pr_auc": round(getattr(r, "_7"), 3),
} for r in clf.itertuples()])

# ---- genre families and archetypes (notebook 07)
cl = read_stats("ch05_clustering")
names = {"A": "Spectacle & family", "B": "Prestige", "C": "Character-driven"}
dump("genre_families.json", [{
    "genre": r.genre, "family": r.cluster, "family_name": names.get(r.cluster, r.cluster),
    "median_budget_m": round(10 ** r.log_budget / 1e6, 1), "median_gross_m": round(10 ** r.log_gross / 1e6, 1),
    "median_roi": round(10 ** r.log_roi, 2), "median_rating": round(r.rating, 2),
    "pct_profitable": round(r.pct_profitable * 100, 1),
} for r in fam.itertuples()])
arch_names = {"1": "Blockbusters", "2": "Mid-budget underperformers", "3": "Prestige mid-budget",
              "4": "Low-budget breakouts", "5": "Flops"}
fa = pd.DataFrame(films)
dump("archetypes.json", [{
    "archetype": a, "name": arch_names.get(a, a), "films": int(len(g)),
    "median_budget_m": round(g["budget_2025"].median() / 1e6, 1), "median_gross_m": round(g["revenue_2025"].median() / 1e6, 1),
    "median_roi": round(g["roi"].median(), 2), "pct_profitable": round((g["roi"] > 1).mean() * 100, 1),
    "median_rating": round(g["rating"].median(), 2), "example": cl.get(f"arch{a}_example"),
} for a, g in fa.dropna(subset=["archetype"]).groupby("archetype")])

print(f"films.json: {n_films} rows, plus missingness, imputation, tests, models, classifiers, genre_families, archetypes")
