# %% [markdown]
# # 06 — Model fitting
#
# Models here measure **which pre-release attributes matter**; they are not
# the point of the project. Three targets on the financial sample:
#
# - `log1p(revenue)` in constant 2025 dollars (regression)
# - `log(ROI)` (regression) — deflation cancels in the ratio
# - `is_profitable` (classification)
#
# **Honesty rules.** The train/test split is **by release year**, not
# random: models are evaluated on films they could not have seen. All
# imputation and scaling happens inside a `Pipeline`/`ColumnTransformer`
# fitted on the training years only. Post-release variables (votes,
# popularity) are excluded — Chapter 4 showed the leakage they carry. The
# class balance is reported, and accuracy is never reported alone.

# %%
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sps
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import LassoCV
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve, root_mean_squared_error, r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan

from src.features import BINARY_PREDICTORS, CATEGORICAL_PREDICTORS, NUMERIC_PREDICTORS
from src.load import load_processed
from src.plotting import apply_style, save_fig
from src.reporting import fmt_int, fmt_p, write_stats, write_table

apply_style()
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

stats = {}

df = load_processed("movies_features")
fin = df[df["has_financials"] & ~df["is_future"]].copy()
fin = fin.dropna(subset=["Budget_2025usd", "Revenue_2025usd"])  # 1910s films without CPI
fin["log_revenue"] = np.log1p(fin["Revenue_2025usd"].astype("float64"))
fin["log_roi"] = np.log(fin["roi"].astype("float64"))
fin["log_budget_2025"] = np.log1p(fin["Budget_2025usd"].astype("float64"))
stats["n_model"] = len(fin)
print(f"modelling sample: {len(fin):,} films (complete financials, released <= 2025, CPI available)")

# %% [markdown]
# ## Train/test split by release year
#
# The threshold is the 80th percentile of release years, so the test set is
# the most recent fifth of films — the setting a studio actually faces:
# predict the next years from the past.

# %%
split_year = int(fin["Release_Year"].astype("float64").quantile(0.8))
train = fin[fin["Release_Year"].astype("float64") <= split_year]
test = fin[fin["Release_Year"].astype("float64") > split_year]
stats.update(split_year=split_year, n_train=len(train), n_test=len(test))
print(f"train: {len(train):,} films (<= {split_year})   test: {len(test):,} films ({split_year + 1}–2025)")

# %% [markdown]
# ## Features and preprocessing
#
# The Chapter 4 feature set. `Release_Year` is dropped from the predictors
# for the year-split models: with the test set strictly later than every
# training film, a year coefficient would extrapolate outside its support
# and silently absorb the split itself. `genre_count` is absent because it
# is the exact sum of the genre flags (Chapter 4).

# %%
numeric = [c for c in NUMERIC_PREDICTORS if c not in ("Budget_2025usd", "Release_Year")] + ["log_budget_2025"]
binary = list(BINARY_PREDICTORS)
categorical = list(CATEGORICAL_PREDICTORS)
genre_cols = sorted(c for c in fin.columns if c.startswith("genre_") and c != "genre_count")
feature_cols = numeric + binary + genre_cols + categorical

def Xy(frame, target):
    X = frame[feature_cols].copy()
    for c in numeric:
        X[c] = X[c].astype("float64")
    for c in binary + genre_cols:
        X[c] = X[c].astype("float64")
    return X, frame[target].astype("float64" if target != "is_profitable" else "bool")

prep = ColumnTransformer(
    [
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), numeric),
        ("bin", "passthrough", binary + genre_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", drop="first"))]), categorical),
    ],
    verbose_feature_names_out=False,
)
print(f"{len(feature_cols)} input columns")

# %% [markdown]
# ## Target 1 — log1p(revenue), constant 2025 dollars
#
# ### OLS on the interpretable set
#
# Fitted with statsmodels on the training years, numerics in natural units
# (log budget keeps an elasticity reading: its coefficient is the % change
# in revenue per 1% change in budget).

# %%
def ols_matrix(frame, med=None):
    X = frame[numeric + binary + genre_cols].copy()
    for c in X.columns:
        X[c] = X[c].astype("float64")
    X["debut_director"] = X["director_mean_prior_rating"].isna().astype(float)
    if med is None:
        med = X.median(numeric_only=True)
    X = X.fillna(med)
    tiers = pd.get_dummies(frame["studio_tier"], prefix="tier", drop_first=True).astype(float)
    X = pd.concat([X, tiers], axis=1)
    return sm.add_constant(X, has_constant="add"), med

X_tr_ols, med_tr = ols_matrix(train)
# Drop columns that are (near-)constant in the training years — they make
# the design matrix rank-deficient. Reported, not silent.
counts = (X_tr_ols.drop(columns="const") != 0).sum()
degenerate = counts[counts < 10].index.tolist()
if degenerate:
    print(f"dropped from OLS (fewer than 10 non-zero training rows): {degenerate}")
    X_tr_ols = X_tr_ols.drop(columns=degenerate)
stats["ols_dropped_degenerate"] = ", ".join(degenerate) if degenerate else "none"
X_te_ols, _ = ols_matrix(test, med_tr)
X_te_ols = X_te_ols.reindex(columns=X_tr_ols.columns, fill_value=0.0)
y_tr = train["log_revenue"]
y_te = test["log_revenue"]

ols = sm.OLS(y_tr, X_tr_ols).fit()
bp_stat, bp_p, _, _ = het_breuschpagan(ols.resid, X_tr_ols)
stats["ols_rev_r2_train"] = round(float(ols.rsquared), 3)
stats["ols_rev_r2_test"] = round(float(r2_score(y_te, ols.predict(X_te_ols))), 3)
stats["ols_bp_p"] = float(bp_p)
print(f"Breusch-Pagan p = {bp_p:.2e} -> heteroscedastic, so inference below uses HC3 robust errors")

ols_r = sm.OLS(y_tr, X_tr_ols).fit(cov_type="HC3")
coef = pd.DataFrame({"coef": ols_r.params, "p (HC3)": ols_r.pvalues}).drop(index="const")
ci_all = ols_r.conf_int().drop(index="const")
coef["ci_lo"], coef["ci_hi"] = ci_all[0], ci_all[1]
top_coef = coef.reindex(coef["coef"].abs().sort_values(ascending=False).index).head(15)

coef_tex = top_coef.reset_index(names="term")
coef_tex = pd.DataFrame(
    {
        "term": coef_tex["term"],
        "coefficient": coef_tex["coef"].map(lambda v: f"{v:+.3f}"),
        "95% CI (HC3)": [f"[{lo:+.2f}, {hi:+.2f}]" for lo, hi in zip(coef_tex["ci_lo"], coef_tex["ci_hi"])],
        "p (HC3)": coef_tex["p (HC3)"].map(fmt_p),
    }
)
write_table(coef_tex, "tab5_1_ols_revenue_coefs", align="lrrr")
for term in ["tier_major", "tier_mid", "is_holiday_release", "is_summer_release", "is_english",
             "genre_documentary", "genre_animation", "genre_horror", "director_mean_prior_rating", "Runtime_Mins"]:
    if term in ols_r.params:
        stats[f"ols_coef_{term.lower()}"] = round(float(ols_r.params[term]), 3)
        stats[f"ols_p_{term.lower()}"] = float(ols_r.pvalues[term])
top_coef[["coef", "p (HC3)"]].round(3)

# %%
stats["ols_budget_elasticity"] = round(float(ols_r.params["log_budget_2025"]), 3)
stats["ols_budget_p"] = float(ols_r.pvalues["log_budget_2025"])
ci = ols_r.conf_int().loc["log_budget_2025"]
stats["ols_budget_ci_lo"] = round(float(ci[0]), 3)
stats["ols_budget_ci_hi"] = round(float(ci[1]), 3)
print(f"budget elasticity: {ols_r.params['log_budget_2025']:.3f} "
      f"[95% CI {ci[0]:.3f}, {ci[1]:.3f}], p = {ols_r.pvalues['log_budget_2025']:.1e}")
print(f"train R^2 = {stats['ols_rev_r2_train']}, test R^2 = {stats['ols_rev_r2_test']} (n test = {len(test):,})")

# %% [markdown]
# ### OLS diagnostics

# %%
fitted = ols.fittedvalues
resid = ols.resid
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
axes[0].scatter(fitted, resid, s=4, alpha=0.25)
axes[0].axhline(0, color="C3", lw=1)
axes[0].set_xlabel("fitted log1p(revenue, 2025$)")
axes[0].set_ylabel("residual")
sm.qqplot(resid, line="45", fit=True, ax=axes[1], markersize=2, alpha=0.3)
axes[1].set_xlabel("theoretical normal quantiles")
axes[1].set_ylabel("standardised residual quantiles")
axes[2].scatter(fitted, np.sqrt(np.abs(resid / resid.std())), s=4, alpha=0.25)
axes[2].set_xlabel("fitted log1p(revenue, 2025$)")
axes[2].set_ylabel("sqrt(|standardised residual|)")
fig.tight_layout()
save_fig(fig, "fig5_1_ols_diagnostics")
stats["ols_resid_skew"] = round(float(sps.skew(resid)), 2)
plt.show()

# %% [markdown]
# Residuals fan out at the low-fitted end and the Q-Q plot shows a heavy
# left tail: the model misses worst on films that earned far *less* than
# their attributes suggest — flops are idiosyncratic. Heteroscedasticity is
# confirmed by Breusch-Pagan, hence the HC3 robust standard errors above.

# %% [markdown]
# ### Regularised and gradient-boosted comparisons
#
# Ridge (alpha chosen by cross-validation inside the training years) and a
# histogram gradient-boosted tree, both through the same leakage-safe
# preprocessing. The boosted tree is the ceiling check: how much signal is
# there beyond the linear fit?

# %%
X_tr, _ = Xy(train, "log_revenue")
X_te, _ = Xy(test, "log_revenue")

results = {}
models = {
    "OLS": None,  # filled from statsmodels above
    "Ridge": Pipeline([("prep", prep), ("m", RidgeCV(alphas=np.logspace(-3, 3, 25)))]),
    "Lasso": Pipeline([("prep", prep), ("m", LassoCV(cv=5, random_state=0, max_iter=20000))]),
    "RandomForest": Pipeline([("prep", prep), ("m", RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=0))]),
    "HistGB": Pipeline([("prep", prep), ("m", HistGradientBoostingRegressor(random_state=0))]),
}
# The floor every model must clear: predict the training-years mean for every film
results["Mean baseline"] = {
    "test_R2": round(float(r2_score(y_te, np.full(len(y_te), y_tr.mean()))), 3),
    "test_RMSE": round(float(root_mean_squared_error(y_te, np.full(len(y_te), y_tr.mean()))), 3),
}
results["OLS"] = {
    "test_R2": stats["ols_rev_r2_test"],
    "test_RMSE": round(float(root_mean_squared_error(y_te, ols.predict(X_te_ols))), 3),
}
for name, pipe in models.items():
    if pipe is None:
        continue
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    results[name] = {
        "test_R2": round(float(r2_score(y_te, pred)), 3),
        "test_RMSE": round(float(root_mean_squared_error(y_te, pred)), 3),
    }
rev_results = pd.DataFrame(results).T
stats["ridge_rev_r2_test"] = float(rev_results.loc["Ridge", "test_R2"])
stats["gb_rev_r2_test"] = float(rev_results.loc["HistGB", "test_R2"])
stats["ols_rev_rmse_test"] = float(rev_results.loc["OLS", "test_RMSE"])
stats["ridge_rev_rmse_test"] = float(rev_results.loc["Ridge", "test_RMSE"])
rev_results

# %% [markdown]
# ## Target 2 — log(ROI)
#
# Identical protocol, second target. Chapter 4's mutual information already
# said this signal is weaker; here is how much weaker.

# %%
y_tr_roi = train["log_roi"]
y_te_roi = test["log_roi"]

ols_roi = sm.OLS(y_tr_roi, X_tr_ols).fit(cov_type="HC3")
roi_results = {
    "Mean baseline": {
        "test_R2": round(float(r2_score(y_te_roi, np.full(len(y_te_roi), y_tr_roi.mean()))), 3),
        "test_RMSE": round(float(root_mean_squared_error(y_te_roi, np.full(len(y_te_roi), y_tr_roi.mean()))), 3),
    },
    "OLS": {
        "test_R2": round(float(r2_score(y_te_roi, ols_roi.predict(X_te_ols))), 3),
        "test_RMSE": round(float(root_mean_squared_error(y_te_roi, ols_roi.predict(X_te_ols))), 3),
    },
}
for name, maker in {
    "Ridge": lambda: Pipeline([("prep", prep), ("m", RidgeCV(alphas=np.logspace(-3, 3, 25)))]),
    "Lasso": lambda: Pipeline([("prep", prep), ("m", LassoCV(cv=5, random_state=0, max_iter=20000))]),
    "RandomForest": lambda: Pipeline([("prep", prep), ("m", RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=0))]),
    "HistGB": lambda: Pipeline([("prep", prep), ("m", HistGradientBoostingRegressor(random_state=0))]),
}.items():
    pipe = maker()
    pipe.fit(X_tr, y_tr_roi)
    pred = pipe.predict(X_te)
    roi_results[name] = {
        "test_R2": round(float(r2_score(y_te_roi, pred)), 3),
        "test_RMSE": round(float(root_mean_squared_error(y_te_roi, pred)), 3),
    }
roi_results = pd.DataFrame(roi_results).T
stats["ols_roi_r2_test"] = float(roi_results.loc["OLS", "test_R2"])
stats["gb_roi_r2_test"] = float(roi_results.loc["HistGB", "test_R2"])
stats["roi_budget_coef"] = round(float(ols_roi.params["log_budget_2025"]), 3)
stats["roi_budget_p"] = float(ols_roi.pvalues["log_budget_2025"])
stats["ridge_roi_r2_test"] = float(roi_results.loc["Ridge", "test_R2"])
ci_roi = ols_roi.conf_int().loc["log_budget_2025"]
stats["roi_budget_ci_lo"] = round(float(ci_roi[0]), 3)
stats["roi_budget_ci_hi"] = round(float(ci_roi[1]), 3)

order = ["Mean baseline", "OLS", "Ridge", "Lasso", "RandomForest", "HistGB"]
labels = {"Mean baseline": "Mean (baseline)", "OLS": "OLS", "Ridge": "Ridge (CV alpha)", "Lasso": "Lasso (CV alpha)",
          "RandomForest": "Random forest", "HistGB": "Gradient-boosted tree"}
rev_results, roi_results = rev_results.loc[order], roi_results.loc[order]
stats["lasso_rev_r2_test"] = float(rev_results.loc["Lasso", "test_R2"])
stats["rf_rev_r2_test"] = float(rev_results.loc["RandomForest", "test_R2"])
stats["baseline_rev_r2_test"] = float(rev_results.loc["Mean baseline", "test_R2"])
stats["lasso_roi_r2_test"] = float(roi_results.loc["Lasso", "test_R2"])
stats["baseline_roi_r2_test"] = float(roi_results.loc["Mean baseline", "test_R2"])
(ROOT / "outputs").mkdir(exist_ok=True)
pd.concat([rev_results.assign(target="log revenue"), roi_results.assign(target="log ROI")]).rename(
    index=labels).reset_index(names="model").to_csv(ROOT / "outputs" / "regression_benchmark.csv", index=False)
stats["rf_roi_r2_test"] = float(roi_results.loc["RandomForest", "test_R2"])
stats["best_rev_model"] = labels[rev_results["test_R2"].idxmax()]
stats["best_rev_r2_test"] = float(rev_results["test_R2"].max())
stats["best_roi_model"] = labels[roi_results["test_R2"].idxmax()]
stats["best_roi_r2_test"] = float(roi_results["test_R2"].max())
cmp_tex = pd.DataFrame(
    {
        "model": [labels[m] for m in order],
        "R² log1p(revenue)": [f"{v:.3f}" for v in rev_results["test_R2"]],
        "RMSE log1p(revenue)": [f"{v:.3f}" for v in rev_results["test_RMSE"]],
        "R² log(ROI)": [f"{v:.3f}" for v in roi_results["test_R2"]],
        "RMSE log(ROI)": [f"{v:.3f}" for v in roi_results["test_RMSE"]],
    }
)
cmp_tex.columns = ["model", "$R^2$ revenue", "RMSE revenue", "$R^2$ ROI", "RMSE ROI"]
write_table(cmp_tex, "tab5_2_regression_comparison")
roi_results

# %%
print(f"budget coefficient on log(ROI): {ols_roi.params['log_budget_2025']:.3f} "
      f"(p = {ols_roi.pvalues['log_budget_2025']:.1e})")

# %% [markdown]
# ### Predicted vs actual, both targets

# %%
gb_rev = models["HistGB"]
pred_rev = gb_rev.predict(X_te)
gb_roi = Pipeline([("prep", prep), ("m", HistGradientBoostingRegressor(random_state=0))]).fit(X_tr, y_tr_roi)
pred_roi = gb_roi.predict(X_te)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
axes[0].scatter(y_te, pred_rev, s=5, alpha=0.3)
lims = [min(y_te.min(), pred_rev.min()), max(y_te.max(), pred_rev.max())]
axes[0].plot(lims, lims, color="C3", lw=1, ls="--")
axes[0].set_xlabel("actual log1p(revenue, 2025$)")
axes[0].set_ylabel("predicted (gradient-boosted)")
axes[0].annotate(f"R² = {stats['gb_rev_r2_test']:.2f}, n = {len(test):,}",
                 xy=(0.03, 0.93), xycoords="axes fraction", fontsize=9)
axes[1].scatter(y_te_roi, pred_roi, s=5, alpha=0.3, color="C1")
lims = [y_te_roi.min(), y_te_roi.max()]
axes[1].plot(lims, lims, color="C3", lw=1, ls="--")
axes[1].set_xlabel("actual log(ROI)")
axes[1].set_ylabel("predicted (gradient-boosted)")
axes[1].annotate(f"R² = {stats['gb_roi_r2_test']:.2f}, n = {len(test):,}",
                 xy=(0.03, 0.93), xycoords="axes fraction", fontsize=9)
fig.tight_layout()
save_fig(fig, "fig5_2_pred_vs_actual")
plt.show()

# %% [markdown]
# ## Target 3 — is_profitable (classification)
#
# **Three-way chronological split.** Inside the training years, films up to
# 2013 fit the models and 2014–2017 is a *validation* period used for one
# thing only: choosing each model's decision threshold (the one that
# maximises F1 there). Each model is then refitted on all training years
# and scored once on the untouched 2018–2025 test films with that
# threshold. The test years never influence a choice.
#
# **Two baselines** every model must beat: always predicting "profitable",
# and a one-line studio rule (profitable if a major studio is involved).
# Reported: precision, recall, F1 at the tuned threshold, ROC-AUC and
# PR-AUC (average precision). Accuracy is never reported.

# %%
y_tr_c = train["is_profitable"].astype(bool)
y_te_c = test["is_profitable"].astype(bool)
stats["class_balance_train"] = round(float(y_tr_c.mean()) * 100, 1)
stats["class_balance_test"] = round(float(y_te_c.mean()) * 100, 1)
core = train[train["Release_Year"].astype("float64") <= 2013]
val = train[train["Release_Year"].astype("float64") > 2013]
X_core, _ = Xy(core, "log_revenue")
X_val, _ = Xy(val, "log_revenue")
y_core_c, y_val_c = core["is_profitable"].astype(bool), val["is_profitable"].astype(bool)
stats.update(n_core=len(core), n_val=len(val),
             class_balance_val=round(float(y_val_c.mean()) * 100, 1))
print(f"fit: {len(core):,} films (<= 2013)   validation: {len(val):,} (2014-2017)   test: {len(test):,} (2018-2025)")
print(f"profitable share: train {stats['class_balance_train']}%, validation {stats['class_balance_val']}%, test {stats['class_balance_test']}%")


def make_clfs():
    return {
        "Logistic": Pipeline([("prep", prep), ("m", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
        "RandomForest": Pipeline([("prep", prep), ("m", RandomForestClassifier(n_estimators=400, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=0))]),
        "HistGB": Pipeline([("prep", prep), ("m", HistGradientBoostingClassifier(random_state=0))]),
        "SVC": Pipeline([("prep", prep), ("m", SVC(kernel="rbf", C=1.0, probability=True, class_weight="balanced", random_state=0))]),
    }


def best_threshold(y, prob):
    grid = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y, prob >= t) for t in grid]
    return float(grid[int(np.argmax(f1s))])


clf_results, curves, cms = {}, {}, {}
for name, pipe in make_clfs().items():
    pipe.fit(X_core, y_core_c)
    thr = best_threshold(y_val_c, pipe.predict_proba(X_val)[:, 1])
    pipe = make_clfs()[name].fit(X_tr, y_tr_c)
    prob = pipe.predict_proba(X_te)[:, 1]
    pred = prob >= thr
    clf_results[name] = {
        "threshold": thr,
        "precision": float(precision_score(y_te_c, pred)),
        "recall": float(recall_score(y_te_c, pred)),
        "F1": float(f1_score(y_te_c, pred)),
        "ROC-AUC": float(roc_auc_score(y_te_c, prob)),
        "PR-AUC": float(average_precision_score(y_te_c, prob)),
    }
    curves[name] = (roc_curve(y_te_c, prob), precision_recall_curve(y_te_c, prob))
    cms[name] = confusion_matrix(y_te_c, pred)

# Baselines
always = np.ones(len(y_te_c), dtype=bool)
studio = (test["studio_tier"] == "major").to_numpy()
for name, pred, score in [("Always profitable", always, np.full(len(y_te_c), 0.5)),
                          ("Major-studio rule", studio, studio.astype(float))]:
    clf_results[name] = {
        "threshold": float("nan"),
        "precision": float(precision_score(y_te_c, pred)),
        "recall": float(recall_score(y_te_c, pred)),
        "F1": float(f1_score(y_te_c, pred)),
        "ROC-AUC": float(roc_auc_score(y_te_c, score)),
        "PR-AUC": float(average_precision_score(y_te_c, score)),
    }
cms["Major-studio rule"] = confusion_matrix(y_te_c, studio)
clf_results = pd.DataFrame(clf_results).T

model_rows = ["Logistic", "RandomForest", "HistGB", "SVC"]
stats["clf_best_auc"] = round(float(clf_results.loc[model_rows, "ROC-AUC"].max()), 3)
stats["clf_best_auc_model"] = {"Logistic": "logistic regression", "RandomForest": "random forest", "HistGB": "gradient-boosted tree", "SVC": "SVM (RBF)"}[clf_results.loc[model_rows, "ROC-AUC"].idxmax()]
stats["clf_best_f1"] = round(float(clf_results.loc[model_rows, "F1"].max()), 3)
stats["clf_best_prauc"] = round(float(clf_results.loc[model_rows, "PR-AUC"].max()), 3)
stats["majority_baseline_f1"] = round(float(clf_results.loc["Always profitable", "F1"]), 3)
stats["majority_baseline_prauc"] = round(float(clf_results.loc["Always profitable", "PR-AUC"]), 3)
stats["studio_rule_f1"] = round(float(clf_results.loc["Major-studio rule", "F1"]), 3)
stats["studio_rule_auc"] = round(float(clf_results.loc["Major-studio rule", "ROC-AUC"]), 3)
for name in model_rows:
    for metric in ["precision", "recall"]:
        stats[f"clf_{name.lower()}_{metric}"] = round(float(clf_results.loc[name, metric]), 3)
    stats[f"clf_{name.lower()}_auc"] = round(float(clf_results.loc[name, "ROC-AUC"]), 3)
    stats[f"clf_{name.lower()}_f1"] = round(float(clf_results.loc[name, "F1"]), 3)

labels_c = {"Logistic": "Logistic regression (balanced)", "RandomForest": "Random forest", "HistGB": "Gradient-boosted tree",
            "SVC": "SVM, RBF kernel", "Always profitable": "Always `profitable' (baseline)", "Major-studio rule": "Major-studio rule (baseline)"}
clf_tex = clf_results.loc[["Always profitable", "Major-studio rule"] + model_rows].reset_index(names="model")
clf_tex["model"] = clf_tex["model"].map(labels_c)
clf_tex["threshold"] = clf_tex["threshold"].map(lambda v: "--" if np.isnan(v) else f"{v:.2f}")
for c in ["precision", "recall", "F1", "ROC-AUC", "PR-AUC"]:
    clf_tex[c] = clf_tex[c].map(lambda v: f"{v:.3f}")
write_table(clf_tex[["model", "threshold", "precision", "recall", "F1", "ROC-AUC", "PR-AUC"]], "tab5_3_classification")
clf_results.rename(index=labels_c).reset_index(names="model").to_csv(
    ROOT / "outputs" / "classification_benchmark.csv", index=False)
clf_results.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for name in model_rows:
    (fpr, tpr, _), (prec, rec, _) = curves[name]
    axes[0].plot(fpr, tpr, label=f"{labels_c[name]} (AUC {clf_results.loc[name, 'ROC-AUC']:.2f})")
    axes[1].plot(rec, prec, label=f"{labels_c[name]} (AP {clf_results.loc[name, 'PR-AUC']:.2f})")
axes[0].plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="chance")
axes[0].set_xlabel("false positive rate")
axes[0].set_ylabel("true positive rate")
axes[0].legend(loc="lower right", fontsize=8)
axes[1].axhline(y_te_c.mean(), ls="--", color="grey", lw=1, label=f"base rate ({y_te_c.mean():.2f})")
axes[1].set_xlabel("recall (share of profitable films found)")
axes[1].set_ylabel("precision (share of 'profitable' calls correct)")
axes[1].legend(loc="lower left", fontsize=8)
fig.tight_layout()
save_fig(fig, "fig5_3_roc_pr")
plt.show()

# %%
best_name = clf_results.loc[model_rows, "ROC-AUC"].idxmax()
fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
for ax, name in zip(axes, ["Major-studio rule", best_name]):
    cm = cms[name]
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=11)
    ax.set_xticks([0, 1], ["predicted\nnot profitable", "predicted\nprofitable"])
    ax.set_yticks([0, 1], ["actually\nnot profitable", "actually\nprofitable"])
    ax.set_xlabel(labels_c[name])
    ax.grid(False)
fig.tight_layout()
save_fig(fig, "fig5_4_confusion_matrices")
plt.show()

# %% [markdown]
# ## Generalisation to an unseen group
#
# The year split tests new *years*. A harder test is a new *kind* of film:
# train on English-language films only (all training years) and test on
# the non-English films of the test years, which the models never saw a
# single example of. If the attributes carry a general signal, it should
# transfer.

# %%
eng_tr = train[train["is_english"].astype(bool)]
ne_te = test[~test["is_english"].astype(bool)]
X_eng, _ = Xy(eng_tr, "log_revenue")
X_ne, _ = Xy(ne_te, "log_revenue")
gen = {}
for name, maker in [("Ridge (revenue)", lambda: Pipeline([("prep", prep), ("m", RidgeCV(alphas=np.logspace(-3, 3, 25)))]))]:
    m_ = maker().fit(X_eng, eng_tr["log_revenue"])
    gen["Ridge, log revenue: R²"] = r2_score(ne_te["log_revenue"], m_.predict(X_ne))
    gen["Ridge, log revenue: R² (English test films)"] = r2_score(test.loc[test["is_english"].astype(bool), "log_revenue"],
                                                                 m_.predict(Xy(test[test["is_english"].astype(bool)], "log_revenue")[0]))
c_ = make_clfs()["Logistic"].fit(X_eng, eng_tr["is_profitable"].astype(bool))
gen["Logistic, profitable: ROC-AUC"] = roc_auc_score(ne_te["is_profitable"].astype(bool), c_.predict_proba(X_ne)[:, 1])
stats["unseen_n_test"] = len(ne_te)
stats["unseen_n_train"] = len(eng_tr)
stats["unseen_rev_r2"] = round(float(gen["Ridge, log revenue: R²"]), 3)
stats["unseen_rev_r2_english"] = round(float(gen["Ridge, log revenue: R² (English test films)"]), 3)
stats["unseen_clf_auc"] = round(float(gen["Logistic, profitable: ROC-AUC"]), 3)
write_table(pd.DataFrame({
    "test": ["log revenue, Ridge: $R^2$ on non-English test films",
             "log revenue, Ridge: $R^2$ on English test films (reference)",
             "profitable, logistic: ROC-AUC on non-English test films"],
    "value": [f"{stats['unseen_rev_r2']:.3f}", f"{stats['unseen_rev_r2_english']:.3f}", f"{stats['unseen_clf_auc']:.3f}"],
}), "tab5_4_unseen_group", align="lr")
pd.Series(gen).round(3)

# %% [markdown]
# ## Which features matter — permutation importance
#
# Importance on the held-out years for the gradient-boosted revenue model:
# how much test R² is lost when each feature is shuffled.

# %%
pi = permutation_importance(gb_rev, X_te, y_te, n_repeats=10, random_state=0, scoring="r2")
imp = pd.Series(pi.importances_mean, index=X_te.columns).sort_values(ascending=False)
stats["perm_top_feature"] = str(imp.index[0])
stats["perm_top_drop"] = round(float(imp.iloc[0]), 3)
stats["perm_second_drop"] = round(float(imp.iloc[1]), 3)
stats["perm_second_feature"] = str(imp.index[1])

top10 = imp.head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.barh(top10.index, top10.values, color="C0")
ax.set_xlabel(f"mean test-R² drop when shuffled (n = {len(test):,} held-out films)")
save_fig(fig, "fig5_5_permutation_importance")
plt.show()
imp.head(10).round(3)

# %% [markdown]
# ## Coefficient forest plot
#
# The OLS coefficients for both targets side by side, each with its HC3
# robust 95% interval, for the terms that matter most for revenue. A bar
# crossing zero is a coefficient the data cannot distinguish from no
# association. Seeing both targets together shows which attributes travel
# with gross but not with return.

# %%
terms = coef.reindex(coef["coef"].abs().sort_values(ascending=False).index).head(14).index[::-1]
ci_roi_all = ols_roi.conf_int()
fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True)
for ax, model_, title, col in [(axes[0], ols_r, "log revenue", "C0"), (axes[1], ols_roi, "log ROI", "C1")]:
    ci_ = model_.conf_int().loc[terms]
    est = model_.params.loc[terms]
    ypos = np.arange(len(terms))
    ax.errorbar(est, ypos, xerr=[est - ci_[0], ci_[1] - est], fmt="o", color=col, ecolor=col, capsize=3, ms=4)
    ax.axvline(0, color="grey", lw=1, ls="--")
    ax.set_yticks(ypos, list(terms))
    ax.set_xlabel(f"OLS coefficient on {title} (HC3 95% CI)")
fig.tight_layout()
save_fig(fig, "fig5_6_coefficient_forest")
plt.show()
both = pd.DataFrame({"revenue": ols_r.params.loc[terms], "roi": ols_roi.params.loc[terms],
                     "roi_p": ols_roi.pvalues.loc[terms]})
stats["forest_sign_flips"] = int(((both["revenue"] > 0) != (both["roi"] > 0)).sum())
both.round(3)

# %%
out = write_stats("ch05_modelling", stats)
print(f"{len(stats)} statistics -> {out.relative_to(ROOT)}")
stats

# %% [markdown]
# ## What the models say (carried to the report)
#
# Numbers quoted from `report/stats/ch05_modelling.json`; the prose
# observations here are confirmed against the executed outputs above.
#
# Exact values are in `report/stats/ch05_modelling.json` and the tables
# above; the report quotes them from there.
#
# - Revenue is moderately predictable from pre-release attributes alone;
#   **log(ROI) is almost unpredictable** across every model class. The gap
#   is the finding: what a film *is* largely determines the scale of its
#   gross, but how much it returns per dollar depends on things outside
#   these attributes — plausibly marketing, release competition and word
#   of mouth, none of which the data contains.
# - The gradient-boosted tree does not beat the regularised linear model
#   on either target, so there is little non-linear signal beyond the
#   linear fit and the OLS coefficients are a fair summary.
# - Budget dominates revenue in both the OLS elasticity (below 1: bigger
#   budgets are associated with less-than-proportionally bigger gross) and
#   the permutation importances. Its coefficient on log(ROI) is negative:
#   bigger budgets are associated with *lower* returns per dollar.
# - The classifier's F1 barely clears the predict-always-profitable
#   baseline; its AUC shows modest real ranking skill. The profitable share
#   itself falls between the training and test years, consistent with
#   Chapter 3's declining-ROI decade trend.
