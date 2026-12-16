"""Combine the seven project notebooks into one complete, runnable notebook."""
import sys
from pathlib import Path

import nbformat as nbf

NB = Path(sys.argv[1])
OUT = Path(sys.argv[2])

parts = [
    ("01_data_audit.ipynb", "Part 1 — Data audit", "Chapter 1"),
    ("02_cleaning_and_missingness.ipynb", "Part 2 — Cleaning and missingness", "Chapter 2"),
    ("03_univariate.ipynb", "Part 3 — Univariate visualisation", "Chapter 3"),
    ("04_multivariate.ipynb", "Part 4 — Multivariate visualisation", "Chapter 3"),
    ("05_feature_engineering.ipynb", "Part 5 — Feature engineering and selection", "Chapter 4"),
    ("06_modelling.ipynb", "Part 6 — Model fitting", "Chapter 5"),
    ("07_clustering.ipynb", "Part 7 — Unsupervised structure: genre profiles and film archetypes", "Chapter 5"),
]

intro = """# Understanding What Makes a Movie Successful — complete project

**IT 462 Exploratory Data Analysis**, Dhirubhai Ambani University, Autumn 2026. Supervisor: Dr. Gopinath Panda.

Group: Kirtan Kamani (202401094, leader), Khanjan Shah (202401092), Shyam Bhuva (202401034), Het Bhungaliya (202401033).

This single notebook contains the whole analysis, in the order of the report: the data audit, cleaning, the missing-data investigation and imputation experiment, univariate and multivariate visualisation with formal hypothesis tests, feature engineering and selection, supervised model fitting, and unsupervised clustering. It runs top to bottom on a fresh kernel from the repository root or from `notebooks/`. It reads only `data/raw/` and imports shared code from `src/`, and it writes the same outputs as the seven chapter notebooks: cleaned and processed data, every figure in `figures/`, the statistics in `report/stats/` and the tables in `report/tables/`.

**Research questions**
1. Does a larger budget buy a higher return, or only a higher gross?
2. Which genres give the best audience rating per dollar of budget?
3. Has the profitability of a mid-budget film changed since 2000?
4. Is release timing associated with revenue?
5. Do critical and commercial success go together, and how much of either can be predicted before release?

All results are associations in observational data, not causal effects. Marketing spend, plausibly the largest omitted variable, is not in the data.

## Contents
""" + "\n".join(f"- {title} (report {ch})" for _, title, ch in parts)

cells = [nbf.v4.new_markdown_cell(intro)]
for fname, title, ch in parts:
    nb = nbf.read(NB / fname, as_version=4)
    cells.append(nbf.v4.new_markdown_cell(f"---\n# {title}\n\n*Report {ch}. Source notebook: `notebooks/{fname}`.*"))
    for c in nb.cells:
        src = c.source
        if c.cell_type == "markdown":
            # demote headings by one level so each part nests under its "Part" heading
            src = "\n".join(("#" + ln) if ln.startswith("#") else ln for ln in src.splitlines())
            cells.append(nbf.v4.new_markdown_cell(src))
        else:
            cells.append(nbf.v4.new_code_cell(src))

cells.append(nbf.v4.new_markdown_cell(
    "---\n# Conclusions\n\n"
    "The answers to the research questions, with every number, are in Chapter 6 of the report "
    "(`report/template2026.pdf`). Every figure and statistic quoted there was produced by the cells above."
))

out = nbf.v4.new_notebook(cells=cells)
out.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(out, OUT)
print(f"wrote {OUT} with {len(cells)} cells")
