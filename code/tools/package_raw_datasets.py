"""Package the raw datasets as one folder of CSV files, with a README that maps them to the topics.

    python tools/package_raw_datasets.py

Copies the four raw files unchanged into outputs/raw_datasets/ and writes a README
with each file's source, row count, column list and what it is for. No analysis,
no cleaning, no merging: these are the raw files exactly as they were collected.
"""

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs" / "raw_datasets"

DATASETS = [
    {
        "file": "movies_eda_checkpoint_2.csv",
        "name": "A. TMDB scrape (primary, vote-filtered)",
        "source": "TMDB public API, scraped by the group",
        "selection": "films with at least 367 votes: the well-watched slice of TMDB",
        "use": "audience rating, popularity, runtime, content rating, production company and country, "
               "budget and revenue where recorded (zero means unknown)",
        "topics": "1, 2, 4, 6-11, 14-26, 30, 41, 44, 60-66, 73, 75, 76-90",
    },
    {
        "file": "top10K-TMDB-movies.csv",
        "name": "B. Kaggle top-rated 10K (secondary)",
        "source": "Kaggle: ahsanaseer/top-rated-tmdb-movies-10k",
        "selection": "the top-rated TMDB films: also a top-biased sample, not independent of file A",
        "use": "cross-source validation of ratings and popularity, TMDB id for joining; no financials",
        "topics": "2, 3, 5, 6, 20, 37, 39",
    },
    {
        "file": "wikidata_films_1960_2025.csv",
        "name": "C. Wikidata films with a US-dollar budget (new)",
        "source": "Wikidata Query Service (CC0); query in data/raw/wikidata_films.rq",
        "selection": "films with a recorded budget in US dollars, 1960-2025; not filtered by votes",
        "use": "budget and box office for films the vote filter leaves out; genres, directors, countries, "
               "languages and runtime; no audience ratings",
        "topics": "1, 3, 5, 7-13, 18, 23, 25, 27, 29, 31-34, 42, 44, 60-62, 70-72, 74, 85-90",
    },
    {
        "file": "tmdb_sample_1960_2025.csv",
        "name": "D. TMDB random sample, unbiased by year (new)",
        "source": "TMDB API: monthly listing, then a seeded random sample per release year",
        "selection": "uniform random sample of up to 350 films per year (seed 42), no vote or popularity filter",
        "use": "the sampling-bias check (topic 13); ratings, votes, budget and revenue for films across the "
               "full popularity range; credits for director and cast questions",
        "topics": "1, 5, 8, 12, 13, 16-18, 20, 23, 26, 33, 42-43, 60-66, 70-75, 76-90",
    },
]


def describe(path):
    head = pd.read_csv(path, nrows=5)
    n = sum(1 for _ in open(path, encoding="utf-8")) - 1
    return n, list(head.columns)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# Raw datasets: movie industry EDA and ML", "",
             "These are the raw files, unchanged from collection. Nothing has been cleaned, merged or filtered. "
             "Each file is kept separate on purpose: the sources select films differently, and combining them "
             "without a plan would count the same film twice.", "",
             "| file | rows | selection | topics it serves |", "|---|---|---|---|"]
    detail = []
    for ds in DATASETS:
        src = RAW / ds["file"]
        if not src.exists():
            print(f"skipping {ds['file']}: not collected yet")
            lines.append(f"| `{ds['file']}` | not collected yet | {ds['selection']} | {ds['topics']} |")
            continue
        shutil.copy2(src, OUT / ds["file"])
        n, cols = describe(src)
        lines.append(f"| `{ds['file']}` | {n:,} | {ds['selection']} | {ds['topics']} |")
        detail += [f"## {ds['name']}", "", f"- **File:** `{ds['file']}` ({n:,} rows, {len(cols)} columns)",
                   f"- **Source:** {ds['source']}", f"- **Selection:** {ds['selection']}",
                   f"- **Use:** {ds['use']}", f"- **Topics:** {ds['topics']}", "",
                   "Columns: " + ", ".join(f"`{c}`" for c in cols), ""]
        prov = RAW / ds["file"].replace(".csv", ".provenance.json")
        if prov.exists():
            detail += ["Provenance: " + json.dumps(json.loads(prov.read_text(encoding="utf-8")))[:600], ""]
    lines += ["", "Topic numbers refer to `movie_industry_eda_ml_topics.txt`.", ""] + detail
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {len(DATASETS)} datasets and README -> {OUT}")


if __name__ == "__main__":
    main()
