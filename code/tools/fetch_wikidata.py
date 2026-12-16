"""Fetch films with a US-dollar budget from Wikidata (CC0), for the sample-expansion analysis.

    python tools/fetch_wikidata.py

Runs data/raw/wikidata_films.rq against the public Wikidata Query Service and
writes data/raw/wikidata_films_1960_2025.csv plus a small provenance file with
the retrieval date and row count. Wikidata asks clients to identify themselves,
so the request carries only the project name.
"""

import csv
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUERY = ROOT / "data" / "raw" / "wikidata_films.rq"
OUT = ROOT / "data" / "raw" / "wikidata_films_1960_2025.csv"
PROV = ROOT / "data" / "raw" / "wikidata_films_1960_2025.provenance.json"
ENDPOINT = "https://query.wikidata.org/sparql"


WINDOW_START, WINDOW_END, STEP = 1960, 2025, 5
WINDOW_TEXT = "FILTER(?year >= 1960 && ?year <= 2025)"


def fetch_window(template, lo, hi, retries=4):
    """One five-year slice; the full range times out on the public endpoint."""
    sparql = template.replace(WINDOW_TEXT, f"FILTER(?year >= {lo} && ?year <= {hi})")
    url = ENDPOINT + "?" + urllib.parse.urlencode({"query": sparql})
    req = urllib.request.Request(url, headers={
        "Accept": "application/sparql-results+json",
        "User-Agent": "IT462-EDA-student-project/1.0",
    })
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                return json.load(resp)["results"]["bindings"]
        except urllib.error.HTTPError as err:
            if err.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
            time.sleep(30 * (attempt + 1))


def main():
    template = QUERY.read_text(encoding="utf-8")
    rows = []
    for lo in range(WINDOW_START, WINDOW_END + 1, STEP):
        hi = min(lo + STEP - 1, WINDOW_END)
        part = fetch_window(template, lo, hi)
        print(f"  {lo}-{hi}: {len(part):,} films", flush=True)
        rows.extend(part)
        time.sleep(5)  # be polite to a shared public service

    cols = ["wikidata_id", "title", "year", "budget_usd", "gross_usd", "runtime_min",
            "genres", "directors", "countries", "languages"]
    keys = ["f", "title", "year", "budget_usd", "gross_usd", "runtime_min",
            "genres", "directors", "countries", "languages"]
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            vals = [r.get(k, {}).get("value", "") for k in keys]
            vals[0] = vals[0].rsplit("/", 1)[-1]
            w.writerow(vals)

    PROV.write_text(json.dumps({
        "source": "Wikidata Query Service (CC0)",
        "query_file": "data/raw/wikidata_films.rq",
        "retrieved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rows": len(rows),
    }, indent=2), encoding="utf-8")
    print(f"wrote {len(rows):,} films -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
