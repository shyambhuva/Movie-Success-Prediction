"""Draw an unbiased random sample of films from TMDB, independent of popularity and votes.

    set TMDB_API_KEY=...        (your own key, read from the environment; never written to disk)
    python tools/fetch_tmdb_sample.py

For each release year 1960-2025:
1. list every film released that year, one quarter at a time (no vote or popularity filter);
2. draw a seeded random sample of SAMPLE_PER_YEAR films;
3. fetch each sampled film's details and credits.

Each year is saved to data/interim/tmdb_checkpoints/ as soon as it finishes, so a stopped run
resumes where it left off. Progress is written to the console line by line.
Output: data/raw/tmdb_sample_1960_2025.csv and a provenance file.
"""

import csv
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECK = ROOT / "data" / "interim" / "tmdb_checkpoints"
OUT = ROOT / "data" / "raw" / "tmdb_sample_1960_2025.csv"
PROV = ROOT / "data" / "raw" / "tmdb_sample_1960_2025.provenance.json"
API = "https://api.themoviedb.org/3"
YEARS = range(1960, 2026)
SAMPLE_PER_YEAR = 150
WORKERS = 24
RATE = 35  # requests per second for one key, under TMDB's per-key limit
_lock = threading.Lock()
_next_slot = [0.0]
FIELDS = ["tmdb_id", "title", "release_date", "year", "budget_usd", "revenue_usd", "runtime_min", "status",
          "original_language", "genres", "production_companies", "production_countries", "director",
          "lead_actors", "vote_count", "vote_average", "popularity", "overview_length"]


def log(msg):
    print(datetime.now().strftime("%H:%M:%S"), msg, flush=True)


def get(path, **params):
    key = os.environ.get("TMDB_API_KEY")
    if not key:
        sys.exit("TMDB_API_KEY is not set")
    params["api_key"] = key
    url = f"{API}{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(6):
        with _lock:  # one shared pacing schedule for all threads
            now = time.monotonic()
            slot = max(now, _next_slot[0])
            _next_slot[0] = slot + 1 / RATE
        time.sleep(max(0, slot - time.monotonic()))
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            if err.code in (429, 500, 502, 503, 504):
                time.sleep(float(err.headers.get("Retry-After", 2 * (attempt + 1))))
                continue
            raise
        except urllib.error.URLError:
            time.sleep(3 * (attempt + 1))
    return None


def month_ranges(year):
    """One calendar month at a time: a busy quarter can exceed TMDB's 10,000-film cap."""
    import calendar
    for month in range(1, 13):
        last = calendar.monthrange(year, month)[1]
        yield f"{year}-{month:02d}-01", f"{year}-{month:02d}-{last:02d}"


def list_page(job):
    start, end, page = job
    return get("/discover/movie", **{"primary_release_date.gte": start, "primary_release_date.lte": end},
               sort_by="primary_release_date.asc", include_adult="false", page=page)


def list_year(year):
    """Every film id released in the year: months listed in parallel, then all pages in parallel."""
    found = {}
    months = list(month_ranges(year))
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        firsts = list(ex.map(list_page, [(s, e, 1) for s, e in months]))
    rest = []
    for (start, end), first in zip(months, firsts):
        if not first:
            continue
        if first["total_pages"] > 500:
            log(f"  WARNING {start}..{end} has {first['total_results']} films; only 500 pages are reachable")
            # if this ever fires, split the month further by day before trusting the sample
        for r in first["results"]:
            found[r["id"]] = r.get("release_date", "")
        rest.extend((start, end, p) for p in range(2, min(first["total_pages"], 500) + 1))
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for data in ex.map(list_page, rest):
            if data:
                for r in data["results"]:
                    found[r["id"]] = r.get("release_date", "")
    return {i: d for i, d in found.items() if d.startswith(str(year))}


def detail(movie_id):
    m = get(f"/movie/{movie_id}", append_to_response="credits", language="en-US")
    if not m or not m.get("release_date"):
        return None
    crew = m.get("credits", {}).get("crew", [])
    cast = m.get("credits", {}).get("cast", [])
    return {
        "tmdb_id": m["id"], "title": m.get("title", ""), "release_date": m["release_date"],
        "year": int(m["release_date"][:4]), "budget_usd": m.get("budget", 0), "revenue_usd": m.get("revenue", 0),
        "runtime_min": m.get("runtime") or "", "status": m.get("status", ""),
        "original_language": m.get("original_language", ""),
        "genres": "|".join(g["name"] for g in m.get("genres", [])),
        "production_companies": "|".join(c["name"] for c in m.get("production_companies", [])),
        "production_countries": "|".join(c["name"] for c in m.get("production_countries", [])),
        "director": "|".join(p["name"] for p in crew if p.get("job") == "Director"),
        "lead_actors": "|".join(p["name"] for p in cast[:3]),
        "vote_count": m.get("vote_count", 0), "vote_average": m.get("vote_average", 0),
        "popularity": m.get("popularity", 0), "overview_length": len(m.get("overview") or ""),
    }


def do_year(year, population_sizes):
    path = CHECK / f"tmdb_{year}.csv"
    if path.exists():
        log(f"{year}: already done, skipping")
        return
    t = time.time()
    pop = list_year(year)
    population_sizes[year] = len(pop)
    rng = random.Random(42 + year)
    ids = sorted(pop)
    chosen = rng.sample(ids, min(SAMPLE_PER_YEAR, len(ids)))
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        rows = [d for d in ex.map(detail, chosen) if d]
    CHECK.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    log(f"{year}: population {len(pop):,}, sampled {len(chosen)}, kept {len(rows)}  ({time.time() - t:.0f}s)")


def main():
    CHECK.mkdir(parents=True, exist_ok=True)
    sizes_path = CHECK / "population_sizes.json"
    sizes = json.loads(sizes_path.read_text()) if sizes_path.exists() else {}
    started = time.time()
    for year in YEARS:
        local = {}
        do_year(year, local)
        sizes.update({str(k): v for k, v in local.items()})
        sizes_path.write_text(json.dumps(sizes), encoding="utf-8")
    rows = []
    for year in YEARS:
        with open(CHECK / f"tmdb_{year}.csv", encoding="utf-8") as fh:
            rows.extend(csv.DictReader(fh))
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    PROV.write_text(json.dumps({
        "source": "TMDB API (discover, movie details, credits)",
        "retrieved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sampling": f"uniform random sample, seed per year, up to {SAMPLE_PER_YEAR} films per release year; "
                    "no vote or popularity filter",
        "population_per_year": sizes,
        "rows": len(rows),
    }, indent=2), encoding="utf-8")
    log(f"wrote {len(rows):,} films -> {OUT} in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
