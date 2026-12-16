"""Rebuild the whole project with one command.

    python main.py             everything (about 15 minutes)
    python main.py --quick     skip re-running the combined notebook

Stages, in order:
  1. build each notebook from its source script in notebooks/source/
  2. run notebooks 01-07 top to bottom on a fresh kernel
  3. run the test suite
  4. turn the statistics into LaTeX macros and check the report
  5. export the dashboard data, the Excel workbook and the dataset report
  6. build (and, unless --quick, run) the combined 00_complete_project notebook
  7. compile the report PDF if pdflatex is installed, and the Overleaf zip

Stops at the first stage that fails, and says which.
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB = ROOT / "notebooks"
SOURCES = [
    ("nb01_data_audit.py", "01_data_audit.ipynb"),
    ("nb02_cleaning.py", "02_cleaning_and_missingness.ipynb"),
    ("nb03_univariate.py", "03_univariate.ipynb"),
    ("nb04_multivariate.py", "04_multivariate.ipynb"),
    ("nb05_features.py", "05_feature_engineering.ipynb"),
    ("nb06_modelling.py", "06_modelling.ipynb"),
    ("nb07_clustering.py", "07_clustering.ipynb"),
]


def run(label, cmd, cwd=ROOT):
    t = time.time()
    print(f"-> {label} ...", flush=True)
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-3000:])
        print(res.stderr[-3000:])
        sys.exit(f"FAILED at: {label}")
    print(f"   done in {time.time() - t:.0f}s")
    return res


def execute(nb_path):
    run(f"run {nb_path.name}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                                "--inplace", "--ExecutePreprocessor.timeout=3600", str(nb_path)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip re-running the combined notebook")
    args = ap.parse_args()

    for src, nb in SOURCES:
        run(f"build {nb}", [sys.executable, str(ROOT / "tools" / "make_nb.py"), str(NB / "source" / src), str(NB / nb)])
    for _, nb in SOURCES:
        execute(NB / nb)

    run("tests", [sys.executable, "-m", "pytest", "tests", "-q"])
    run("statistics -> LaTeX macros", [sys.executable, str(ROOT / "report" / "build_stats.py")])
    res = run("check report", [sys.executable, str(ROOT / "report" / "check_report.py"), str(ROOT / "report")])
    if "NO PROBLEMS FOUND" not in res.stdout:
        print(res.stdout)
        sys.exit("FAILED at: check report")
    run("dashboard data", [sys.executable, str(ROOT / "dashboard" / "export_data.py")])
    run("workbook and dataset report", [sys.executable, str(ROOT / "tools" / "export_outputs.py")])

    combined = NB / "00_complete_project.ipynb"
    run("build combined notebook", [sys.executable, str(ROOT / "tools" / "combine_nb.py"), str(NB), str(combined)])
    if not args.quick:
        execute(combined)

    pdflatex = shutil.which("pdflatex")
    miktex = Path.home() / "AppData" / "Local" / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64" / "pdflatex.exe"
    if not pdflatex and miktex.exists():
        pdflatex = str(miktex)
    if pdflatex:
        for i in (1, 2):
            run(f"pdflatex pass {i}", [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "template2026.tex"],
                cwd=ROOT / "report")
    else:
        print("-> pdflatex not found: skipping the PDF (upload report/overleaf_upload.zip to Overleaf instead)")
    run("Overleaf zip", [sys.executable, str(ROOT / "report" / "make_overleaf_zip.py")])
    print("All stages finished.")


if __name__ == "__main__":
    main()
