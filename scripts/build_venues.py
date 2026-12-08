"""build_venues.py — compile each venue manuscript and check its page limit.

The structural checker in validate_venue.py proves that inputs resolve and
macros are defined; it cannot prove the document builds. Two defects this
project hit were invisible to it and obvious to a compiler: a macro name
containing digits (a control sequence is letters only, so \\newcommand silently
defines nothing and derails the run) and a table-cell macro used mid-sentence.
Both are caught here.

Tectonic is the engine the repository documents. It does not read TEXINPUTS, so
the paper directory, which holds neurips_2026.sty, is passed explicitly with
-Z search-path.

Usage:
    python scripts/build_venues.py              # build all, report pages
    python scripts/build_venues.py clea         # build one
    python scripts/build_venues.py --check      # non-zero if any fails or overruns
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root, for clea
from clea.paths import PAPER, venue_dir

SHARED = PAPER

# Page limits excluding references and appendices, from each call for papers.
LIMITS = {"clea": 9}


def build(venue: str) -> tuple[bool, str]:
    d = venue_dir(venue)
    if not (d / "main.tex").exists():
        return False, "no main.tex"
    r = subprocess.run(
        ["tectonic", "-X", "compile", "-Z", f"search-path={SHARED}", "main.tex"],
        cwd=d, capture_output=True, text=True)
    if r.returncode:
        # Surface the first real TeX error rather than the whole transcript.
        err = next((l for l in (r.stderr + r.stdout).splitlines()
                    if "error:" in l.lower() or "! " in l), "build failed")
        return False, err.strip()[:160]
    return True, ""


def pages(venue: str) -> tuple[int, int]:
    """(body pages, total pages). Body ends where the bibliography starts."""
    pdf = venue_dir(venue) / "main.pdf"
    info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
    total = int(re.search(r"Pages:\s+(\d+)", info).group(1))
    txt = subprocess.run(["pdftotext", str(pdf), "-"],
                         capture_output=True, text=True).stdout
    sheets = txt.split("\f")
    body = next((i for i, p in enumerate(sheets) if "References" in p), total)
    return body, total


def main() -> int:
    """Compile each venue (or the named ones) with tectonic and report its page count."""
    ap = argparse.ArgumentParser()
    ap.add_argument("venues", nargs="*")
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero if any venue fails to build or overruns")
    args = ap.parse_args()

    if not shutil.which("tectonic"):
        print("tectonic not found. Install with: brew install tectonic")
        return 1

    names = args.venues or sorted(LIMITS)
    bad = 0
    print(f"{'venue':9s} {'body':>5s} {'total':>6s} {'limit':>6s}  status")
    for v in names:
        ok, err = build(v)
        if not ok:
            print(f"{v:9s} {'':>5s} {'':>6s} {'':>6s}  BUILD FAILED: {err}")
            bad += 1
            continue
        body, total = pages(v)
        limit = LIMITS.get(v)
        over = limit is not None and body > limit
        if over:
            bad += 1
        status = (f"OVER by {body - limit}" if over
                  else "at limit" if limit and body == limit
                  else "fits")
        print(f"{v:9s} {body:5d} {total:6d} {limit or 0:6d}  {status}")
    if args.check:
        if bad:
            print(f"\n{bad} venue(s) failed to build or exceeded the page limit.")
            return 1
        print("\nall venues build and fit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
