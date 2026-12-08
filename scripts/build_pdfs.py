"""build_pdfs.py — compile the venue manuscripts into tracked PDFs.

`build_venues.py` compiles in place and leaves `main.pdf` next to the build
scratch, where it is gitignored. That is right for a smoke test and wrong for
sharing: a co-author who wants to read the current paper should not have to
install a TeX engine, and neither should a reader of the repository.

So this writes named, tracked PDFs to `paper/pdf/<venue>.pdf`.

The obvious hazard is the one this repository has already been bitten by. On
27 August the five `main.pdf` files in the tree were 24 August builds: three days
and nineteen corrected numbers out of date, describing page counts that no longer
matched, while being reported as current. A tracked PDF that can
silently drift from its sources is worse than no tracked PDF, because it looks
authoritative. Two things prevent that here.

**A source fingerprint, not a timestamp.** For each venue we resolve the full
input graph -- `main.tex`, every `\\input` reachable from it, every figure it
includes, the style file and the bibliography -- and record a SHA-256 of each in
`paper/pdf/manifest.json`. `--check` recomputes them and fails if any differs.
Timestamps would be useless: git does not preserve mtimes, so every file looks
freshly modified after a clone.

**Reproducible output.** `SOURCE_DATE_EPOCH` and `FORCE_SOURCE_DATE` are pinned,
so recompiling unchanged sources produces a byte-identical PDF. Without that,
every rebuild would rewrite all seven files and each commit would carry ~10 MB of
noise. With it, only the venues whose sources actually moved produce new bytes.
Verified: two clean builds of the same sources hash identically.

The engine is recorded per venue because the two available engines do not agree
byte for byte. Tectonic is what the repository documents and is preferred when
present; pdfLaTeX + BibTeX is the fallback and is what Overleaf runs. `--check`
compares source fingerprints, never PDF bytes, so a rebuild on either engine
satisfies it and the manifest says which one was used.

Usage:
    python scripts/build_pdfs.py              # build all, refresh the manifest
    python scripts/build_pdfs.py clea         # build one
    python scripts/build_pdfs.py --check      # non-zero if any PDF is stale
    python scripts/build_pdfs.py --final      # release build: refuses while a \\ResultSlot is left
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root, for clea
from clea.paths import PAPER, PAPER_FIGURES, PDF, ROOT, venue_dir

SHARED = PAPER
FIGURES = PAPER_FIGURES
OUT = PDF
MANIFEST = OUT / "manifest.json"

# Any fixed date works; this one is arbitrary and must simply never change, or
# every PDF's bytes move at once for no reason. 2016-01-01T00:00:00Z.
SOURCE_DATE_EPOCH = "1451606400"

# Page limits excluding references and appendices, from each call for papers.
# Kept in step with build_venues.py.
LIMITS = {"clea": 9}

BUILD_JUNK = ("*.aux", "*.log", "*.out", "*.bbl", "*.blg", "*.fls",
              "*.fdb_latexmk", "*.synctex.gz", "*.toc", "*.loa")


# --------------------------------------------------------------------------
# Source graph
# --------------------------------------------------------------------------
def _resolve(spec: str, cwd: Path) -> Path | None:
    """Resolve an \\input target the way TeX would, given our search paths."""
    for base in (cwd, SHARED, ROOT):
        p = (base / spec) if not Path(spec).is_absolute() else Path(spec)
        if not p.suffix:
            p = p.with_suffix(".tex")
        if p.exists():
            return p.resolve()
    return None


def _figure_path(spec: str) -> Path:
    """The figure file \\includegraphics{spec} names (.pdf when spec has no suffix)."""
    p = FIGURES / spec
    return p if p.suffix else p.with_suffix(".pdf")


def source_files(venue: str) -> list[Path]:
    """Every file whose contents can change this venue's PDF.

    Walks \\input transitively from main.tex, collects \\includegraphics
    targets, and adds the style file and bibliography, which are pulled in by
    \\usepackage and \\bibliography rather than by \\input and so are invisible
    to the walk.
    """
    d = venue_dir(venue)
    root = d / "main.tex"
    if not root.exists():
        return []

    seen: set[Path] = set()
    figures: set[Path] = set()
    queue = [root.resolve()]
    while queue:
        f = queue.pop()
        if f in seen:
            continue
        seen.add(f)
        text = f.read_text(errors="replace")
        inputs = (_resolve(spec, f.parent) for spec in re.findall(r"\\input\{([^}]+)\}", text))
        queue += [nxt for nxt in inputs if nxt is not None]
        graphics = (_figure_path(spec) for spec in
                    re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text))
        figures |= {p.resolve() for p in graphics if p.exists()}

    extra = [SHARED / "neurips_2026.sty", SHARED / "references.bib"]
    return sorted(seen | figures | {p.resolve() for p in extra if p.exists()})


def fingerprint(venue: str) -> dict[str, str]:
    """{repo-relative path: sha256} over the venue's whole source graph."""
    out = {}
    for f in source_files(venue):
        rel = f.relative_to(ROOT).as_posix()
        out[rel] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------
def _env() -> dict[str, str]:
    e = dict(os.environ)
    e["SOURCE_DATE_EPOCH"] = SOURCE_DATE_EPOCH
    e["FORCE_SOURCE_DATE"] = "1"
    e["TEXINPUTS"] = f"{SHARED}{os.pathsep}" + e.get("TEXINPUTS", "")
    e["BIBINPUTS"] = f"{SHARED}{os.pathsep}" + e.get("BIBINPUTS", "")
    return e


def _clean(d: Path) -> None:
    for pat in BUILD_JUNK:
        for f in d.glob(pat):
            f.unlink()


def _engine() -> str | None:
    if shutil.which("tectonic"):
        return "tectonic"
    if shutil.which("pdflatex") and shutil.which("bibtex"):
        return "pdflatex"
    return None


def _engine_version(engine: str) -> str:
    """The engine's first --version line (at most 80 characters), or its name if it prints none."""
    r = subprocess.run([engine, "--version"], capture_output=True,
                       text=True, timeout=30)
    lines = (r.stdout or r.stderr).strip().splitlines()
    return lines[0].strip()[:80] if lines else engine


def _stage(tmp: Path) -> Path:
    """Mirror the paper tree into a scratch directory.

    Building in place would drop .aux/.log next to the sources. In this
    repository those sources live in a cloud-synced folder, which makes an
    in-place build both slow -- every intermediate write is synced -- and untidy,
    since three LaTeX passes over seven venues churn a lot of files someone then
    has to remember to gitignore. Staging keeps every byproduct out of the
    repository by construction; only the finished PDF is copied back.

    The manuscript's paths (\\input{sections/...}, \\graphicspath{{figures/}})
    are relative to paper/, so the mirror is paper/ itself, without the built
    PDFs, the Overleaf packages or build byproducts, at tmp/paper.
    """
    base = tmp / "paper"
    shutil.copytree(PAPER, base, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("pdf", "overleaf", *BUILD_JUNK))
    (base / "main.pdf").unlink(missing_ok=True)
    return base


def build(venue: str, engine: str, staged: Path) -> tuple[bool, str]:
    """Compile one venue inside the staged tree; (True, "") or (False, the first error line)."""
    d = staged / venue_dir(venue).relative_to(PAPER)
    if not (d / "main.tex").exists():
        return False, "no main.tex"
    _clean(d)
    (d / "main.pdf").unlink(missing_ok=True)
    env = _env()
    env["TEXINPUTS"] = f"{staged}{os.pathsep}" + env.get("TEXINPUTS", "")
    env["BIBINPUTS"] = f"{staged}{os.pathsep}" + env.get("BIBINPUTS", "")

    if engine == "tectonic":
        cmds = [["tectonic", "-X", "compile", "-Z",
                 f"search-path={staged}", "main.tex"]]
    else:
        # Three passes plus BibTeX: pass one writes the .aux, BibTeX reads it,
        # passes two and three settle references and page numbers.
        cmds = [["pdflatex", "-interaction=nonstopmode", "main.tex"],
                ["bibtex", "main"],
                ["pdflatex", "-interaction=nonstopmode", "main.tex"],
                ["pdflatex", "-interaction=nonstopmode", "main.tex"]]

    for cmd in cmds:
        r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, env=env)
        # BibTeX returns non-zero on warnings, and pdflatex under
        # nonstopmode returns non-zero for recoverable errors. The real test is
        # whether a PDF came out, checked below.
        if cmd[0] == "tectonic" and r.returncode:
            err = next((l for l in (r.stderr + r.stdout).splitlines()
                        if "error:" in l.lower() or "! " in l), "build failed")
            return False, err.strip()[:160]

    if not (d / "main.pdf").exists():
        log = (d / "main.log")
        err = "no PDF produced"
        if log.exists():
            err = next((l for l in log.read_text(errors="replace").splitlines()
                        if l.startswith("!")), err)
        return False, err.strip()[:160]
    return True, ""


def log_problems(d: Path) -> dict[str, int]:
    """Counts of the things a reader of the build log would notice."""
    log = d / "main.log"
    if not log.exists():
        return {}
    t = log.read_text(errors="replace")
    return {
        "undefined": len(re.findall(r"Warning:.*(?:undefined|Citation)", t)),
        "multiply_defined": t.count("multiply defined"),
        "overfull": t.count("Overfull"),
    }


def pages(pdf: Path) -> tuple[int, int]:
    """(body pages, total pages). Body ends where the bibliography starts."""
    info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True,
                          text=True).stdout
    m = re.search(r"Pages:\s+(\d+)", info)
    total = int(m.group(1)) if m else 0
    txt = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True,
                         text=True).stdout
    sheets = txt.split("\f")
    body = next((i for i, p in enumerate(sheets) if "References" in p), total)
    return body, total


def identity_strings() -> list[str]:
    """Names to look for, sourced from outside the repository.

    A hardcoded list of author surnames deanonymizes the repository it is meant
    to protect -- anyone who greps the tree finds the authors in the
    anonymity check itself. So the list lives in the environment
    (CLFAIR_IDENTITY_STRINGS, comma-separated) or in an untracked
    `.identity-strings` file, one per line. The structural checks in
    identity_leak() need no list and always run.
    """
    raw = os.environ.get("CLFAIR_IDENTITY_STRINGS", "")
    items = [s.strip() for s in raw.split(",")]
    local = ROOT / ".identity-strings"
    if local.exists():
        items += [ln.strip() for ln in local.read_text().splitlines()
                  if ln.strip() and not ln.startswith("#")]
    return [s for s in items if s]


def identity_leak(pdf: Path, anonymous: bool = True) -> list[str]:
    """Anonymity tripwire: nothing here may appear in a submitted PDF.

    Two layers. The name search needs a configured list (see
    identity_strings()); the structural checks do not, and are what catches a
    build that silently stopped being anonymous. They are skipped for a
    final build, where an author block and PDF metadata are correct.
    """
    txt = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True,
                         text=True).stdout
    info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True,
                          text=True).stdout
    hay = (txt + info).lower()
    leaks = [n for n in identity_strings() if n.lower() in hay]
    if not anonymous:
        return leaks

    first_page = txt.split("\f")[0]
    if "anonymous" not in first_page.lower():
        leaks.append("title block is not anonymous")
    # [ \t]* not \s*: \s eats the newline and matches the next line
    leaks += [f"PDF metadata {field} is set" for field in ("Author", "Title", "Subject", "Keywords")
              if re.search(rf"^{field}:[ \t]*(\S.*)$", info, re.M)]
    return leaks


def builds_anonymous(venue_dir: Path) -> bool:
    """True unless this venue's main.tex asks for a final build."""
    main = venue_dir / "main.tex"
    if not main.exists():
        return True
    for line in main.read_text().splitlines():
        if "neurips_2026" in line and "usepackage" in line:
            return "final" not in line.split("{")[0]
    return True


# --------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------
# \ResultSlot{<study>} marks a result still to be filled; its definition
# (\newcommand{\ResultSlot}...) is not followed by "{" and so is not counted.
RESULT_SLOT = re.compile(r"\\ResultSlot\{([^}]*)\}")


def result_slots(venue: str) -> list[str]:
    """Every \\ResultSlot placeholder left in a venue's TeX sources, as 'file:line study'."""
    return [f"{path.relative_to(ROOT)}:{n} {study}"
            for path in source_files(venue) if path.suffix == ".tex"
            for n, line in enumerate(path.read_text().splitlines(), 1)
            for study in RESULT_SLOT.findall(re.sub(r"(?<!\\)%.*", "", line))]


def report_slots(names: list[str]) -> int:
    """Print how many placeholders each venue still has; returns the total."""
    total = 0
    for v in names:
        slots = result_slots(v)
        total += len(slots)
        print(f"{v}: {len(slots)} \\ResultSlot placeholder(s) left")
    return total


def load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return {"venues": {}}


def check(names: list[str]) -> int:
    """1 when a tracked PDF is missing, stale against its sources, or out of the manifest."""
    man = load_manifest()
    stale, missing, drifted = [], [], []
    for v in names:
        pdf = OUT / f"{v}.pdf"
        rec = man.get("venues", {}).get(v)
        if not pdf.exists():
            missing.append(v)
            continue
        if rec is None:
            drifted.append(f"{v}: PDF present but not in the manifest")
            continue
        now = fingerprint(v)
        was = rec.get("sources", {})
        changed = sorted(set(now) ^ set(was))
        changed += sorted(k for k in set(now) & set(was) if now[k] != was[k])
        if changed:
            stale.append((v, changed))
        if rec.get("pdf_sha256") != hashlib.sha256(pdf.read_bytes()).hexdigest():
            drifted.append(f"{v}: {v}.pdf was edited or rebuilt without "
                           f"refreshing the manifest")

    # The loop above only visits venues that exist on disk, so a manifest entry
    # whose venue directory has been removed was invisible to it: the withdrawn
    # "ttcl" venue sat in the manifest for as long as it took someone to diff
    # the two by hand.
    for v in sorted(set(man.get("venues", {})) - set(names)):
        if not venue_dir(v).is_dir():
            drifted.append(f"{v}: in the manifest with no {venue_dir(v).relative_to(ROOT)}/")

    for v in missing:
        print(f"  MISSING  paper/pdf/{v}.pdf")
    for v, changed in stale:
        print(f"  STALE    paper/pdf/{v}.pdf — {len(changed)} source(s) changed "
              f"since it was built")
        for c in changed[:6]:
            print(f"             {c}")
        if len(changed) > 6:
            print(f"             ... and {len(changed) - 6} more")
    for d in drifted:
        print(f"  DRIFTED  {d}")

    if missing or stale or drifted:
        print("\nRun: python scripts/build_pdfs.py")
        return 1
    print(f"tracked PDFs are current for all {len(names)} venue(s) "
          f"(built with {man.get('engine', 'unknown')}).")
    return 0


def _notes(body: int, limit: int | None, problems: dict[str, int], leaks: list[str]) -> list[str]:
    """What keeps one built venue from being submittable; empty when nothing does."""
    notes = []
    if limit is not None and body > limit:
        notes.append(f"OVER by {body - limit}pp")
    if problems.get("undefined"):
        notes.append(f"{problems['undefined']} undefined ref/cite")
    if problems.get("multiply_defined"):
        notes.append(f"{problems['multiply_defined']} duplicate label")
    if problems.get("overfull"):
        notes.append(f"{problems['overfull']} overfull box")
    if leaks:
        notes.append(f"IDENTITY LEAK: {', '.join(leaks)}")
    return notes


def _build_one(v: str, engine: str, staged: Path, man: dict) -> bool:
    """Build one venue, copy its PDF to paper/pdf/, record it in man and print its row;
    True when it needs attention before submission."""
    ok, err = build(v, engine, staged)
    if not ok:
        print(f"{v:12s} {'':>5s} {'':>6s} {'':>6s}  BUILD FAILED: {err}",
              flush=True)
        return True

    d = staged / venue_dir(v).relative_to(PAPER)
    dst = OUT / f"{v}.pdf"
    shutil.copyfile(d / "main.pdf", dst)
    body, total = pages(dst)
    limit = LIMITS.get(v)
    problems = log_problems(d)
    leaks = identity_leak(dst, anonymous=builds_anonymous(d))
    notes = _notes(body, limit, problems, leaks)
    status = "; ".join(notes) or ("at limit" if limit and body == limit
                                  else "fits")

    man["venues"][v] = {
        "pdf": f"paper/pdf/{v}.pdf",
        "pdf_sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
        "body_pages": body,
        "total_pages": total,
        "page_limit": limit,
        "log": problems,
        "sources": fingerprint(v),
    }
    print(f"{v:12s} {body:5d} {total:6d} {limit or 0:6d}  {status}",
          flush=True)
    return bool(notes)


def main() -> int:
    """Build every venue's PDF (or the named ones) and the manifest; --check and --final
    only verify."""
    ap = argparse.ArgumentParser()
    ap.add_argument("venues", nargs="*")
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero if any tracked PDF is stale or missing")
    ap.add_argument("--final", action="store_true",
                    help="release build: refuse while any \\ResultSlot placeholder is left")
    args = ap.parse_args()
    names = args.venues or sorted(LIMITS)

    left = report_slots(names)
    if args.final and left:
        print("\n".join(s for v in names for s in result_slots(v)))
        print(f"refusing a release build: {left} placeholder(s) left")
        return 1
    if args.check:
        return check(names)

    engine = _engine()
    if engine is None:
        print("No TeX engine found. Install tectonic (brew install tectonic) "
              "or a TeX distribution providing pdflatex and bibtex.")
        return 1

    OUT.mkdir(parents=True, exist_ok=True)
    man = load_manifest()
    man["engine"] = _engine_version(engine)
    man.setdefault("venues", {})

    bad = 0
    print(f"engine: {man['engine']}")
    print(f"{'venue':12s} {'body':>5s} {'total':>6s} {'limit':>6s}  status",
          flush=True)
    with tempfile.TemporaryDirectory(prefix="build_pdfs_") as tmp:
        staged = _stage(Path(tmp))
        for v in names:
            bad += _build_one(v, engine, staged, man)

    MANIFEST.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n")
    print(f"\nwrote {len(names)} PDF(s) and {MANIFEST.relative_to(ROOT)}")
    if bad:
        print(f"{bad} venue(s) need attention before submission.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
