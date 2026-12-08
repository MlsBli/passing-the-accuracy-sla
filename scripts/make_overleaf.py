"""make_overleaf.py — build a self-contained, Overleaf-ready package per venue.

Why this exists
---------------
Overleaf runs the compiler from the *project root*, not from the main
document's directory, so every input must be a plain descendant path of the
root. paper/ is laid out that way (main.tex at its root, its sections under
sections/), but it also holds the built PDFs, the Overleaf packages and
working notes, none of which belong in an Overleaf project.

This tool copies one venue into a package that holds exactly what it compiles:

    main.tex            the venue main
    preamble.tex        \\
    macros.tex           |  from paper/, unchanged content
    numbers.tex          |
    studies.tex          |
    references.bib       |
    neurips_2026.sty    /
    sections/*.tex      the sections main.tex reaches
    figures/*.pdf       the figures the venue actually includes

`main.tex` sits at the root, so Overleaf selects it as the main document with no
configuration, and every path is a plain descendant path that resolves from the
root. Nothing about the manuscript's content changes -- only the paths.

Usage:
    python scripts/make_overleaf.py                 # all venues -> paper/overleaf/
    python scripts/make_overleaf.py clea            # one venue
    python scripts/make_overleaf.py --zip           # also write <venue>.zip
    python scripts/make_overleaf.py --verify        # compile each package via tectonic
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root, for clea
from clea.paths import PAPER, PAPER_FIGURES, PAPER_SECTIONS, ROOT, VENUES, venue_dir

SHARED = PAPER
FIGURES = PAPER_FIGURES
OUT = PAPER / "overleaf"

# Shared files that land at the package root, keeping their basename.
ROOT_LEVEL = ["preamble.tex", "macros.tex", "numbers.tex", "studies.tex",
              "references.bib", "neurips_2026.sty"]

# Path rewrites, longest prefix first. Applied to main.tex and to every copied
# shared section, because LaTeX resolves \input against the compilation
# directory (the package root) rather than against the including file.
REWRITES = [
    ("../../shared/sec/", "sec/"),
    ("../../figures/", "figures/"),
    ("../../shared/", ""),
]

# \input{../../shared/<name>} for a shared .tex that is neither a sec/ section
# nor root-level -- metascience's claim_survival and prospective ledgers. These
# land in sec/ rather than at the root, because the flattening collapses two
# namespaces into one and a venue-local section may share the basename:
# shared/prospective.tex and venues/metascience/prospective.tex both exist, and
# under the blanket ../../shared/ -> "" rewrite both resolve to prospective.tex,
# which silently inputs the body section into the preamble.
SHARED_ROOT = re.compile(r"\\input\{\.\./\.\./shared/([^}/]+)\}")
ROOT_STEMS = {n[:-4] for n in ROOT_LEVEL if n.endswith(".tex")}


def is_shared_root(name: str) -> bool:
    return name not in ROOT_STEMS and (SHARED / f"{name}.tex").exists()


def rewrite(text: str) -> str:
    # Before the blanket prefix rules, which would send these to the root.
    text = SHARED_ROOT.sub(
        lambda m: (rf"\input{{sec/{m.group(1)}}}" if is_shared_root(m.group(1))
                   else m.group(0)),
        text)
    for old, new in REWRITES:
        text = text.replace(old, new)
    return text


def included_figures(texts: list[str]) -> set[str]:
    """Figure basenames referenced by \\includegraphics across the package."""
    names: set[str] = set()
    for t in texts:
        for arg in re.findall(r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}", t):
            names.add(Path(arg.strip()).name)
    return names


SHARED_SEC = re.compile(r"\\input\{sections/([^}]+)\}")
LOCAL = re.compile(r"\\input\{([^}/]+)\}")
# Venue files first, then shared sections, then shared root files, as the
# walk has always taken them, so a missing venue file is reported first.
KIND_ORDER = {"local": 0, "shared": 1, "root": 2}

README_TEMPLATE = """Overleaf package: {venue}

Upload this folder (or {venue}.zip) to Overleaf via New Project -> Upload Project.

main.tex is at the root, so Overleaf selects it automatically. Compile with
pdfLaTeX. No main-document or path configuration is needed.

This package is generated. Do not edit it as a source of truth -- edit
paper/ in the repository and regenerate with:

    python scripts/make_overleaf.py {venue} --zip

Reported numbers come from paper/numbers.tex, which is generated from the
frozen result CSVs by evaluation/emit_numbers.py. Editing a number here would not
change the repository and would be silently overwritten.

main.tex loads neurips_2026 with [final,dblblindworkshop], the workshop's final
format with the author block.
"""


def _shared_inputs(body: str) -> set[tuple[str, str]]:
    """The (kind, name) shared sections and shared root files body \\inputs."""
    return ({("shared", n) for n in SHARED_SEC.findall(body)}
            | {("root", n) for n in SHARED_ROOT.findall(body) if is_shared_root(n)})


def _carry(venue: str, kind: str, name: str, src: Path, dst: Path) -> str:
    """Write one \\input target into the package, its paths rewritten; returns its text."""
    f, out, what = {
        "local": (src / f"{name}.tex", dst / f"{name}.tex", "missing venue file"),
        "shared": (PAPER_SECTIONS / f"{name}.tex", dst / "sections" / f"{name}.tex",
                   "missing shared section"),
        "root": (SHARED / f"{name}.tex", dst / "sections" / f"{name}.tex", "missing shared file"),
    }[kind]
    if not f.exists():
        raise SystemExit(f"{venue}: {what} {f}")
    body = f.read_text()
    out.write_text(rewrite(body))
    return body


def _unresolved_inputs(dst: Path) -> list[str]:
    """Every \\input in the package that names no file inside it, as 'file -> arg'."""
    return [f"{tex.relative_to(dst)} -> {arg}"
            for tex in sorted(dst.rglob("*.tex"))
            for arg in (a.strip() for a in re.findall(r"\\input\{([^}]+)\}", tex.read_text()))
            if not any(c.exists() for c in (dst / arg, dst / f"{arg}.tex"))]


def _copy_figures(venue: str, collected: list[str], dst: Path) -> None:
    """Copy every figure the package's sources include into its figures/ folder."""
    missing = []
    for name in sorted(included_figures(collected)):
        cands = [FIGURES / name, FIGURES / f"{name}.pdf"]
        srcf = next((c for c in cands if c.exists()), None)
        if srcf is None:
            missing.append(name)
            continue
        shutil.copy2(srcf, dst / "figures" / srcf.name)
    if missing:
        raise SystemExit(f"{venue}: figures not found: {', '.join(missing)}")


def _carry_inputs(venue: str, main_text: str, src: Path, dst: Path) -> list[str]:
    """Carry every file main.tex reaches through \\input into the package; returns their
    original texts in the order they were carried."""
    # Transitive closure over \input, because both kinds of file can pull in a
    # shared section: main.tex does, shared sections reference shared tables,
    # and a venue-local section can embed a shared table too (clea's constraint
    # section does exactly that). Scanning only main.tex silently drops those.
    # Venue files are only ever \input from main.tex.
    pending = {("local", n) for n in LOCAL.findall(main_text)} | _shared_inputs(main_text)
    seen: set[tuple[str, str]] = set()
    collected = []
    while pending:
        item = min(pending, key=lambda it: KIND_ORDER[it[0]])
        pending.discard(item)
        if item in seen:
            continue
        seen.add(item)
        body = _carry(venue, *item, src, dst)
        collected.append(body)
        pending |= _shared_inputs(body)
    return collected


def _carry_root_level(venue: str, dst: Path) -> list[str]:
    """Write the ROOT_LEVEL shared files at the package root; returns their original texts."""
    collected = []
    for name in ROOT_LEVEL:
        s = SHARED / name
        if not s.exists():
            raise SystemExit(f"{venue}: missing shared file {s}")
        body = s.read_text()
        collected.append(body)
        # .sty and .bib carry no repository-relative input paths, but running
        # them through the same rewrite is harmless and keeps this uniform.
        (dst / name).write_text(rewrite(body))
    return collected


def build_package(venue: str) -> Path:
    """Write paper/overleaf/<venue>/: the venue, every file it \\inputs and its figures,
    with paths rewritten so the folder compiles from its own root."""
    src = venue_dir(venue)
    main = src / "main.tex"
    if not main.exists():
        raise SystemExit(f"{venue}: no main.tex")

    dst = OUT / venue
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "sections").mkdir(parents=True)
    (dst / "figures").mkdir()

    main_text = main.read_text()
    collected = [main_text, *_carry_inputs(venue, main_text, src, dst), *_carry_root_level(venue, dst)]
    (dst / "main.tex").write_text(rewrite(main_text))

    # Self-containment, checked without a TeX engine. The checks run this tool without
    # --verify (which needs tectonic), so without this check a package that
    # generates cleanly could still fail to compile, as when metascience's
    # \input{../../shared/X} form was rewritten to a root-level name that was
    # never copied. Resolving every generated \input against the package
    # catches that class at generation.
    unresolved = _unresolved_inputs(dst)
    if unresolved:
        raise SystemExit(f"{venue}: package is not self-contained, "
                         f"{len(unresolved)} unresolved input(s):\n  "
                         + "\n  ".join(unresolved))

    _copy_figures(venue, collected, dst)
    (dst / "README.txt").write_text(README_TEMPLATE.format(venue=venue))
    return dst


def make_zip(pkg: Path) -> Path:
    """pkg zipped beside it as <venue>.zip, replacing an older one."""
    z = pkg.with_suffix(".zip")
    if z.exists():
        z.unlink()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in (f for f in sorted(pkg.rglob("*")) if f.is_file()):
            zf.write(f, f.relative_to(pkg))
    return z


def verify(pkg: Path) -> tuple[bool, str]:
    """Compile the package the way Overleaf does: from the package root, with no
    search path. Any surviving `../../` would fail here."""
    if not shutil.which("tectonic"):
        return False, "tectonic not installed"
    r = subprocess.run(["tectonic", "-X", "compile", "main.tex"],
                       cwd=pkg, capture_output=True, text=True)
    if r.returncode:
        err = next((l for l in (r.stderr + r.stdout).splitlines()
                    if "error:" in l.lower() or l.startswith("! ")), "build failed")
        return False, err.strip()[:200]
    pdf = pkg / "main.pdf"
    info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
    m = re.search(r"Pages:\s+(\d+)", info)
    return True, f"{m.group(1) if m else '?'} pages"


def main() -> int:
    """Write each venue's Overleaf package, optionally zipped and compiled standalone."""
    ap = argparse.ArgumentParser()
    ap.add_argument("venues", nargs="*")
    ap.add_argument("--zip", action="store_true", help="also write <venue>.zip")
    ap.add_argument("--verify", action="store_true",
                    help="compile each package from its own root via tectonic")
    args = ap.parse_args()

    names = args.venues or sorted(VENUES)
    OUT.mkdir(exist_ok=True)

    bad = 0
    for v in names:
        pkg = build_package(v)
        files = sum(1 for f in pkg.rglob("*") if f.is_file())
        line = f"{v:9s} {files:3d} files"
        if args.zip:
            z = make_zip(pkg)
            line += f"  {z.stat().st_size / 1e6:.1f} MB zip"
        if args.verify:
            ok, msg = verify(pkg)
            line += f"  {'OK' if ok else 'FAIL'}: {msg}"
            bad += not ok
        print(line)

    if args.verify and bad:
        print(f"\n{bad} package(s) failed to compile standalone.")
        return 1
    print(f"\nPackages in {OUT.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
