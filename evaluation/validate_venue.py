r"""validate_venue.py — structural checks on a venue manuscript.

No LaTeX toolchain required. Expands input directives recursively and verifies
included file exists, every \ref resolves, no label is defined twice, every
generated macro used is defined, and every citation is in the bibliography.
Catches the failure modes that matter when five manuscripts share one source of
numbers; it cannot check that the result compiles or fits a page limit.

A structural problem fails the run. The page count is an ESTIMATE and only warns
-- scripts/build_venues.py compiles each venue and is the gate for page limits.

Usage: python evaluation/validate_venue.py [venue ...]
"""
from __future__ import annotations
import hashlib
import json as _json
import re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))  # build_pdfs.py
import build_pdfs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root, for clea
from clea.paths import PAPER, PDF, ROOT, VENUES, venue_dir

# Page limits excluding references and appendices, from each call for papers.
LIMITS = {"clea": 9}

# NeurIPS single-column body holds roughly this many words per page once the
# title block, section headings and inter-paragraph space are accounted for.
#
# Refitted 27 Aug 2026 by least squares against real pdfLaTeX builds of all seven
# versions, measured to the page before the References heading:
#
#   ai4good 4774w 2fig 2tab -> 9    metascience 4508w 1fig 0tab -> 8
#   cl4fm   4337w 2fig 2tab -> 8    taieval     4294w 1fig 2tab -> 8
#   clea    4923w 0fig 2tab -> 9
#                                   ttcl-short  3116w 1fig 1tab -> 6
#
# The previous constants (540 / 0.30 / 0.26) were fitted when no version carried
# two body figures, and they charged far too much per float: they put cl4fm at
# 9.2/8 and ai4good at 10.0/9 while both compiled at their limit exactly. Since
# floats share pages with text rather than displacing a fixed slab of it, the
# fitted float costs came down to 0.17 and 0.12. Residuals are now within
# +/-0.24pp on all seven, and the fit was constrained never to run more than
# 0.25pp optimistic, so the estimator stays a usable early warning.
#
# Refit before tightening any of this: scripts/build_venues.py compiles and is the
# only real gate.
WORDS_PER_PAGE = 570
# A float costs roughly this fraction of a page including its caption.
FIGURE_PAGES = 0.17
TABLE_PAGES = 0.12
# The estimate is worth about a quarter page either way -- float placement alone
# moves it more than that. Inside this band we report "near limit" rather than
# failing, because only a real pdflatex build settles it.
PAGE_SLACK = 0.25

# Above the slack band the estimate is reported as an overrun but does NOT fail
# the run, because the estimate has been wrong in exactly that range: with the
# current manuscripts it puts ai4good at ~9.5/9 and cl4fm at ~8.5/8 while real
# Tectonic builds put both exactly at their limit. Failing on that failed the check
# on a repository whose manuscripts all fit, which is worse than not checking --
# it teaches everyone to ignore the check.
#
# scripts/build_venues.py compiles and measures, and is the gate for page limits.
# This estimator keeps a backstop for a gross overrun only: an estimate more
# than a full page over is usually outside its demonstrated error and means
# someone added a section without looking.
#
# "Usually", because on 28 Aug 2026 the backstop fired on a manuscript that
# fits. The metascience body gained a text-heavy validity map: the counter below
# counts a float's cells and caption as prose AND charges FIGURE_PAGES /
# TABLE_PAGES for the float, so a table carrying ~470 words of text is paid for
# twice. It estimated ~9.2/8pp on a body Tectonic builds at exactly 8. Rather
# than refit -- six integer page counts cannot separate the double-count from
# the per-page rate, and a refit that made this venue pass ran 0.7pp optimistic
# on ai4good -- the backstop now defers to a real measurement when one exists:
# paper/pdf/manifest.json records the body page count of the last build of every
# tracked PDF, and scripts/build_pdfs.py --check is what keeps that honest.
HARD_OVER = 1.0
MANIFEST = PDF / "manifest.json"


def measured_pages(venue: str) -> int | None:
    """Body pages from the last tracked build, or None if not recorded.

    Only when the record provably still describes the tree: the manifest also
    stores the source fingerprint and the PDF hash of that build, so a
    measurement taken before the section someone just added cannot be used to
    excuse it. Without those two checks this reads a number that was true once,
    which is the failure mode the estimator exists to catch.
    """
    if not MANIFEST.exists():
        return None
    try:
        rec = _json.loads(MANIFEST.read_text())["venues"][venue]
    except KeyError:  # no build recorded for this venue yet, so estimate instead
        return None
    n = rec.get("body_pages")
    if not (isinstance(n, int) and n > 0):
        return None
    if rec.get("sources") != build_pdfs.fingerprint(venue):
        return None
    pdf = ROOT / rec.get("pdf", "")
    if not pdf.is_file():
        return None
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != rec.get("pdf_sha256"):
        return None
    return n


def expand(text: str, cwd: Path, missing: list[str], seen: set[Path]) -> str:
    """text with every \\input inlined once, transitively, each resolved against cwd, the
    directory TeX compiles in; unresolved paths go to missing."""
    out = []
    for line in text.split("\n"):
        m = re.match(r"\s*\\input\{([^}]+)\}", line)
        if not m:
            out.append(line)
            continue
        p = cwd / m.group(1)
        if not p.suffix:
            p = p.with_suffix(".tex")
        if not p.exists():
            missing.append(str(p.relative_to(ROOT)))
            continue
        if p in seen:
            continue
        seen.add(p)
        out.append(expand(p.read_text(), cwd, missing, seen))
    return "\n".join(out)


def _problems(full: str, missing: list[str]) -> dict[str, list[str]]:
    """Every structural problem in a venue's expanded source, by kind."""
    labels = set(re.findall(r"\\label\{([^}]+)\}", full))
    refs = {k.strip() for m in re.finditer(r"\\(?:ref|eqref|autoref)\{([^}]+)\}", full)
            for k in m.group(1).split(",")}
    dups = sorted(l for l in labels if full.count("\\label{%s}" % l) > 1)
    defined = set(re.findall(r"\\newcommand\{\\(\w+)\}", full))
    used = set(re.findall(r"\\((?:Sp|Bi|Rho|Rt|NSeeds|Perm|EqAcc|Collapse|Mon)\w+)", full))
    bib = set(re.findall(r"@\w+\{([^,]+),",
                         (PAPER / "references.bib").read_text()))
    cited = {k.strip() for m in re.finditer(r"\\cite[a-zA-Z]*(?:\[[^\]]*\])?\{([^}]+)\}", full)
             for k in m.group(1).split(",")}

    # A control sequence is letters only, so \newcommand{\XMem200} silently
    # fails to define anything and derails the rest of the run. The emitter
    # spells digits out; catch it here if that ever regresses.
    numeric_defs = sorted(set(re.findall(r"\\newcommand\{\\(\w*\d\w*)\}", full)))

    # The cell form of a generated number already contains "{\tiny$\pm$...}",
    # so using it inside $...$ closes math mode early. Prose wants \Xn / \Xsd.
    cell = {m for m, body_ in re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", full)
            if "\\tiny" in body_}
    in_math = {u for m in re.finditer(r"(?<!\$)\$([^$]+)\$(?!\$)", full)
               for u in re.findall(r"\\(\w+)", m.group(1))}
    cell_in_math = sorted(cell & in_math)

    return {
        "missing \\input files": missing,
        "undefined references": sorted(refs - labels),
        "duplicate labels": dups,
        "undefined generated macros": sorted(used - defined),
        "citations absent from bib": sorted(cited - bib),
        "macro names containing digits": numeric_defs,
        "table-cell macros used inside $...$": cell_in_math,
    }


def _body_size(full: str) -> tuple[int, int, int, float]:
    """(words, figures, tables, estimated pages) of the body before \\appendix."""
    body = full.split("\\appendix")[0]
    # A LaTeX comment is not manuscript text either. Venue main.tex files carry
    # long header comments recording each call's rules -- metascience's and
    # ttcl-short's run to twenty lines -- and counting them reported four venues
    # near or over limits their real Tectonic builds meet exactly.
    body = re.sub(r"(?<!\\)%.*", "", body)
    # Expand generated macros to the text they render before counting: prose is
    # macro-dense now, and stripping "\\SpDerppAPn" loses a word the reader sees.
    defs = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", full, re.M))
    def _expand(m):
        return defs.get(m.group(1), m.group(0))
    # Definition lines are inputs, not manuscript text. Leaving them in made the
    # estimate jump ~600 words when the numbers layer grew to cover ablation
    # arms -- a measurement artifact, not prose.
    rendered = "\n".join(line for line in body.split("\n")
                         if not line.lstrip().startswith("\\newcommand"))
    for _ in range(3):
        rendered = re.sub(r"\\([A-Za-z]+)(?![A-Za-z])", _expand, rendered)
    prose = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^}]*\})?", " ", rendered)
    # Strip math delimiters and stranded punctuation left behind by macro
    # removal, or a macro-dense sentence inflates the count with bare "$".
    prose = re.sub(r"[$&~^_{}\\]", " ", prose)
    words = len([w for w in prose.split() if re.search(r"[A-Za-z0-9]", w)])
    n_fig = len(re.findall(r"\\begin\{figure\}", body))
    n_tab = len(re.findall(r"\\begin\{table\}", body))
    return words, n_fig, n_tab, words / WORDS_PER_PAGE + n_fig * FIGURE_PAGES + n_tab * TABLE_PAGES


def _budget(venue: str, pages: float) -> tuple[str, bool]:
    """(the page-budget note, whether it fails the venue) for an estimated page count."""
    limit = LIMITS.get(venue)
    over = limit is not None and pages > limit + PAGE_SLACK
    built = measured_pages(venue)
    # A measurement beats an estimate. Only fail when the estimate is grossly
    # over AND no tracked build contradicts it.
    fails_budget = (over and pages > limit + HARD_OVER
                    and not (built is not None and limit is not None
                             and built <= limit))
    if not limit:
        return "", fails_budget
    if not over:
        if pages > limit - PAGE_SLACK:
            return f"~{pages:.1f}/{limit}pp  near limit -- verify on Overleaf", fails_budget
        return f"~{pages:.1f}/{limit}pp  fits", fails_budget
    if built is not None and built <= limit:
        gate = f" -- tracked build measures {built}pp, within the limit"
    elif fails_budget:
        gate = ""
    else:
        gate = " -- estimate only, confirm with scripts/build_venues.py"
    return (f"~{pages:.1f}/{limit}pp  OVER by ~{pages - limit:.1f}pp "
            f"(~{int((pages - limit) * WORDS_PER_PAGE)} words){gate}"), fails_budget


def check(venue: str) -> bool:
    """Print one venue's structural problems and page estimate; True when it passes."""
    main = venue_dir(venue) / "main.tex"
    if not main.exists():
        print(f"[{venue}] no main.tex")
        return False
    missing: list[str] = []
    full = expand(main.read_text(), main.parent, missing, {main})
    problems = _problems(full, missing)
    words, n_fig, n_tab, pages = _body_size(full)
    budget, fails_budget = _budget(venue, pages)
    ok = not any(problems.values()) and not fails_budget
    print(f"[{venue}] {'OK  ' if ok else 'FAIL'}  body~{words}w "
          f"+{n_fig}fig +{n_tab}tab = {budget}")
    for name, items in problems.items():
        if items:
            print(f"    {name}: {items[:8]}")
    return ok


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(VENUES)
    results = [check(v) for v in names]
    raise SystemExit(0 if all(results) else 1)
