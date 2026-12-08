#!/usr/bin/env python3
"""
check_refs.py - per-venue cross-reference audit.

Every \\ref in a venue must resolve to a \\label defined in a file that venue
actually includes. LaTeX reports this as a warning and still produces a PDF, so a
reference to a section the venue does not carry survives to submission looking
like a number.

    python evaluation/check_refs.py              # every venue
    python evaluation/check_refs.py clea         # one venue
    python evaluation/check_refs.py --strict     # non-zero exit on any dangling ref

Written after four dangling references were found by hand in one sitting: the
fairness result pointed into the body section that does not contain it, the reset
baselines pointed at the appendix for the memory variants, a new paragraph cited a
section label that never existed, and a shared checklist cited a table only one
venue includes. None of them broke a build.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root, for clea
from clea.paths import ROOT, VENUES, venue_dir

INPUT_RE = re.compile(r"\\input\{([^}]+)\}")
LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
REF_RE = re.compile(r"\\(?:ref|eqref|autoref|Cref|cref)\{([^}]+)\}")


def resolve(target: str, base: Path) -> Path | None:
    """The file \\input{target} names from a file in base, or None."""
    for candidate in (base / target, base / f"{target}.tex"):
        if candidate.is_file():
            return candidate
    return None


def expand(main: Path) -> list[Path]:
    """Every file a venue actually pulls in, following \\input transitively. TeX resolves
    an \\input against the directory it compiles in, main.tex's."""
    seen: list[Path] = []
    queue = [main]
    while queue:
        path = queue.pop()
        if path in seen:
            continue
        seen.append(path)
        targets = (resolve(target, main.parent) for target in INPUT_RE.findall(path.read_text()))
        queue += [nxt for nxt in targets if nxt is not None]
    return seen


def _labels(venue: str, texts: dict[Path, str]) -> tuple[dict[str, Path], list[str]]:
    """Each label's first defining file, and a problem line for every label two files define."""
    labels: dict[str, Path] = {}
    dupes: list[str] = []
    for path, name in ((path, name) for path, text in texts.items() for name in LABEL_RE.findall(text)):
        if name in labels and labels[name] != path:
            dupes.append(f"{venue}: label {name!r} defined in both "
                         f"{labels[name].name} and {path.name}")
        labels.setdefault(name, path)
    return labels, dupes


def _dangling(venue: str, texts: dict[Path, str], labels: dict[str, Path]) -> list[str]:
    """A problem line for every \\ref outside a comment that names no label the venue includes."""
    problems = []
    for path, text in texts.items():
        # Comments do not reach LaTeX, so a reference inside one is not dangling.
        text = "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in text.splitlines())
        problems += [f"{venue}: \\ref{{{name}}} in {path.relative_to(ROOT)} "
                     "resolves to no label this venue includes"
                     for name in REF_RE.findall(text) if name not in labels]
    return problems


def audit(venue: str) -> list[str]:
    """One venue's duplicated labels and dangling references."""
    main = venue_dir(venue) / "main.tex"
    if not main.is_file():
        return [f"{venue}: no main.tex"]
    texts = {path: path.read_text() for path in expand(main)}
    labels, dupes = _labels(venue, texts)
    return dupes + _dangling(venue, texts, labels)


def _argv_guard(known: set[str]) -> int | None:
    """Reject unknown flags, and answer --help without doing the work.

    These tools test for their flags with `in sys.argv`, so anything else was
    ignored: `emit_numbers.py --help` regenerated a tracked file instead of
    printing usage. Returns an exit code to use, or None to continue.
    """
    args = sys.argv[1:]
    if {"-h", "--help"} & set(args):
        print((__doc__ or "").strip())
        return 0
    unknown = [a for a in args if a.startswith("-") and a not in known]
    if unknown:
        print(f"unrecognised option(s): {' '.join(unknown)}", file=sys.stderr)
        print(f"known: {' '.join(sorted(known)) or '(none)'}", file=sys.stderr)
        return 2
    return None


def main() -> int:
    """Check every venue (or the named ones) for dangling and duplicated references."""
    rc = _argv_guard({"--strict"})
    if rc is not None:
        return rc
    strict = "--strict" in sys.argv
    wanted = [a for a in sys.argv[1:] if not a.startswith("-")]
    venues = wanted or sorted(VENUES)
    total = 0
    for venue in venues:
        problems = audit(venue)
        total += len(problems)
        if problems:
            print(f"\n{venue}: {len(problems)} problem(s)")
            print("\n".join(f"  {p}" for p in problems))
        else:
            print(f"{venue}: every reference resolves")
    if total:
        print(f"\n{total} dangling or duplicated reference(s)")
        return 1 if strict else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
