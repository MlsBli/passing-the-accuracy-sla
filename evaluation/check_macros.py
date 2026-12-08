"""check_macros.py — every generated macro a manuscript uses must be defined.

The generated-number layer (paper/numbers.tex) is what stops a result from
being typed by hand, but it introduces its own failure mode: a manuscript can
reference a macro that emit_numbers.py never emits. LaTeX reports that as
"Undefined control sequence" hundreds of lines into a log, and if a venue is not
rebuilt the mistake survives.

This walks main.tex and the sections, collects every command that
looks like it belongs to a generated family, and checks it against the union of
numbers.tex, macros.tex and studies.tex.

    python3 evaluation/check_macros.py            # report
    python3 evaluation/check_macros.py --strict   # non-zero exit on any undefined
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root, for clea
from clea.paths import PAPER, PAPER_SECTIONS, ROOT

SHARED = PAPER

# Files that define macros.
DEFINING = ["numbers.tex", "macros.tex", "studies.tex", "preamble.tex"]

DEF_RE = re.compile(r"\\(?:newcommand|renewcommand|providecommand)\s*\{?\\([A-Za-z]+)\}?")
USE_RE = re.compile(r"\\([A-Za-z]+)")

# Command names defined by LaTeX, the venue class, or packages we load. A macro
# not in numbers.tex is only a problem if nothing else could define it, so this
# list keeps the check from drowning in false positives.
KNOWN_PREFIXES = ("Rt", "Bi", "Sp", "Perm", "Rho", "NSeeds", "Trunc", "Probe",
                  "Gate", "Router", "Bootstrap", "Fairness", "Refit",
                  "Reservoir", "Harm", "Steps")


def defined_names() -> set[str]:
    names: set[str] = set()
    for name in DEFINING:
        path = SHARED / name
        if path.exists():
            names |= set(DEF_RE.findall(path.read_text()))
    return names


def used_names(only: Path | None = None) -> dict[str, list[Path]]:
    """Macros referenced by the manuscripts.

    With `only`, restrict to the files one venue actually reaches, so
    `check_macros.py paper/main.tex` audits that venue rather than every
    venue at once.
    """
    used: dict[str, list[Path]] = {}
    if only is not None:
        targets = _reachable(only)
    else:
        targets = sorted(PAPER_SECTIONS.glob("*.tex"))
        targets += sorted(PAPER.glob("*.tex"))
    for path in targets:
        if path.name in DEFINING:
            continue
        text = path.read_text()
        # Strip comment tails so a commented-out macro is not reported.
        text = "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in text.splitlines())
        for name in (n for n in USE_RE.findall(text) if n.startswith(KNOWN_PREFIXES)):
            used.setdefault(name, []).append(path.relative_to(ROOT))
    return used


def _input_target(parent: Path, raw: str) -> Path | None:
    """The file \\input{raw} reaches from a file in parent, or None."""
    for cand in (parent / f"{raw}.tex", parent / raw):
        if cand.resolve().is_file():
            return cand.resolve()
    return None


def _reachable(main_tex: Path) -> list[Path]:
    """Files a venue reaches through \\input, transitively, each resolved against main.tex's
    directory, where TeX compiles."""
    seen: list[Path] = []
    pending = [main_tex.resolve()]
    while pending:
        path = pending.pop()
        if path in seen or not path.is_file():
            continue
        seen.append(path)
        targets = (_input_target(main_tex.resolve().parent, raw)
                   for raw in re.findall(r"\\input\{([^}]+)\}", path.read_text()))
        pending += [t for t in targets if t is not None]
    return seen


def duplicate_definitions() -> dict[str, int]:
    """Macros defined more than once in the generated layer.

    LaTeX reports this as "Command ... already defined" hundreds of lines into a
    log, with no hint of which emitter produced the collision. It happens
    whenever a generated name loses a dimension -- a control arm gaining a second
    stream family, say -- so it is worth catching here instead.
    """
    counts: dict[str, int] = {}
    for name in DEFINING:
        path = SHARED / name
        if not path.exists():
            continue
        for macro in DEF_RE.findall(path.read_text()):
            counts[macro] = counts.get(macro, 0) + 1
    return {k: v for k, v in counts.items() if v > 1}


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
    """Report generated macros the manuscripts use but no generator defines, and duplicates."""
    rc = _argv_guard({"--strict"})
    if rc is not None:
        return rc
    strict = "--strict" in sys.argv
    paths = [Path(a) for a in sys.argv[1:] if not a.startswith("-")]
    target = paths[0] if paths else None
    if target is not None and not target.is_file():
        print(f"no such file: {target}")
        return 1
    have = defined_names()
    used = used_names(target)
    missing = {n: p for n, p in used.items() if n not in have}
    dupes = duplicate_definitions()

    print(f"{len(have)} macros defined, {len(used)} generated-family macros used")
    if dupes:
        print(f"\n{len(dupes)} DUPLICATE definition(s) -- LaTeX will refuse these:")
        for name, n in sorted(dupes.items())[:10]:
            print(f"  \\{name:44} defined {n} times")
        print("A generated name has lost a dimension; fix the emitter.")
        return 1
    if not missing:
        print("All referenced generated macros are defined.")
        return 0

    print(f"\n{len(missing)} UNDEFINED macro(s):")
    for name in sorted(missing):
        where = ", ".join(str(p) for p in sorted(set(missing[name]))[:3])
        print(f"  \\{name:44} used in {where}")
    print("\nRegenerate with evaluation/emit_numbers.py, or fix the reference.")
    return 1 if strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
