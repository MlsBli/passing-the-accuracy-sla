"""check_significance_claims.py — every significance claim must match its p-value.

The generated-number layer guarantees a printed p-value comes from a CSV. It does
not guarantee the *sentence* around it says the right thing. This closes that gap
in both directions:

  a sentence asserting significance must cite a corrected p-value below 0.05
  a sentence denying significance must cite one at or above 0.05

Both failures have shipped in real papers, and the second is the one people
forget: prose softened to "not significant" while the number underneath moved.

Correction family matters, so the check reads the Holm-corrected macro
(`...Holm`) and ignores the raw one. A claim that cites only a raw p-value is
reported too, because "significant at p=0.002" is not a claim anyone can check
without knowing how many tests it came from.

    uv run python evaluation/check_significance_claims.py
    uv run python evaluation/check_significance_claims.py --strict
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root, for clea
from clea.paths import PAPER, ROOT, VENUES

SHARED = PAPER

DEF_RE = re.compile(r"\\newcommand\s*\{?\\([A-Za-z]+)\}?\s*\{([^{}]*)\}")
INPUT_RE = re.compile(r"\\input\{([^}]+)\}")
SIG_RE = re.compile(r"\bsignifican\w*", re.IGNORECASE)
HOLM_RE = re.compile(r"\\(Rt[A-Za-z]*Holm)\b")
RAW_P_RE = re.compile(r"\\(Rt[A-Za-z]*P)\b")

# Cues that turn an assertion of significance into a denial of it. Matched only
# in the few words immediately before the significance word, not anywhere in the
# sentence: "the refit gate is significantly worse ... and what does not fix it"
# asserts significance and happens to contain "not", and searching the whole
# sentence read that as a denial.
NEGATION = re.compile(
    r"\b(not|neither|nor|no|none|nothing|never|without|fails? to|"
    r"cannot|stops? short|absent)\b", re.IGNORECASE)
NEGATION_WINDOW_WORDS = 6


def negated(sent: str) -> bool | None:
    """True if every significance word in the sentence is negated, False if none
    is, None if they disagree -- which no p-value can adjudicate, so the caller
    reports it for attribution by hand instead of guessing."""
    verdicts = []
    for m in SIG_RE.finditer(sent):
        pre = sent[:m.start()].split()[-NEGATION_WINDOW_WORDS:]
        verdicts.append(bool(NEGATION.search(" ".join(pre))))
    if not verdicts:
        return False
    if all(verdicts):
        return True
    if not any(verdicts):
        return False
    return None

ALPHA = 0.05


def strip_comments(text: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in text.splitlines())


def expand(text: str, base: Path, seen: set[Path]) -> str:
    def sub(match: re.Match) -> str:
        raw = match.group(1)
        for cand in (base / f"{raw}.tex", base / raw, ROOT / f"{raw}.tex"):
            path = cand.resolve()
            if path.is_file() and path not in seen:
                seen.add(path)
                return expand(strip_comments(path.read_text()), base, seen)
        return ""
    return INPUT_RE.sub(sub, text)


def _number(body: str) -> float | None:
    """A macro body's numeric value, or None when it holds no number."""
    try:
        return float(re.sub(r"[^0-9.eE+-]", "", body))
    except ValueError:
        return None


def macro_values() -> dict[str, float]:
    """Every generated macro with a numeric body, by name."""
    out: dict[str, float] = {}
    for path in (SHARED / name for name in ("numbers.tex", "macros.tex", "studies.tex")):
        if not path.exists():
            continue
        out.update({macro: value for macro, body in DEF_RE.findall(path.read_text())
                    if (value := _number(body)) is not None})
    return out


def sentences(text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text)
    # Split on sentence enders, keeping LaTeX commands intact enough for a
    # sentence-level read. Abbreviations like "Sec." over-split, which only ever
    # makes the check stricter about how close a p-value has to be to its claim.
    return [s for s in re.split(r"(?<=[.;:])\s+", flat) if s.strip()]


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


def _holm_problems(venue: str, short: str, holm: list[str], values: dict[str, float],
                   denies: bool | None) -> list[str]:
    """Problems with the Holm-corrected p-value macros one significance sentence cites."""
    problems = []
    for macro in holm:
        if macro not in values:
            problems.append(f"[{venue}] undefined macro \\{macro}: {short}")
            continue
        p = values[macro]
        if denies is None:
            problems.append(
                f"[{venue}] mixes an asserted and a denied significance "
                f"claim in one sentence, so \\{macro}={p:g} cannot be "
                f"attributed automatically -- split the sentence: {short}")
        elif denies and p < ALPHA:
            problems.append(
                f"[{venue}] denies significance but \\{macro}={p:g} < {ALPHA}: "
                f"{short}")
        elif not denies and p >= ALPHA:
            problems.append(
                f"[{venue}] claims significance but \\{macro}={p:g} >= {ALPHA}: "
                f"{short}")
    return problems


def _check_sentence(venue: str, sent: str, values: dict[str, float]) -> tuple[list[str], list[str]]:
    """(problems, notes) for one sentence that makes a significance claim."""
    holm = HOLM_RE.findall(sent)
    raw_only = RAW_P_RE.findall(sent)
    denies = negated(sent)
    short = re.sub(r"\s+", " ", sent)[:130]
    if holm:
        return _holm_problems(venue, short, holm, values, denies), []
    if raw_only:
        return [], [f"[{venue}] cites a raw p-value beside a significance "
                    f"claim with no corrected value: {short}"]
    # Neither a corrected nor a raw p-value. Previously skipped in
    # silence, which made an unsupported significance claim the
    # one case this tool could not see. Not a hard failure --- the
    # body legitimately asserts significance and leaves the
    # arithmetic to an appendix --- but it has to be listed so a
    # human can confirm each one is backed somewhere.
    return [], [f"[{venue}] asserts significance with no p-value in the "
                f"sentence; check the cited appendix carries it: {short}"]


def main() -> int:
    """Check every venue's significance claims against their Holm-corrected p-value macros."""
    rc = _argv_guard({"--strict"})
    if rc is not None:
        return rc
    strict = "--strict" in sys.argv
    values = macro_values()
    problems: list[str] = []
    unsupported: list[str] = []
    checked = 0

    for venue, main_tex in sorted((v, d / "main.tex") for v, d in VENUES.items() if (d / "main.tex").is_file()):
        full = strip_comments(expand(main_tex.read_text(), main_tex.parent, {main_tex}))
        for sent in (s for s in sentences(full) if SIG_RE.search(s)):
            checked += 1
            found, notes = _check_sentence(venue, sent, values)
            problems += found
            unsupported += notes

    print(f"checked {checked} significance-bearing sentence(s) across venues")
    for note in unsupported:
        print(f"  note: {note}")
    if not problems:
        print("every significance claim agrees with its Holm-corrected p-value.")
        return 0
    print(f"\n{len(problems)} problem(s):")
    for problem in problems:
        print(f"  {problem}")
    return 1 if strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
