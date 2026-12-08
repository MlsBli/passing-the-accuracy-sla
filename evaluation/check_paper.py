#!/usr/bin/env python3
"""check_paper.py — the manuscripts' claims about the frozen results still hold.

Four checks no generator makes, standard library only:
  bolding     each table's bolded cell is the column's best continual learner. The
              cells are macros, so a rerun updates the values but never moves the
              \\textbf, and the caption then asserts something false. Joint
              retraining (the dagger-marked full-data reference) is excluded, and
              the Bias in Bios EO column is restricted to the non-collapsed
              cluster its caption defines (deployed-head BalAcc > 0.5).
  literals    every decimal literal in manuscript prose matches a value in the
              evidence: a generated macro, a config.py value or a pilot CSV. A
              stale literal is still valid LaTeX, which is how nineteen of them
              once went out of date by up to 0.007. Value-based, so it keeps
              working as the prose moves.
  budgets     any seed count off the main campaign's budget, in any tracked CSV
              with an n_seeds column, is the value of some \\NSeeds* macro, so the
              paper can state it (an undisclosed five-seed arm once reached every
              abstract).
  orphans     a shared section no venue includes starts with the unrendered
              marker, and a marked one is not included again.

Usage: python3 evaluation/check_paper.py    (exit 1 on any problem)
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root, for clea
from clea.paths import BIOS_AGG, BIOS_DIAG, PAPER, PAPER_SECTIONS, ROOT, SPURIOUS_AGG, SPURIOUS_DIAG

SEC = PAPER_SECTIONS
ORPHAN_MARK = "%% NOT INCLUDED BY ANY VENUE"
# Macro method tokens; matched longest first so "Fairderpp" wins over "Fair".
METHOD_TOKENS = {"Joint": "joint_retrain", "Finetune": "finetune", "Agem": "agem",
                 "Groupdro": "group_dro", "Fairl": "fairl", "Fsw": "fsw",
                 "Fairderpp": "fair_derpp", "Fairgem": "fair_gem", "Derpp": "derpp"}


def _summary(path: Path) -> dict[str, dict]:
    return {r["method"]: r for r in csv.DictReader(path.open())}


def _longest_match(candidates, test) -> str | None:
    return next((c for c in sorted(candidates, key=len, reverse=True) if test(c)), None)


def _method_of(macro: str, table: str) -> str | None:
    """The method a \\Sp... / \\Bi... cell macro reports (Spurious spells DER++ der_pp)."""
    token = _longest_match(METHOD_TOKENS, macro[2:].startswith)
    name = METHOD_TOKENS.get(token)
    return "der_pp" if table == "spurious" and name == "derpp" else name


def _bolding_problem(macro: str, table: str, specs: dict, head: dict) -> str | None:
    """Why one bolded cell is not its column's best continual learner, or None."""
    method, suffix = _method_of(macro, table), _longest_match(specs, macro.endswith)
    if method is None or suffix is None:
        return f"{macro}: could not resolve to a method/metric"
    src, col, direction = specs[suffix]
    pool = [m for m in src if m != "joint_retrain"
            and not (suffix == "HeadEO" and float(head[m]["BalAcc_mean"]) <= 0.5)]
    vals = {m: float(src[m][f"{col}_mean"]) for m in pool}
    best = max(vals, key=lambda m: direction * vals[m])
    return None if best == method else (f"{macro}: bolded {method} but best is {best} "
                                        f"({vals[best]:+.4f} vs {vals[method]:+.4f})")


def bolding() -> list[str]:
    spur = _summary(SPURIOUS_AGG / "results_summary.csv")
    mem, head = _summary(BIOS_AGG / "results_retune_summary.csv"), _summary(BIOS_AGG / "results_test_summary.csv")
    specs = {  # macro suffix -> (source table, csv column, +1 if higher is better)
        "spurious": {"BalAcc": (spur, "BalAcc", +1), "AccBWT": (spur, "Acc-BWT", +1),
                     "AP": (spur, "AccParity", -1), "EO": (spur, "EO", -1),
                     "FBWT": (spur, "F-BWT", +1), "Worst": (spur, "WorstGroup", +1)},
        "bios": {"MemBalAcc": (mem, "BalAcc", +1), "MemWorst": (mem, "WorstGroup", +1),
                 "HeadBalAcc": (head, "BalAcc", +1), "HeadEO": (head, "EO", -1)},
    }
    problems = []
    for table, name in (("spurious", "tab-spurious.tex"), ("bios", "tab-bios.tex")):
        bolded = re.findall(r"\\textbf\{\\([A-Za-z]+)\}", (SEC / name).read_text())
        problems += [] if bolded else [f"{name}: no bolded cells found to check"]
        problems += [f"{name}: {p}" for p in (_bolding_problem(m, table, specs[table], head) for m in bolded) if p]
    return problems


def _evidence_values() -> set[float]:
    """Every decimal in the generated macros, both config.py files and the pilot CSVs, to 4 and 3 places."""
    texts = [body for name in ("numbers.tex", "studies.tex")
             for body in re.findall(r"\\newcommand\{\\\w+\}\{(.*)\}\s*$",
                                    (PAPER / name).read_text(), re.M)]
    # Tuned hyperparameters are legitimately literal in the appendix tables;
    # evaluation/check_config_manifest.py is what verifies those against the manifest.
    texts += [(ROOT / "clea" / suite / "config.py").read_text() for suite in ("spurious", "bios")]
    # Validation-only pilot evidence lives in its own CSVs, not in numbers.tex.
    texts += [p.read_text() for p in sorted(BIOS_DIAG.glob("pilot_*.csv"))]
    values = {float("0" + v if v.startswith(".") else v)
              for t in texts for v in re.findall(r"\d*\.\d+(?:[eE][-+]?\d+)?", t)}
    # Prose legitimately rounds a full-precision source, so 4 places license 3.
    return {round(v, places) for v in values for places in (4, 3)}


def literals() -> list[str]:
    sources = _evidence_values()
    # A length multiplier is typesetting, not a value: p{0.235\textwidth} is a
    # column width. Strip the occurrence rather than excusing the value.
    length = re.compile(r"0?\.\d+\s*\\(?:text|line|column|page)width")
    unsourced: dict[float, str] = {}
    for p in sorted(SEC.glob("*.tex")) + sorted(PAPER.glob("main.tex")):
        lines = ((i, length.sub("", line)) for i, line in enumerate(p.read_text().split("\n"), 1)
                 if not line.lstrip().startswith("%"))
        for i, v in ((i, round(float(v), 4)) for i, line in lines
                     for v in re.findall(r"(?<![\d.])0\.\d{3,4}(?![\d])", line) if round(float(v), 4) not in sources):
            unsourced.setdefault(v, f"{p.name}:{i}")
    return [f"{v} at {loc} matches no macro, config value or pilot CSV" for v, loc in sorted(unsourced.items())]


def budgets() -> list[str]:
    declared = {int(v) for v in re.findall(r"\\newcommand\{\\NSeeds\w+\}\{(\d+)\}",
                                          (PAPER / "numbers.tex").read_text())}
    main = {int(r["n_seeds"]) for code in (SPURIOUS_AGG, BIOS_AGG)
            for r in csv.DictReader((code / "results_summary.csv").open()) if r.get("n_seeds")}
    seeded = [(f, rows) for code in (SPURIOUS_AGG, SPURIOUS_DIAG, BIOS_AGG, BIOS_DIAG) for f in sorted(code.glob("*.csv"))
              if (rows := list(csv.DictReader(f.open()))) and "n_seeds" in rows[0]]
    return sorted({f"{f.name}: n_seeds={n} is off-budget and has no \\NSeeds macro to quote"
                   for f, rows in seeded for n in {int(r["n_seeds"]) for r in rows if r.get("n_seeds")}
                   if n not in main | declared})


def orphans() -> list[str]:
    text = "".join(p.read_text() for p in [*PAPER.glob("main.tex"), *SEC.glob("*.tex")])
    included = set(re.findall(r"\\input\{[^}]*sections/([^}]+)\}", text)) | {"appendix"}
    problems = []
    for p in sorted(SEC.glob("*.tex")):
        marked = p.read_text().startswith(ORPHAN_MARK)
        if (p.stem in included) == marked:
            problems.append(f"{p.name} is marked unrendered but is included" if marked
                            else f"{p.name} is included by nothing and is not marked as such")
    return problems


def main() -> int:
    problems = [f"{name}: {p}" for name, check in (("bolding", bolding), ("literals", literals),
                                                   ("budgets", budgets), ("orphans", orphans))
                for p in check()]
    print("\n".join(problems) or "manuscript claims hold: bolding, prose literals, seed budgets, orphan sections")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
