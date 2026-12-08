"""Every directory the code reads or writes, relative to this file, so a copy of the tree stays
self-contained. Standard library only: the static checks import it."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

# Spurious Shift: unseeded runs write to SPURIOUS, seeded ones to SPURIOUS_RUNS/seed<N>/.
SPURIOUS = RESULTS / "spurious"
SPURIOUS_RUNS = SPURIOUS / "runs"
SPURIOUS_AGG = SPURIOUS / "aggregates"
SPURIOUS_DIAG = SPURIOUS / "diagnostics"  # every other per-suite table
SPURIOUS_FIGURES = FIGURES / "spurious"

# Bias in Bios: same layout, plus the frozen-encoder arm's aggregates.
BIOS = RESULTS / "bios"
BIOS_RUNS = BIOS / "runs"
BIOS_AGG = BIOS / "aggregates"
BIOS_DIAG = BIOS / "diagnostics"
BIOS_FIGURES = FIGURES / "bios"
BIOS_FROZEN_AGG = RESULTS / "bios_frozen" / "aggregates"
BIOS_DATA = ROOT / "data" / "bios"  # BIOS_DATA_PATH's default; gitignored

AUDIT = RESULTS / "audit"
STUDIES = RESULTS / "studies"
CONTROLS = RESULTS / "controls"  # one folder per study, named by what it ran
NO_RETRAINING = CONTROLS / "no_retraining"
SPURIOUS_CONTROLS = {  # scripts/spurious/control_runs.py's groups
    "projection_penalty_drift": CONTROLS / "spurious_projection_penalty_drift",
    "tuned_penalty_post_adam": CONTROLS / "spurious_tuned_penalty_post_adam",
    "joint_penalty_retuned_post_adam": CONTROLS / "spurious_joint_penalty_retuned_post_adam"}

# The manuscript: main.tex at the root of paper/ beside the preamble, macros, generated
# numbers, references and style file; its sections; the figures it includes; the built PDF.
PAPER = ROOT / "paper"
PAPER_SECTIONS = PAPER / "sections"
PAPER_FIGURES = PAPER / "figures"
PAPER_ONLY_FIGURES = PAPER_FIGURES  # figures drawn for the paper alone, not by a suite
PDF = PAPER / "pdf"
VENUES = {"clea": PAPER}  # venue name -> the directory holding its main.tex; the paper is the one venue


def venue_dir(name: str) -> Path:
    """The directory holding venue `name`'s main.tex; paper/<name>/ for a name VENUES lacks."""
    return VENUES.get(name, PAPER / name)
