#!/usr/bin/env python3
"""Render the README's three figures as SVG into results/figures/readme/.

    python evaluation/readme_figures.py
"""

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clea.paths import BIOS_FIGURES, FIGURES, ROOT, SPURIOUS_FIGURES

README = FIGURES / "readme"
CONVERTED = {"spurious_summary_main": SPURIOUS_FIGURES / "summary_main.pdf",
             "bios_head_vs_probe": BIOS_FIGURES / "head_vs_probe.pdf"}
README_HEIGHT = 2.2  # inches; the suite's trajectory figure is 3.2
SOURCE_DATE_EPOCH = "1451606400"  # fixed build date: reruns are byte-identical


def redraw_trajectories() -> None:
    """Redrawn shorter than the suite's figure, whose 5.5-inch paper panels stretch at README width."""
    sys.path.insert(0, str(ROOT / "evaluation" / "spurious"))
    import matplotlib
    import plot_results

    matplotlib.rcParams.update({"svg.fonttype": "path", "svg.hashsalt": "clea"})
    plot_results.plot_trajectories(height=README_HEIGHT,
                                   out=str(README / "spurious_trajectories.svg"))


def main() -> None:
    os.environ["SOURCE_DATE_EPOCH"] = SOURCE_DATE_EPOCH
    README.mkdir(exist_ok=True)
    for name, pdf in CONVERTED.items():
        subprocess.run(["pdftocairo", "-svg", str(pdf), str(README / f"{name}.svg")], check=True)
    redraw_trajectories()


if __name__ == "__main__":
    main()
