#!/usr/bin/env python3
"""No tracked text file holds a merge-conflict marker and every tracked .py file parses; stdlib only."""
import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    git = lambda *args: subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout
    marks = git("grep", "-n", "-I", "-e", "^<<<<<<<", "-e", "^>>>>>>>")
    failures = [f"{line}: unresolved conflict marker" for line in marks.splitlines()]
    for path in (ROOT / p for p in git("ls-files", "-z", "*.py").split("\0") if p):
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            failures.append(f"{path.relative_to(ROOT)}:{exc.lineno}: {exc.msg}")
    print("\n".join(failures) or "PASS: no conflict markers, every tracked .py file parses")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
