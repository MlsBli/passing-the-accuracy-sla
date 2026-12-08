"""Plumbing for the scripts that write tracked files: the released seeds, CSV text, --check diffs,
refuse-to-overwrite writes and sha256 receipts. Standard library only: the static checks import it."""
import argparse
import csv
import hashlib
import io
import json
import platform
import subprocess
from pathlib import Path

from clea.paths import ROOT

SEEDS = tuple(range(10))  # every released aggregate covers seeds 0-9


def rel(path: Path) -> str:
    """path relative to the repository root when it lies inside it, for messages and manifests."""
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def csv_text(rows: list[dict], fieldnames: list[str] | None = None, lineterminator: str = "\n", **writer_kw) -> str:
    """Header plus rows; columns default to every key in first-seen order. CRLF files pass lineterminator="\\r\\n"."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames or list(dict.fromkeys(k for r in rows for k in r)),
                            lineterminator=lineterminator, **writer_kw)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def sha256(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def check_flag(description: str) -> bool:
    """The CLI of a generator whose only flag is --check."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--check", action="store_true", help="regenerate in memory and diff against the tracked files")
    return ap.parse_args().check


def check(outputs: dict[Path, str], remake: str) -> int:
    """--check: 0 when every file matches its text byte for byte, else 1 after a STALE line per file."""
    stale = [p for p, text in outputs.items() if not p.is_file() or p.read_bytes() != text.encode()]
    print("\n".join([*(f"STALE {rel(p)}" for p in stale), f"remake: {remake}"]) if stale
          else f"current: {', '.join(rel(p) for p in outputs)}")
    return int(bool(stale))


def write(outputs: dict[Path, str], overwrite: bool = False) -> None:
    """Write each text byte for byte; without overwrite, refuse when any file already exists."""
    if not overwrite and (existing := [rel(p) for p in outputs if p.exists()]):
        raise SystemExit(f"{', '.join(existing)} already exist(s); delete to regenerate, or run --check")
    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def receipt(command: str, inputs: dict[str, str], outputs: dict[str, str], **extra) -> str:
    """manifest.json text: command, commit, Python, `extra` (package versions, rules), input and output sha256s."""
    return json.dumps({"command": command, "git_commit": git("rev-parse", "HEAD"),
                       "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
                       "python": platform.python_version(), **extra, "inputs": inputs,
                       "outputs": {name: sha256(text) for name, text in outputs.items()}}, indent=2) + "\n"
