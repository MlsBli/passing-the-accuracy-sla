"""CLFAIR_TUNED: a `tune.py --out-json` file overrides a config's tuned constants at import.
Each config.py calls apply_tuned(globals(), ...) as its last statement."""

import json


def apply_tuned(namespace: dict, path: str | None) -> None:
    """Set each JSON key in `namespace`; only existing numeric names, so a misspelled key fails."""
    if not path:
        return
    for key, value in json.loads(open(path).read()).items():
        current = namespace.get(key)
        if not isinstance(current, (int, float)) or isinstance(current, bool):
            raise SystemExit(f"CLFAIR_TUNED: {key!r} is not a numeric constant in config.py")
        namespace[key] = type(current)(value)
