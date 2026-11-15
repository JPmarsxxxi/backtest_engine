"""A hash of this package's code, so a result can say what made it."""
from __future__ import annotations

import hashlib
from pathlib import Path

_SKIP = {"tests", "audit", "examples", "__pycache__"}


def code_hash() -> str:
    """SHA-256 over the checks' source files. Works from any copied snapshot folder."""
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if _SKIP.intersection(relative.parts):
            continue
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()
