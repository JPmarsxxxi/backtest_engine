"""A hash of this package's generator code, so a result can say what made it."""
from __future__ import annotations

import hashlib
from pathlib import Path

_SKIP = {"tests", "audit", "__pycache__", "results", ".numba_cache"}


def code_hash() -> str:
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if _SKIP.intersection(relative.parts):
            continue
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()
