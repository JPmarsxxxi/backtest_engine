"""Hash every file the build promised not to change (acceptance 27).

Usage, from anywhere:

    python hash_tree.py snapshot <repo_root> <routine_root> <out.json>
    python hash_tree.py compare  <repo_root> <routine_root> <baseline.json>

Hashes bytes only; it never parses a file. It skips the `data` junction and any
other link, so nothing on the D: data drive is opened. Repo files come from git's
own listing (tracked plus untracked, not ignored). Routine files are its code and
docs: everything except `runs/` (outputs, may hold real data) and `__pycache__`.
Files named as sealed are never opened; they are compared by size and write time.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# Same pattern as access_guard.SEALED_NAME (kept here so this script runs on its own; a test checks they match).
_SEALED_NAME = re.compile(r"seal|holdout|unlock", re.I)
OWN_PREFIX = "backtest_engine2/mc_standard/"
ROUTINE_SKIP_DIRS = {"runs", "__pycache__", ".git"}


def _is_link(path: Path) -> bool:
    return path.is_symlink() or os.path.isjunction(path)


def is_sealed_name(rel: str) -> bool:
    return bool(_SEALED_NAME.search(rel.rsplit("/", 1)[-1]))


def _fingerprint_without_opening(path: Path) -> str:
    """Sealed files are never opened, not even to hash. Size and write time still show a change."""
    info = path.stat()
    return f"NOT_OPENED size={info.st_size} mtime_ns={info.st_mtime_ns}"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def repo_files(repo_root: Path) -> list[str]:
    listed = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "-co", "--exclude-standard", "-z"],
        capture_output=True, check=True,
    ).stdout.decode("utf-8", "surrogateescape").split("\0")
    keep = []
    for rel in listed:
        if not rel or rel.startswith(OWN_PREFIX) or "__pycache__" in rel.split("/"):
            continue
        keep.append(rel)
    return sorted(set(keep))


def routine_files(routine_root: Path) -> list[str]:
    keep = []
    for folder, subdirs, files in os.walk(routine_root):
        subdirs[:] = [d for d in subdirs if d not in ROUTINE_SKIP_DIRS
                      and not _is_link(Path(folder) / d)]
        for name in files:
            keep.append((Path(folder) / name).relative_to(routine_root).as_posix())
    return sorted(keep)


def snapshot(repo_root: Path, routine_root: Path) -> dict:
    table: dict[str, str] = {}
    for prefix, root, names in (("repo", repo_root, repo_files(repo_root)),
                                ("routine", routine_root, routine_files(routine_root))):
        for rel in names:
            path = root / rel
            key = f"{prefix}:{rel}"
            if not path.exists():
                table[key] = "MISSING"
            elif _is_link(path) or path.is_dir():
                table[key] = "LINK_OR_DIR"
            elif is_sealed_name(rel):
                table[key] = _fingerprint_without_opening(path)
            else:
                table[key] = _sha(path)
    return table


def compare(old: dict, new: dict) -> dict:
    return {
        "changed": sorted(k for k in old if k in new and old[k] != new[k]),
        "removed": sorted(k for k in old if k not in new),
        "added": sorted(k for k in new if k not in old),
    }


def main(argv: list[str]) -> int:
    if len(argv) != 5 or argv[1] not in {"snapshot", "compare"}:
        print(__doc__)
        return 2
    mode, repo_root, routine_root, target = argv[1], Path(argv[2]), Path(argv[3]), Path(argv[4])
    table = snapshot(repo_root, routine_root)
    if mode == "snapshot":
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(table, indent=0, sort_keys=True), encoding="utf-8")
        print(f"hashed {len(table)} files; saved to {target}")
        return 0
    difference = compare(json.loads(target.read_text(encoding="utf-8")), table)
    print(json.dumps(difference, indent=1))
    print(f"compared {len(table)} files: {len(difference['changed'])} changed, "
          f"{len(difference['removed'])} removed, {len(difference['added'])} added")
    return 0 if not any(difference.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
