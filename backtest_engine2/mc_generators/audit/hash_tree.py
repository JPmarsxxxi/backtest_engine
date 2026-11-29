"""Hash every file this build promised not to change (SPEC acceptance 17).

Usage, from anywhere:

    python hash_tree.py snapshot <out.json> <repo_root> <other_root> [<other_root> ...]
    python hash_tree.py compare  <baseline.json> <repo_root> <other_root> [<other_root> ...]

Mirrors `mc_standard/audit/hash_tree.py`, which is not edited, with this build's own folder left
out. Hashes bytes only and never parses a file. Repo files come from git's own listing (tracked
plus untracked, not ignored). Other roots (`backtest-routine`, `regime-switch`) are walked, skipping
`runs/` (outputs that may hold real data), `.git` and `__pycache__`. Links and junctions are never
followed, so nothing on the data drive is opened. Files named as sealed are never opened: they are
compared by size and write time only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

SEALED_NAME = re.compile(r"seal|holdout|unlock", re.I)  # Same pattern as mc_standard's access guard.
OWN_PREFIX = "backtest_engine2/mc_generators/"
SKIP_DIRS = {"runs", "__pycache__", ".git", ".pytest_cache"}


def _is_link(path: Path) -> bool:
    return path.is_symlink() or os.path.isjunction(path)


def is_sealed_name(rel: str) -> bool:
    return bool(SEALED_NAME.search(rel.rsplit("/", 1)[-1]))


def _fingerprint_without_opening(path: Path) -> str:
    info = path.stat()
    return f"NOT_OPENED size={info.st_size} mtime_ns={info.st_mtime_ns}"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def repo_files(repo_root: Path) -> list[str]:
    listed = subprocess.run(["git", "-C", str(repo_root), "ls-files", "-co", "--exclude-standard", "-z"],
                            capture_output=True, check=True).stdout.decode("utf-8", "surrogateescape").split("\0")
    return sorted({rel for rel in listed
                   if rel and not rel.startswith(OWN_PREFIX) and not SKIP_DIRS.intersection(rel.split("/"))})


def walked_files(root: Path) -> list[str]:
    keep = []
    for folder, subdirs, files in os.walk(root):
        subdirs[:] = [d for d in subdirs if d not in SKIP_DIRS and not _is_link(Path(folder) / d)]
        keep.extend((Path(folder) / name).relative_to(root).as_posix() for name in files)
    return sorted(keep)


def snapshot(repo_root: Path, others: list[Path]) -> dict:
    table: dict[str, str] = {}
    sources = [("repo", repo_root, repo_files(repo_root))]
    sources += [(other.name, other, walked_files(other)) for other in others]
    for prefix, root, names in sources:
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
    return {"changed": sorted(k for k in old if k in new and old[k] != new[k]),
            "removed": sorted(k for k in old if k not in new),
            "added": sorted(k for k in new if k not in old)}


def main(argv: list[str]) -> int:
    if len(argv) < 4 or argv[1] not in {"snapshot", "compare"}:
        print(__doc__)
        return 2
    mode, target = argv[1], Path(argv[2])
    table = snapshot(Path(argv[3]), [Path(p) for p in argv[4:]])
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
