"""Sealed-holdout guard (D6, D10, D11).

No default bounds. Slices and sealed blocks come from a declared SPLITS file (JSON):

    {"slices": [{"name": "EXPLORE", "from": "2003-01-03", "to_exclusive": "2009-10-16", "sealed": false},
                {"name": "TEST",    "from": "2019-01-04", "to_exclusive": "2022-01-01", "sealed": true}]}

Every load / fit / score / view request must fall inside one declared slice; a request touching a sealed slice raises, even partly.

Unlock pointer (D11): `unlock=` is a PATH to a file a human created with a script. It is valid only if the file parses, its seal matches
(spec sha256, blocks, SPLITS sha256, nonce), it names the requesting spec's sha256 and the sealed blocks touched, and it is not spent.
A use marks the file spent. A bare token that someone typed is not a path to such a file and is refused. This module never creates
an unlock file.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

KINDS = ("load", "fit", "score", "view")


class GuardError(RuntimeError):
    pass


class SealedError(GuardError):
    pass


class UnlockError(SealedError):
    pass


@dataclass(frozen=True)
class Slice:
    name: str
    lo: pd.Timestamp
    hi: pd.Timestamp  # exclusive
    sealed: bool


def unlock_seal(spec_sha256: str, blocks, splits_sha256: str, nonce: str) -> str:
    return hashlib.sha256(f"{spec_sha256}|{','.join(sorted(blocks))}|{splits_sha256}|{nonce}".encode()).hexdigest()


class Guard:
    def __init__(self, splits_path, log_path=None):
        self.splits_path = str(splits_path)
        raw = open(self.splits_path, "rb").read()
        self.splits_sha256 = hashlib.sha256(raw).hexdigest()
        doc = json.loads(raw)
        if "slices" not in doc or not doc["slices"]:
            raise GuardError("SPLITS file declares no slices")
        self.slices = [Slice(s["name"], pd.Timestamp(s["from"]), pd.Timestamp(s["to_exclusive"]), bool(s["sealed"])) for s in doc["slices"]]
        names = [s.name for s in self.slices]
        if len(set(names)) != len(names):
            raise GuardError("duplicate slice names in SPLITS")
        order = sorted(self.slices, key=lambda s: s.lo)
        for a, b in zip(order, order[1:]):
            if a.hi > b.lo:
                raise GuardError(f"slices {a.name} and {b.name} overlap")
        for s in self.slices:
            if s.hi <= s.lo:
                raise GuardError(f"slice {s.name} is empty")
        self.by_name = {s.name: s for s in self.slices}
        self.log_path = log_path
        self.log: list[dict] = []

    def sealed_names(self):
        return [s.name for s in self.slices if s.sealed]

    def slice_of(self, date) -> str | None:
        d = pd.Timestamp(date)
        for s in self.slices:
            if s.lo <= d < s.hi:
                return s.name
        return None

    def dates_of(self, name: str, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
        s = self.by_name[name]
        return index[(index >= s.lo) & (index < s.hi)]

    def _record(self, kind, dates, outcome, slices):
        rec = dict(t=time.time(), pid=os.getpid(), kind=kind, n=int(len(dates)),
                   lo=str(dates.min()) if len(dates) else None, hi=str(dates.max()) if len(dates) else None,
                   slices=sorted(slices), outcome=outcome)
        self.log.append(rec)
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

    def _classify(self, dates):
        found, outside = set(), 0
        lo = np.array([s.lo.value for s in self.slices])
        hi = np.array([s.hi.value for s in self.slices])
        v = dates.asi8
        hit = np.zeros(len(v), bool)
        for i, s in enumerate(self.slices):
            m = (v >= lo[i]) & (v < hi[i])
            if m.any():
                found.add(s.name)
            hit |= m
        outside = int((~hit).sum())
        return found, outside

    def _refuse(self, kind, dates, found, msg, cls=GuardError):
        self._record(kind, dates, "refused: " + msg, found)
        raise cls(msg)

    def check(self, kind: str, dates, spec_sha256: str | None = None, unlock=None, multi: bool = False) -> list[str]:
        """Raise unless every date lies inside declared, non-sealed slices (one slice, unless multi). Returns the slice names used."""
        if kind not in KINDS:
            raise GuardError(f"unknown request kind {kind!r}")
        d = pd.DatetimeIndex(dates)
        if len(d) == 0:
            raise GuardError("empty request")
        found, outside = self._classify(d)
        sealed_hit = [n for n in found if self.by_name[n].sealed]
        if sealed_hit:
            self._open_unlock(kind, d, found, sealed_hit, spec_sha256, unlock)
            self._record(kind, d, "ok: sealed block opened by unlock", found)
            return sorted(found)
        if unlock is not None:
            self._refuse(kind, d, found, "unlock given but no sealed date requested")
        if outside:
            self._refuse(kind, d, found, f"{outside} requested date(s) lie outside every declared slice")
        if len(found) > 1 and not multi:
            self._refuse(kind, d, found, f"request spans slices {sorted(found)}; a request must fall inside one slice")
        self._record(kind, d, "ok", found)
        return sorted(found)

    def _open_unlock(self, kind, d, found, sealed_hit, spec_sha256, unlock):
        msg = f"request touches sealed block(s) {sorted(sealed_hit)}"
        if unlock is None:
            self._refuse(kind, d, found, msg, SealedError)
        if not isinstance(unlock, (str, os.PathLike)) or not os.path.isfile(unlock):
            self._refuse(kind, d, found, msg + "; unlock is not a pointer to an unlock file", UnlockError)
        try:
            doc = json.load(open(unlock, encoding="utf-8"))
            ok = (doc["seal"] == unlock_seal(doc["spec_sha256"], doc["blocks"], doc["splits_sha256"], doc["nonce"]))
        except (KeyError, ValueError, TypeError):
            ok = False
        if not ok:
            self._refuse(kind, d, found, msg + "; unlock file malformed or seal mismatch", UnlockError)
        if doc.get("spent"):
            self._refuse(kind, d, found, msg + "; unlock already spent", UnlockError)
        if doc["splits_sha256"] != self.splits_sha256:
            self._refuse(kind, d, found, msg + "; unlock was issued for a different SPLITS file", UnlockError)
        if spec_sha256 is None or doc["spec_sha256"] != spec_sha256:
            self._refuse(kind, d, found, msg + "; unlock is tied to a different spec hash", UnlockError)
        if not set(sealed_hit) <= set(doc["blocks"]):
            self._refuse(kind, d, found, msg + "; unlock does not cover these blocks", UnlockError)
        if len(found) > len(sealed_hit):
            self._refuse(kind, d, found, msg + "; request mixes sealed and open slices", UnlockError)
        doc["spent"] = True
        tmp = str(unlock) + ".tmp"
        json.dump(doc, open(tmp, "w", encoding="utf-8"))
        os.replace(tmp, unlock)

    def merge(self, records) -> None:
        """Fold a worker's access log back into this guard's log."""
        for r in records:
            self.log.append(r)
            if self.log_path:
                with open(self.log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r) + "\n")

    def sealed_attempts(self) -> int:
        return sum(1 for r in self.log if r["outcome"].startswith("refused") and "sealed" in r["outcome"])

    def log_hash(self) -> str:
        body = json.dumps([{k: v for k, v in r.items() if k not in ("t", "pid")} for r in self.log], sort_keys=True)
        return hashlib.sha256(body.encode()).hexdigest()


def check_in_worker(guard: Guard, kind: str, dates, spec_sha256=None):
    """Run a check on a private copy of the guard (as a worker process does); return (outcome, that copy's log)."""
    g = Guard(guard.splits_path)
    try:
        g.check(kind, dates, spec_sha256=spec_sha256, multi=True)
        out = "ok"
    except GuardError as e:
        out = f"raised: {type(e).__name__}"
    return out, g.log
