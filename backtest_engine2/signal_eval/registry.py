"""Trial registry (D33, D38): SQLite index plus one parquet of per-date scores per trial. Atomic writes, no delete.

The same spec on the same data twice is one trial; any change is a new trial. Exploratory trials count toward K and are shown separately.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time

import numpy as np
import pandas as pd

from . import selection


class RegistryError(RuntimeError):
    pass


_COLS = ("trial_id spec_sha256 splitter_sha splits_sha256 data_sha engine_config mean_score se t n_eff n_dates n_paths extra_mean tripwire_flagged "
         "guard_log_hash family committed rule_file rule_sha256 created").split()


def trial_key(spec_sha256: str, engine_config: dict, splitter_sha: str, splits_sha256: str, data_sha: str) -> str:
    body = json.dumps([spec_sha256, engine_config, splitter_sha, splits_sha256, data_sha], sort_keys=True, default=str)
    return hashlib.sha256(body.encode()).hexdigest()[:16]


class Registry:
    def __init__(self, root: str):
        self.root = str(root)
        os.makedirs(os.path.join(self.root, "trials"), exist_ok=True)
        self._db = os.path.join(self.root, "registry.sqlite")
        with sqlite3.connect(self._db) as c:
            c.execute("create table if not exists trials (trial_id text primary key, spec_sha256 text, splitter_sha text, splits_sha256 text, "
                      "data_sha text, engine_config text, mean_score real, se real, t real, n_eff real, n_dates integer, n_paths integer, "
                      "extra_mean real, tripwire_flagged integer, guard_log_hash text, family text, committed integer, rule_file text, "
                      "rule_sha256 text, created real)")

    def _q(self, sql, args=()):
        with sqlite3.connect(self._db) as c:
            return c.execute(sql, args).fetchall()

    def log(self, *, spec_sha256, engine_config, splitter_sha, splits_sha256, data_sha, ic_series: pd.Series, card: dict,
            tripwire_flagged: bool, guard_log_hash: str, family: str, committed: bool, rule_file: str | None = None, n_paths: int = 1) -> str:
        if not np.isfinite(card.get("mean_score", np.nan)) or ic_series.dropna().empty:
            raise RegistryError("refusing to log a NaN result")
        rule_sha = None
        if committed:
            if not rule_file or not os.path.isfile(rule_file):
                raise RegistryError("a committed trial needs the rule file that was written before running")
            rule_sha = hashlib.sha256(open(rule_file, "rb").read()).hexdigest()
        tid = trial_key(spec_sha256, engine_config, splitter_sha, splits_sha256, data_sha)
        old = self._q("select mean_score, committed from trials where trial_id=?", (tid,))
        if old:
            if abs(old[0][0] - card["mean_score"]) > 1e-9:
                raise RegistryError(f"trial {tid} re-run gave a different mean score: {old[0][0]} vs {card['mean_score']} (not deterministic)")
            return tid
        path = os.path.join(self.root, "trials", f"{tid}.parquet")
        tmp = path + ".tmp"
        ic_series.rename("ic").to_frame().to_parquet(tmp)
        os.replace(tmp, path)
        row = (tid, spec_sha256, splitter_sha, splits_sha256, data_sha, json.dumps(engine_config, sort_keys=True, default=str), card["mean_score"],
               card["se"], card["t"], card["n_eff"], int(card.get("n_dates", len(ic_series))), int(n_paths), card.get("extra_mean"),
               int(tripwire_flagged), guard_log_hash, family, int(committed), rule_file, rule_sha, time.time())
        self._q(f"insert into trials values ({','.join('?' * len(_COLS))})", row)
        return tid

    def get(self, tid: str) -> dict:
        r = self._q("select * from trials where trial_id=?", (tid,))
        if not r:
            raise RegistryError(f"unknown trial {tid}")
        return dict(zip(_COLS, r[0]))

    def list(self, family: str | None = None) -> pd.DataFrame:
        rows = self._q("select * from trials" + (" where family=?" if family else ""), (family,) if family else ())
        return pd.DataFrame(rows, columns=_COLS)

    def series(self, tid: str) -> pd.Series:
        return pd.read_parquet(os.path.join(self.root, "trials", f"{tid}.parquet"))["ic"]

    def k(self, family: str | None = None) -> dict:
        d = self.list(family)
        c = int(d["committed"].sum()) if len(d) else 0
        return dict(committed=c, exploratory=len(d) - c, total=len(d))

    def k_effective(self, threshold: float, family: str | None = None) -> int:
        d = self.list(family)
        if len(d) == 0:
            return 0
        return selection.k_effective(pd.DataFrame({r.trial_id: self.series(r.trial_id) for r in d.itertuples()}), threshold)

    def family_mixes_splitters(self, family: str) -> bool:
        return self.list(family)["splitter_sha"].nunique() > 1

    def deflated_for(self, tid: str, k_mode: str, threshold: float | None = None, family: str | None = None) -> dict:
        """Deflated score of a logged trial with K from this registry (floored at 1). k_mode: 'count' or 'effective' (threshold required)."""
        t = self.get(tid)
        fam = family if family is not None else t["family"]
        if k_mode == "count":
            K = self.k(fam)["total"]
        elif k_mode == "effective":
            if threshold is None:
                raise RegistryError("k_mode='effective' needs a threshold")
            K = self.k_effective(threshold, fam)
        else:
            raise RegistryError("k_mode must be 'count' or 'effective'")
        K = max(K, 1)
        return dict(K=K, K_split=self.k(fam), luck_level=selection.luck_level(K, t["se"]),
                    deflated_score=selection.deflated_score(t["mean_score"], t["se"], K),
                    mixes_splitters=self.family_mixes_splitters(fam))
