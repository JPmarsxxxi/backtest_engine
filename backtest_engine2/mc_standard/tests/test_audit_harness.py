"""The audit runner must never record a machine failure as an old-code finding, and the guard must refuse real data."""
from __future__ import annotations

import json
import os
from concurrent.futures.process import BrokenProcessPool

import pytest

from mc_standard.audit import access_guard, connection_scan, hash_tree, run_audit


def _lost_workers(runs, workers):
    raise BrokenProcessPool("A child process terminated abruptly")


def _old_code_crash(runs, workers):
    raise ValueError("made-up crash inside old code")


def _good(runs, workers):
    return {"rate": 0.05}


@pytest.mark.parametrize("error", [_lost_workers])
def test_lost_workers_save_nothing_and_stop(tmp_path, monkeypatch, error):
    monkeypatch.setattr(run_audit, "tasks", lambda: {"a/first": (_good, 1), "a/second": (error, 1), "a/third": (_good, 1)})
    with pytest.raises(BrokenProcessPool):
        run_audit.run(tmp_path, 1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a__first.json"]


def test_old_code_crash_is_recorded_as_a_finding(tmp_path, monkeypatch):
    monkeypatch.setattr(run_audit, "tasks", lambda: {"a/crash": (_old_code_crash, 1)})
    run_audit.run(tmp_path, 1)
    saved = json.loads((tmp_path / "a__crash.json").read_text(encoding="utf-8"))
    assert "made-up crash" in saved["crashed"]


def test_finished_tasks_are_skipped_on_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(run_audit, "tasks", lambda: {"a/first": (_good, 1)})
    run_audit.run(tmp_path, 1)
    monkeypatch.setattr(run_audit, "tasks", lambda: {"a/first": (_lost_workers, 1)})
    run_audit.run(tmp_path, 1)


@pytest.mark.parametrize("path", ["D:\\trading_data\\x.parquet", "D:/anything.csv", "C:\\Users\\x\\backtest-routine\\holdouts.json",
                                  "C:\\repo\\backtest_engine2\\data\\y.parquet", "C:\\Users\\x\\backtest-routine\\runs\\r\\a.json"])
def test_guard_refuses_real_and_sealed_paths(path):
    assert access_guard.is_denied(path)
    with pytest.raises(PermissionError):
        open(path)


@pytest.mark.parametrize("name", ["holdouts.json", "_SEALED_HOLDOUT.md", "x044_sealed_test.py", "SEALED_UNLOCK.json"])
def test_caller_scan_never_opens_sealed_files(tmp_path, monkeypatch, name):
    # The sealed name exists only in the folder listing: the guard refuses to create such a file, and a
    # scan that tried to stat or open it would fail here.
    (tmp_path / "ordinary.py").write_text("run_until_converged()\n", encoding="utf-8")
    empty = tmp_path / "empty"
    empty.mkdir()
    listing = {tmp_path: [(str(tmp_path), [], ["ordinary.py", name])], empty: []}
    monkeypatch.setattr(connection_scan.os, "walk", lambda root: listing[connection_scan.Path(root)])
    not_read = []
    rows = connection_scan.scan(tmp_path, empty, not_read)
    assert [row["file"] for row in rows] == ["repo:ordinary.py"]
    assert [connection_scan.Path(p).name for p in not_read] == [name]


@pytest.mark.parametrize("name", ["my_sealed_data.csv", "Sealed.parquet", "x9_SEALED.py", "sealed", "Holdout_v2.json",
                                  "prices_unlock.txt", "unseal_me.md"])
def test_guard_refuses_any_file_named_as_sealed(tmp_path, name):
    path = tmp_path / name
    assert access_guard.is_denied(path)
    with pytest.raises(PermissionError):
        open(path, "w")
    assert not path.exists()


def test_guard_judges_the_file_name_not_its_folders(tmp_path):
    folder = tmp_path / "sealed_folder_name"
    assert not access_guard.is_denied(folder / "ordinary.csv")
    assert access_guard.is_denied(folder / "sealed.csv")


def test_every_sealed_name_pattern_is_the_same():
    assert hash_tree._SEALED_NAME.pattern == access_guard.SEALED_NAME.pattern
    assert hash_tree._SEALED_NAME.flags == access_guard.SEALED_NAME.flags


def test_hash_check_never_opens_sealed_files(tmp_path, monkeypatch):
    # The guard refuses to create a sealed-named file, so the fixture is written under an ordinary
    # name and renamed (a rename is not an open).
    (tmp_path / "ordinary.py").write_text("a", encoding="utf-8")
    (tmp_path / "staging.py").write_text("b", encoding="utf-8")
    os.rename(tmp_path / "staging.py", tmp_path / "x1_sealed_test.py")
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(hash_tree, "repo_files", lambda root: ["ordinary.py", "x1_sealed_test.py"])
    real_sha = hash_tree._sha
    hashed = []
    monkeypatch.setattr(hash_tree, "_sha", lambda path: (hashed.append(path.name), real_sha(path))[1])
    table = hash_tree.snapshot(tmp_path, empty)
    assert hashed == ["ordinary.py"]
    assert table["repo:x1_sealed_test.py"].startswith("NOT_OPENED size=1 ")
    (tmp_path / "staging.py").write_text("bb", encoding="utf-8")
    os.replace(tmp_path / "staging.py", tmp_path / "x1_sealed_test.py")
    assert hash_tree.compare(table, hash_tree.snapshot(tmp_path, empty))["changed"] == ["repo:x1_sealed_test.py"]


def test_guard_allows_ordinary_paths(tmp_path):
    target = tmp_path / "made_up.txt"
    target.write_text("ok", encoding="utf-8")
    assert not access_guard.is_denied(target)
