"""Refuse, and log, any attempt by audit code to open real or sealed data (acceptance 28).

Installed on import, in every process that loads the adapters, through Python's audit hook.
The log path comes from the MC_AUDIT_ACCESS_LOG environment variable.
"""
from __future__ import annotations

import os
import re
import sys

_DENY = re.compile(
    r"(^[dD]:[\\/])|trading_data|backtest_engine2[\\/]data([\\/]|$)|backtest-routine[\\/]runs"
    r"|holdouts\.json|_SEALED_HOLDOUT|SEALED_UNLOCK|backtest-routine_prepared", re.I)
# Any file whose own name mentions sealing, a holdout or an unlock, in any case and anywhere in the name.
# Only the file name is tested: folder names such as pytest's per-test folders must not trip it.
SEALED_NAME = re.compile(r"seal|holdout|unlock", re.I)
_installed = False
_busy = False


def is_sealed_name(path: object) -> bool:
    name = os.path.basename(os.fspath(path).replace("\\", "/").rstrip("/"))
    return bool(SEALED_NAME.search(name))


def is_denied(path: object) -> bool:
    return isinstance(path, (str, os.PathLike)) and (bool(_DENY.search(os.fspath(path))) or is_sealed_name(path))


def _record(line: str) -> None:
    global _busy
    target = os.environ.get("MC_AUDIT_ACCESS_LOG")
    if not target or _busy:
        return
    _busy = True
    try:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    finally:
        _busy = False


def _hook(event: str, args: tuple) -> None:
    if event != "open" or _busy or not args or isinstance(args[0], int):
        return
    if is_denied(args[0]):
        _record(f"DENIED pid={os.getpid()} path={args[0]}")
        raise PermissionError(f"audit access guard: {args[0]} is real or sealed data")


def install() -> None:
    global _installed
    if not _installed:
        sys.addaudithook(_hook)
        _installed = True
        _record(f"GUARD pid={os.getpid()}")


install()
