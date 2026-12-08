"""Private-by-default filesystem helpers for the SQLite files (cache and budget)."""

from __future__ import annotations

import contextlib
import os
import sqlite3
from pathlib import Path

DIR_MODE = 0o700
FILE_MODE = 0o600


def secure_dir(path: Path, *, tighten_existing: bool = False) -> None:
    """Create ``path`` (and missing parents) as 0700. Existing dirs are only tightened on request."""
    missing = []
    probe = path
    while not probe.exists() and probe != probe.parent:
        missing.append(probe)
        probe = probe.parent
    for directory in reversed(missing):
        directory.mkdir(mode=DIR_MODE, exist_ok=True)
        with contextlib.suppress(OSError):
            directory.chmod(DIR_MODE)  # mkdir's mode is subject to the umask
    if tighten_existing and path.exists():
        with contextlib.suppress(OSError):
            path.chmod(DIR_MODE)


def _chmod_siblings(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm", "-journal"):
        sibling = db_path.with_name(db_path.name + suffix)
        if sibling.exists():
            with contextlib.suppress(OSError):
                sibling.chmod(FILE_MODE)


def connect_private(db_path: Path, *, timeout: float = 30.0) -> sqlite3.Connection:
    """Open a SQLite connection, creating the DB file 0600 (and fixing -wal/-shm modes)."""
    secure_dir(db_path.parent)
    if not db_path.exists():
        fd = os.open(db_path, os.O_CREAT | os.O_RDWR, FILE_MODE)
        os.close(fd)
    conn = sqlite3.connect(db_path, timeout=timeout, isolation_level=None)
    _chmod_siblings(db_path)
    return conn


def finish_private(db_path: Path) -> None:
    """Re-apply 0600 to the DB and any -wal/-shm created by the work just done."""
    _chmod_siblings(db_path)
