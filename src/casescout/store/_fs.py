"""Private-by-default SQLite file creation (mirrors ``casescout.sources.fsutil``).

``store`` may import only ``domain`` (ARCHITECTURE §3), so the tiny helper is repeated here rather
than imported from ``sources``. Same behavior: directories 0700, DB and -wal/-shm files 0600.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
from pathlib import Path

DIR_MODE = 0o700
FILE_MODE = 0o600


def secure_dir(path: Path) -> None:
    """Create ``path`` (and missing parents) as 0700. Existing dirs are left alone."""
    missing = []
    probe = path
    while not probe.exists() and probe != probe.parent:
        missing.append(probe)
        probe = probe.parent
    for directory in reversed(missing):
        directory.mkdir(mode=DIR_MODE, exist_ok=True)
        with contextlib.suppress(OSError):
            directory.chmod(DIR_MODE)  # mkdir's mode is subject to the umask


def chmod_siblings(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm", "-journal"):
        sibling = db_path.with_name(db_path.name + suffix)
        if sibling.exists():
            with contextlib.suppress(OSError):
                sibling.chmod(FILE_MODE)


def connect_private(
    db_path: Path, *, timeout: float = 30.0, check_same_thread: bool = True
) -> sqlite3.Connection:
    """Open a SQLite connection (autocommit), creating the DB file 0600."""
    secure_dir(db_path.parent)
    if not db_path.exists():
        fd = os.open(db_path, os.O_CREAT | os.O_RDWR, FILE_MODE)
        os.close(fd)
    conn = sqlite3.connect(
        db_path, timeout=timeout, isolation_level=None, check_same_thread=check_same_thread
    )
    chmod_siblings(db_path)
    return conn
