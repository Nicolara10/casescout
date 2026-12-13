"""``MetadataStore`` is safe to share across threads: one SQLite connection per thread."""

from __future__ import annotations

import gc
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from casescout.store import MetadataStore
from casescout.store.metadata import StoreError


@pytest.fixture
def store(tmp_path):
    with MetadataStore(tmp_path / "t.sqlite3") as s:
        yield s


def _in_thread(fn):
    out: list = []
    errors: list = []

    def run():
        try:
            out.append(fn())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=run)
    t.start()
    t.join()
    assert not errors, errors
    return out[0]


def test_each_thread_gets_its_own_connection(store):
    main = store._conn
    assert store._conn is main  # stable within a thread
    other = _in_thread(lambda: store._conn)
    assert other is not main
    assert isinstance(other, sqlite3.Connection)


def test_connections_are_configured_in_every_thread(store):
    def probe():
        c = store._conn
        return (
            c.execute("PRAGMA journal_mode").fetchone()[0],
            c.execute("PRAGMA foreign_keys").fetchone()[0],
            c.row_factory is sqlite3.Row,
        )

    assert _in_thread(probe) == ("wal", 1, True)


def test_transaction_depth_is_per_thread(store):
    seen = {}
    with store.transaction():
        assert store._depth == 1
        seen["other"] = _in_thread(lambda: store._depth)
        # The other thread is not "inside" this thread's transaction and can open its own
        # (after we commit); here it only proves the depth is not shared.
    assert seen["other"] == 0
    assert store._depth == 0


def test_concurrent_stance_cache_writes_and_reads_do_not_corrupt(store):
    n_threads, per_thread = 8, 25
    barrier = threading.Barrier(n_threads)

    def work(t: int) -> None:
        barrier.wait()
        for i in range(per_thread):
            store.put_stance_cache(t * 1000 + i, "h", "v1", "m", f"result-{t}-{i}")
            assert store.get_stance_cache(t * 1000 + i, "h", "v1", "m") == f"result-{t}-{i}"
            store.put_stance_cache(i, "shared", "v1", "m", f"by-{t}")  # contended same keys
            store.count_cases()

    with ThreadPoolExecutor(n_threads) as pool:
        for f in [pool.submit(work, t) for t in range(n_threads)]:
            f.result()
    rows = store._conn.execute("SELECT COUNT(*) FROM stance_cache").fetchone()[0]
    assert rows == n_threads * per_thread + per_thread
    assert store._conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    for t in range(n_threads):
        assert store.get_stance_cache(t * 1000 + 3, "h", "v1", "m") == f"result-{t}-3"


def test_a_finished_threads_connection_is_released(store):
    ids = []
    for _ in range(3):
        _in_thread(lambda: ids.append(id(store._conn)))
    gc.collect()
    assert len(store._all) == 1  # only this thread's connection is still tracked


def test_close_closes_every_thread_connection_and_blocks_reuse(tmp_path):
    s = MetadataStore(tmp_path / "c.sqlite3")
    ready, release = threading.Event(), threading.Event()
    holder: list[sqlite3.Connection] = []

    def hold():
        holder.append(s._conn)
        ready.set()
        release.wait(5)

    t = threading.Thread(target=hold)
    t.start()
    ready.wait(5)
    s.close()
    release.set()
    t.join()
    with pytest.raises(sqlite3.ProgrammingError):
        holder[0].execute("SELECT 1")
    with pytest.raises(StoreError):
        s.count_cases()


def test_a_connection_opened_while_close_runs_is_closed_not_leaked(tmp_path, monkeypatch):
    """close() lands between a thread opening its connection and registering it: the late
    connection must be closed (and the call refused), not left open and untracked."""
    import casescout.store.metadata as mod

    s = MetadataStore(tmp_path / "race.sqlite3")
    opened: list[sqlite3.Connection] = []
    real = mod.connect_private

    def racing(*args, **kwargs):
        conn = real(*args, **kwargs)
        opened.append(conn)
        s.close()  # another thread's close() winning the race
        return conn

    monkeypatch.setattr(mod, "connect_private", racing)
    with pytest.raises(StoreError):
        _in_thread_raises(lambda: s.count_cases())
    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        opened[0].execute("SELECT 1")  # closed
    assert len(s._all) == 0


def _in_thread_raises(fn):
    box: list[BaseException] = []

    def run():
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001
            box.append(exc)

    t = threading.Thread(target=run)
    t.start()
    t.join()
    if box:
        raise box[0]
