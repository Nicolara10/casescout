"""The launcher (Step 19): loopback by default, non-loopback refused, no URLs in the access log."""

from __future__ import annotations

import socket
import threading
import time
from datetime import datetime

import httpx
import pytest
import uvicorn

from casescout import serve
from casescout.api import ApiDeps, create_app
from casescout.config import Settings

CANARY = "ZQX-QUERY-CANARY-4417-jane-roe"


def test_default_bind_host_is_loopback():
    args = serve.build_parser().parse_args([])
    assert args.host == serve.DEFAULT_HOST == "127.0.0.1"
    assert args.allow_non_loopback is False
    assert serve.is_loopback(args.host)


@pytest.mark.parametrize(
    "host", ["127.0.0.1", "localhost", "LOCALHOST", "127.0.0.2", "::1", "[::1]"]
)
def test_loopback_hosts_are_accepted(host):
    serve.check_bind(host)  # does not raise


@pytest.mark.parametrize(
    "host", ["0.0.0.0", "::", "", "192.168.1.5", "10.0.0.1", "example.com", "localhost.evil.com"]
)
def test_non_loopback_is_refused_without_the_flag(host):
    with pytest.raises(serve.BindRefused, match="PRE_LIVE_CHECKLIST"):
        serve.check_bind(host)


def test_non_loopback_is_refused_even_with_the_flag_because_there_is_no_auth():
    assert serve.AUTH_IMPLEMENTED is False
    with pytest.raises(serve.BindRefused, match="no authentication") as err:
        serve.check_bind("0.0.0.0", allow_non_loopback=True)
    assert "PRE_LIVE_CHECKLIST" in str(err.value)


def test_main_refuses_a_non_loopback_bind_before_building_anything(monkeypatch, capsys):
    def boom(*_a, **_k):
        raise AssertionError("must refuse before the app or server is built")

    monkeypatch.setattr(serve, "get_settings", boom)
    monkeypatch.setattr(serve.uvicorn, "Server", boom)
    for argv in (["--host", "0.0.0.0"], ["--host", "0.0.0.0", "--allow-non-loopback"]):
        assert serve.main(argv) == 2
        assert "docs/PRE_LIVE_CHECKLIST.md" in capsys.readouterr().err


def test_main_binds_loopback_by_default_with_the_access_log_off(monkeypatch, tmp_path):
    seen: list[uvicorn.Config] = []

    class StubServer:
        def __init__(self, config: uvicorn.Config) -> None:
            seen.append(config)

        def run(self) -> None:
            pass

    monkeypatch.setattr(serve, "get_settings", lambda: Settings(_env_file=None, data_dir=tmp_path))
    monkeypatch.setattr(serve.uvicorn, "Server", StubServer)
    assert serve.main([]) == 0
    [config] = seen
    assert config.host == "127.0.0.1" and config.port == 8000
    assert config.access_log is False
    assert config.proxy_headers is False and config.reload is False


def test_main_prints_a_contradictory_source_setting_as_one_line(monkeypatch, tmp_path, capsys):
    bad = Settings.model_construct(local_only_sources=True, remote_search_enabled=True)
    monkeypatch.setattr(serve, "get_settings", lambda: bad)
    assert serve.main([]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "Traceback" not in err


def test_bad_port_is_a_usage_error(capsys):
    assert serve.main(["--port", "70000"]) == 2
    assert "--port" in capsys.readouterr().err


# -- the real server: a query string never reaches any log ---------------------------------------


class _Corpus:
    def count_cases(self) -> int:
        return 0

    def corpus_as_of(self) -> datetime | None:
        return None


class _Budget:
    def remaining(self, bucket: str, priority: object) -> dict[str, int]:
        return {}


class _Agent:
    def run(self, request):  # pragma: no cover - /research is not called here
        raise AssertionError


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_access_logs_do_not_carry_the_request_url_or_query(tmp_path, capfd):
    settings = Settings(_env_file=None, data_dir=tmp_path)
    app = create_app(settings, deps=ApiDeps(agent=_Agent(), corpus=_Corpus(), budget=_Budget()))
    port = _free_port()
    config = serve.build_server_config(app, "127.0.0.1", port)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 15
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        assert server.started, "server did not start"
        base = f"http://127.0.0.1:{port}"
        assert httpx.get(f"{base}/health?q={CANARY}").status_code == 200
        assert httpx.get(f"{base}/no-such-page-{CANARY}?situation={CANARY}").status_code == 404
        assert httpx.get(f"{base}/research/?situation={CANARY}").status_code == 404
        # a client Host that is not allowed still must not log anything URL-shaped
        assert (
            httpx.get(f"{base}/health?q={CANARY}", headers={"Host": "evil.test"}).status_code == 400
        )
    finally:
        server.should_exit = True
        thread.join(timeout=15)
    out = capfd.readouterr()
    assert not thread.is_alive()
    assert CANARY not in out.out + out.err
    assert "GET /" not in out.out + out.err  # uvicorn's access-log line shape
    access = __import__("logging").getLogger("uvicorn.access")
    assert not access.handlers  # the access logger has nowhere to write


def test_the_server_config_never_enables_the_access_log():
    config = serve.build_server_config(object(), "127.0.0.1", 0)
    assert config.access_log is False
    assert config.server_header is False
