"""``python -m casescout.serve``: run the web app on loopback (Step 19, pre-live checklist).

A deliberately small launcher. It closes two items the Step 14/18 reviews flagged:

* **It binds ``127.0.0.1`` unless told otherwise.** There is NO authentication yet, so a
  non-loopback bind (``--host 0.0.0.0``, a LAN address, a hostname) is REFUSED, even with
  ``--allow-non-loopback``: the flag is the explicit opt-in, and ``AUTH_IMPLEMENTED`` is the second
  key that does not exist yet. Real auth is a "before any non-loopback exposure" item in
  ``docs/PRE_LIVE_CHECKLIST.md``.
* **It never writes request URLs to an access log.** The page posts JSON, but a client (or a
  no-script browser) can still send text in a URL, and uvicorn's default access log records the raw
  request line, query string included. Access logging is therefore OFF, with no flag to turn it on
  (the app's own JSON logger records only lengths and ids; see ``api/logs.py``).

It is the only place that starts a server. ``create_app`` still refuses contradictory source
settings (``check_local_only``); that error is printed as one line, never a traceback.
"""

from __future__ import annotations

import argparse
import ipaddress
import sys
from collections.abc import Sequence

import uvicorn

from casescout.config import get_settings

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000

# The second key for a non-loopback bind. There is no authentication in CaseScout yet, so this is a
# constant, not a setting: flipping it is a code change that belongs with the auth implementation
# (and its tests), never an environment variable someone can set by mistake.
AUTH_IMPLEMENTED = False

CHECKLIST = "docs/PRE_LIVE_CHECKLIST.md"


class BindRefused(Exception):
    """A non-loopback bind was requested without the opt-in or without authentication."""


def is_loopback(host: str) -> bool:
    """True for ``localhost`` and loopback IP literals. No name is ever resolved: ``localhost`` is
    accepted by spelling and rewritten to ``127.0.0.1`` before it reaches uvicorn
    (:func:`bind_address`), and any other name is refused (one that resolves to loopback today is
    not trusted to do so tomorrow)."""
    text = host.strip().lower()
    if text == "localhost":
        return True
    try:
        return ipaddress.ip_address(text.strip("[]")).is_loopback
    except ValueError:
        return False


def bind_address(host: str) -> str:
    """The address handed to uvicorn: ``localhost`` becomes ``127.0.0.1`` (so no name is ever
    resolved) and the brackets of an IPv6 literal (``[::1]``) are removed (uvicorn wants ``::1``).
    Call only on a host :func:`is_loopback` accepted."""
    text = host.strip().lower()
    if text == "localhost":
        return DEFAULT_HOST
    return text.strip("[]")


def check_bind(host: str, *, allow_non_loopback: bool = False) -> None:
    """Raise :class:`BindRefused` unless ``host`` is loopback, or non-loopback is explicitly
    allowed AND authentication exists (it does not yet)."""
    if is_loopback(host):
        return
    if not allow_non_loopback:
        raise BindRefused(
            f"refusing to bind {host!r}: CaseScout binds loopback only by default. A non-loopback "
            f"bind needs --allow-non-loopback AND real authentication; see {CHECKLIST}."
        )
    if not AUTH_IMPLEMENTED:
        raise BindRefused(
            f"refusing to bind {host!r}: CaseScout has no authentication yet, so it must not be "
            f"reachable beyond this machine. Complete the 'before any non-loopback exposure' "
            f"items in {CHECKLIST} first."
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m casescout.serve",
        description="Run the CaseScout web app (loopback only; no access log).",
    )
    parser.add_argument(
        "--host", default=DEFAULT_HOST, help=f"bind address (default {DEFAULT_HOST})"
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="TCP port (default 8000)")
    parser.add_argument(
        "--allow-non-loopback",
        action="store_true",
        help="explicit opt-in for a non-loopback --host; still refused until auth exists",
    )
    return parser


def build_server_config(app: object, host: str, port: int) -> uvicorn.Config:
    """The uvicorn configuration: no access log (it would record raw URLs), no reload, no proxy
    header trust, no ``Server:`` banner."""
    return uvicorn.Config(
        app,  # type: ignore[arg-type]
        host=host,
        port=port,
        access_log=False,
        proxy_headers=False,
        server_header=False,
        date_header=False,
        reload=False,
        lifespan="on",
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 0 <= args.port <= 65535:
        print("error: --port must be between 0 and 65535", file=sys.stderr)
        return 2
    try:
        check_bind(args.host, allow_non_loopback=args.allow_non_loopback)
    except BindRefused as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    from casescout.api.app import create_app  # heavy imports only once the bind is accepted

    try:
        app = create_app(get_settings())
    except ValueError as exc:  # SettingsError, or create_app's own check: one clean line
        print(f"error: {' '.join(str(exc).split())}", file=sys.stderr)
        return 2
    uvicorn.Server(build_server_config(app, bind_address(args.host), args.port)).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
