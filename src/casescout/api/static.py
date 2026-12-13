"""The static front end (ARCHITECTURE §13): a fixed allowlist of files, read once at startup.

Deliberately NOT ``StaticFiles``: that serves whatever is under a directory (listing, symlinks,
future files) and resolves paths per request. Here the set of servable files is the constant
``ASSETS`` below; each is read into memory when the app is created, and a route is registered for
exactly that URL. A request path is only ever compared against those URLs, never joined to a
filesystem path, so traversal (``..``, encoded or not) has nothing to reach and an unlisted name
is an ordinary 404. Routes go through the normal app stack, so ``HardeningMiddleware`` adds the
CSP and the other security headers exactly as for every other response.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

# <repo>/web/static. The package is run from the source tree (editable install); the files are
# not package data. A missing directory fails ``create_app`` loudly rather than serving a blank page.
STATIC_DIR: Final = Path(__file__).resolve().parents[3] / "web" / "static"


@dataclass(frozen=True, slots=True)
class Asset:
    url: str  # the only path this asset is served at
    filename: str  # a bare name inside STATIC_DIR
    media_type: str


ASSETS: Final = (
    Asset("/", "index.html", "text/html; charset=utf-8"),
    Asset("/static/app.js", "app.js", "text/javascript; charset=utf-8"),
    Asset("/static/app.css", "app.css", "text/css; charset=utf-8"),
)
ASSET_URLS: Final = frozenset(a.url for a in ASSETS)


def load_assets(directory: Path = STATIC_DIR) -> dict[str, tuple[bytes, str]]:
    """``url -> (body, media type)``. Raises ``RuntimeError`` if any file is missing."""
    loaded: dict[str, tuple[bytes, str]] = {}
    for asset in ASSETS:
        path = directory / asset.filename
        if not path.is_file():
            raise RuntimeError(
                f"front-end file missing: {asset.filename} (expected in {directory})"
            )
        loaded[asset.url] = (path.read_bytes(), asset.media_type)
    return loaded
