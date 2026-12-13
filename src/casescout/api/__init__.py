"""The HTTP API (ARCHITECTURE §3, §10.2): ``create_app(settings)``.

A composition root, so it may import every other package plus ``config``. It never reads the H7
remote-search gate: ``casescout.composition`` owns that.
"""

from casescout.api.app import ApiDeps, create_app

__all__ = ["ApiDeps", "create_app"]
