"""Request-scoped logging (ARCHITECTURE §10.2).

* ``request_id`` lives in a contextvar (it propagates into the worker thread that runs the agent).
* User text is NEVER logged: only ``describe_text`` (length + a short SHA-256 prefix) for the long
  situation, and ``describe_label`` (LENGTH ONLY) for the short ``side``: an unkeyed hash of a short,
  guessable value ("plaintiff") is reversible by a dictionary and links requests, so it is not logged.
* The JSON formatter drops exception tracebacks (they can quote model output or upstream URLs) and
  prints only the fields a call site passes explicitly, so secrets cannot ride along.
"""

from __future__ import annotations

import hashlib
import json
import logging
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from casescout.sources.http import configure_logging as protect_wire_logs

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

_HANDLER_MARK = "_casescout_api_handler"


def describe_text(text: str) -> dict[str, Any]:
    """What may be logged about user text: its length and a 12-hex-digit SHA-256 prefix."""
    return {"len": len(text), "sha256": hashlib.sha256(text.encode()).hexdigest()[:12]}


def describe_label(text: str) -> dict[str, Any]:
    """What may be logged about a SHORT free-text field (``side``): its length, nothing else."""
    return {"len": len(text)}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_var.get(),
            "event": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            for key, value in fields.items():
                # Call-site fields can never overwrite ts/level/logger/request_id/event.
                payload[f"field_{key}" if key in payload else key] = value
        return json.dumps(payload, default=str, ensure_ascii=True)


def configure_api_logging(level: str = "INFO") -> None:
    """Idempotent: one JSON handler on the ``casescout`` logger; keeps httpx/httpcore quiet.

    ``propagate`` is OFF: the agent logs with ``exc_info`` (tracebacks that can quote model output),
    which this formatter drops but a root handler (``basicConfig``, ``uvicorn --log-config``) would
    print. Anything wanting these logs must attach its own handler to ``casescout``."""
    logger = logging.getLogger("casescout")
    logger.propagate = False
    logger.setLevel(level.upper() if level.upper() in logging.getLevelNamesMapping() else "INFO")
    if not any(getattr(h, _HANDLER_MARK, False) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        setattr(handler, _HANDLER_MARK, True)
        logger.addHandler(handler)
    protect_wire_logs()
