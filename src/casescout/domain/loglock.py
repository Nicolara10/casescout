"""Silence third-party loggers that can record user or model-written text (stdlib only, pure).

``eyecite`` logs raw citation objects, including their matched text, at WARNING when two citations
overlap in a way it does not recognise ("Unknown overlap case. Last cite: %s. Current: %s"). The
callers feed it model-written citations and names (``textguard`` over model free text, the
``/compare`` failure classifier over the baseline's output), so that record would carry model text to
whatever handler is installed (stderr, the root logger) BEFORE any redaction runs. The model SDK
likewise dumps request bodies at DEBUG, and the HTTP stack logs URLs and headers. These helpers make
that unable to happen. They live in ``domain`` only so ``analysis``, ``graph`` and ``llm`` (all
allowed to import it) share one implementation.

Three layers, because a lockdown that only sets a level or a handler is undone by the next
``logging.config`` call or ``logger.setLevel`` that restores DEBUG:

1. a level above CRITICAL, no propagation to the root, and a ``NullHandler`` (so the stdlib's
   last-resort stderr handler never takes over);
2. a ``DropAll`` FILTER on every payload logger. Unlike a level or a handler, a filter survives a
   later ``setLevel(DEBUG)``, ``propagate = True`` or ``addHandler``: the record is dropped inside
   ``Logger.handle`` before any handler of that logger (or of any ancestor, via propagation) sees it;
3. the same name-based drop on the handlers that exist on the root logger, which also covers a
   logger created later whose records propagate to them.

All three are idempotent and cheap, and are re-applied at each call site (right before a model call
or a parse), so a logger that appears or is reconfigured in between is caught at the next use.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

_SILENT = logging.CRITICAL + 1


class DropAll(logging.Filter):
    """Drops every record that reaches it (attach it to the logger that must never speak)."""

    def filter(self, record: logging.LogRecord) -> bool:
        return False


class DropPayloadNames(logging.Filter):
    """For HANDLERS: drops a record whose logger is one of ``prefixes`` or a descendant of one."""

    def __init__(self, prefixes: Iterable[str]) -> None:
        super().__init__()
        self.prefixes = tuple(prefixes)

    def filter(self, record: logging.LogRecord) -> bool:
        return record.name.partition(".")[0] not in self.prefixes


def silence_logger_tree(prefix: str) -> None:
    """Silence logger ``prefix`` and every existing descendant (all three layers on the loggers).
    Call it AFTER the library is imported (its import creates its child loggers)."""
    _silence(logging.getLogger(prefix))
    for name, existing in list(logging.root.manager.loggerDict.items()):
        if isinstance(existing, logging.Logger) and (
            name == prefix or name.startswith(prefix + ".")
        ):
            _silence(existing)


def _silence(log: logging.Logger) -> None:
    log.setLevel(_SILENT)
    log.propagate = False
    log.disabled = False  # a disabled logger is not a filter; keep the filter the single mechanism
    if not any(isinstance(f, DropAll) for f in log.filters):
        log.addFilter(DropAll())
    if not any(isinstance(h, logging.NullHandler) for h in log.handlers):
        log.addHandler(logging.NullHandler())


def drop_payload_on_root_handlers(prefixes: Iterable[str]) -> None:
    """Layer 3: attach the name-based drop to every handler on the root logger (and the stdlib's
    last-resort handler), so a payload logger that was created or re-routed later still cannot
    print through them."""
    wanted = tuple(prefixes)
    handlers = list(logging.getLogger().handlers)
    if logging.lastResort is not None:
        handlers.append(logging.lastResort)
    for handler in handlers:
        if not any(
            isinstance(f, DropPayloadNames) and set(wanted) <= set(f.prefixes)
            for f in handler.filters
        ):
            handler.addFilter(DropPayloadNames(wanted))


def silence_eyecite_logs() -> None:
    silence_logger_tree("eyecite")
    drop_payload_on_root_handlers(("eyecite",))
