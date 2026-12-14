"""Audit web-H3 (Step 18a): ``eyecite`` logs raw citation objects, including their matched text and
the guessed antecedent, at WARNING on its "Unknown overlap case" branch. The ``/compare`` failure
classifier and ``textguard`` feed it MODEL-WRITTEN citations and names, so that record would reach
stderr or the root handler before any redaction. These tests inspect the root logger, stderr and a
handler on eyecite's own logger for a canary smuggled into a model-written citation.
"""

from __future__ import annotations

import logging

import pytest

from casescout.analysis import textguard
from casescout.domain import FailureCategory
from casescout.evals.baseline import BaselineItem
from casescout.evals.failures import classify_item
from casescout.graph.extract import citation_cover, extract_citation_groups
from casescout.store import MetadataStore

CANARY = "ZQXCANARY7731"
# Found by search: a short cite and a full cite that overlap in a way eyecite does not recognise.
# ``antecedent_guess`` takes the text before the short cite, which is where the canary rides.
TRIGGER = f"{CANARY}, 410 U.S. at 190 200, 410 U.S. 113 id. 113"
EYECITE_LOGGERS = ("eyecite", "eyecite.helpers", "eyecite.models", "eyecite.annotate")


class Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.fixture
def pristine_eyecite_loggers():
    """Undo any earlier lockdown, so the CONTROL sees eyecite exactly as shipped."""
    import eyecite  # noqa: F401  (creates its child loggers)

    saved = {}
    for name in EYECITE_LOGGERS:
        lg = logging.getLogger(name)
        saved[name] = (lg.level, lg.propagate, list(lg.handlers), list(lg.filters))
        lg.setLevel(logging.NOTSET)
        lg.propagate = True
        lg.handlers[:] = [h for h in lg.handlers if not isinstance(h, logging.NullHandler)]
        lg.filters[:] = []  # pristine = no lockdown at all, including the drop filter
    yield
    for name, (level, propagate, handlers, filters) in saved.items():
        lg = logging.getLogger(name)
        lg.setLevel(level)
        lg.propagate = propagate
        lg.handlers[:] = handlers
        lg.filters[:] = filters


@pytest.fixture
def sinks(capfd):
    root = Capture()
    own = Capture()
    logging.getLogger().addHandler(root)
    logging.getLogger("eyecite.helpers").addHandler(own)
    yield root, own, capfd
    logging.getLogger().removeHandler(root)
    logging.getLogger("eyecite.helpers").removeHandler(own)


def leaked(root: Capture, own: Capture, capfd) -> str:
    err = capfd.readouterr()
    return " ".join(root.messages + own.messages) + err.out + err.err


def test_control_eyecite_itself_logs_the_canary_when_left_alone(
    pristine_eyecite_loggers, sinks, caplog
):
    """If this fails, the trigger no longer reaches the warning and the tests below prove nothing."""
    from eyecite import get_citations

    root, own, capfd = sinks
    with caplog.at_level(logging.WARNING):
        get_citations(TRIGGER)
    assert CANARY in leaked(root, own, capfd) + caplog.text


def test_textguard_scan_of_model_text_never_logs_the_canary(
    pristine_eyecite_loggers, sinks, caplog
):
    root, own, capfd = sinks
    with caplog.at_level(logging.DEBUG):
        textguard.scan(TRIGGER, known_names=[])
    assert CANARY not in leaked(root, own, capfd) + caplog.text


def test_citation_extraction_of_a_model_written_citation_never_logs_the_canary(
    pristine_eyecite_loggers, sinks, caplog
):
    root, own, capfd = sinks
    with caplog.at_level(logging.DEBUG):
        extract_citation_groups(TRIGGER)
        citation_cover(TRIGGER)
    assert CANARY not in leaked(root, own, capfd) + caplog.text


def test_the_compare_failure_classifier_never_logs_a_model_written_citation(
    pristine_eyecite_loggers, sinks, caplog, tmp_path
):
    """The audited path: a baseline item's citation (model-written) is parsed by eyecite BEFORE the
    item is redacted. The record would be at WARNING, on stderr, with the matched text."""
    root, own, capfd = sinks
    item = BaselineItem(
        case_name="Doe v. Roe",
        citation=TRIGGER,
        quoted_passage="x" * 50,
        claimed_stance="supporting",
    )
    with caplog.at_level(logging.DEBUG), MetadataStore(tmp_path / "m.sqlite3") as store:
        outcome = classify_item(item, store, None)
    assert outcome is FailureCategory.NONEXISTENT_CITATION  # still classified, then redacted
    assert CANARY not in leaked(root, own, capfd) + caplog.text


def test_a_hostile_reconfiguration_is_undone_at_each_call_site(
    pristine_eyecite_loggers, sinks, caplog
):
    """Every call site re-asserts the lockdown right before it parses, so an application that
    reset eyecite's logger levels or propagation in between does not reopen the leak."""
    root, own, capfd = sinks
    helpers = logging.getLogger("eyecite.helpers")
    helpers.setLevel(logging.DEBUG)
    helpers.propagate = True
    with caplog.at_level(logging.DEBUG):
        textguard.scan(TRIGGER, known_names=[])
    assert CANARY not in leaked(root, own, capfd) + caplog.text
    assert not helpers.isEnabledFor(logging.CRITICAL) and helpers.propagate is False


# -- FIX 1: the lockdown survives RUNTIME reconfiguration -------------------------------------------


def reconfigure_to_debug(name: str) -> Capture:
    """What a later ``logging.config`` / ``setLevel`` does to a named logger: DEBUG, propagating,
    with a handler attached to it."""
    lg = logging.getLogger(name)
    lg.setLevel(logging.DEBUG)
    lg.propagate = True
    lg.handlers[:] = [h for h in lg.handlers if not isinstance(h, logging.NullHandler)]
    mem = Capture()
    lg.addHandler(mem)
    return mem


def test_reconfiguring_an_eyecite_logger_after_a_parse_does_not_reopen_the_leak(
    pristine_eyecite_loggers, sinks, caplog
):
    """The call site is NOT re-run after the reconfiguration: eyecite is called directly, so only the
    logger's own filter (not a level, handler or propagation setting) can be what saves us."""
    from eyecite import get_citations

    root, own, capfd = sinks
    textguard.scan(f"first parse, {CANARY}", known_names=[])  # the lockdown is installed
    mem = reconfigure_to_debug("eyecite.helpers")
    with caplog.at_level(logging.DEBUG):
        get_citations(TRIGGER)
    assert mem.messages == []
    assert CANARY not in leaked(root, own, capfd) + caplog.text


def test_control_without_the_filter_the_same_reconfiguration_does_leak(
    pristine_eyecite_loggers, sinks, caplog
):
    from eyecite import get_citations

    root, own, capfd = sinks
    textguard.scan(f"first parse, {CANARY}", known_names=[])
    mem = reconfigure_to_debug("eyecite.helpers")
    logging.getLogger("eyecite.helpers").filters.clear()  # the old level/handler-only design
    with caplog.at_level(logging.DEBUG):
        get_citations(TRIGGER)
    assert CANARY in " ".join(mem.messages)


def test_a_logger_created_after_the_lockdown_is_dropped_at_the_root_handlers(
    pristine_eyecite_loggers, sinks
):
    root, own, capfd = sinks
    textguard.scan(f"parse, {CANARY}", known_names=[])  # attaches the drop to the root handlers
    logging.getLogger("eyecite").propagate = True  # a later reconfiguration re-routes to the root
    late = logging.getLogger("eyecite.created_after_the_lockdown")
    late.setLevel(logging.DEBUG)
    late.warning("raw citation text %s", CANARY)
    assert CANARY not in leaked(root, own, capfd)
    logging.getLogger("something.else").warning("kept")
    assert "kept" in root.messages  # only the payload names are dropped
