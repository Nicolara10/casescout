"""Audit web-H1 (Step 18a): with JavaScript disabled or failed, the page's form must not be able to
put the description in a URL (browser history, the server's DEFAULT access log), and the server must
not reflect a query string in a redirect.

Before: ``<form>`` with NAMED controls and no ``method`` is a GET form, so a native submit sent
``/?situation=...&side=...``. The fix is structural, not behavioural: the controls carry no ``name``
(the script reads them by id), the form is ``method="post"``, and the button ships disabled until the
script has attached its handler. These tests read the shipped HTML the way a browser's native form
submission would, with no script running.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient

from casescout.api import ApiDeps, create_app
from casescout.api.static import STATIC_DIR
from casescout.config import Settings
from casescout.sources import ApiBudget, BudgetLimits
from casescout.store import MetadataStore

INDEX = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
JS = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
CONTROLS = {"input", "textarea", "select", "button", "object", "output", "fieldset"}
CANARY = "ZQX-CANARY-7731"


class Form(HTMLParser):
    """Collects the form's attributes and every control, as the platform's form-submission
    algorithm would see them."""

    def __init__(self) -> None:
        super().__init__()
        self.form: dict[str, str | None] = {}
        self.controls: list[tuple[str, dict[str, str | None]]] = []

    def handle_starttag(self, tag, attrs):
        if tag == "form":
            self.form = dict(attrs)
        if tag in CONTROLS:
            self.controls.append((tag, dict(attrs)))


def parse() -> Form:
    parser = Form()
    parser.feed(INDEX)
    return parser


def successful_controls(form: Form) -> list[tuple[str, str]]:
    """What a native submit would send: ``(name, value)`` of every enabled, NAMED control."""
    return [
        (attrs["name"], attrs.get("value") or "")
        for _tag, attrs in form.controls
        if attrs.get("name") and "disabled" not in attrs
    ]


def test_no_control_has_a_name_so_a_native_submit_carries_no_fields():
    form = parse()
    assert [tag for tag, _a in form.controls].count("textarea") == 1
    assert [(tag, a.get("id")) for tag, a in form.controls if "name" in a] == []
    assert successful_controls(form) == []
    # ...so even the worst-case native GET would have an EMPTY query string.
    assert urlencode(successful_controls(form)) == ""


def test_the_form_is_a_post_form_with_no_action_or_override():
    form = parse()
    assert (form.form.get("method") or "").lower() == "post"  # not the GET default
    assert "action" not in form.form  # posts to the page's own URL: nothing to redirect through
    for _tag, attrs in form.controls:
        assert not {"formaction", "formmethod", "formtarget", "form"} & set(attrs)


def test_the_submit_button_ships_disabled_until_the_script_attaches_its_handler():
    form = parse()
    [(_, button)] = [(t, a) for t, a in form.controls if a.get("id") == "submit"]
    assert "disabled" in button  # implicit submission (Enter) is also blocked by a disabled default
    # The script enables it only AFTER the submit handler is attached.
    handler = JS.index('getElementById("research-form").addEventListener("submit", onSubmit)')
    enable = JS.index('getElementById("submit").disabled = false')
    assert handler < enable


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_script_enables_the_button_only_once_it_has_run(tmp_path):
    config = tmp_path / "c.json"
    config.write_text(
        json.dumps(
            {
                "initialSubmitDisabled": True,
                "responses": [{"ok": False, "status": 500, "body": "x"}],
            }
        )
    )
    done = subprocess.run(
        [shutil.which("node"), "tests/js_harness.js", str(STATIC_DIR / "app.js"), str(config)],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=str(STATIC_DIR.parents[1]),
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["afterLoad"] == {"buttonDisabled": False}


def test_the_script_reads_the_fields_by_id_not_by_name_or_form_data():
    assert 'getElementById("situation").value' in JS and 'getElementById("side").value' in JS
    assert not re.search(r"FormData|\.elements\b|querySelector\([^)]*name", JS)


# -- the server side: no slash-redirect that reflects a query ----------------------------------------


@pytest.fixture
def client(tmp_path):
    class Agent:
        def run(self, request):
            raise AssertionError("not called")

    store = MetadataStore(tmp_path / "m.sqlite3")
    app = create_app(
        Settings(_env_file=None, data_dir=tmp_path / "data"),
        deps=ApiDeps(
            agent=Agent(), corpus=store, budget=ApiBudget(tmp_path / "b.sqlite3", BudgetLimits())
        ),
    )
    return TestClient(app, raise_server_exceptions=False, follow_redirects=False)


@pytest.mark.parametrize(
    "path", ["/research/", "/research//", "/static/app.js/", "/static/app.css/"]
)
def test_a_trailing_slash_is_a_plain_404_never_a_redirect_reflecting_the_query(client, path):
    response = client.get(path, params={"situation": CANARY, "side": CANARY})
    assert response.status_code in (404, 405)
    assert "location" not in response.headers
    assert CANARY not in response.text


def test_the_no_script_native_post_to_the_page_url_is_refused_without_echo(client):
    """What a browser would send if the (unnamed) form somehow submitted: a bodiless POST to `/`."""
    response = client.post("/", content=b"")
    assert response.status_code == 405
    assert "location" not in response.headers
    assert client.app.router.redirect_slashes is False


def test_the_app_never_issues_a_redirect_for_a_get_with_a_query(client):
    response = client.get("/", params={"situation": CANARY})
    assert response.status_code == 200 and "location" not in response.headers
    assert CANARY not in response.text
