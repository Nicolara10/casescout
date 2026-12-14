"""``scripts/demo.py`` runs end to end with no key and no network, and exits 0 (Step 19)."""

from __future__ import annotations

import importlib.util
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from casescout.domain import ResearchResponse

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "scripts" / "demo.py"
KEYS = ("ANTHROPIC_API_KEY", "COURTLISTENER_API_TOKEN", "GOVINFO_API_KEY", "OPENAI_API_KEY")


def _load_demo():
    spec = importlib.util.spec_from_file_location("casescout_demo_script", DEMO)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_demo_script_runs_offline_as_a_subprocess_and_exits_zero(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in KEYS}
    env["CASESCOUT_LLM_PROVIDER"] = "anthropic"  # the demo must not depend on (or read) settings
    done = subprocess.run(
        [sys.executable, str(DEMO)],
        cwd=tmp_path,  # no .env here, no repo root: the demo needs neither
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    out = done.stdout
    assert "NOT LEGAL ADVICE" in out
    assert "Verified excerpt:" in out and "Model assessment (not verified)" in out
    assert "May help you (model-assessed)" in out
    assert "BINDING" in out  # a court WAS selected in the default demo
    assert "Synthetic cases and a scripted model" in out


def test_demo_makes_no_network_connection(monkeypatch, capsys):
    def refuse(self, *args, **kwargs):
        raise AssertionError("the demo opened a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)
    demo = _load_demo()
    assert demo.main(["--json"]) == 0
    response = ResearchResponse.model_validate_json(capsys.readouterr().out)
    assert response.supporting and response.opposing
    assert response.usage.remote_requests == 0
    assert response.verification.hallucination_events == 0


def test_without_a_selected_court_nothing_is_called_binding(capsys):
    assert _load_demo().main(["--forum", "none"]) == 0
    out = capsys.readouterr().out
    assert "forum_provenance=MODEL_INFERRED" in out
    assert "Binding: BINDING" not in out and "Binding: UNDETERMINED" in out


def test_demo_usage_errors_exit_two(capsys):
    demo = _load_demo()
    assert demo.main(["--forum", "MARS"]) == 2
    assert demo.main(["--scenario", "no-such-scenario"]) == 2
    assert demo.main(["--list"]) == 0
    assert "fl-sovereign-immunity-road" in capsys.readouterr().out


@pytest.mark.parametrize("path", ["README.md"])
def test_readme_points_at_the_demo(path):
    assert "scripts/demo.py" in (ROOT / path).read_text(encoding="utf-8")
