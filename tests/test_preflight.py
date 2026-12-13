"""``hiagent preflight``: readiness checks and the CLI wiring, offline.

Everything external is stubbed: dependency probes, each backend's ``preflight``, and ``connect_mcp``.
No package is installed, no network is touched. The key assertion is that a credential value never
reaches the output — preflight reports only *set* / *not set*.
"""
from __future__ import annotations

import json

import pytest

from hiagent import preflight
from hiagent.cli import main
from hiagent.preflight import (
    STATUSES,
    Check,
    build_report,
    check_mcp,
    overall_ok,
    report_ready,
    run_checks,
)


def test_overall_ok_reduces_checks():
    assert overall_ok([Check("a", True, ""), Check("b", True, "")]) is True
    assert overall_ok([Check("a", True, ""), Check("b", False, "")]) is False
    assert overall_ok([]) is True


def test_check_status_defaults_from_ok():
    assert Check("a", True, "").status == "ok"
    assert Check("a", False, "").status == "missing"
    assert Check("a", False, "", status="failed").status == "failed"


def test_optional_dep_missing_gives_install_hint(monkeypatch):
    monkeypatch.setattr(preflight, "_module_installed", lambda m: m != "mcp")
    checks = {c.name: c for c in preflight.check_optional_deps()}
    assert checks["dependency:mcp"].ok is False
    assert "pip install 'hiagent[mcp]'" in checks["dependency:mcp"].detail
    assert checks["dependency:mcp"].how == "pip install 'hiagent[mcp]'"
    assert checks["dependency:anthropic"].ok is True


def test_optional_dep_required_follows_requested_backend(monkeypatch):
    monkeypatch.setattr(preflight, "_module_installed", lambda m: True)
    # Bare survey: every dependency is informational.
    assert all(not c.required for c in preflight.check_optional_deps())
    # --backend claude: the anthropic dependency becomes required, the others stay optional.
    by_name = {c.name: c for c in preflight.check_optional_deps(requested_backend="claude")}
    assert by_name["dependency:anthropic"].required is True
    assert by_name["dependency:mcp"].required is False
    assert by_name["dependency:httpx"].required is False


def test_backend_check_passes_and_fails(monkeypatch):
    def fake_create(name, config):
        class B:
            def preflight(self):
                return [] if name == "claude" else ["OPENAI_API_KEY is not set"]
        return B()

    monkeypatch.setattr("hiagent.backends.model.base.create_backend", fake_create)
    assert preflight.check_backend("claude").ok is True
    bad = preflight.check_backend("api")
    assert bad.ok is False and "OPENAI_API_KEY is not set" in bad.detail


def test_echo_backend_is_noop():
    c = preflight.check_backend("echo")
    assert c.ok is True and "test backend" in c.detail


def test_backend_which_cannot_construct_is_reported(monkeypatch):
    def boom(name, config):
        raise ValueError(f"unknown backend {name!r}")

    monkeypatch.setattr("hiagent.backends.model.base.create_backend", boom)
    c = preflight.check_backend("nope")
    assert c.ok is False and "cannot check" in c.detail


def test_agent_check_registered_and_unknown():
    ok = preflight.check_agent("rpent")
    assert ok.ok is True and "registered" in ok.detail
    bad = preflight.check_agent("does-not-exist")
    assert bad.ok is False and "unknown agent" in bad.detail


def test_mcp_check_off_by_default(monkeypatch):
    # No --mcp urls: connect_mcp must never be reached.
    monkeypatch.setattr(preflight, "check_mcp",
                        lambda *a, **k: pytest.fail("MCP must not be probed by default"))
    checks = run_checks(backend="claude")
    assert not any(c.name.startswith("mcp:") for c in checks)


def test_mcp_missing_extra(monkeypatch):
    monkeypatch.setattr(preflight, "_module_installed", lambda m: False)
    c = check_mcp("http://127.0.0.1:9/mcp")
    assert c.ok is False and "hiagent[mcp]" in c.detail
    assert c.status == "blocked"
    assert c.blocked_by == "mcp"
    # blocked_by must surface in the schema-1 item and point at the mcp dependency item's name.
    item = preflight._item(c)
    assert item["blocked_by"] == "mcp"


def test_mcp_connect_failure_is_one_line(monkeypatch):
    monkeypatch.setattr(preflight, "_module_installed", lambda m: True)

    def boom(url, timeout_s=5.0):
        raise OSError("refused")

    monkeypatch.setattr("hiagent.tools.mcp.connect_mcp", boom)
    c = check_mcp("http://127.0.0.1:9/mcp")
    assert c.ok is False and "cannot connect: OSError" in c.detail


def test_mcp_connect_success_closes_client(monkeypatch):
    monkeypatch.setattr(preflight, "_module_installed", lambda m: True)
    closed = []

    class FakeClient:
        def close(self):
            closed.append(True)

    monkeypatch.setattr("hiagent.tools.mcp.connect_mcp",
                        lambda url, timeout_s=5.0: (FakeClient(), ["t1", "t2"]))
    c = check_mcp("http://127.0.0.1:9/mcp")
    assert c.ok is True and "2 tool(s)" in c.detail
    assert closed == [True]


def test_report_ready_only_counts_required():
    # A failing but optional item does not make the report "not ready".
    assert report_ready([Check("dependency:mcp", False, "", required=False, status="missing")])
    # A failing required item does.
    assert not report_ready([Check("backend:claude", False, "", required=True, status="missing")])
    # unknown counts as ready (can't tell, don't block).
    assert report_ready([Check("x", False, "", required=True, status="unknown")])


def test_build_report_is_schema_1():
    checks = [Check("dependency:anthropic", True, "importable", kind="python", status="ok"),
              Check("backend:claude", True, "ready", kind="backend", required=True, status="ok")]
    report = build_report(checks, agent=None)
    assert report["tool"] == "hiagent preflight"
    assert report["schema"] == 1
    assert report["mode"] == "check"
    assert set(report) >= {"tool", "schema", "mode", "ready", "targets"}
    assert len(report["targets"]) == 1
    target = report["targets"][0]
    assert set(target) >= {"target", "kind", "ready", "items"}
    assert target["target"] == "hiagent"
    for item in target["items"]:
        assert set(item) >= {"kind", "name", "required", "status"}
        assert item["status"] in STATUSES


def test_build_report_target_is_named_agent():
    report = build_report([Check("agent:rpent", True, "ok", kind="agent", required=True)],
                          agent="rpent")
    assert report["targets"][0]["target"] == "rpent"


def test_cli_human_report(monkeypatch, capsys):
    monkeypatch.setattr(preflight, "run_checks",
                        lambda **k: [Check("dependency:anthropic", True, "importable",
                                           kind="python", required=False, status="ok"),
                                     Check("backend:claude", False, "ANTHROPIC_API_KEY is not set",
                                           kind="backend", required=True, status="missing")])
    rc = main(["preflight", "--backend", "claude"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "dependency:anthropic" in out
    assert "backend:claude" in out
    assert "not ready" in out


def test_cli_json_is_schema_1(monkeypatch, capsys):
    monkeypatch.setattr(preflight, "run_checks",
                        lambda **k: [Check("backend:claude", True, "ready",
                                           kind="backend", required=True, status="ok")])
    rc = main(["preflight", "--backend", "claude", "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    payload = json.loads(out)
    assert payload["schema"] == 1
    assert payload["ready"] is True
    item = payload["targets"][0]["items"][0]
    assert item == {"kind": "backend", "name": "claude", "required": True,
                    "status": "ok", "detail": "ready"}


def test_cli_survey_ready_even_if_optional_dep_missing(monkeypatch, capsys):
    # No flags: a missing optional dependency is informational, so the survey is still ready (0).
    monkeypatch.setattr(preflight, "run_checks",
                        lambda **k: [Check("dependency:mcp", False, "missing",
                                           kind="python", required=False, status="missing")])
    rc = main(["preflight", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["ready"] is True


def test_cli_required_missing_exits_one(monkeypatch, capsys):
    monkeypatch.setattr(preflight, "run_checks",
                        lambda **k: [Check("backend:claude", False, "no key",
                                           kind="backend", required=True, status="missing")])
    rc = main(["preflight", "--backend", "claude", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert payload["ready"] is False


def test_cli_unknown_backend_exits_two_with_valid_json(capsys):
    rc = main(["preflight", "--backend", "nonexistent", "--json"])
    out = capsys.readouterr().out
    assert rc == 2
    payload = json.loads(out)  # still valid JSON
    assert payload["schema"] == 1


def test_cli_unknown_agent_exits_two(capsys):
    rc = main(["preflight", "--agent", "does-not-exist", "--json"])
    out = capsys.readouterr().out
    assert rc == 2
    payload = json.loads(out)
    assert payload["schema"] == 1


def test_key_value_never_printed(monkeypatch, capsys):
    """A set credential must be reported as present, never echoed — in schema-1 JSON."""
    secret = "sk-SECRET-abcdef-0123456789"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)
    monkeypatch.setattr(preflight, "check_optional_deps",
                        lambda requested_backend=None: [
                            Check("dependency:anthropic", True, "importable",
                                  kind="python", status="ok")])
    rc = main(["preflight", "--backend", "claude", "--json"])
    out = capsys.readouterr().out
    assert rc in (0, 1)
    assert secret not in out
