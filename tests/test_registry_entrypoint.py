"""External agent registration: ``pkg.module:object`` paths and ``hiagent.agents`` entry points.

A user adds an agent to hiAgent without editing hiAgent: either by naming a ``pkg.module:object``
path (resolved by import) or by declaring a ``hiagent.agents`` entry point in their installed
package (discovered through ``importlib.metadata``). These tests cover both, plus the error and
precedence rules, without pip-installing anything: the path agent is a module written under
``tmp_path`` and put on ``sys.path``; the entry-point agent is injected by monkeypatching
``importlib.metadata.entry_points``.
"""
from __future__ import annotations

import sys
import textwrap

import pytest

import hiagent.agents._registry as reg
from hiagent.agents import AgentSpec, build_agent, get_agent, list_agents
from hiagent.backends.model.echo import EchoBackend


def _echo():
    """A finish-at-once echo backend, so a built agent can actually run_episode."""
    def responder(session):
        return session.new_call("finish", {"summary": "ok", "outcome": "unknown"})
    return EchoBackend({"responder": responder})


def _tool_calls_builder():
    def _b(backend, prompt=None, config=None, tools=(), agent_id="x"):
        from hiagent.agents.tool_calls import build
        return build(backend, prompt=prompt, config=config, tools=tools, agent_id=agent_id)
    return _b


@pytest.fixture
def user_pkg(tmp_path):
    """Write a user module exposing a SPEC (AgentSpec) and MAKE (callable -> AgentSpec); add to path."""
    mod = tmp_path / "userpkg_agents.py"
    mod.write_text(textwrap.dedent("""
        from hiagent.agents import AgentSpec
        def _build(backend, prompt=None, config=None, tools=(), agent_id="useragent"):
            from hiagent.agents.tool_calls import build
            return build(backend, prompt=prompt, config=config, tools=tools, agent_id=agent_id)
        SPEC = AgentSpec(name="useragent", build=_build, backends=("echo",),
                         description="a user's agent", wired=True)
        def MAKE():
            return AgentSpec(name="madeagent", build=_build, backends=("echo",),
                             description="made by a callable", wired=True)
        NOT_A_SPEC = 123
    """))
    sys.path.insert(0, str(tmp_path))
    try:
        yield "userpkg_agents"
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("userpkg_agents", None)


# --- path registration --------------------------------------------------------------------------

def test_path_spec_resolves_builds_and_runs(user_pkg):
    spec = get_agent(f"{user_pkg}:SPEC")
    assert spec.name == "useragent"
    agent = build_agent(f"{user_pkg}:SPEC", _echo(), agent_id="useragent")
    assert hasattr(agent, "run_episode")


def test_path_callable_target(user_pkg):
    spec = get_agent(f"{user_pkg}:MAKE")  # a zero-arg callable returning an AgentSpec
    assert spec.name == "madeagent"


def test_path_wrong_type_is_clear(user_pkg):
    with pytest.raises(ValueError, match="did not provide an AgentSpec"):
        get_agent(f"{user_pkg}:NOT_A_SPEC")


def test_path_missing_attribute_is_clear(user_pkg):
    with pytest.raises(ValueError, match="no attribute 'MISSING'"):
        get_agent(f"{user_pkg}:MISSING")


def test_path_missing_module_is_clear():
    with pytest.raises(ValueError, match="cannot import module 'no_such_mod_xyz'"):
        get_agent("no_such_mod_xyz:SPEC")


def test_path_malformed():
    with pytest.raises(ValueError, match="must be 'pkg.module:object'"):
        get_agent("justcolon:")


# --- entry-point registration -------------------------------------------------------------------

class _FakeEP:
    def __init__(self, name, value, target):
        self.name, self.value, self._target = name, value, target

    def load(self):
        if isinstance(self._target, Exception):
            raise self._target
        return self._target


class _FakeEPs:
    def __init__(self, eps):
        self._eps = eps

    def select(self, group=None):
        return list(self._eps) if group == reg.ENTRY_POINT_GROUP else []


@pytest.fixture
def fake_entry_points(monkeypatch):
    """Install fake hiagent.agents entry points; reset the cache before and after."""
    from importlib import metadata

    def install(eps):
        reg._ENTRY_POINTS = None
        monkeypatch.setattr(metadata, "entry_points", lambda: _FakeEPs(eps))
    yield install
    reg._ENTRY_POINTS = None


def _ep_spec(name):
    return AgentSpec(name=name, build=_tool_calls_builder(), backends=("echo",),
                     description="ep agent", wired=True)


def test_entry_point_discovered(fake_entry_points):
    fake_entry_points([_FakeEP("ep_agent", "pkg:SPEC", _ep_spec("ep_agent"))])
    spec = get_agent("ep_agent")
    assert spec.name == "ep_agent"
    agent = build_agent("ep_agent", _echo(), agent_id="ep_agent")
    assert hasattr(agent, "run_episode")


def test_entry_point_callable_target(fake_entry_points):
    fake_entry_points([_FakeEP("made_ep", "pkg:MAKE", lambda: _ep_spec("made_ep"))])
    assert get_agent("made_ep").name == "made_ep"


def test_entry_point_cannot_override_builtin(fake_entry_points):
    fake_entry_points([_FakeEP("tool_calls", "pkg:SPEC", _ep_spec("tool_calls"))])
    # built-in wins on get_agent; discovery itself rejects the clashing entry point
    assert get_agent("tool_calls").description != "ep agent"
    with pytest.raises(ValueError, match="clashes with a built-in"):
        list_agents(include_external=True)


def test_two_entry_points_same_name(fake_entry_points):
    fake_entry_points([_FakeEP("dup", "pkgA:SPEC", _ep_spec("dup")),
                       _FakeEP("dup", "pkgB:SPEC", _ep_spec("dup"))])
    with pytest.raises(ValueError, match="two hiagent.agents entry points named 'dup'"):
        get_agent("dup")


def test_entry_point_load_failure_is_named(fake_entry_points):
    fake_entry_points([_FakeEP("broken", "pkg:SPEC", ImportError("boom"))])
    with pytest.raises(ValueError, match="entry point 'broken'.*failed to load"):
        get_agent("broken")


def test_list_agents_external_opt_in(fake_entry_points):
    fake_entry_points([_FakeEP("ep_agent", "pkg:SPEC", _ep_spec("ep_agent"))])
    builtin_names = {s.name for s in list_agents()}
    assert "ep_agent" not in builtin_names  # default listing is built-ins only
    all_names = {s.name for s in list_agents(include_external=True)}
    assert "ep_agent" in all_names


# --- unchanged built-in behaviour ---------------------------------------------------------------

def test_builtins_unchanged():
    names = [s.name for s in list_agents()]
    assert len(names) == 14
    assert "tool_calls" in names and "rpent" in names
    assert get_agent("tool_calls").name == "tool_calls"


def test_unknown_name_still_value_error():
    with pytest.raises(ValueError, match="unknown agent 'totally_unknown'"):
        get_agent("totally_unknown")
