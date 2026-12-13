# Contributing to hiAgent

hiAgent is one framework for many robot agents. Most contributions add an agent
(a prompt and an `AgentSpec` in its own folder) or a model backend. This page
says how to set up, test, and what a change needs so it can be reviewed quickly.

## Set up

```bash
git clone https://github.com/humanoidintelligence/hiAgent.git && cd hiAgent
pip install -e '.[dev]'          # the core harness plus pytest and ruff
python -m pytest                 # run from the repo root; no model, robot or network
ruff check .                     # what CI enforces (rules in pyproject.toml)
```

`[dev]` pulls in `hirobot[mcp]`, which is not on PyPI; install it from the
[hiRobot](https://github.com/humanoidintelligence/hiRobot) repo first (see its
docs). The core package itself has no third-party dependencies.

The suite is offline: the model, MCP servers and robot are faked or scripted
(the `echo` backend), so it runs on any machine with no GPU, API key or robot.
CI (`.github/workflows/ci.yml`) runs the same two commands on Python 3.9-3.13,
builds the wheel and imports it, and loads each example. A test that needs an
extra skips without it (`pytest.importorskip`); a new one should too.

## Adding an agent

An agent is a self-contained folder under `src/hiagent/agents/<name>/`: an
`agent_<name>.py` (its `AgentSpec`, registered in `agents/__init__.py`) and a
`prompt_<name>.txt` loaded when the caller passes no prompt. Keep it single-file
in spirit — an agent does not import another agent. Register it as `wired=True`
only when it runs end to end on the offline suite; otherwise register it as a
stub and note what it waits on. Add a per-agent test next to the others in
`tests/` (echo backend, stub host tools) and a row in `docs/agents.md` and its
`zh-CN` pair. Declare in `AgentSpec.tools` only the tools the agent truly
requires; tools discovered over MCP at runtime are not declared there.

## Layout and tools

The repository layout follows §8 of the team conventions. In short: code and
tests under `src/hiagent/` and `tests/`; user-facing, copy-and-run scripts under
`examples/` (one row each in `examples/README.md`); hiBench integration glue
kept outside the package in `examples/benchmark/`, loaded by path, so the core
imports no `hibench` (`tests/test_core_no_hibench.py` guards this). The core knows no robot
and no model: everything it acts through is reached over MCP via
`hiagent.tools.mcp.connect_mcp`, never imported.

## Pull requests

- One topic per pull request. Keep refactors separate from behavior changes.
- CI passes: `python -m pytest -q` and `ruff check .` (line length 100, target
  py39). Add no new `ruff` findings in the files you touch.
- Update the docs your change makes wrong: the README, `docs/agents.md`,
  `docs/api.md`, and their `zh-CN` pairs.
- Commit messages: a short summary line, then what changed and why.
- Keep local paths, machine or environment names and credentials out of the
  tracked files (`src/`, `tests/`, `docs/`, `examples/`, `assets/`, and the root
  files): they are published as-is.

## Reporting problems

Open a GitHub issue with what you ran (the `run` call or CLI command, the agent
and backend), the hiAgent commit, and the full error.

## License

hiAgent is licensed under [Apache-2.0](LICENSE). By contributing you agree that
your contribution is licensed under the same terms.
