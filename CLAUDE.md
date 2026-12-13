# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

hiAgent is an agent workflow framework: on top of the lower-level frameworks
(hiRobot, hiWBC, hiVLA, hiTool), it lets you define an agent's workflow the way
PyTorch defines a neural network. One `run(task, agent, backend, tools,
workspace, limits)` call runs any registered agent to the end and returns a
`RunResult`. An agent is a self-contained folder (a prompt and an `AgentSpec`);
model backends (`claude`, `api`, `codex`, `echo`) are chosen independently, and
tools reach the agent over MCP — hiAgent imports no robot, simulator or model
SDK. Training is planned in a separate project on top of hiAgent; hiAgent itself
carries no training dependencies.

The package `src/hiagent` is a working framework: `run.py`, the agent registry
(`agents/`, fourteen built-in agents), model backends (`backends/`), the MCP
connector (`tools/mcp.py`), a sandbox for code-running agents, and the `hiagent`
CLI. See [docs/architecture.md](docs/architecture.md) for the full picture.

## Commands

```bash
pip install -e '.[dev]'                  # + pytest, ruff
pytest                                   # full suite
ruff check .                             # lint (line-length 100, target py39)
```

## Conventions

Layout, license (Apache-2.0), ruff line-length 100, and the `src/hiagent` package layout
mirror the sibling hiRobot / hiVLA repos; match them. Keep heavy dependencies
optional and lazy-imported.
