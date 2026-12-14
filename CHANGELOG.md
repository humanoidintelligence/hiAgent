# Changelog

User-facing changes in each hiAgent release, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Before 0.1.0, any
release may change the API incompatibly; such changes are listed under
"Removed" or "Changed" and marked **breaking**.

## [0.0.2] - 2026-12-14

Documentation release; no API change.

### Changed

- Tagline is now "A Unified Modular Framework for Robot Agents".
- README links the new companion [hiLLM](https://github.com/humanoidintelligence/hiLLM),
  which serves robot LLMs (models that output code or tool calls) as OpenAI-compatible
  endpoints that the `api` backend connects to. OpenETA's ETA0 is now listed as served by
  hiLLM, with a hiAgent recipe planned, instead of under the hiVLA / hiBench lane.
- Docs: on a LIBERO robot that serves `move_to_pose`, discover-first agents drive it in
  absolute `cartesian` rather than `cartesian_delta`, so those runs are not directly
  comparable to delta-only runs.

## [0.0.1] - 2026-12-13

First public release. One `run(...)` call drives any registered agent to the end
on a chosen model backend; tools reach the agent over MCP and hiAgent imports no
robot, simulator or model SDK. Early development: the API is unstable and may
change incompatibly before 0.1.0.

### Added

- `run(task, agent, backend, tools, workspace, limits)`: run any registered
  agent to the end on a chosen model backend, returning a `RunResult` (answer,
  stop reason, usage). A `RunHandle` cancels a run from another thread.
- Agent registry (`hiagent.agents`): fourteen built-in agents, each a
  self-contained folder (a prompt and an `AgentSpec`). Twelve run wired; two
  (`roborsi`, `zetta`) are registered as stubs. `hiagent agents` lists them.
- Model backends (`create_backend`): `claude` (Anthropic Messages API), `api`
  (any OpenAI-compatible endpoint), `codex` (GPT via the Codex CLI app-server),
  and `echo` (a Python function, for tests).
- MCP connector (`hiagent.tools.mcp.connect_mcp`): attach any MCP
  server's tools over streamable HTTP, with `hitool.connect` / `hivla.connect`
  as thin specializations. hiAgent imports no robot, simulator or model SDK.
- CLI: `hiagent agents`, `hiagent run`, `hiagent preflight`, `hiagent serve`
  (serve one episode over HTTP for remote evaluation).
- hiBench integration kept outside the package, in
  [`examples/benchmark/`](examples/benchmark/) (loaded by path), with parallel
  and custom-agent evaluation recipes in [`examples/`](examples/). The glue is
  loaded by file path (`--policy <checkout>/examples/benchmark/hibench_policy.py:HiAgentPolicy`),
  and the core imports no `hibench`.

[0.0.2]: https://github.com/humanoidintelligence/hiAgent/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/humanoidintelligence/hiAgent/releases/tag/v0.0.1
