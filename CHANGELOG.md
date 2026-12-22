# Changelog

User-facing changes in each hiAgent release, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Before 0.1.0, any
release may change the API incompatibly; such changes are listed under
"Removed" or "Changed" and marked **breaking**.

## [0.0.3] - 2026-12-22

### Added

- MCP over stdio: `connect_mcp` also accepts a `StdioServer(command, args, env, cwd)`, started as
  a subprocess and stopped when the client closes. The subprocess inherits the display variables
  (`DISPLAY`, `WAYLAND_DISPLAY`, `XAUTHORITY`, `XDG_RUNTIME_DIR`) so a desktop server reaches the
  same screen.
- `hiagent run --mcp-stdio "CMD ARGS"` starts an MCP server that way (one quoted command line,
  run without a shell).
- `connect_mcp(..., headers=...)` sends extra HTTP headers with every request, for an MCP server
  that requires a login token; `bearer_headers()` builds `Authorization: Bearer <token>` from
  `HIAGENT_MCP_TOKEN`, and `hiagent run --mcp URL` sends it when that variable is set. The token is
  never logged or put in an error message.
- `examples/desktop_cua/`: a desktop computer-use agent that drives DeskDive's MCP server through
  `desktop_observe` and `desktop_act`. The agent refuses a `desktop_act` (as a failed tool result)
  unless the model called `desktop_observe` after its previous action and passes that screenshot's
  `observation_id`. DeskDive itself accepts the frame id from the previous action's result, so a
  model could click several times without looking, and did.

### Changed

- The hiBench policy glue (`examples/benchmark/hibench_policy.py`) gives each episode the id
  `t{task_id}-r{trial}` on both the in-process and remote paths, so a recorder in front of the model
  service (the `api` backend sends it as `X-Episode-Id`) can join model calls to hiBench's
  `episodes.jsonl` rows. It was the same id for every episode before.

### Fixed

- Closing an MCP client now really closes the connection. It used to fail inside (closed from
  a different task than the one that opened it) and swallow the error, so the HTTP client was not
  closed and the server's session was not ended.
- A JSON-RPC error the server answers a tool call with (for example a refused or paused action)
  comes back to the model as a failed tool result instead of ending the run. A lost connection
  (the server process exited, the HTTP session dropped) still ends the run, now as
  `ConnectionError`.
- A server error with code -32000 on a live connection (DeskDive answers an unknown monitor with
  `-32000 "Invalid input: monitor primary"`) is a failed tool result too. The MCP SDK uses the
  same code for a closed connection, so the run used to end with "MCP connection lost".
- The tool-call loop counts a turn that ended without a tool call (answered with a nudge) toward
  `max_policy_calls`. A model that kept replying in text was nudged without limit until the wall
  clock ran out (one desktop run spent 295 requests on 2 tool calls with `max_policy_calls=30`).
- An MCP server that fails to start or answer the handshake raises `ConnectionError` (it raised
  an exception group, or a `CancelledError` that `except Exception` does not catch), so
  `hiagent run` exits with code 2 instead of printing a traceback.
- An HTTP MCP server that answers 401 or 403 is reported as a likely auth failure, saying whether
  a token was sent (the SDK passes on only "Server returned an error response").
- `hiagent run --backend echo` with `--mcp` or `--mcp-stdio` finishes at once instead of failing
  with "the echo backend needs a callable 'responder'".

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

[0.0.3]: https://github.com/humanoidintelligence/hiAgent/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/humanoidintelligence/hiAgent/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/humanoidintelligence/hiAgent/releases/tag/v0.0.1
