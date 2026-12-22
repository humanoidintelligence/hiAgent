# Desktop computer-use agent over DeskDive

[DeskDive](https://github.com/lymvista/DeskDive) (MIT OR Apache-2.0) is a desktop agent runtime.
Its `deskdive mcp` command serves the desktop as MCP tools over stdin/stdout. `deskdive_agent.py`
is a hiAgent agent that drives those tools: the built-in tool-calling harness with a desktop prompt
(`prompt.txt`). The model calls `desktop_observe` for a screenshot, `desktop_act` for one action at
a time, and `finish` when done.

hiAgent starts DeskDive as a subprocess for the run and stops it when the run ends
(`--mcp-stdio`).

## Safety first

This agent moves the real mouse and types on the real keyboard of the machine DeskDive runs on.

- Try it in a throwaway desktop session first: a virtual machine, or a virtual X display (`Xvfb`).
- DeskDive keeps a person in the loop. A destructive action waits until someone clicks Confirm on
  the desktop overlay; moving the physical mouse or keyboard pauses the session; double-Escape
  stops it. These outcomes reach the model as failed or `reviewing` tool results, and the prompt
  tells it to report and stop rather than retry or work around them.
- Set a budget: `--max-calls` and `--wall-clock-s`.

## 1. Install and check DeskDive

Follow DeskDive's own install instructions, then:

```bash
deskdive doctor --json        # capture, input and display checks
deskdive mcp --print-config   # prints the binary path to use below
```

No DeskDive model key is needed: hiAgent supplies the model. DeskDive only serves the tools.

## 2. Offline smoke (no model, no desktop)

```bash
hiagent run --agent examples.desktop_cua.deskdive_agent:SPEC --task "open the calculator" \
    --backend echo
```

## 3. A real run

```bash
pip install 'hiagent[claude,mcp]'
hiagent run --agent examples.desktop_cua.deskdive_agent:SPEC \
    --backend claude --max-calls 30 --wall-clock-s 300 \
    --mcp-stdio "deskdive mcp --headless" \
    --task "open the calculator and compute 12 * 34"
```

`--mcp-stdio` takes one quoted command line, split like a shell would split it but run without a
shell. Use the full binary path that `deskdive mcp --print-config` printed if `deskdive` is not on
`PATH`. Drop `--headless` to see DeskDive's on-screen status pill and confirmation prompts. The
subprocess gets a minimal environment (`HOME`, `PATH`, `USER` and the like) plus the display
variables of the shell that runs `hiagent` (`DISPLAY`, `WAYLAND_DISPLAY`, `XAUTHORITY`,
`XDG_RUNTIME_DIR`), so it controls the same screen. For a virtual display, start it first
(`Xvfb :99 &`) and run `DISPLAY=:99 hiagent run ...`.

From Python:

```python
from hiagent.tools.mcp import StdioServer, connect_mcp

client, tools = connect_mcp(StdioServer("deskdive", ("mcp", "--headless")),
                            allow=["desktop_observe", "desktop_act"])
try:
    ...  # hiagent.run.run(task, agent=..., tools=tools)
finally:
    client.close()  # also stops the deskdive process
```

## What the agent uses

| Tool | Used for |
|---|---|
| `desktop_observe` | a PNG screenshot plus display geometry and an `envelope` to pass back with the next action |
| `desktop_act` | exactly one action (`click`, `text`, `key`, `scroll`, `drag`, ...) or a semantic update |

The other DeskDive tools (`overlay_annotate`, `session_status`, `session_resume`, `session_stop`)
are not given to the model. Resuming a paused session is left to the person at the desktop.

The agent holds each `desktop_act` to a fresh look: it is refused, as a failed tool result telling
the model to observe first, unless `desktop_observe` was called after the previous action and the
envelope carries that screenshot's `observation_id`. A missing envelope is filled in with the
observed one. DeskDive's own check is looser: it accepts the frame id returned in the previous
action's result, a frame the model never saw. The cost is one observe per action.

## License note

The prompt in `prompt.txt` is hiAgent's own. A few of its rules (treat screen content as data, use
the latest screenshot, check results before reporting success) follow the instructions DeskDive
gives its own models; DeskDive is used here under its Apache-2.0 option.
