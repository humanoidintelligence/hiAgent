# hiAgent API 参考

[English](api.md) | [简体中文](api.zh-CN.md) · [架构](architecture.zh-CN.md) · [agent](agents.zh-CN.md) · [自研 agent](custom-agent.zh-CN.md) · [README](../README.zh-CN.md)

调用方用来运行一个任务的公开 Python 接口。hiAgent 不认识任何机器人、任何模型；由调用方填好任务的观测/动作契约，并执行它拿回的决策。这里没有任何东西 import 机器人、仿真器或模型 SDK。

> 状态：早期开发。这些签名可能变化。

## 目录

- [`run`](#run) — 把一个任务跑到结束
- [`RunResult`](#runresult) — 一个 run 的产物
- [`Limits`](#limits) — 一个 run 的预算
- [`RunHandle`](#runhandle) — 从另一个线程取消
- [`backend_kind`](#backend_kind) — 校验 backend 名
- [`CodeTask`、`Bridge`](#codetask-与-bridge) — 任务与通往其世界的接缝
- [数据类型](#数据类型) — `EpisodeContext`、`Observation`、`ActionSpec`、`Decision`、`Feedback`、`Usage`、`AgentError`
- [`Workspace`](#workspace) — 每 run 的目录
- [agent 与工具](#agent-与工具) — registry 与 MCP 连接器

## `run`

```python
from hiagent.run import run, Limits

def run(task, *, agent, backend="echo", tools=(),
        workspace=None, limits=None, handle=None) -> RunResult
```

在一个 own-loop backend 上把一个任务跑到结束，返回一个 [`RunResult`](#runresult)。

| 参数 | 含义 |
|---|---|
| `task` | 一个 [`CodeTask`](#codetask-与-bridge)：一个 `context` 和一个 `bridge`（当机器人完全经 MCP 够到时可为 `None`）。 |
| `agent` | 一个 agent 对象，例如来自 `hiagent.agents.build_agent(...)`。每个 agent 都暴露 `run_episode(...)`。 |
| `backend` | backend 名；须在 `OWN_LOOP_BACKENDS = ("api", "claude", "codex", "echo")` 之内。它选定 model/harness。 |
| `tools` | 透传给 agent 的 `run_episode` 的 host 工具（它要驱动的 MCP 工具）。 |
| `workspace` | 可选的 [`Workspace`](#workspace)，用于日志与留存。 |
| `limits` | 一个 [`Limits`](#limits)；agent 可能更早停。 |
| `handle` | 一个 [`RunHandle`](#runhandle)，允许从另一个线程取消。 |

每个 agent 都自持一个工具调用循环、暴露 `run_episode(context, bridge=None, ...)`；`run()` 校验 backend 并分发到它。没有 `run_episode` 的 agent 会抛 `TypeError`。

## `RunResult`

```python
@dataclass
class RunResult:
    answer: str                  # agent 最终的公开摘要（它的 finish 声明）
    stop_reason: str             # "finished" | "budget_exhausted" | "cancelled" | 某错误码
    usage: Usage                 # 花掉的 token 与请求数
    latency_s: float             # 墙钟秒数
    cost_usd: float | None = None   # 当 backend 上报时
    steps: int = 0               # 做过的 policy 调用次数
    events: list[dict] = ...     # 来自 agent 的结构化日志条目
    summary: dict = ...          # agent 的 end_episode 摘要（若有）
```

## `Limits`

```python
@dataclass
class Limits:
    max_policy_calls: int | None = None   # act / 工具调用轮次的上限
    wall_clock_s: float | None = None      # 墙钟预算
```

`None` 表示 hiAgent 不设限（调用方或任务仍可能设限）。

## `RunHandle`

```python
from hiagent.run import new_handle

handle = new_handle()
# 在另一个线程里：
handle.cancel()
```

`cancel()` 从任意线程调用都安全：它置上循环在两次 policy 调用之间检查的标志，并关闭 agent 的会话，使正在进行的 `act` 迅速抛出。把 handle 传给 `run(..., handle=handle)`。

## `backend_kind`

```python
def backend_kind(backend: str) -> str   # "own_loop"，否则抛 ValueError
```

已知 backend 返回 `"own_loop"`，未知的抛异常。既然 agent 都是原生的，每个 backend 都是 own-loop；这个函数保留，让调用方对"循环活在哪里"保持一套说法。

## `CodeTask` 与 `Bridge`

`run` 驱动的工作单元，以及通往任务世界的接缝：

```python
@dataclass
class CodeTask:
    context: EpisodeContext
    bridge: Bridge | None
    episode_id: str = "run"

class Bridge:
    def observe(self) -> Observation: ...
    def call(self, name, args=(), kwargs=None) -> Any: ...  # 运行一个具名的机器人/工具函数
    def done(self) -> bool: ...
```

跑代码的 agent（`code_writes`、`shell_runs`）从它写的 cell 或 shell 里*调用*机器人与工具函数，hiAgent 把这些经 `Bridge.call` 转发。对 `tool_calls`/`rpent` 引擎而言，机器人改为经 MCP `tools` 够到，bridge 只提供任务文本（`observe`）和 episode 结束检查（`done`）；当机器人完全经 MCP 够到时，bridge 可以省略（`None`）。

## 数据类型

来自 `hiagent.types`：

- **`EpisodeContext`**——一个 episode 的固定事实：`action_spec`、`state_names`、`cameras`、`control_limit`、`max_policy_calls`、`replan_interval`。
- **`ActionSpec`**——一个原生动作向量的含义：`size`、`low`、`high`、`names`、`description`。`check(vector)` 返回某向量为何非法，合法则返 `None`。
- **`Observation`**——一个公开观测：`instruction`、`images`（相机名 → PNG/JPEG 字节）、`state`、`step`。
- **`Decision`**——`act` 的返回：`actions`（原生向量）或一个 `stop_reason`，一段简短的 `reason`、`usage`，以及决策前做的任何 `tool_calls`。设了停止原因时 `.stop` 为真。
- **`Feedback`**——调用方执行决策后上报的内容：`executed_steps`（一个前缀）和可选的 `note`。
- **`Usage`**——`requests`、`input_tokens`、`output_tokens`、`cache_read_input_tokens`、`cache_creation_input_tokens`、`complete`。`None` 表示 backend 未上报该值。`.add(other)` 做累加。
- **`AgentError`**——智能体无法产出决策。`category` 为 `"infrastructure"`（传输、凭证、重试耗尽）或 `"policy"`（模型拒绝或持续违反契约）；`code` 是一个简短的机器码。

## `Workspace`

来自 `hiagent.workspace`。每个 run 一个目录，是 hiAgent 守住的唯一一份状态。

```python
from hiagent.workspace import Workspace

ws = Workspace.create("/path/to/ws", task="...", agents="...")  # 持久
ws = Workspace.temporary()                                        # 一次性
```

布局：`TASK.md`、`AGENTS.md`、`skills/`、`memory/`、`runs/<episode>/`。`skills/` 与 `memory/` 跨 episode 保留（一次 campaign）；`runs/` 每 episode 一份。常用成员：`write_task` / `read_task`、`write_agents` / `read_agents`、`skills_dir`、`memory_dir`、`run_dir(episode)`、`list_runs()`、`write_result(episode, result)`、`has_campaign_state()`、`cleanup()`。`Workspace` 是上下文管理器；退出时会清理一次性工作区。

## agent 与工具

- **agent registry**——`hiagent.agents`：`list_agents()`、`get_agent(name)`、`build_agent(name, ...)`，以及 `AgentSpec` 数据类。`AgentSpec.tools` 列出调用方必须提供的 MCP 工具名，`AgentSpec.tools_via`（`"tools"` 或 `"bridge"`）说明它们怎么交给 agent；`missing_tools(name, available)` 列出缺的，`check_tools(name, available)` 缺了就抛 `ValueError`。`hiagent.bench.run_on_robot` 在模型开跑前做这个检查。见[agent 文档](agents.zh-CN.md#registry)。
- **MCP 连接器**——`hiagent.tools.mcp.connect_mcp(url, allow=None, timeout_s=300.0)` 对任意 MCP server 开一个 streamable-HTTP 客户端，返回 `(client, tools)`；`allow` 限制暴露哪些工具名。`hiagent.tools.hitool.connect(...)` 为 hiTool 在其上构建，`hiagent.tools.hivla.connect(...)` 为 hiVLA（它的 `predict_actions` 返回一个 action chunk，供 `gpt_as_policy` agent 审核）。需要 `pip install 'hiagent[mcp]'`。
- **host 工具**——`hiagent.hosttools`：`finish`、`ask_operator`、`spawn_agent`，以及给跑代码的 agent 的 `python` / `shell` / 文件工具。
- **默认 prompt**——每个 agent 把默认 prompt 与代码放在一块，作 `agents/<name>/prompt_<name>.txt`，调用方不传 prompt 时加载它（见各 `agent_<name>.py` 里的 `_default_prompt()`）。
