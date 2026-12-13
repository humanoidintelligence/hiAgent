# hiAgent 架构

[English](architecture.md) | [简体中文](architecture.zh-CN.md) · [agent](agents.zh-CN.md) · [API 参考](api.zh-CN.md) · [自研 agent](custom-agent.zh-CN.md) · [README](../README.zh-CN.md)

一个 agent = 一个 **model** + 一个 **harness**。hiAgent 的职责是罩在持循环的那个 harness 之外的通用环境——一套 `run()` 合约、一个工作区、经 MCP 够到的工具、一个沙箱——于是其上的一个 agent 就是一个自包含文件夹：一段 prompt 加一份工具选择。本页按一个 run 触达各部分的顺序走一遍。公开的 Python 类型见 [API 参考](api.zh-CN.md)；agent 如何接入见[agent 文档](agents.zh-CN.md)。

![hiAgent 架构图](../assets/architecture.png)

## 唯一入口

调用方把一个任务、一份工具清单、一个工作区和若干预算交给 hiAgent，拿回一个 `RunResult`——答案、停止原因，以及消耗（请求数、token、时延、成本）：

```python
result = run(task, agent=agent, backend="echo", tools=tools, workspace=ws)
```

`run()` 在 `hiagent.run` 里。它校验 backend，交给 agent 的 `run_episode`，把循环跑到结束。传入的 `RunHandle` 可在两次 policy 调用之间从另一个线程取消这个 run。hiAgent 不认识任何机器人、任何模型；任务和工具把外部世界带进来。

## 两层：harness 与 model

一个 agent 拆成两层，各自独立选择。

**harness** 持有循环。它可替换：一个自带循环的外部 CLI harness（Claude Code、Codex、经 ACP 的某个 DeepSeek harness），或你自己写的一个。**model** 是 harness 驱动的聊天模型（Claude、GPT、DeepSeek、测试用的 `echo`）。harness 一轮一轮地驱动 model；二者不并列，换 model 从不触碰 harness。

> **代码当前如何表达这一点。** 在当前实现里，持循环的那层是一个 **backend**，由 hiAgent 一轮一轮驱动 model，而不是把循环交给一个外部进程：
>
> | backend | 调用什么 |
> |---|---|
> | `claude` | Anthropic Messages API |
> | `codex` | Codex app-server（shell、web、MCP 全关） |
> | `echo` | 测试用的脚本化替身——无模型、无网络 |
> | `api` | 任意 OpenAI 兼容端点（OpenAI、DashScope / 百炼 Qwen、本地 vLLM / sglang） |
>
> 这些归在 `OWN_LOOP_BACKENDS = ("api", "claude", "codex", "echo")` 下。图中的"harness 层"是更一般的设计：一个自带循环的外部 harness，或一个自研的，都在同一层接入。外部 harness 车道（RPent 早先的子进程封装版）保留在 `rpent-subprocess-baseline` 分支，作保真对照。

## 通用 harness 环境

无论哪个 harness 持有循环，hiAgent 都用一套共享环境罩住它：

- `run()` 合约（一个任务进去，一个 `RunResult` 出来）；
- 一个[工作区](#工作区会留存的状态)——`TASK.md`、`AGENTS.md`、`skills/`、`memory/`、`runs/`；
- [host 工具](#host-工具)——`finish`、`ask_operator`、`spawn_agent`，以及给跑代码的 agent 的 `python` / `shell`；
- [经 MCP 够到的工具](#工具走-mcp机器人本体留在-hirobot)；
- 给跑代码的 agent 的[沙箱](#沙箱分级且如实上报)。

正因为这套环境是共享的，其上的一个 agent 就是一个**自包含文件夹**——一段 prompt、一份工具选择，需要时再带自己的循环。见[agent 文档](agents.zh-CN.md)。

## agent：模型如何够到工具

一个 agent 是共享环境上一个自包含文件夹——一段 prompt、一个 `AgentSpec`，需要时再带自己的循环。按模型如何够到工具可以把 agent 大致分类，但代码不存任何类别——registry 不记类别，`run()` 按能力分发（看 agent 是否暴露 `run_episode`），而不是按某个标签：

| 模型如何行动 |
|---|
| `tool_calls`——每步一次工具调用（含 VLA 审一个动作块） |
| `code_writes`——每步一段 Python cell，在受限内核里跑 |
| `shell_runs`——一个 shell 加一个持久工作区 |

每个内置 agent（`tool_calls`、`rpent`、`code_writes`、`shell_runs`）都暴露 `run_episode(...)`、跑一个工具循环。新增一个 agent 是加一个文件夹，而不是改核心。registry 与如何写新 agent 见[agent 文档](agents.zh-CN.md)。

## 工具走 MCP：机器人本体留在 hiRobot

hiAgent 不 import 任何机器人、任何模型。模型借以行动的一切都是经 [MCP](https://modelcontextprotocol.io) 够到的工具，由 hi 系列底层框架提供。调用方列出这些 server；每个 backend 拿到同一份清单，于是只有一份账单。

- **hiRobot** 提供本体：`describe_robot`、`get_observation`、`send_actions` 等，按类别分组（观测、执行、技能、episode）。它的 `SafetyGate` 检查每条指令。**物理运动只经 hiRobot**——即便是 import 了 hiRobot 自己客户端、够到同一 server 的跑代码的 agent，也仍要穿过这道闸。
- **hiTool** 提供感知与抓取（SAM3 的 `segment`、AnyGrasp 的 `detect_grasps`、深度、几何）：只读，每模型一个进程，从不移动机器人。
- **hiVLA** 与 hiTool 同理：`predict_actions` 返回一个不移动机器人的动作块，外加 `describe_model` 和 `reset_session`。由 agent 自己闭环——从 hiRobot 读一个观测，再把动作块经 hiRobot 的 `send_actions` 送回，受同一道 `SafetyGate` 约束。

`hiagent.tools.mcp.connect_mcp(url, allow=...)` 对任意 MCP server 开一个 streamable-HTTP 客户端，把它的工具包成 host 工具；`hiagent.tools.hitool` 构建在其上。模型无法拷贝图像字节，于是它以 `camera:<name>` 或 `image:<index>` 指代当前观测的某张图，工具在调用前把它解析成 data URI。

## host 工具

在 MCP 工具之外，harness 另加少量自己的工具，来自 `hiagent.hosttools`：

- `finish`——声明结果和一段简短摘要，结束 episode。
- `ask_operator`——在任务允许时向人提问。
- `spawn_agent`——启动一个子智能体（一次嵌套的 `run`）。
- `python`（给 `code_writes`）与 `shell` / `read_file` / `write_file` / `edit_file`（给 `shell_runs`）——跑代码的 agent 行动的方式，全部限定在工作区内。

## 工作区：会留存的状态

每个 run 都带一个**工作区**：一个布局固定的目录。

```
workspace/
  TASK.md            任务与成功标准（调用方写）
  AGENTS.md          agent 的指令（prompt 的文件形式）
  skills/            可复用代码与技能文档      <- 跨 episode 保留
  memory/            事实与尝试记录            <- 跨 episode 保留
  runs/<episode>/    本 episode 的日志、图片、result.json
```

`skills/` 与 `memory/` 跨 episode 保留（一次 *campaign*），于是 agent 能自我改进（RSI）；`runs/` 则每 episode 一份。只调工具的 agent 可用一次性工作区（`Workspace.temporary()`）；跑代码的 agent 用持久工作区（`Workspace.create(root)`）。工作区是 hiAgent 守住的唯一一份状态，backend 在它周围来去。

## 沙箱：分级，且如实上报

只调工具的 agent 不跑代码、不需要沙箱。跑代码的 agent 尝试上真内核沙箱（Landlock + seccomp）；在宿主给不了时，降级为带资源限制、文件系统仅限工作区的受限子进程。run 上报*实际生效*的那一层（记在 `RunResult.summary` 里），而不是假定隔离成立。沙箱不暴露任何设备或驱动套接字、除列出的工具外无出路。

## 离线验证

一个脚本化的 `echo` backend 加假 MCP server 把整条循环跑起来——每个 agent、工作区、沙箱自报——无需模型、无需机器人、无需网络。`pytest` 把这些全部跑一遍，于是 harness 可在 CI 里测。
