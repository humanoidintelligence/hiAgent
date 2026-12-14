# agent

[English](agents.md) | [简体中文](agents.zh-CN.md) · [架构](architecture.zh-CN.md) · [API 参考](api.zh-CN.md) · [自研 agent](custom-agent.zh-CN.md) · [README](../README.zh-CN.md)

一个 *agent* 就是模型如何够到工具。一个 agent 是[通用 harness 环境](architecture.zh-CN.md#通用-harness-环境)上的一个**自包含文件夹**——一段 prompt、一份工具选择，需要时再带自己的循环。它跑在持循环的那个 harness 上，经 MCP 够到机器人。

```bash
hiagent agents            # 列出每个已注册 agent，带 backend、wired/stub 与所需工具
hiagent preflight         # 检查本机能否跑起来（依赖、backend 凭据）；只检查不改动
```

## 支持的 agent

agent 按模型如何够到工具大致分成下面三类。这种分组（有时记作 A/B/C）只是给读者的示意，不是代码强制的分类：registry 不存任何类别，`run()` 按能力分发（看一个 agent 是否暴露 `run_episode`），新增一个 agent 也不需要归到某一类。

| 模型如何行动 | 内置 | 循环 |
|---|---|---|
| 每步一次工具调用 | `tool_calls`、`rpent`、`gpt_as_policy`、`uni_robot_agent`、`openeta`\*、`roborsi`\*、`zetta`\* | 一个工具循环 |
| 每步一段 Python cell | `code_writes`、`cap_x`、`pyrua_lean`、`hexashell`、`fast_rua` | 共用的 turn pump |
| 一个 shell + 持久工作区 | `shell_runs`、`roboharness` | 共用的 turn pump |

每行第一个之后的都是**移植配方**——把一个外部 robot-use 项目的 prompt 和控制模式搬到 hiAgent 自己的引擎上，每个都是照 `rpent` 的自包含副本，不是依赖、也不是子进程。`uni_robot_agent`（uni-robot-agent 的 Clean 基线）、`pyrua_lean`、`hexashell`、`fast_rua`（PyRUA-Lean → HexaShell → Fast-RUA 这条写代码一脉，共用 hiAgent 的 cell 引擎）和 `roboharness`（RoboHarness 的工作区配方）都离线端到端能跑。标 \* 的三个登记为 **stub**（`wired=False`）：引擎和 prompt 离线能跑，但忠实复现还卡在 hi 栈缺口上——`openeta`（stage-2）和 `roborsi` 要工具名对齐加重型感知 server，`zetta` 要一个执行中 critic 的中断 hook（它 RPent 一脉的基础配方已就位，定义它的进化层还没有）。`hiagent agents` 会打印每个 agent 的 wired/stub 状态。

有两类项目这里**刻意不**做成 agent。PyRUA-REAL 是两个角色（Researcher + Engineer）互发消息的多 agent RSI 循环，要等 hiAgent 有了多 agent 方法。直接吐动作的策略/VLA 模型——pear（JSON 增量动作）、Show-Harness（离散动作 token）——不是"模型够到工具"，归 hiVLA / hiBench 车道（放在 `predict_actions` 后面、当 solver 评测），和任何已发布策略权重的处理一致。OpenETA 的 ETA0 `main`（开源权重 27B）每轮在回复里写一个动作、不是数值动作块，端点由 [hiLLM](https://github.com/humanoidintelligence/hiLLM) 提供，对应的 hiAgent 配方在计划中。

- **每步一次工具调用——`tool_calls`。** 模型靠一次调一个 **MCP 工具**（`describe_robot`、`get_observation`、`send_actions`、感知）来驱动机器人，没有动作向量契约。一旦本体与感知都是 MCP server，这就是 hi 栈上一个智能体的原生形态。内置两个 agent：
  - `tool_calls`（`agents/tool_calls/`）：`ToolCallsAgent` 配一段通用、与具体配方无关的默认 prompt（调手上的工具直到 `finish`）。
  - `rpent`（`agents/rpent/`）：同一引擎配 RPent 的 discover-first prompt，自带一份独立副本。
  - `gpt_as_policy`（`agents/gpt_as_policy/`）：VLA 提案闭环。模型先观测，向 hiVLA 的 `predict_actions` 要一个 action chunk，审核它，再经 hiRobot 的 `send_actions` 执行或重新要——模型就是那个为 VLA 产出把关的 policy。自带一份引擎副本；经 `hiagent.tools.hivla` 配一个 hiVLA server。

  因为是 discover-first，它们用 `describe_robot` 报出来的任意动作模式。在 serve 了 `move_to_pose` 的 LIBERO 机体上，它们会用绝对 `cartesian`（而非原生 `cartesian_delta`），这会改变步数预算和可比性；见 [custom-agent.md](custom-agent.zh-CN.md) 的「LIBERO 上的动作模式」。
- **每步一段 Python cell——`code_writes`。** 模型每步写一段 Python cell；cell 在受限内核里跑（`agents/code_writes/`、`sandbox/`），其 `robot` 代理把调用经任务的 `Bridge` 转发。内置两个 agent：
  - `code_writes`（`agents/code_writes/`）：一段通用的写 cell 默认 prompt。
  - `cap_x`（`agents/cap_x/`）：同一引擎配 Code-as-Policies prompt——每步写一段 Python cell，组合机器人与感知原语，运行时发现本体，而不硬编码相机名或动作布局。自带一份引擎副本。（只接 base CaP recipe；CaP-Agent0 的视觉 diff / 技能蒸馏 / ensemble 暂不接。）
- **一个 shell + 工作区——`shell_runs`。** 模型在持久工作区里用 `shell` / `read_file` / `write_file` / `edit_file` 干活，跨 run 累积 `skills/` 与 `memory/`（`agents/shell_runs/`）。

## 一个 agent 一个文件夹

每个 agent 是 `hiagent/agents/` 下一个自包含文件夹：实现 `agent_<name>.py` 和它的默认 prompt `prompt_<name>.txt` 放在一块，于是一个 agent 的两半在同一处读到。

```
agents/
├── _registry.py          # AgentSpec / register / get_agent / list_agents / build_agent
├── _loop.py              # 共用的 turn pump（code-driven agents）
├── tool_calls/
│   ├── agent_tool_calls.py
│   └── prompt_tool_calls.txt
├── rpent/
│   ├── agent_rpent.py    # 自带一份引擎副本；不 import tool_calls
│   └── prompt_rpent.txt
├── code_writes/
│   ├── agent_code_writes.py
│   └── prompt_code_writes.txt
├── cap_x/
│   ├── agent_cap_x.py    # 自带一份 cell 引擎副本；不 import code_writes
│   └── prompt_cap_x.txt
├── gpt_as_policy/
│   ├── agent_gpt_as_policy.py  # 自带一份工具调用引擎副本；不 import rpent
│   └── prompt_gpt_as_policy.txt
└── shell_runs/
    ├── agent_shell_runs.py
    └── prompt_shell_runs.txt
```

每个 `agent_<name>.py` 用 `resources.files(__package__).joinpath("prompt_<name>.txt").read_text()` 加载默认 prompt，于是没传 prompt 的调用方拿到的就是与代码放在一块、随包打包的那段。

## registry

agent 注册在 `hiagent.agents` 里。每个是一个 `AgentSpec`：

```python
from hiagent.agents import list_agents, build_agent, get_agent

for spec in list_agents():
    print(spec.name, spec.wired, spec.description)

spec = get_agent("rpent")             # -> AgentSpec
agent = build_agent("rpent", backend)  # 构造 agent 对象
```

`AgentSpec` 记录 `name`、它能跑的 `backends`、一个惰性的 `build` 函数、一行 `description`，以及 `wired`——它是否端到端接好。没有类别字段：registry 不对 agent 做分类。builder 是惰性的（首次使用时才 import），于是 import registry 保持轻量、不拉入可选的模型/MCP 依赖。

另有两个字段说明调用方要提供什么：

- `tools`：agent 需要调用方提供的工具名，用公开的 MCP 名字（hiRobot 的 `describe_robot` / `get_observation` / `send_actions` / `hold`，hiVLA 的 `predict_actions`）。agent 自带的工具（`finish`、`python`、shell 和文件工具）不列。hiAgent 只按名字声明，不为检查而 import hiRobot 或 hiVLA。
- `tools_via`：这些工具怎么交给 agent。`"tools"` 作为 host 工具交给模型直接调用（工具调用类 agent）。`"bridge"` 经 `McpBridge` 提供，作为 Python cell 或工作区里的 `robot` 对象（cell 类和 shell 类 agent）。

| agent | `tools` | `tools_via` |
|---|---|---|
| `rpent`、`openeta`、`roborsi`、`zetta` | `describe_robot`、`get_observation`、`send_actions` | `tools` |
| `gpt_as_policy` | 上面三个 + `predict_actions` | `tools` |
| `uni_robot_agent` | 上面三个 + `hold` | `tools` |
| `code_writes`、`cap_x`、`pyrua_lean`、`hexashell`、`fast_rua` | `describe_robot`、`get_observation`、`send_actions` | `bridge` |
| `tool_calls` | 无 | `tools` |
| `shell_runs`、`roboharness` | 无 | `bridge` |

`missing_tools(name, available)` 返回声明了但不在 `available` 里的名字；`check_tools(name, available)` 缺了就抛 `ValueError`，消息列出缺的和已有的。`hiagent.bench.run_on_robot` 在模型开跑前用它实际提供的工具名调 `check_tools`，所以比如给 `rpent` 只开 `categories=("observe",)` 会当场报错，而不是跑到一半才出错。`hiagent agents` 每行打印 `tools(<tools_via>)=...`。

## 工具调用引擎

`agents/tool_calls/agent_tool_calls.py` 里有 `ToolCallsAgent`：一个在普通工具调用循环里经 MCP host 工具驱动机器人的 agent，直到模型调 `finish` 或预算耗尽。它与具体配方无关——一个具体 agent 就是这个类加一段 prompt。`tool_calls` agent 是它配一段通用默认 prompt；`rpent` 复用同一引擎配 RPent 的 discover-first prompt，在自己的文件夹里留一份独立副本，而不是 import 这个。

它在裸循环之上只加了一个机制：`LatestObservation`。`get_observation` 在结果里返回相机图像，这个 holder 把它们捕获下来，于是之后的感知调用能以 `camera:<name>` 或 `image:<index>` 指代某张图，而不必拷贝字节。任意 MCP 感知工具都免费获得这一点。

## 写一个 agent：`rpent` 范例

`rpent` 是把 RPent 的控制*配方*移植到 hiAgent 引擎上——而非 RPent 的代码。循环、工具调度、重试和取消都是 hiAgent 的（共用的 turn pump 加 backend），于是不依赖 `rpent`、不用 `mcp<2` 锁、没有子进程。它的文件夹自带一份工具调用引擎副本（`RpentAgent`），不 import `tool_calls`，于是文件夹能自上而下独立读完。区分这个 agent 的是 prompt（`prompt_rpent.txt`）：

```python
from hiagent.agents.rpent import build

agent = build(backend)   # RpentAgent 配 discover-first prompt
```

这段 prompt 是 **discover-first**（先探查）的：它只提 MCP 工具，并让模型在运行时从 `describe_robot` 读取本体，从不假定相机名、观测键或动作布局。实际的 MCP 工具由调用方经 `run(..., tools=[...])` 提供；`finish` 由 agent 自己加上。

要新增一个 agent，建一个文件夹放它的 `agent_<name>.py` 和 `prompt_<name>.txt`，再注册一个 `AgentSpec`，其 `build` 返回该 agent 对象。像 `rpent` 那样复制引擎、或复用 `ToolCallsAgent` 都行；单位是文件夹。

RPent 早先的子进程封装版——RPent 在自己的 venv 里作为外部 harness 运行——保留在 `rpent-subprocess-baseline` 分支作保真对照，不在 `main` 上。