# 👋 hiAgent：统一、模块化的机器人智能体框架

<div align="center">

**作者：**[人形智能小组](https://humanoidintelligence.github.io)

[OpenMOSS](https://openmoss.ai) / [上海创智学院](https://www.sii.edu.cn/) / [复旦大学](https://www.fudan.edu.cn/)

[English](./README.md) | **简体中文** · **文档：**[架构](docs/architecture.zh-CN.md) · [agent](docs/agents.zh-CN.md) · [API 参考](docs/api.zh-CN.md) · **PyPI：**[hiagent](https://pypi.org/project/hiagent/)

**配套项目：**[hiRobot](https://github.com/humanoidintelligence/hiRobot) · [hiWBC](https://github.com/humanoidintelligence/hiWBC) · [hiVLA](https://github.com/humanoidintelligence/hiVLA) · [hiTool](https://github.com/humanoidintelligence/hiTool) · [hiLLM](https://github.com/humanoidintelligence/hiLLM) · [hiUI](https://github.com/humanoidintelligence/hiUI)

<!-- agents-gallery:start -->

<table>
<tr><td align="center"><a href="docs/agents.zh-CN.md"><img src="assets/agents/cap_x.png" width="100" alt="hiAgent"></a><br><sub>CaP-X</sub></td><td align="center"><a href="docs/agents.zh-CN.md"><img src="assets/agents/gpt_as_policy.png" width="100" alt="OpenAI / GPT-as-Policy"></a><br><sub>GPT-as-Policy</sub></td><td align="center"><a href="docs/agents.zh-CN.md"><img src="assets/agents/rpent.png" width="100" alt="RLinf / RPent"></a><br><sub>RPent</sub></td><td align="center"><a href="docs/agents.zh-CN.md"><img src="assets/agents/pyrua_lean.png" width="100" alt="DAGroup-PKU / PyRUA-Lean"></a><br><sub>PyRUA-Lean</sub></td><td align="center"><a href="docs/agents.zh-CN.md"><img src="assets/agents/hexashell.png" width="100" alt="HexaFuture / HexaShell"></a><br><sub>HexaShell</sub></td><td align="center"><a href="docs/agents.zh-CN.md"><img src="assets/agents/fast_rua.png" width="100" alt="roboterax / Fast-RUA"></a><br><sub>Fast-RUA</sub></td></tr>
<tr><td align="center"><a href="docs/agents.zh-CN.md"><img src="assets/agents/openeta.png" width="100" alt="OpenMOSS / OpenETA"></a><br><sub>OpenETA</sub></td><td align="center"><a href="docs/agents.zh-CN.md"><img src="assets/agents/uni_robot_agent.png" width="100" alt="Open-RUA / uni-robot-agent"></a><br><sub>uni-robot-agent</sub></td><td align="center"><a href="docs/agents.zh-CN.md"><img src="assets/agents/roboharness.png" width="100" alt="roboharness-lab / RoboHarness"></a><br><sub>RoboHarness</sub></td><td align="center"><a href="docs/agents.zh-CN.md"><img src="assets/agents/roborsi.png" width="100" alt="SenseNova-RoboRSI"></a><br><sub>RoboRSI</sub></td><td align="center"><a href="docs/agents.zh-CN.md"><img src="assets/agents/zetta.png" width="100" alt="Zetta-Embodiment"></a><br><sub>Zetta</sub></td><td align="center"><a href="docs/agents.zh-CN.md"><img src="assets/agents/more.png" width="100" alt="查看全部 agent"></a><br><sub>查看全部 →</sub></td></tr>
</table>

<!-- agents-gallery:end -->

</div>

<!-- toc -->

<details>
<summary><b>目录</b></summary>

- [简介](#简介)
- [架构](#架构)
- [统一接口](#统一接口)
- [支持的 backend 与 MCP 服务](#支持的-backend-与-mcp-服务)
- [支持的 agent](#支持的-agent)
- [仓库结构](#仓库结构)
- [快速开始](#快速开始)
- [下一步](#下一步)
- [联系方式](#联系方式)
- [引用](#引用)
- [许可证](#许可证)

</details>

<!-- /toc -->

## 简介

hiAgent 是**统一、模块化的机器人智能体框架**。它是把 hi 系列整合起来的上层：让机器人智能体可定义、可运行、可替换——持有循环、一个工作区和一个沙箱，接下一个任务交给模型，驱动它跑到结束，正如 `transformers` 把众多预训练模型收拢到一个库之后。模型借以行动的一切——机器人、全身控制、VLA 模型、感知与抓取——都是经 [MCP](https://modelcontextprotocol.io) 够到的工具，由 hi 系列底层框架（[hiRobot](https://github.com/humanoidintelligence/hiRobot)、[hiWBC](https://github.com/humanoidintelligence/hiWBC)、[hiVLA](https://github.com/humanoidintelligence/hiVLA)、[hiTool](https://github.com/humanoidintelligence/hiTool)）提供。hiAgent 本身不认识任何机器人、任何模型。

机器人智能体形态各异：有的一次只调一个工具，有的每步写一段 Python cell，有的作为完整的 coding agent 在 shell 里运行。每一种通常都自带循环、自带模型接线、自带一套工作区的想法，于是比较两个 agent、或把一个 agent 换到另一个模型上，都意味着重写胶水代码。hiAgent 把这层胶水标准化：

- **一个框架，许多 agents**：`run(task, agent, backend, tools, workspace, limits)` 把任意 agent 跑到结束，返回答案、停止原因与消耗。同一套工具、同一个 backend 交给每一个 agent，于是你可以在一个模型上比较多个 agent，或让一个 agent 跨多个模型。
- **`transformers` 的单文件哲学**：每个 agent 是一个自包含文件夹——一段 prompt、一个 `AgentSpec`，需要时再带自己的循环。新增一个 agent 是加一个文件夹，而不是改核心；`run()` 按 agent 的能力分发，而不是按固定类别。
- **子模块解耦，专注于 pipeline**：harness 与 model 是分开、可互换的两层（自带循环的外部 CLI，如 Claude Code、Codex，或 hiAgent 自己的循环；Claude、GPT、DeepSeek 或 `echo`）。整套 hi 系列——感知、VLA 模型、全身控制、机器人——串成一条机器人执行的数据流水线，每一环都是 hiAgent 去连、而从不 import 的可替换 MCP 工具；hiAgent 只编排这条流水线，不实现其中任何一环。机器人指令每次调用都要穿过 hiRobot 的 `SafetyGate`。
- **不止机械臂，也支持人形**：经 hiRobot，同一个 agent 既能驱动人形机器人、也能驱动机械臂，仿真或真实硬件皆可，无论底层是哪家厂商的 SDK——agent 代码本身不变。

> [!WARNING]
> **状态——早期开发。** API 不稳定，随时可能变。harness 核心与已接好的 agent 已构建并离线测通；真实模型 backend 与在线评分尚待交接。

## 架构

![hiAgent 架构图。调用方经一个 run(task, agent, backend, tools, workspace, limits) 调用,把一个任务、一份工具清单、一个工作区和若干预算交进去,拿回一个 RunResult(答案、停止原因、消耗)和一串事件;run 可从另一个线程取消,其中 backend 这个参数选定下方的 model 与 harness。虚线的 hiAgent 容器内是三个纵向堆叠的层,对应 src/hiagent/ 目录,由双向箭头自上而下相连。最上是 backends——一个 run 所驱动的东西——分两行:model(走 Messages API 的 claude、走 OpenAI API 的 gpt、deepseek、测试用的 echo)在上,harness(经 Claude Code SDK 的 claude_code、经 app-server 的 codex、经 dsh over ACP 的 deepseek_harness、作测试循环的 echo)在下。中间是核心,用一圈粗的 teal 边框画出:agents,八个示例小框,两行各四个——cap_x(code as policies)、rpent(一次工具调用,discover-first)、gpt_as_policy(一次工具调用,审一个 VLA 动作块)、openeta(一次工具调用,discover-first),以及 pyrua_lean(program-as-policy,一段 Python cell)、hexashell(每步一段 Python cell)、fast_rua(每步一段 Python cell)、roboharness(把机器人当成一个代码工程,一个工作区)——各配一行"模型如何够到工具"的说明;标题说一个 agent 就是一段 prompt 加一份工具选择,分发按能力而非按类别,并注明这些形态只是示例、不是固定的档——代码不按任何类别分支,完整的 14 个 agent 清单见 hiagent agents / docs/agents.md——新增一个就是一个文件夹加一段 prompt 加一个 AgentSpec。agents 这一层向上读到它驱动的 backends,向下读到它使用的 workspace 层。最下是 workspace——每个 agent 都得到的共享环境——五个模块小框:run.py、memory、tools、skills、sandbox。容器下方经 MCP(数量不限,由调用方选;hiAgent 一个都不 import):hiRobot 的可选 MCP server(按类别分的机器人工具:观测、执行、技能、episode;安全检查留在 hiRobot)立于真实机器人与仿真器之前;hiTool(只读的模型工具,如 SAM3 的 segment、detect_grasps,每模型一个进程)立于模型 worker 之前;hiVLA(vla:把机器人交给一个 VLA 模型做闭环运行;preview 模式返一个动作块、不移动)立于 VLA 模型 server 之前;以及任意其他 server。](assets/architecture.png)

调用方把一个任务和一份工具清单交给 hiAgent，harness 驱动模型直到任务结束，然后返回答案、停止原因和消耗。一个 agent = 一个 **model** + 一个 **harness**，二者是独立选定的两层：harness 持有循环，model 是它驱动的聊天模型。hiAgent 的职责是罩在持循环的那个 harness 之外的**通用环境**——一套 `run()` 合约、一个工作区、host 工具、经 MCP 够到的工具，以及一个沙箱——于是上层的 agent 就是一个自包含文件夹：一段 prompt 加一份工具选择。入口、两层、MCP 工具规矩、工作区与沙箱都在 [docs/architecture.zh-CN.md](docs/architecture.zh-CN.md)。

## 统一接口

agent、模型 backend 和一套工具是三个独立的选择——一个名字、一个名字、一个
URL——换其中任意一个,另外两个都不用动。下面是各个接口点;完整合约见
[docs/api.zh-CN.md](docs/api.zh-CN.md),各层见
[docs/architecture.zh-CN.md](docs/architecture.zh-CN.md)。

| 接口点 | 选定什么、做什么 |
|---|---|
| `run(task, agent, backend, tools, workspace, limits)` | 把一个 agent 跑到结束,返回 `RunResult`(答案、停止原因、消耗) |
| `agent=` 名字(`get_agent` / `build_agent`) | 选哪个 agent——`"rpent"`、`"tool_calls"`……(`hiagent agents` 会列出) |
| `backend=` 名字(`create_backend`) | 选哪个模型——`"claude"`、`"api"`、`"codex"`、`"echo"` |
| `connect_mcp(url)`——`hitool.connect` / `hivla.connect`,或 hiRobot 的 server | 经 MCP 接上某个服务的工具,即你交给 `run` 的 `tools` |
| `hiagent agents` · `hiagent preflight` · `hiagent serve` | 列出 agent · 检查本机能否运行 · 为远程评测经 HTTP 提供一次 episode |

## 支持的 backend 与 MCP 服务

- **模型 backend**(由 `backend=` 选定、`create_backend` 构建):`claude`(Anthropic Messages API,`hiagent[claude]`)、`api`(任意 OpenAI 兼容端点——OpenAI、DashScope / 百炼 Qwen、自建 vLLM / sglang,或 [hiLLM](https://github.com/humanoidintelligence/hiLLM) 提供的机器人 LLM 端点;`hiagent[openai]`)、`codex`(经 Codex CLI app-server 的 GPT)、`echo`(一个 Python 函数,供测试)。**状态**:`api` 已在 Qwen + LIBERO 上端到端;其余由离线测试覆盖,`claude` 网关路径已走通。
- **MCP 服务**——agent 可驱动,hiAgent 一个都不 import、只经 MCP 去连(`hiagent[mcp]`):[hiRobot](https://github.com/humanoidintelligence/hiRobot)(按类别分的机器人执行——观测、执行、技能、episode——安全检查留在 hiRobot)、[hiTool](https://github.com/humanoidintelligence/hiTool)(只读的感知与规划,如 `segment`、`detect_grasps`;`:8765/mcp`)、[hiVLA](https://github.com/humanoidintelligence/hiVLA)(`predict_actions`,交回一个 VLA 动作块供 agent 审;`:8766/mcp`)。**状态**:hiRobot 在远程 LIBERO 评测中用过;hiTool、hiVLA 有连接器与离线测试。
- **agent**:registry 里共十四个,都在每个 backend 上跑;`hiagent agents` 会列出每个及其 wired/stub 状态。按模型如何行动分组的完整清单见下面的[支持的 agent](#支持的-agent)。

## 支持的 agent

十二个 agent 已接好、在每个 backend 上都能跑；另有两个（`roborsi`、`zetta`）登记为 stub——文件夹、prompt、引擎都在、离线能跑，但忠实复现还卡在下面说的 hi 栈缺口上。每个都是 `hiagent/agents/` 下一个自包含文件夹——一个 `agent_<name>.py` 加一个 `prompt_<name>.txt`——`hiagent agents` 会列出已注册的及其 wired/stub 状态。下表按模型如何够到工具来排；这是给读者的示意、不是代码强制的分类，因为 `run()` 按能力分发，新增一个 agent 也不需要归到某一行。

| 模型如何行动 | 内置 agent |
|---|---|
| 每步一次工具调用（含 VLA 审一个动作块） | `tool_calls`、`rpent`、`gpt_as_policy`、`uni_robot_agent`（uni-robot-agent）、`openeta`（OpenETA）、`roborsi`（SenseNova-RoboRSI）\*、`zetta`（Zetta-Embodiment）\* |
| 每步一段 Python cell，在受限内核里跑 | `code_writes`、`cap_x`、`pyrua_lean`（PyRUA-Lean）、`hexashell`（HexaShell）、`fast_rua`（Fast-RUA） |
| 一个 shell 加一个持久工作区 | `shell_runs`、`roboharness`（RoboHarness） |

\* 登记为 stub：引擎和 prompt 离线能跑，但忠实复现需要 hi 栈还没有的能力——`roborsi` 要工具名对齐加重型感知 server，`zetta` 要一个执行中 critic 的中断 hook。

`rpent` 是"移植配方"的范例；上面每个 agent 都是同一套引擎上的自包含文件夹，只在 prompt 和工具选择上不同。三个写代码配方（`pyrua_lean`、`hexashell`、`fast_rua`）是 PyRUA-Lean → HexaShell → Fast-RUA 一脉，共用 hiAgent 的 cell 引擎。有两类项目这里**刻意不**做成 agent：PyRUA-REAL（两个角色互发消息的多 agent RSI 循环）要等 hiAgent 有了多 agent 方法，而直接吐数值动作块的策略模型（pear、Show-Harness）归 hiVLA / hiBench 车道、不做 agent。OpenETA 的 ETA0 每轮在回复里写一个动作，由 [hiLLM](https://github.com/humanoidintelligence/hiLLM) 提供端点，对应的 hiAgent 配方在计划中。各个 agent、registry，以及怎么写一个，都在 [docs/agents.zh-CN.md](docs/agents.zh-CN.md)。

## 仓库结构

<details>
<summary><b>展开目录树</b></summary>

```
hiAgent/
├── src/hiagent/
│   ├── cli.py               # `hiagent agents`
│   ├── run.py               # run(task, agent, backend, ...) -> RunResult；RunHandle（跨线程取消）
│   ├── workspace.py         # Workspace：TASK.md、AGENTS.md、skills/、memory/、runs/<episode>/（skills+memory 留存）
│   ├── types.py             # Observation、Action、Feedback、Usage、EpisodeContext、AgentError 等
│   ├── agents/              # agent registry（AgentSpec）；每个 agent 一个自包含文件夹
│   │   ├── __init__.py      # 各 agent 的注册；`import hiagent.agents` 把每个 agent 接起来
│   │   ├── _registry.py     # registry 机制：AgentSpec、register / get_agent / build_agent / list_agents
│   │   ├── _loop.py         # 每个 agent 共用的 turn pump
│   │   ├── tool_calls/      # agent_tool_calls.py（ToolCallsAgent，经 MCP 工具驱动机器人）+ prompt_tool_calls.txt
│   │   ├── rpent/           # agent_rpent.py（RpentAgent，自带引擎副本）+ prompt_rpent.txt（discover-first）
│   │   ├── code_writes/     # agent_code_writes.py（CodeWritesAgent，每步一段 Python cell）+ prompt_code_writes.txt
│   │   ├── cap_x/           # agent_cap_x.py（CapXAgent，Code-as-Policies；自带一份 cell 引擎副本）+ prompt_cap_x.txt
│   │   ├── gpt_as_policy/   # agent_gpt_as_policy.py（GptAsPolicyAgent，审一个 VLA 动作块；自带一份工具调用引擎副本）+ prompt_gpt_as_policy.txt
│   │   └── shell_runs/      # agent_shell_runs.py（ShellRunsAgent，shell + 持久工作区 + spawn_agent）+ prompt_shell_runs.txt
│   ├── backends/
│   │   ├── model/           # hiAgent 一轮一轮驱动的聊天模型 backend：claude、api（OpenAI 兼容）、codex、echo
│   │   └── harness/         # 自带循环的外部 CLI 的 harness-runtime 接口（占位）
│   ├── sandbox/             # code_writes cell 的受限内核：host、worker（子进程）、confine、guards、wire
│   └── tools/               # base.py：HostTool；mcp.py：通用 MCP 连接器（connect_mcp）；hitool.py / hivla.py：hiTool 与 hiVLA 的工具；builtin/：finish、ask_operator、spawn_agent、python（cell）、shell/read/write/edit
├── tests/                   # pytest 套件；模型、MCP、机器人都是假的或脚本化的（echo），无网络
├── examples/                # 可复制即跑的脚本，按路径加载、不随包安装：benchmark/（hiBench 胶水 + LIBERO 评测）、custom_agent_eval/
├── docs/                    # 公开文档（architecture、agents、api），中英双语
├── assets/                  # README 图片
└── pyproject.toml
```

</details>

## 快速开始

**安装。**hiAgent 没有必需依赖；extras（`claude`、`openai`、`mcp`）加上模型
backend 和 MCP 客户端。装全套、检查本机、跑离线测试:

```bash
pip install hiagent        # 核心 harness；按需加 extra，例如 'hiagent[claude,openai,mcp]' 或 'hiagent[bench]'
hiagent preflight          # 检查依赖、凭据，以及（带 --mcp 时）某个 server；什么都不改
```

从源码装（开发，或跑离线测试）：

```bash
git clone https://github.com/humanoidintelligence/hiAgent.git && cd hiAgent
pip install -e '.[dev]'
pytest                     # 整条循环，离线：无模型、无机器人、无网络
```

核心安装自成一体。`[dev]` 和 `[bench]` 两个 extra 会从 PyPI 带上
[`hirobot[mcp]`](https://pypi.org/project/hirobot/)。

**列出 agent。**

```bash
hiagent agents            # 已注册的 agent，带 backend、所需工具与 wired/stub
```

**从 Python 调用。**

```python
from hiagent.run import run

result = run(task, agent=agent, backend="echo", tools=tools, workspace=ws)
print(result.answer, result.stop_reason, result.usage)
```

`run()` 校验 backend，分发到 agent 的 `run_episode`，由它持有自己的工具调用循环：`tool_calls` 与 `rpent` 直接调 MCP 工具，`code_writes` 与 `shell_runs` 经自己写的 cell 或 shell 够到机器人。一个 `RunHandle` 可从另一个线程取消一次 run。

## 下一步

| 想做什么 | 看哪篇 |
|---|---|
| 看接口：`run`、`RunResult`、`Workspace` 和各数据类型 | [API 参考](docs/api.zh-CN.md) |
| 理解 harness：入口、两层、MCP 规矩、沙箱 | [架构](docs/architecture.zh-CN.md) |
| 挑一个 agent，或写一个 | [agent](docs/agents.zh-CN.md) |

## 联系方式

- [Peng Li](https://artpli.github.io)：pengli.ds [at] gmail.com
- [Xipeng Qiu](https://xpqiu.github.io)：xpqiu [at] fudan.edu.cn

## 引用

如果你在研究中用到 hiAgent，请引用：

```bibtex
@misc{hiagent,
  title  = {hiAgent: A Unified Modular Framework for Robot Agents},
  author = {Li, Peng and Zhang, Yifei and Qiu, Xipeng},
  year   = {2026},
  url    = {https://github.com/humanoidintelligence/hiAgent}
}
```

## 许可证

[Apache License 2.0](LICENSE)。完整条款见 [LICENSE](LICENSE)。
