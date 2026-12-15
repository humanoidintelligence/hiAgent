# hiAgent：面向机器人 agent 的统一、模块化框架

[English](./index.md) | **简体中文** · [GitHub](https://github.com/humanoidintelligence/hiAgent)

hiAgent 是**统一、模块化的机器人智能体框架**。它是把 hi 系列整合起来的上层：让机器人智能体可定义、可运行、可替换——持有循环、一个工作区和一个沙箱，接下一个任务交给模型，驱动它跑到结束，正如 `transformers` 把众多预训练模型收拢到一个库之后。模型借以行动的一切——机器人、全身控制、VLA 模型、感知与抓取——都是经 [MCP](https://modelcontextprotocol.io) 够到的工具，由 hi 系列底层框架提供。hiAgent 本身不认识任何机器人、任何模型。

![hiAgent 架构：一次 run() 调用接收任务、工具、工作区与预算，返回 RunResult；内部是 backend、agent、workspace 三层，机器人、工具与 VLA 模型都经 MCP 够到。](../assets/architecture.png)

> [!WARNING]
> **状态——早期开发。** API 不稳定，随时可能变。harness 核心与已接好的 agent 已构建并离线测通；真实模型 backend 与在线评分尚待交接。

## 安装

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

## 快速开始

先列出已注册的 agent，再把一个任务跑到结束：

```bash
hiagent agents                                   # 已注册的 agent，带 backend、所需工具与已接好/占位
hiagent run --agent tool_calls --task "pick up the cup" --backend echo
```

`hiagent run` 在 `echo` backend 上离线跑一个任务（无模型、无机器人），或用 `--mcp <url>` 加真实 backend 对接真实工具。从 Python 调用：

```python
from hiagent.run import run

result = run(task, agent=agent, backend="echo", tools=tools, workspace=ws)
print(result.answer, result.stop_reason, result.usage)
```

`run()` 校验 backend，再分发给 agent 的 `run_episode`，循环由 agent 自己持有：`tool_calls` 和 `rpent` 直接调 MCP 工具，`code_writes` 和 `shell_runs` 经它们写的 cell 或 shell 够到机器人。`RunHandle` 可从另一个线程取消一次运行。

## 页面

| 页面 | 内容 |
| --- | --- |
| [架构](architecture.zh-CN.md) | `run()` 入口、backend 与 agent 两层、MCP 工具规则、工作区与沙箱 |
| [agent](agents.zh-CN.md) | 每个已注册的 agent、它的 backend，以及调用方必须提供的工具 |
| [API 参考](api.zh-CN.md) | 每个调用及其失败模式、配置与 CLI |
| [写你自己的 agent](custom-agent.zh-CN.md) | 写一个 agent、登记它、离线调试并跑到评测 |
