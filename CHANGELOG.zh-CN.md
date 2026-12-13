# 更新日志

每个 hiAgent 版本用户看得到的变化，新的在上面。格式参照
[Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。0.1.0 之前任何版本都可能有不兼容的接口改动，
这类改动列在"移除"或"变更"下，并标 **不兼容**。

## [0.0.1] - 2026-12-13

首个公开发布。一个 `run(...)` 调用就能在选定的模型 backend 上把任意已登记的 agent 跑到结束；
工具经 MCP 接入，hiAgent 不 import 任何机器人、仿真器或模型 SDK。早期开发：API 不稳定，0.1.0 之前可能有不兼容改动。

### 新增

- `run(task, agent, backend, tools, workspace, limits)`：在选定的模型 backend 上把任意已登记的
  agent 跑到结束，返回 `RunResult`（答案、停止原因、消耗）。`RunHandle` 可从另一个线程取消一次 run。
- agent registry（`hiagent.agents`）：14 个内置 agent，每个是一个自包含文件夹（一段 prompt 加一个
  `AgentSpec`）。12 个已接好可跑，2 个（`roborsi`、`zetta`）登记为 stub。`hiagent agents` 会列出。
- 模型 backend（`create_backend`）：`claude`（Anthropic Messages API）、`api`（任意 OpenAI 兼容端点）、
  `codex`（经 Codex CLI app-server 的 GPT）、`echo`（一个 Python 函数，供测试）。
- MCP 连接器（`hiagent.tools.mcp.connect_mcp`）：经 streamable HTTP 接上任意 MCP server 的工具，
  `hitool.connect` / `hivla.connect` 是其上的薄封装。hiAgent 不 import 任何机器人、仿真器或模型 SDK。
- CLI：`hiagent agents`、`hiagent run`、`hiagent preflight`、`hiagent serve`（为远程评测经 HTTP 提供一次 episode）。
- 与 hiBench 的集成放在包外的 [`examples/benchmark/`](examples/benchmark/)（按路径加载），并行评测与自研 agent
  评测配方在 [`examples/`](examples/)。胶水按文件路径加载
  （`--policy <检出目录>/examples/benchmark/hibench_policy.py:HiAgentPolicy`），核心不 import `hibench`。

[0.0.1]: https://github.com/humanoidintelligence/hiAgent/releases/tag/v0.0.1
