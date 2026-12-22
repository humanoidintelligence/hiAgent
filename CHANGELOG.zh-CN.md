# 更新日志

每个 hiAgent 版本用户看得到的变化，新的在上面。格式参照
[Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。0.1.0 之前任何版本都可能有不兼容的接口改动，
这类改动列在"移除"或"变更"下，并标 **不兼容**。

## [0.0.3] - 2026-12-22

### 新增

- MCP 支持 stdio：`connect_mcp` 也接受 `StdioServer(command, args, env, cwd)`，作为子进程启动，客户端关闭时停掉。
  子进程继承显示相关的环境变量（`DISPLAY`、`WAYLAND_DISPLAY`、`XAUTHORITY`、`XDG_RUNTIME_DIR`），桌面类服务器能
  看到同一块屏幕。
- `hiagent run --mcp-stdio "CMD ARGS"` 用这种方式启动 MCP 服务器（一整行带引号的命令，不经过 shell）。
- `connect_mcp(..., headers=...)` 给每个请求加额外的 HTTP 请求头，用于要求登录 token 的 MCP 服务器；
  `bearer_headers()` 从 `HIAGENT_MCP_TOKEN` 生成 `Authorization: Bearer <token>`，设了这个变量时
  `hiagent run --mcp URL` 会带上它。token 不写进日志和错误信息。
- `examples/desktop_cua/`：桌面 computer-use agent，通过 `desktop_observe` 和 `desktop_act` 驱动 DeskDive 的 MCP
  服务器。除非模型在上一个动作之后调过 `desktop_observe`，并带上那张截图的 `observation_id`，否则 agent 会拒绝
  `desktop_act`（作为失败的工具结果交给模型）。DeskDive 自己接受上一个动作结果里的帧 id，模型可以不看屏幕连点几下，
  实际也这么做过。

### 变更

- hiBench 的 policy 胶水（`examples/benchmark/hibench_policy.py`）在进程内和远程两条路径上都给每个 episode
  一个 id `t{task_id}-r{trial}`，模型服务前面的记录器（`api` 后端把它作为 `X-Episode-Id` 发出）就能把模型调用和
  hiBench `episodes.jsonl` 的行对上。以前每个 episode 都是同一个 id。

### 修复

- 关闭 MCP 客户端现在真的会关掉连接。以前关闭和打开不在同一个任务里，内部失败后错误被吞掉，HTTP 客户端没关，服务器上的
  会话也没结束。
- 工具调用时服务器回复的 JSON-RPC 错误（比如动作被拒或会话被暂停）作为失败的工具结果交给模型，不再中断整个运行。
  连接断开（服务器进程退出、HTTP 会话失效）仍然结束运行，现在抛 `ConnectionError`。
- 连接正常时服务器回的 -32000 错误（DeskDive 对不存在的显示器回 `-32000 "Invalid input: monitor primary"`）也作为
  失败的工具结果交给模型。MCP SDK 表示连接已关闭用的也是这个码，以前会被当成连接断开，整个运行以
  "MCP connection lost" 结束。
- 工具调用循环把没有调用工具就结束的一轮（随后会被提醒继续）也计入 `max_policy_calls`。以前模型一直只回文字时会被无限
  提醒，直到时间上限才停（一次桌面运行在 `max_policy_calls=30` 下发了 295 次请求，只调了 2 次工具）。
- MCP 服务器启动失败或握手没有应答时抛 `ConnectionError`（以前是异常组，或者 `except Exception` 拦不住的
  `CancelledError`），`hiagent run` 以退出码 2 结束，不再打 traceback。
- HTTP MCP 服务器回 401 或 403 时，错误信息会说可能是鉴权失败，并说明有没有带 token（SDK 只给
  "Server returned an error response"）。
- `hiagent run --backend echo` 加 `--mcp` 或 `--mcp-stdio` 时会立即结束，不再报 "the echo backend needs a
  callable 'responder'"。

## [0.0.2] - 2026-12-14

文档版本，接口无改动。

### 变更

- 副标题改为 "A Unified Modular Framework for Robot Agents"。
- README 加入新配套项目 [hiLLM](https://github.com/humanoidintelligence/hiLLM)：它把机器人 LLM
  （输出代码或工具调用的模型）起成 OpenAI 兼容端点，由 `api` backend 连接。OpenETA 的 ETA0 改列为由 hiLLM
  提供端点、hiAgent 配方在计划中，不再归 hiVLA / hiBench 车道。
- 文档：在提供 `move_to_pose` 的 LIBERO 机器人上，discover-first agent 用绝对位姿 `cartesian` 而不是
  `cartesian_delta`，这类结果和只用增量的结果不能直接比较。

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

[0.0.3]: https://github.com/humanoidintelligence/hiAgent/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/humanoidintelligence/hiAgent/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/humanoidintelligence/hiAgent/releases/tag/v0.0.1
