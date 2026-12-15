# 写你自己的 agent

[English](custom-agent.md) | [简体中文](custom-agent.zh-CN.md) · [agent](agents.zh-CN.md) · [架构](architecture.zh-CN.md) · [API 参考](api.zh-CN.md) · [README](../README.zh-CN.md)

怎么在你自己的包里写一个 agent，调试它、接上真机、在基准上评测——**全程不改 hiAgent 的源码**。完整配方见
[`examples/custom_agent_eval/`](../examples/custom_agent_eval/)。

整条流程五步：安装、写、离线调试、接机器人、评测。

## 0. 安装

每个配套工具是独立进程，经 MCP/HTTP 通信，所以各自可用一个环境：

```bash
pip install 'hiagent[claude,openai,mcp]'   # 装 hiAgent 和你需要的模型 + MCP extra
hiagent preflight --json                # 查依赖和 backend 凭据；不改任何东西
```

`hirobot`、`hitool`、`hivla` 各自跑自己的 MCP server，见各项目文档。评测还要装 `hibench` 和
`hiagent[bench]`（第 5 步）。

## 1. 写 agent

一个 agent 就是共享 harness 上的一段 prompt 加一份工具选择（见 [agent](agents.zh-CN.md)）。两种写法：

**复用内置 harness，换自己的 prompt 和工具。** 让 `AgentSpec` 指向一个内置 builder（`tool_calls`、
`code_writes`、`shell_runs`）：

```python
from hiagent.agents import AgentSpec

PROMPT = "You control a robot by calling the provided MCP tools one at a time. ..."

def _build(backend, prompt=None, config=None, tools=(), agent_id="my_agent"):
    from hiagent.agents.tool_calls import build
    return build(backend, prompt=prompt or PROMPT, config=config, tools=tools, agent_id=agent_id)

SPEC = AgentSpec(name="my_agent", build=_build,
                 backends=("api", "claude", "codex", "echo"),
                 description="my tool-calling agent", wired=True, tools=())
```

**或者写一个全新的 agent。** 给 `build` 一个函数，返回的对象要暴露

```python
run_episode(context, bridge=None, *, limits, cancel, workspace, tools) -> dict
```

它自己持有工具调用循环，返回一个 summary dict（`answer`、`stop_reason`、`usage`、`events` 等）。
`src/hiagent/agents/` 下的内置 agent 就是参考样例。

`AgentSpec` 字段：`name`、`build`、`backends`（能跑的 backend 名，或 `("*",)`）、`description`、
`wired`、`tools`（调用方必须提供的 MCP 工具名，模型跑之前会检查）、`tools_via`（`"tools"` = 模型直接调；
`"bridge"` = 它们支撑 code agent 的 cell 里那个 `robot` 代理）。

## 2. 登记——不用 fork

hiAgent 按三种方式依次解析一个 agent 名：**内置** → **`hiagent.agents` entry point** → **`pkg.module:object`
路径**（见 `src/hiagent/agents/_registry.py` 的 `get_agent`）。两种外部形式都接受 `AgentSpec` 或返回它的零参
callable。内置名永远优先，外部 agent 不得覆盖内置。

**entry point**（装好的包，按名字引用）。在**你自己**包的 `pyproject.toml`：

```toml
[project.entry-points."hiagent.agents"]
my_agent = "mypkg.my_agent:SPEC"
```

`pip install -e .` 后，`hiagent agents --all` 会列出它（光 `hiagent agents` 只列内置，因为列外部要 import
它们的包）。

**路径**（本地、快、不用打包）：凡是接受 agent 名的地方，直接写 `mypkg.my_agent:SPEC`——`hiagent run --agent …`、
以及 hiBench 的 `-p agent=…`。

## 3. 用 `echo` 离线调试

```bash
hiagent run --agent mypkg.my_agent:SPEC --task "pick up the cup" --backend echo --json
```

`echo` 是个占位 backend，立刻 finish——无模型、无机器人——所以能在花 token 前先跑通
注册表 → build → 循环。选项：`--backend`（默认 `echo`）、`--prompt`（覆盖系统 prompt）、`--mcp URL`（第 4 步）、
`--max-calls` / `--wall-clock-s`（预算）、`--json`。退出码：跑完 `0`，参数错或 MCP 连不上 `2`。`--json`
输出含 `config_hash` 和 `run_spec`（第 6 步）。

## 4. 接机器人（仿真或真机）

起一个 hiRobot / hiTool / hiVLA 的 MCP server，然后换真 backend 加 `--mcp` 跑：

```bash
hiagent run --agent mypkg.my_agent:SPEC --task "pick up the cup" \
    --backend claude --mcp http://127.0.0.1:8000/mcp
```

`connect_mcp(url)` 提供机器人和感知工具；其中绝不含 reset，所以 episode 的掌控权留在评测方手里。凭据都从环境读，
绝不写进命令行：

- `claude`：`ANTHROPIC_API_KEY`，或走网关时 `ANTHROPIC_AUTH_TOKEN` + `ANTHROPIC_BASE_URL`。
- `api`（OpenAI 兼容，比如自部署 vLLM 或 Qwen）：在 agent 的 backend 配置里设 `base_url` / `base_url_env`，
  以及 `api_key_env`（默认 `OPENAI_API_KEY`）命名的 key。每次运行的 `extra_headers`（api）或 SDK 的
  `default_headers`（claude）让网关补自己的头。

真机清单（hiRobot G1 经 MCP）见 hiRobot 文档。

## 5. 在 hiBench 上评测

评测从 hiAgent 发起；hiBench 持有 episode 循环、seed、预算和判分。`hiagent serve` 跑 agent，`hibench run`
经 HTTP 对它评一个套件（远程 policy/env 分离）：

```bash
pip install "hiagent[bench]"      # 从 PyPI 带上 hirobot[mcp]；核心包不依赖 hibench
pip install "hibench[libero]"      # 从 PyPI 装 hibench 和这个套件的依赖
hibench setup libero               # 装 LIBERO 本体和资源，见 hiBench 的 docs/benchmarks/libero.md
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/path/to/libero/config

AGENT="mypkg.my_agent:SPEC" BACKEND=claude SUITE=libero_spatial TASKS=0 TRIALS=1 \
    ./examples/custom_agent_eval/eval.sh
```

`eval.sh` 包了 [`examples/benchmark/hibench_libero.sh`](../examples/benchmark/hibench_libero.sh)：起 `hiagent serve`、等它就绪，
再跑 `hibench run <suite> --policy examples/benchmark/hibench_policy.py:HiAgentPolicy -p agent=… -p backend=… -p
endpoint=…`。`-p agent=` 和 `--agent` 接受同样的三种形式，hiBench 原样转给 serve。要把套件铺到多张 GPU，用
[`examples/benchmark/launch.py`](../examples/benchmark/)。

成绩以 hiBench 裁判结论为准。agent 的自报记在一旁、不计分。

**LIBERO 上的动作模式（可比性）。** discover-first 的 agent（`rpent`、`openeta`、`roborsi`、`zetta`、
`uni_robot_agent`、`gpt_as_policy`）从 `describe_robot` 读本体，机体 serve 什么动作模式就用什么。在 LIBERO
上，当机体暴露 `move_to_pose`（hiBench 的绝对位姿 `cartesian` 模式）时，这些 agent 会用绝对 `cartesian`，
而不是 LIBERO 原生的 `cartesian_delta`——而且 `move_to_pose` 每个 tick 发一次 `CARTESIAN` 动作，每次都算
一步 LIBERO 预算。用了它的运行与纯 delta 的运行**不直接可比**。hiBench 会记录这点：每个 episode 的
`action_modes`、以及结果文件顶层的并集，都会把用了 `move_to_pose` 的运行记为 `"cartesian"`（`hibench run`
结束时打印一行 `action modes: …`），所以某次运行用没用它事后看得到。hiAgent 自己不产出任何动作模式记录——这
完全在 hiBench 的结果里。要让一次运行和老的纯 delta 数字可比，就得让机体不 serve `move_to_pose`（这是
hiRobot/hiBench 侧的选择；hiAgent 没有按 agent 关掉某个已 serve 模式的开关）。

## 6. 运行身份：`config_hash` 和 `run_spec`

每个 `RunResult` 都带一个确定性的 `config_hash`（以及 `run_spec`，含 `agent`、`model`、`hiagent_version`、
`config_hash`）。它给 agent 名、prompt 和工具接口——这些会改变模型输入分布的东西——算指纹。hiBench 用它判断两次运行能否
合并或续跑；prompt 或工具描述一改，hash 就不同。见 `src/hiagent/runspec.py`。

## 训练

不在这里做。训练由 hiTrain 编排，hiTrain 依赖 hiAgent（反过来不成立），所以配方将来放 `examples/distill_decider/`、
在脚本里 `import hitrain`——绝不进 `src/hiagent`。等 hiTrain 有代码再写。
