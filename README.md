# mrt-toolkit

> **许可**：本仓库代码 MIT；模型权重另行授权，以 HuggingFace 模型卡为准（`google/magenta-realtime-2`，第三方报道称 CC BY 4.0）——**商用发行前必须自行确认**，详见文末「许可」。

Magenta RealTime 2（MRT2）本地音乐生成工具集：**MCP 服务端**（LLM/Agent 直接调用本地生成）+ **可续跑批量 CLI** + **skill** + **设计方案** + **基准脚本**。

实测（8C/16T x86-64 CPU，JAX CPU 后端，`mrt2_small` 230M）：**RTF ≈ 6.5** —— 1 秒音频需 6.5 秒算力；模型加载 15s；MusicCoCa 热态嵌入 0.42s。**非实时**：60s 片段 ≈ 6.5 分钟，96 条内容包 ≈ 10 小时（过夜）。模型与 JIT 只加载/编译一次，之后常驻。

## 结构

```
mrt-toolkit/
├── mcp/
│   ├── server.py        # MCP 服务端（stdio；mcp 2.x MCPServer）——开发期工具
│   └── test_client.py   # 端到端冒烟测试（握手→列工具→状态→预热→估时→生成→批量护栏→列输出）
├── mrtlib/
│   ├── core.py          # 共享生成核心（加载/常驻/计时/命名/hash key/估时）；MCP 与 CLI 共用
│   └── batch.py         # 内容包批量 CLI（manifest 断点续跑，`python -m mrtlib.batch`）
├── skill/SKILL.md       # Agent skill（本地生成用法与踩坑）
├── docs/design.md       # 方案：可行性、部署形态、架构、生产流程、实测、风险、TBD 清单
└── bench/bench.py       # perf（加载/嵌入/稳态 RTF）+ verify（输出校验）+ shapes（时长是否重编译）
```

## 安装

```bash
git clone <this-repo> mrt-toolkit && cd mrt-toolkit
uv venv --python 3.12
uv pip install -r requirements.txt      # magenta-rt, mcp, numpy, soundfile

# 模型资源（一次性，落在 $MAGENTA_HOME；默认 ~/Documents/Magenta/magenta-rt-v2/）
.venv/Scripts/mrt models init                 # MusicCoCa + SpectroStream 资源
# JAX 后端需要 raw checkpoint（不是 MLX 的 .mlxfn）；HF 直连不稳时用镜像：
CKPT="${MAGENTA_HOME:-$HOME/Documents/Magenta}/magenta-rt-v2/checkpoints"
mkdir -p "$CKPT"
curl -L -C - -o "$CKPT/mrt2_small.safetensors" \
  "https://hf-mirror.com/google/magenta-realtime-2/resolve/main/checkpoints/mrt2_small.safetensors"
```

## 测试与基准

```bash
.venv/Scripts/python mcp/test_client.py       # 期望末行 MCP TEST OK（约 1.5 分钟）
.venv/Scripts/python bench/bench.py           # RTF 基准（perf）
.venv/Scripts/python bench/bench.py verify    # 4s 长块 RTF + 非静音校验
.venv/Scripts/python bench/bench.py shapes    # 不同时长是否重编译（约 5 分钟）
.venv/Scripts/python -m mrtlib.batch plan.json --dry-run   # 批量计划预估
```

## MCP 工具

| 工具 | 用途 |
|---|---|
| `mrt_status` | 后端、实测 RTF 常数、可用 checkpoint、输出目录 |
| `mrt_warmup(model)` | 预先加载 + 付清首次 JIT，之后单条只剩 `duration × RTF` |
| `mrt_estimate(duration_s, model)` | 预估耗时（未加载时含加载时间） |
| `mrt_generate(prompt, duration_s, model, temperature, top_k, name)` | 单条生成 → `{path, rtf, timings}` |
| `mrt_batch_generate(items, model)` | **小批量**；预估超 15 分钟直接拒绝并指向 CLI |
| `mrt_list_outputs()` | 已生成 wav 列表 |

prompt 用英文风格描述，如 `"calm ambient forest, sparse piano"`。生成产物落在 `mcp/outputs/`（gitignored）。参数非法或超出预算时，工具**返回** `{"error": ..., "max_duration_s": ...}` 而不是抛错——mcp 2.x 会把异常压成 "Error executing tool"，客户端看不到原因。

### 内容包批量（10h 级生产走这里，不走 MCP）

```bash
cd mrt-toolkit
.venv/Scripts/python -m mrtlib.batch plan.json --dry-run     # 只出估算，不加载模型
.venv/Scripts/python -m mrtlib.batch plan.json --limit 2     # 先试 2 条
.venv/Scripts/python -m mrtlib.batch plan.json               # 正式跑；Ctrl-C 安全，可续跑
```

`plan.json`：数组或 `{"model", "out_dir", "items": [{prompt, duration_s, name}]}`。每出一条即原子写一次 manifest，重跑同一命令自动跳过已完成项；单进程只加载一次模型。schema 见 `docs/design.md` 附录 A。

### 客户端接入

```bash
# Claude Code
claude mcp add magenta-rt -- /abs/path/mrt-toolkit/.venv/Scripts/python.exe /abs/path/mrt-toolkit/mcp/server.py

# Hermes
hermes mcp add magenta-rt -- python /abs/path/mrt-toolkit/mcp/server.py
```

Cursor / 其他 MCP 客户端（`.cursor/mcp.json` 等）：`command` 指向仓库 venv 的 python，`args` 指向 `mcp/server.py`。

## 踩坑（详见 skill/SKILL.md）

- JAX 后端要 `checkpoints/*.safetensors`（raw），MLX 的 `.mlxfn` 不适用。
- HF 直连易卡死 → `HF_ENDPOINT=https://hf-mirror.com`，`curl -C -` 断点续传。
- `mcp` 2.x：FastMCP 改名 `MCPServer`；结果字段 snake_case（`server_info`）。
- 生成吃满全部 CPU 线程，勿与游戏并跑（限速方案见 `docs/design.md` §6.2）。
- 部署结论：实时流式仅 Apple Silicon；Windows 走「内容包预生成 + 后台生成接管」（分钟级接管）。
- 长批量用 `mrtlib.batch`：MCP 调用活不过 10 小时，且进程被杀不会续跑。
- RTF 对机器状态敏感：换硬件/限线程/热降频后必须重跑 `bench.py perf` 更新 `mrtlib/core.py` 的常数。

## 许可

本仓库代码 [MIT](LICENSE) © 2026 Song Li。

不包含模型权重：`magenta-rt` 上游仓库为 Apache-2.0，权重许可以 HuggingFace 模型卡（`google/magenta-realtime-2`）为准（第三方报道称 CC BY 4.0，商用发行前需逐一确认）。
