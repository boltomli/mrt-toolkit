# mrt-toolkit

Magenta RealTime 2（MRT2）本地音乐生成工具集：**MCP 服务端**（LLM/Agent 直接调用本地生成）+ **skill** + **设计方案** + **基准脚本**。

实测（8C/16T x86-64 CPU，JAX CPU 后端，`mrt2_small` 230M）：**RTF ≈ 6.5** —— 1 秒音频需 6.5 秒算力；模型加载 15s；MusicCoCa 热态嵌入 0.42s。**非实时**：60s 片段 ≈ 6.5 分钟，96 条内容包 ≈ 10 小时（过夜）。

## 结构

```
mrt-toolkit/
├── mcp/
│   ├── server.py        # MCP 服务端（stdio；mcp 2.x MCPServer）
│   └── test_client.py   # 端到端冒烟测试（握手→列工具→估时→生成→批量→列输出）
├── skill/SKILL.md       # Agent skill（本地生成用法与踩坑）
├── docs/design.md       # 方案：可行性、部署形态、架构、生产流程、实测、风险
└── bench/bench.py       # perf 基准（加载/嵌入/稳态 RTF/换 prompt）+ verify（输出校验）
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
.venv/Scripts/python mcp/test_client.py       # 期望末行 MCP TEST OK（约 1 分钟）
.venv/Scripts/python bench/bench.py           # RTF 基准（perf）
.venv/Scripts/python bench/bench.py verify    # 4s 长块 RTF + 非静音校验
```

## MCP 工具

| 工具 | 用途 |
|---|---|
| `mrt_status` | 后端、实测 RTF 常数、可用 checkpoint、输出目录 |
| `mrt_estimate(duration_s, model)` | 预估耗时（未加载时含模型加载时间） |
| `mrt_generate(prompt, duration_s, model, temperature, top_k, name)` | 单条生成 → `{path, rtf, timings}` |
| `mrt_batch_generate(items, model)` | JSON 数组批量（内容包生产），逐条报告失败项不中断 |
| `mrt_list_outputs()` | 已生成 wav 列表 |

prompt 用英文风格描述，如 `"calm ambient forest, sparse piano"`。生成产物落在 `mcp/outputs/`（gitignored）。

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

## 许可

本仓库代码 [MIT](LICENSE) © 2026 Song Li。

不包含模型权重：`magenta-rt` 上游仓库为 Apache-2.0，权重许可以 HuggingFace 模型卡（`google/magenta-realtime-2`）为准（第三方报道称 CC BY 4.0，商用发行前需逐一确认）。
