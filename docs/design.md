# MRT2 游戏配乐方案（设计 + 生产流程）

> 模型：Magenta RealTime 2（`magenta-rt` 2.x，`mrt2_small` 230M / `mrt2_base` 2.4B）。
> 本文合并了「可行性分析」与「生产/集成流程」，实测数据见 §8，工具见仓库 `mcp/`、`mrtlib/` 与 `bench/`。
> 尚未收敛的决策集中在 **§12 待定项（TBD）**，正文用 `TBD-x` 交叉引用。

---

## 1. 结论（TL;DR）

| 能力 | 现状 |
|---|---|
| 本地部署 / 开放权重 | ✅ 上游仓库 Apache-2.0；权重许可以 HF 模型卡为准（商用前确认） |
| 文本 + 音频双通道条件 | ✅ MusicCoCa 支持 text prompt 与参考音频嵌入，可热切换 |
| 实时流式（生成快于播放） | ⚠️ 仅 Apple Silicon（MLX + C++ `magentart::core`）；x86 + JAX **不实时** |
| Windows 原生 GPU 推理 | ❌ JAX 无 Windows CUDA wheel；WSL2 CUDA 为 experimental，且不是可发行的游戏运行环境 |
| 离线 / 批量生成 | ✅ CPU 可跑：`mrt2_small` 实测 RTF ≈ 6.5（1s 音频需 6.5s 算力） |
| 2.4B（`mrt2_base`）质量路线 | ⚠️ **未标定（TBD-1）**：无 RTF、无内存画像；fp32 权重约 9.6GB，16GB 参考机能否跑需实测 |

**因此：Windows 游戏不能"进程内实时跑模型"。** 集成形态只能是外部化推理，且以**预生成内容包为主、后台生成增强为辅**（形态 A + D，见 §2）。

---

## 2. 部署形态

| 形态 | 说明 | 用途 |
|---|---|---|
| **A 预生成内容包** | 开发机对状态空间覆盖式生成 → Opus 打包随游戏发行；运行时选段 + 交叉淡化 + 参数化处理 | 发行保底，零运行时依赖、可质检、可过审 |
| **B 局域网 Mac 实时流式** | Apple Silicon 跑 MRT2 流式，Windows 游戏经网络拉 PCM | 开发/演示期验证「状态 → prompt → 音乐」全链路 |
| **D 预生成 + 后台生成接管** | 切换瞬间播预生成片段（0 延迟），同时后台为新状态生成专属片段，完成后在小节边界无缝接管 | 发行时的个性化增强（**分钟级**接管延迟可接受） |

已否决：WSL2 + CUDA 作为随游戏发行的运行时（不能要求玩家安装 WSL2 / CUDA）。GPU 加速仅保留「开发机内容生产加速」这一用途。

**发行组合 = A（保底）+ D（增强）**，B 只用于开发期。路线：

| 阶段 | 内容 | 状态 |
|---|---|---|
| P0 | 跑通 B 的全链路 demo（Mac 流式） | 未开始 |
| P1 | A 的内容包管线（状态聚类 → 词库 → 批量 → 试听 → 打包） | **部分**：批量与 manifest 增量已可用（`mrtlib/batch.py`），词库/聚类/试听未固化（TBD-9） |
| P2 | D 的后台生成接管（sidecar） | 未开始（运行期接口未实现，TBD-3） |

---

## 3. 架构

游戏侧只做两件事：**上报状态**、**消费音频**；模型逻辑全部在独立的配乐服务进程。

```
┌──────────────────────── 游戏进程 ────────────────────────┐
│ ① GameState Adapter ──事件流──▶ ② Prompt Composer         │
│ ④ 音频消费端（环形缓冲 / FMOD·Wwise 自定义源）◀──PCM──┐   │
└──────────────────────┬────────────────────────────────┼───┘
                       │ IPC（named pipe / localhost WS）│
┌──────────────────────▼────────────────────────────────┴───┐
│ ③ Music Server（sidecar 进程）                             │
│    推理（magenta-rt）· 任务队列 · 持久缓存 · 资源治理      │
└────────────────────────────────────────────────────────────┘
```

设计原则：

- **控制面 / 音频面分离**：状态与 prompt 走小消息，PCM 走大块流，任一端挂掉另一端可独立降级。
- **游戏永不阻塞等音乐**：允许 1~2s 预读；断供时无缝切预生成备胎。
- **配乐服务可替换**：A / B / D 对游戏暴露同一套接口，切换只是配置差异。

---

## 4. 组件

### 4.1 GameState（游戏内）

把游戏进展翻译成结构化状态，而不是截帧丢给模型：

```json
{ "scene": "forest_night", "phase": "exploration", "progress": 0.42,
  "intensity": 0.6, "threat": "low", "bpm_hint": 120, "ts": 0 }
```

事件驱动 + 1~2s 节流采样双通道，避免逐帧上报。截帧 + VLM 描述当作**可选兜底**，仅在状态不可枚举（回放 / 观战 / UGC）时使用：延迟 0.5~2s，且截帧可能含 UI 与玩家信息。

### 4.2 Prompt Composer（状态 → 音乐语义）

| 状态 | 映射 |
|---|---|
| `phase` | 词表替换：exploration → `calm ambient forest, sparse piano`；combat → `driving percussion, tense strings` |
| `progress` | 分幕词库（0~⅓ / ⅓~⅔ / ⅔~1） |
| `threat` | 维度拼接：`+ dark brooding undertone` |
| `intensity` | 走**生成/DSP 参数**（密度、能量、音量），不改 prompt 文本 |

防抖（关键）：

- 滞回：状态稳定 N 秒才换 prompt，避免阈值附近抖动。
- 只在小节/段落边界换 prompt（服务端维护节拍网格），边界处 0.5~2s 交叉淡化。
- 换 prompt 频率上限（如 ≥8s 一次）；战斗内只允许连续参数变化。

### 4.3 Music Server（sidecar）

职责：模型生命周期（加载 ~15s + JIT，藏进加载屏）、任务队列（当前状态 + 预测状态两个槽位，取消/合并/优先级）、持久缓存（`hash(prompt+model+params+duration)` → wav，跨存档复用）、音频供给（48kHz 立体声 PCM 分块）、资源治理（线程限制 / 优先级 / pause-resume）、观测（水位、RTF、降级标记）。

IPC 契约（带版本号、幂等、心跳超时自动降级重连）。**注：以下为设计意图，尚未实现**；契约版本号取值、PCM 块大小/采样格式、心跳超时秒数均未定（TBD-3）。

| 接口 | 方向 | 说明 |
|---|---|---|
| `UpdateState(state)` / `SetPrompt(text)` | 游戏 → 服务 | 结构化状态，或 prompt 旁路 |
| `PullAudio(n)` / 流订阅 | 服务 → 游戏 | PCM 分块，游戏侧环形缓冲消费 |
| `Pause()` / `Resume()` / `SetPriority()` | 游戏 → 服务 | 资源治理（§6.2） |
| `GetStatus()` | 游戏 → 服务 | 水位、RTF、降级、缓存命中率 |
| `EnqueueGenerate(prompt, duration)` | 游戏 → 服务 | 显式预取（预测逻辑可放任一侧） |

与 MCP 的分工：`mrt-toolkit` MCP 是**开发期**工具（人/LLM 调，产内容包、调词库）；Music Server 是**运行期**（游戏调）。

已实现的部分：生成核心 `mrtlib/core.py`（加载/常驻/计时/命名/`hash(prompt+model+params+duration)` key），MCP 与 CLI 共用同一实现。运行期 sidecar 直接 import 它就能复用同一套语义，不必重写（TBD-3）。

尚未实现的部分：队列、取消、优先级、pause-resume、PCM 供给——这些在 MCP 侧**不做**，因为 MCP 工具是同步阻塞调用，与运行期调度语义不同。

### 4.4 音频消费端（游戏内）

- 有 FMOD / Wwise：服务输出 PCM 灌入自定义源，复用 bus、ducking、混响、节拍同步。**推荐**。
- 裸 AudioSource：双缓冲拉取 + 淡化，自行处理 ducking。
- 层结构：bed（内容包常驻 loop）+ intensity 层 + 一次性 stinger（死亡 / Boss 登场 / UI）。
- ducking 永远在引擎侧（音乐独立 bus，SFX/对白侧链压限）。

---

## 5. 离线生产（内容包）

| # | 步骤 | 要点 |
|---|---|---|
| 1 | 状态聚类 | scene × phase ≈ 8×4 = 32 聚类，intensity 分 2~3 档 |
| 2 | prompt 词库 | 每聚类 2~3 条英文风格描述 → 共 64~96 条（运行时复用同一词库）。**词库本体尚未产出（TBD-9）** |
| 3 | 批量生成 | `python -m mrtlib.batch plan.json`（可续跑，见 §5.1）。CPU RTF 6.5 → 96 × 60s ≈ **10h，过夜跑** |
| 4 | 试听质检 | **必做**：模型输出不可预审，人工剔除瑕疵/跑题，缺额补产 |
| 5 | 后处理 | 响度归一（电平差 <1dB）、首尾 2~4s 交叉淡化裁 loop 点 |
| 6 | 编码打包 | Opus 128k（≈58MB/h）→ 64~96 条共 **≈100~160MB**，附 `manifest.json`（schema 见附录 A） |
| 7 | 增量更新 | manifest 记 `hash(prompt+model+params+duration)` → 词库迭代只重产变化聚类，不整包重跑（已由 `mrtlib/batch.py` 实现） |

模型口径：内容包**一律按 `mrt2_small` 出**。`mrt2_base`（2.4B）质量更好但**未标定**（无 RTF、无内存画像，fp32 权重约 9.6GB），参考机 16GB 能否跑需实测（TBD-1）——在拿到实测前不得把 base 写进产能计划。

### 5.1 CLI 批量（唯一可跑通 10h 级生产的入口）

**不要用 MCP 跑内容包。** MCP 工具是单次同步调用，96 × 60s ≈ 10h 的工作量既超过客户端超时，也无法在进程被杀后续跑。`mrt_batch_generate` 因此在预估超 15 分钟时直接拒绝，并指向 CLI。

```bash
cd mrt-toolkit
.venv/Scripts/python -m mrtlib.batch plan.json --dry-run          # 只出估算，不加载模型
.venv/Scripts/python -m mrtlib.batch plan.json --limit 2          # 先试 2 条
.venv/Scripts/python -m mrtlib.batch plan.json                    # 正式跑，Ctrl-C 安全
.venv/Scripts/python -m mrtlib.batch plan.json --retry-failed     # 重试失败项
```

`plan.json` 是数组或 `{"model", "out_dir", "items": [...]}`，每条 `{prompt, duration_s, name}`。行为保证：

- **每出一条就写一次 manifest**（原子写），进程被杀/断电后重跑同一命令自动跳过已完成项。
- **key = hash(prompt+model+params+duration)**：同一条重复出现只产一份；改 temperature 算新条目。
- **进程内只加载一次模型**（常驻），批量不会每段音频重付加载/JIT。
- 默认输出目录与 MCP 相同（`mcp/outputs/`，gitignored），可用 `--out` 改。

---

## 6. 运行时集成

### 6.1 三类参数，三条链路（不要混）

| 类型 | 例子 | 路径 | 延迟 |
|---|---|---|---|
| 换风格（prompt） | 场景 / 阶段切换 | 先播内容包同状态片段顶上；后台生成完成后按小节边界接管 | 出声 0~2s，接管分钟级 |
| 连续参数 | intensity、音量、滤波 | 游戏内 DSP/bus 即时生效，**不等模型** | <100ms |
| 瞬时事件 | 死亡、Boss、UI | 预生成 stinger | 0 |

配套：预测预取（`progress` 趋势提前排队）、队列上限 2（当前 + 预测）、prompt 变化则取消旧任务。

### 6.2 防卡播放 与 防抢资源

```
音频回调线程 ──只读──▶ 环形缓冲 ◀──写入── 生成线程（异步）
                          └ 水位过低 → 切内容包 loop（三级兜底）
```

- **音频线程零等待**：回调只读缓冲，生成/解码/IO 全在工作线程；预读 1~2 个块。
- **三级兜底永不静音**：生成片段 → 同状态内容包 loop → 通用 fallback loop。
- **验收演练**：播放中强杀 Music Server，游戏必须只有一次无缝淡化。**尚未演练（TBD-4）**。

| 手段 | 做法 |
|---|---|
| 独立进程 | 优先级 BELOW_NORMAL，崩了不影响游戏 |
| 限线程 | JAX intra-op 线程上限 + 进程亲和性（游戏/生成分核） |
| 主动让路 | 性能敏感期 `Pause()`，结束 `Resume()` |
| 接受代价 | 限速后 RTF 恶化（预期 8~12×，**未实测** TBD-2）→ 60s 片段 6.5 → 8~10 分钟，仍在分钟级预算内 |
| 低配开关 | 关闭后台生成 = 纯内容包模式（功能完整） |

---

## 7. 延迟预算

| 环节 | 预算 |
|---|---|
| 状态采样 + 上报 | 50~100ms（节流/事件驱动时更低） |
| Prompt Composer | <10ms |
| MusicCoCa 嵌入（热） | 0.42s（实测） |
| 换 prompt 的生成代价 | 6.5s / 秒音频（CPU 实测） |
| 预读缓冲 | 1~2s |
| **玩家感知「状态变化 → 音乐变化」** | 内容包即时（0~2s）；后台接管分钟级，预测预取常把它提前到 0 |

即：这不是「按键切歌」，而是「氛围随进展平滑演化」。秒级事件必须走预生成 stinger。

---

## 8. 实测数据（Windows 11 / 8C16T x86-64 / 16GB RAM / JAX CPU / `mrt2_small`）

方法：`MagentaRT2Jax.generate()` 流式续写（state 传递），25 帧 = 1s @48kHz；脚本 `bench/bench.py`。
**本表仅 `mrt2_small` 有效**；`mrt2_base` 未标定（TBD-1）。

| 指标 | 实测 |
|---|---|
| 模型加载（一次性） | 15.0 s |
| MusicCoCa 嵌入（冷 / 热） | 2.64 s / **0.42 s** |
| 首次生成（含 JIT） | 2.0 s / 0.2s 音频 |
| 稳态 1s 块 ×3 | 6.73 / 6.51 / 6.52 s → **RTF ≈ 6.5** |
| 4s 长块 | 24.84 s → RTF ≈ 6.2（长块无明显摊薄） |
| 输出验证 | 48kHz 立体声，RMS ≈0.032（-30dBFS）、peak 0.245，非静音 ✅ |

结论：CPU 连准实时都做不到（要不中断需 6.5× 预读，音乐永远落后 6s 以上）；但作**离线产能**可用（60s 素材 ≈ 6.5 分钟，通宵 ≈ 400+ 分钟素材）。

> **复测要求**：换硬件、换模型尺寸、或改了 JAX 线程数/限速之后，必须重跑 `bench.py perf`
> 并更新本表；测时机器需空闲，且记录是否热降频（同一机器不同时段差 1.5× 是见过的）。
> 另存 `bench.py shapes`：对 25/100/250 帧各跑两次，第二次明显不变快即说明改变时长不会重新 JIT
> （估时可按 `duration × RTF` 线性外推）——该项尚未在干净环境下标定（TBD-7）。

---

## 9. 风险与验证项

| # | 风险 | 兜底 |
|---|---|---|
| 1 | 运行时算力不足（已实测 CPU 无法实时） | 形态 A + D |
| 2 | prompt 切换导致音乐跳变 | 滞回 + 小节边界 + 交叉淡化；P0 做 10 次连续切换听测 |
| 3 | 生成「游戏感」不足 | 迭代词库；audio prompt 用参考混音锚定风格 |
| 4 | 权重许可不满足商用 | 发行前核对 HF 模型卡，必要时换用/自训 |
| 5 | 生成断供（RTF 抖动、驱动问题） | 水位监控 + 无缝切内容包 loop |
| 6 | 230M 速度 vs 2.4B 质量 | **未验证（TBD-1）**：base 无 RTF、无内存画像（fp32 权重约 9.6GB）。标定前内容包一律用 small |
| 7 | 长跑内存/状态累积 | 4h soak test；段落边界重开生成会话 |
| 8 | 后台生成抢 CPU 抢帧 | 限线程 + 降优先级；接管延迟容忍分钟级 |
| 9 | 长时间工具调用不可交付（单次 MCP 调用拖 10h） | MCP 工具超 15 分钟预估就拒绝；生产走 `mrtlib/batch.py`（manifest 续跑）（TBD-10） |

---

## 10. 验收清单

> 状态：本节条目均为**目标**，尚未逐条验收。标注 TBD 的项见 §12。

生产：一晚（≈10h）产出 ≥96 条通过试听片段；归一后电平差 <1dB 且 loop 无接缝；内容包 ≤200MB；manifest 增量可用（✅ 已可用：重跑同一 plan 时已完成项自动跳过）。

运行时：场景切换 0~2s 出声、后台 ≤10 分钟无缝接管；连续参数 <100ms；强杀 server / 断供演练游戏无感（TBD-4 未演练）；限速下 Boss 战帧率无可感影响（TBD-2 未限速实测）。

服务：心跳超时降级 → 重连恢复；二周目重复场景缓存命中 0 等待；低配模式纯内容包完整可玩（TBD-3 未实现运行期接口）。

---

## 11. 许可

本仓库代码 MIT（© 2026 Song Li），不含模型权重。上游 `magenta-rt` 仓库为 Apache-2.0；权重在 HuggingFace（`google/magenta-realtime-2`），许可以模型卡为准（第三方报道称 CC BY 4.0，与上游代码许可不同）。商用发行前逐一确认。

---

## 12. 待定项（TBD）

未收敛的设计决策集中在这里，正文用 `TBD-x` 交叉引用。闭环后改成 ✅ 并保留记录（不删行，避免编号漂移）。

| ID | 位置 | 内容 | 阻塞什么 | 状态 |
|---|---|---|---|---|
| TBD-1 | §1 §5 §9 | `mrt2_base` 无 RTF、无内存占用实测（fp32 权重约 9.6GB；16GB 机能否跑未验证） | “内容包用 base” 的质量路线 | **待测**（需大内存机器；标定前按 small 执行） |
| TBD-2 | §6.2 §9 | 限速（8~12×）后的 RTF 恶化为预估，未实测 | 低配阈值、Boss 战帧率承诺 | 待测 |
| TBD-3 | §4.3 | 运行期 sidecar 未实现；契约版本号、PCM 块大小/采样格式、心跳超时秒数未定 | 形态 D（后台接管） | 待实现 |
| TBD-4 | §6.2 §10 | “强杀 server 无缝降级” 演练未做 | 运行时验收 | 未演练 |
| TBD-5 | §9 #7 | 4h soak test（长跑内存/状态累积）未做 | 长时段稳定性 | 未做 |
| TBD-6 | §5 附录 A | manifest schema 已有 v1 实现（`mrtlib/batch.py`），是否作为正式契约冻结 | 跨工具兼容 | 草案可用 |
| TBD-7 | §8 | 不同时长是否触发重新 JIT（决定估时能否线性外推） | 混合时长批量的估时精度 | 待测（`bench.py shapes` 已就绪，需干净环境跑） |
| TBD-8 | §7 §8 | 嵌入耗时常数不一致：代码取 1.0s（保守），实测 0.42s；首次（冷）嵌入更高 | 预估精度 | 待决策（是否按冷/热分档） |
| TBD-9 | §5 步骤2 | 64~96 条 prompt 词库未产出（状态→风格词表） | 内容包生产第一步 | 未开始 |
| TBD-10 | §5.1 | MCP 单次调用预算：`MAX_DURATION_S = 180s`（≈20 分钟算力），批量预算 15 分钟 | 超长片段的交付方式 | 已生效，阈值可调 |

---

## 附录 A. manifest schema（v1，已实现）

由 `mrtlib/batch.py` 写入，与运行时缓存设计（§4.3 持久缓存）同构：`key = hash(prompt+model+params+duration)`。

```json
{
  "version": 1,
  "model": "mrt2_small",
  "out_dir": "mcp/outputs",
  "items": {
    "4d23757785b3": {
      "status": "ok",
      "prompt": "calm ambient forest, sparse piano",
      "name": "forest_night_calm",
      "model": "mrt2_small",
      "audio_s": 60.0,
      "embed_s": 0.5,
      "generate_s": 402.1,
      "rtf": 6.7,
      "temperature": 1.3,
      "top_k": 40,
      "key": "4d23757785b3",
      "path": "mcp/outputs/forest_night_calm_60s.wav",
      "completed_at": "2026-11-29T18:20:00Z",
      "error": null
    }
  }
}
```

约定：`status ∈ {ok, failed}`；`ok` 且文件存在且非空才算完成（文件被删则自动重产）；`failed` 默认跳过，`--retry-failed` 重试；写入是原子的（tmp + replace），断电不会损坏续跑状态。

与内容包 `manifest.json` 的关系：本 schema 记录**生成事实**（可重产），发行包还需 state → 片段映射与归一/裁切参数（§5 step 6），那层尚未定义（TBD-6）。
