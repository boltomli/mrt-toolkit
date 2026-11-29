---
name: magenta-rt-local-music
description: Use when generating local music with magenta-rt or its MCP.
version: 1.1.0
author: Song Li
license: MIT
metadata:
  hermes:
    tags: [music, generation, mcp, magenta]
    related_skills: [native-mcp]
---

# magenta-rt local music generation

Local Magenta RealTime 2 setup (JAX CPU backend, `mrt2_small` 230M).

## When to Use

- Generating music clips or batch content packs via the local MCP server (`mcp/` in this repo).
- Debugging magenta-rt install / download / generation issues (RTF, checkpoints, HF downloads).
- Questions about local generation performance or the game-music integration design.

## Locations

- Repo (source of truth): `mrt-toolkit/` — `mcp/server.py`, `mcp/test_client.py`, `bench/bench.py`, `docs/design.md`, `skill/SKILL.md`; venv at repo root.
- Models (shared, `MAGENTA_HOME` override): `~/Documents/Magenta/magenta-rt-v2/` (`checkpoints/`, `models/`, `resources/`).
- Smoke test: `cd <repo> && .venv/Scripts/python mcp/test_client.py` (expect last line `MCP TEST OK`).

## Measured performance (8C/16T x86-64 CPU, 16GB RAM)

- RTF ≈ 6.5 (1s audio = 6.5s compute); model load 15s; warm MusicCoCa embed 0.42s.
- NOT realtime on CPU. 60s clip ≈ 6.5 min; 96-clip content pack ≈ 10 h overnight.
- Realtime streaming is Apple Silicon (MLX) only; WSL2 rejected as a deployment target for games.

## Generate (Python)

```python
from magenta_rt import MagentaRT2Jax
from magenta_rt.config import MUSICCOCA

mrt = MagentaRT2Jax(size="mrt2_small")
emb = mrt.embed_style("calm ambient forest", use_mapper=True)
wav, _ = mrt.generate(conditioning={MUSICCOCA.key: emb}, frames=25 * duration_s,
                      cfg_scales={"musiccoca": 3.0, "notes": 0.1, "drums": 1.0})
wav.write(str(path))  # 48kHz stereo
```

## MCP tools

`mrt_status`, `mrt_estimate(duration_s, model)`, `mrt_generate(prompt, duration_s, model, temperature, top_k, name)`, `mrt_batch_generate(items, model)` (JSON array; per-item failures reported, batch continues), `mrt_list_outputs`. Outputs: `mcp/outputs/*.wav` (gitignored); existing files are never overwritten.

## Pitfalls

- **JAX needs raw checkpoints** (`checkpoints/mrt2_small.safetensors`), not `.mlxfn` (MLX-only export). Missing file → `FileNotFoundError` from safetensors.
- **HF direct download can stall**; use `HF_ENDPOINT=https://hf-mirror.com` and `curl -C -` resume. `mrt models download` (mlxfn) works direct, `mrt checkpoints download` may hang.
- **mcp 2.x**: FastMCP renamed to `MCPServer` (`mcp.server.mcpserver`); result fields are snake_case (`server_info`); `@mcp.tool()` returns the original function, so it stays directly callable.
- CPU generation saturates all threads — never run alongside a game without throttling (`docs/design.md` §6.2).
- Design/benchmarks/risks: `docs/design.md`; run `bench/bench.py` after changing hardware or model size.
