---
name: magenta-rt-local-music
description: Use when generating local music with magenta-rt or its MCP.
version: 1.2.0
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

- Repo (source of truth): `mrt-toolkit/` — `mcp/server.py`, `mrtlib/core.py`, `mrtlib/batch.py`, `mcp/test_client.py`, `bench/bench.py`, `docs/design.md`, `skill/SKILL.md`; venv at repo root.
- Models (shared, `MAGENTA_HOME` override): `~/Documents/Magenta/magenta-rt-v2/` (`checkpoints/`, `models/`, `resources/`).
- Smoke test: `cd <repo> && .venv/Scripts/python mcp/test_client.py` (expect last line `MCP TEST OK`).

## Measured performance (8C/16T x86-64 CPU, 16GB RAM)

- RTF ≈ 6.5 (1s audio = 6.5s compute); model load 15s; warm MusicCoCa embed 0.42s.
- Load + first JIT are paid once per process, then the model stays resident (`mrt_warmup` moves that cost up front).
- NOT realtime on CPU. 60s clip ≈ 6.5 min; 96-clip content pack ≈ 10 h overnight.
- RTF is machine-state sensitive: re-run `bench/bench.py perf` after hardware/throttling changes.
- Realtime streaming is Apple Silicon (MLX) only; WSL2 rejected as a deployment target for games.

## Generate (Python)

```python
from mrtlib import core

core.warm("mrt2_small")          # optional: pay load + first JIT up front
clip = core.generate("calm ambient forest", duration_s=30)
print(clip["path"], clip["rtf"])  # 48kHz stereo wav; never overwrites
```

Raw magenta-rt calls are equivalent (`MagentaRT2Jax` + `embed_style` + `generate` +
`wav.write`), but `mrtlib.core` also gives you the shared file naming, timing, and
`hash(prompt+model+params+duration)` key used by the manifest.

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

`mrt_status`, `mrt_warmup(model)`, `mrt_estimate(duration_s, model)`,
`mrt_generate(prompt, duration_s, model, temperature, top_k, name)`,
`mrt_batch_generate(items, model)` (JSON array; per-item failures reported, batch
continues; **refused above a 15-minute estimated budget**), `mrt_list_outputs`.
Outputs: `mcp/outputs/*.wav` (gitignored); existing files are never overwritten.
Invalid input comes back as `{"error": ...}` in the tool result, not as an opaque
"Error executing tool" (mcp 2.x swallows exception messages).

## Content packs (CLI, not MCP)

A full pack is ~10 h — no MCP client survives that call, and a killed call cannot
resume. Use the CLI, which writes the manifest after every clip:

```bash
cd <repo>
.venv/Scripts/python -m mrtlib.batch examples/plan.example.json --dry-run   # estimates only
.venv/Scripts/python -m mrtlib.batch examples/plan.example.json --limit 2   # smoke 2 clips
.venv/Scripts/python -m mrtlib.batch examples/plan.example.json             # full run; Ctrl-C safe, re-run resumes
```

See `docs/design.md` §5.1 and appendix A for the plan/manifest schema.

## Pitfalls

- **JAX needs raw checkpoints** (`checkpoints/mrt2_small.safetensors`), not `.mlxfn` (MLX-only export). Missing file → `FileNotFoundError` from safetensors.
- **HF direct download can stall**; use `HF_ENDPOINT=https://hf-mirror.com` and `curl -C -` resume. `mrt models download` (mlxfn) works direct, `mrt checkpoints download` may hang.
- **mcp 2.x**: FastMCP renamed to `MCPServer` (`mcp.server.mcpserver`); result fields are snake_case (`server_info`); `@mcp.tool()` returns the original function, so it stays directly callable.
- CPU generation saturates all threads — never run alongside a game without throttling (`docs/design.md` §6.2).
- Design/benchmarks/risks/TBD list: `docs/design.md`; run `bench/bench.py` after changing hardware or model size.
- **Consuming the audio in a game engine** (ring buffer, three-level fallback, FMOD/Wwise source, ducking) is out of scope for this skill: `docs/design.md` §4.4 + §6.2.
