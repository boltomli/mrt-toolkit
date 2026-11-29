"""Magenta RealTime 2 MCP server — local music generation tools for LLM dev agents.

Stdio transport, wraps ``magenta-rt`` (JAX CPU backend, ``mrt2_small`` by default).
This is the *dev-time* surface (design.md §4.3): interactive single clips and small
batches. Full content packs (≈10 h) go through ``python -m mrtlib.batch`` instead,
because no MCP client survives a call that long.

Generation logic lives in ``mrtlib/core.py`` so the future runtime sidecar can
import the same implementation (design.md §4.3, §12 TBD-3).

Run:  python mcp/server.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Allow `python mcp/server.py` (repo root is not on sys.path when run as a script).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from mrtlib import core  # noqa: E402

mcp = MCPServer("magenta-rt")


def _error(message: str, **extra: Any) -> str:
    """Return a validation failure as a normal tool result.

    mcp 2.x turns a raised exception into a bare "Error executing tool <name>" and
    keeps the real message in the server log only, which tells an LLM nothing. A
    JSON ``error`` payload survives to the client and stays actionable.
    """
    return json.dumps({"error": message} | extra, ensure_ascii=False)


@mcp.tool()
def mrt_status() -> str:
    """Server status: loaded model, measured RTF constants, output dir, available checkpoints."""
    from magenta_rt import paths

    ckpt_dir = paths.magenta_home() / "checkpoints"
    checkpoints = (
        sorted(p.name for p in ckpt_dir.glob("*.safetensors"))
        if ckpt_dir.exists()
        else []
    )
    return json.dumps(
        core.state()
        | {
            "backend": "jax-cpu",
            "measured_rtf": core.RTF,
            "model_load_s": core.MODEL_LOAD_S,
            "max_duration_s": core.MAX_DURATION_S,
            "mcp_call_budget_s": core.MCP_CALL_BUDGET_S,
            "output_dir": str(core.OUT_DIR),
            "available_checkpoints": checkpoints,
            "note": "RTF = seconds of compute per second of audio. A model without a measured "
            "RTF still works but cannot be estimated (design.md TBD-1); fetch more "
            "checkpoints with: mrt checkpoints download <name>",
        },
        ensure_ascii=False,
    )


@mcp.tool()
def mrt_warmup(model: str = core.DEFAULT_MODEL) -> str:
    """Load the model and pay the one-time JAX JIT now, so later generates are fast.

    The model already stays resident for the life of this process; call this once at
    session start (behind a loading screen) to move the ~15 s load + first-call JIT
    off the first real generate.
    """
    return json.dumps(core.warm(model), ensure_ascii=False)


@mcp.tool()
def mrt_estimate(duration_s: float = 30.0, model: str = core.DEFAULT_MODEL) -> str:
    """Estimate wall-clock time to generate a clip (unloaded model also pays load time)."""
    try:
        duration_s = core.check_duration(duration_s)
    except ValueError as exc:
        return _error(str(exc), max_duration_s=core.MAX_DURATION_S)
    return json.dumps(core.estimate(duration_s, model), ensure_ascii=False)


@mcp.tool()
def mrt_generate(
    prompt: str,
    duration_s: float = 30.0,
    model: str = core.DEFAULT_MODEL,
    temperature: float = core.DEFAULT_TEMPERATURE,
    top_k: int = core.DEFAULT_TOP_K,
    name: str = "",
) -> str:
    """Generate one music clip from an English style/genre/mood prompt.

    Returns JSON with the wav path and actual timing, or ``{"error": ...}`` when the
    request is rejected. CPU-only: expect ~6.5x realtime for mrt2_small (a 30s clip
    takes ~3.5 min) — use short durations while iterating.
    """
    try:
        return json.dumps(
            core.generate(prompt, duration_s, model, temperature, top_k, name),
            ensure_ascii=False,
        )
    except ValueError as exc:
        return _error(str(exc), max_duration_s=core.MAX_DURATION_S)


@mcp.tool()
def mrt_batch_generate(items: str, model: str = core.DEFAULT_MODEL) -> str:
    """Generate a handful of clips in one call — NOT for full content packs.

    items: JSON array of {"prompt": "...", "duration_s": 60, "name": "forest_night_calm"}.
    Clips are generated sequentially; failures are reported per item and do not abort
    the batch. The call is refused when the estimated wall-clock exceeds the MCP call
    budget — a 96-clip pack is ~10 h, so run `python -m mrtlib.batch plan.json`
    instead (resumable, manifest-driven).
    """
    parsed = json.loads(items)
    if not isinstance(parsed, list) or not parsed:
        return _error("items must be a non-empty JSON array of clip objects")

    durations = [
        float(item.get("duration_s", 30)) for item in parsed if isinstance(item, dict)
    ]
    projected = sum(durations) * core.RTF.get(model, 0.0) + core.EMBED_S * len(parsed)
    if projected > core.MCP_CALL_BUDGET_S:
        return _error(
            f"projected {projected / 60:.0f} min of compute exceeds the "
            f"{core.MCP_CALL_BUDGET_S / 60:.0f} min MCP call budget",
            next_step="python -m mrtlib.batch plan.json",
            why="resumable, writes the manifest after every clip, survives a kill",
        )

    clips: list[dict[str, Any]] = []
    for index, item in enumerate(parsed):
        if not isinstance(item, dict) or not item.get("prompt"):
            clips.append(
                {"index": index, "error": "item must be an object with a prompt"}
            )
            continue
        try:
            clips.append(
                core.generate(
                    prompt=item["prompt"],
                    duration_s=float(item.get("duration_s", 30)),
                    model=model,
                    temperature=float(
                        item.get("temperature", core.DEFAULT_TEMPERATURE)
                    ),
                    top_k=int(item.get("top_k", core.DEFAULT_TOP_K)),
                    name=item.get("name", ""),
                )
            )
        except Exception as exc:  # keep the batch going, report the item
            clips.append({"index": index, "prompt": item["prompt"], "error": repr(exc)})

    ok = sum(1 for clip in clips if "error" not in clip)
    return json.dumps(
        {"count": len(clips), "ok": ok, "failed": len(clips) - ok, "clips": clips},
        ensure_ascii=False,
    )


@mcp.tool()
def mrt_list_outputs() -> str:
    """List generated wav files in the output directory with sizes."""
    files = [
        {"name": path.name, "mb": round(path.stat().st_size / 1e6, 2)}
        for path in sorted(core.OUT_DIR.glob("*.wav"))
    ]
    return json.dumps(
        {"dir": str(core.OUT_DIR), "count": len(files), "files": files},
        ensure_ascii=False,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
