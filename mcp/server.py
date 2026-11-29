"""Magenta RealTime 2 MCP server — local music generation tools for LLM dev agents.

Stdio transport, wraps ``magenta-rt`` (JAX CPU backend, ``mrt2_small`` by default).

Run:  python mcp/server.py
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)

DEFAULT_MODEL = "mrt2_small"

# Measured on an 8C/16T x86-64 laptop CPU, JAX CPU backend, mrt2_small.
# RTF = seconds of compute per second of audio; see docs/design.md §8.
RTF = {"mrt2_small": 6.5}
MODEL_LOAD_S = 15.0
EMBED_S = 1.0  # warm MusicCoCa text embed (measured 0.42s)
FRAMES_PER_S = 25  # 25 SpectroStream frames = 1s @ 48kHz
CFG_SCALES = {"musiccoca": 3.0, "notes": 0.1, "drums": 1.0}

MAX_DURATION_S = 600.0

mcp = MCPServer("magenta-rt")

_model_lock = threading.Lock()  # guards _state and lazy loading
_gen_lock = threading.Lock()  # one generation at a time (model is not re-entrant)
_state: dict[str, Any] = {"mrt": None, "model": None, "load_s": None}


def _load_model(model: str):
    """Lazily load (and cache) the JAX model. First call pays load + JIT."""
    with _model_lock:
        if _state["mrt"] is None or _state["model"] != model:
            from magenta_rt import MagentaRT2Jax

            started = time.perf_counter()
            _state["mrt"] = MagentaRT2Jax(size=model)
            _state["load_s"] = round(time.perf_counter() - started, 1)
            _state["model"] = model
        return _state["mrt"]


def _slug(text: str, limit: int = 40) -> str:
    """Filesystem-safe short name derived from a prompt."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:limit].rstrip("-") or "clip"


def _check_duration(duration_s: float) -> float:
    if not 0.1 <= duration_s <= MAX_DURATION_S:
        raise ValueError(
            f"duration_s must be in (0.1, {MAX_DURATION_S}], got {duration_s}"
        )
    return float(duration_s)


def _output_path(name: str, duration_s: float) -> Path:
    """Unique wav path — never overwrite an existing clip."""
    stem = f"{name or 'clip'}_{int(round(duration_s))}s"
    path, suffix = OUT_DIR / f"{stem}.wav", 1
    while path.exists():
        suffix += 1
        path = OUT_DIR / f"{stem}_{suffix}.wav"
    return path


def _generate(
    prompt: str,
    duration_s: float = 30.0,
    model: str = DEFAULT_MODEL,
    temperature: float = 1.3,
    top_k: int = 40,
    name: str = "",
) -> dict[str, Any]:
    """Generate one clip and return its report (shared by the MCP tools)."""
    from magenta_rt.config import MUSICCOCA

    if not prompt.strip():
        raise ValueError("prompt must not be empty")
    duration_s = _check_duration(duration_s)

    mrt = _load_model(model)
    # Generation mutates model state: serialize to keep concurrent tool calls safe.
    with _gen_lock:
        started = time.perf_counter()
        embedding = mrt.embed_style(prompt, use_mapper=True)
        embed_s = time.perf_counter() - started

        started = time.perf_counter()
        wav, _ = mrt.generate(
            conditioning={MUSICCOCA.key: embedding},
            frames=int(duration_s * FRAMES_PER_S),
            temperature=temperature,
            top_k=top_k,
            cfg_scales=CFG_SCALES,
        )
        generate_s = time.perf_counter() - started

        path = _output_path(name or _slug(prompt), duration_s)
        wav.write(str(path))

    return {
        "path": str(path),
        "prompt": prompt,
        "model": model,
        "audio_s": round(duration_s, 1),
        "embed_s": round(embed_s, 1),
        "generate_s": round(generate_s, 1),
        "rtf": round(generate_s / duration_s, 2),
    }


def _estimate(duration_s: float, model: str) -> dict[str, Any]:
    rtf = RTF.get(model)
    loaded = _state["model"] == model
    load_s = 0.0 if loaded else MODEL_LOAD_S
    report: dict[str, Any] = {
        "audio_s": round(duration_s, 1),
        "model": model,
        "model_loaded": loaded,
        "embed_s": EMBED_S,
    }
    if rtf is None:
        report |= {"model_load_s": load_s, "generate_s": None, "total_s": None}
        report["note"] = (
            f"no RTF measured for {model!r}; run bench/bench.py to calibrate"
        )
    else:
        report |= {
            "model_load_s": load_s,
            "generate_s": round(duration_s * rtf, 1),
            "total_s": round(load_s + EMBED_S + duration_s * rtf, 1),
            "rtf": rtf,
            "realtime": rtf < 1.0,
        }
    return report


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
        {
            "model_loaded": _state["mrt"] is not None,
            "model": _state["model"],
            "last_load_s": _state["load_s"],
            "backend": "jax-cpu",
            "measured_rtf": RTF,
            "model_load_s": MODEL_LOAD_S,
            "output_dir": str(OUT_DIR),
            "available_checkpoints": checkpoints,
            "note": "RTF = seconds of compute per second of audio. A model without a measured "
            "RTF still works; fetch more checkpoints with: mrt checkpoints download <name>",
        },
        ensure_ascii=False,
    )


@mcp.tool()
def mrt_estimate(duration_s: float = 30.0, model: str = DEFAULT_MODEL) -> str:
    """Estimate wall-clock time to generate a clip (unloaded model also pays load time)."""
    return json.dumps(_estimate(_check_duration(duration_s), model), ensure_ascii=False)


@mcp.tool()
def mrt_generate(
    prompt: str,
    duration_s: float = 30.0,
    model: str = DEFAULT_MODEL,
    temperature: float = 1.3,
    top_k: int = 40,
    name: str = "",
) -> str:
    """Generate one music clip from an English style/genre/mood prompt.

    Returns JSON with the wav path and actual timing. CPU-only: expect ~6.5x realtime
    for mrt2_small (a 30s clip takes ~3.5 min) — use short durations while iterating.
    """
    return json.dumps(
        _generate(prompt, duration_s, model, temperature, top_k, name),
        ensure_ascii=False,
    )


@mcp.tool()
def mrt_batch_generate(items: str, model: str = DEFAULT_MODEL) -> str:
    """Generate many clips in one call (content-pack production).

    items: JSON array of {"prompt": "...", "duration_s": 60, "name": "forest_night_calm"}.
    Clips are generated sequentially; failures are reported per item and do not abort
    the batch. On CPU budget ~6.5 min per 60s clip — for overnight runs, not interactive.
    """
    parsed = json.loads(items)
    if not isinstance(parsed, list) or not parsed:
        raise ValueError("items must be a non-empty JSON array")

    clips: list[dict[str, Any]] = []
    for index, item in enumerate(parsed):
        if not isinstance(item, dict) or not item.get("prompt"):
            clips.append(
                {"index": index, "error": "item must be an object with a prompt"}
            )
            continue
        try:
            clips.append(
                _generate(
                    prompt=item["prompt"],
                    duration_s=float(item.get("duration_s", 30)),
                    model=model,
                    temperature=float(item.get("temperature", 1.3)),
                    top_k=int(item.get("top_k", 40)),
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
        for path in sorted(OUT_DIR.glob("*.wav"))
    ]
    return json.dumps(
        {"dir": str(OUT_DIR), "count": len(files), "files": files}, ensure_ascii=False
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
