"""Shared MRT2 generation core — used by the dev-time MCP server and the batch CLI.

Why this module exists: ``docs/design.md`` §4.3 splits the toolkit into a *dev-time*
MCP surface (human / LLM driven) and a *runtime* game sidecar (not implemented yet,
§12 TBD-3). Both need identical model loading, timing accounting, file naming and
prompt hashing, so that logic lives here once and is imported — never copied.

The model is loaded lazily and **stays resident for the lifetime of the process**
(``_state["mrt"]``), including the one-time JAX JIT. Call :func:`warm` to pay that
cost up front instead of on the first real generate.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "mcp" / "outputs"  # gitignored; shared by MCP and CLI

DEFAULT_MODEL = "mrt2_small"
FRAMES_PER_S = 25  # 25 SpectroStream frames = 1s @ 48kHz
CFG_SCALES = {"musiccoca": 3.0, "notes": 0.1, "drums": 1.0}
DEFAULT_TEMPERATURE = 1.3
DEFAULT_TOP_K = 40

# Measured on 8C/16T x86-64 laptop CPU, JAX CPU backend, mrt2_small. design.md §8.
# RTF = seconds of compute per second of audio. Unmeasured sizes stay absent on
# purpose: mrt2_base has no RTF and no memory profile yet (design.md TBD-1).
RTF: dict[str, float] = {"mrt2_small": 6.5}
MODEL_LOAD_S = 15.0
EMBED_S = 1.0  # conservative budget; warm embed measured at 0.42s (TBD-8)

# One clip per call. 180s @ RTF 6.5 ≈ 19.5 min of compute, which is already the
# practical ceiling for a synchronous MCP tool call (design.md §12 TBD-10).
MAX_DURATION_S = 180.0
# Above this estimated wall-clock, the MCP surface refuses and points at the CLI.
MCP_CALL_BUDGET_S = 900.0

_model_lock = threading.Lock()  # guards _state and lazy loading
_gen_lock = threading.Lock()  # one generation at a time (model is not re-entrant)
_state: dict[str, Any] = {"mrt": None, "model": None, "load_s": None, "warm_s": None}


def load_model(model: str = DEFAULT_MODEL):
    """Lazily load (and keep resident) the JAX model. Repeat calls are free."""
    with _model_lock:
        if _state["mrt"] is None or _state["model"] != model:
            from magenta_rt import MagentaRT2Jax

            started = time.perf_counter()
            _state["mrt"] = MagentaRT2Jax(size=model)
            _state["load_s"] = round(time.perf_counter() - started, 1)
            _state["model"] = model
            _state["warm_s"] = None  # new model: JIT is cold again
        return _state["mrt"]


def is_loaded(model: str | None = None) -> bool:
    return _state["mrt"] is not None and (model is None or _state["model"] == model)


def state() -> dict[str, Any]:
    """Snapshot of model lifecycle state for status surfaces."""
    return {
        "model_loaded": is_loaded(),
        "model": _state["model"],
        "last_load_s": _state["load_s"],
        "warm": _state["warm_s"] is not None,
        "warm_s": _state["warm_s"],
    }


def warm(model: str = DEFAULT_MODEL, prime_s: float = 1.0) -> dict[str, Any]:
    """Load the model and pay the first-call JIT now, discarding the audio.

    Use before a batch or when a UI loading screen is already on screen.
    ``prime_s`` only affects how many frames the JIT primer renders, not what
    later calls can do.
    """
    from magenta_rt.config import MUSICCOCA

    started = time.perf_counter()
    mrt = load_model(model)
    load_s = time.perf_counter() - started
    if _state["warm_s"] is not None:
        return {
            "model": model,
            "already_warm": True,
            "load_s": round(load_s, 1),
            "warm_s": _state["warm_s"],
        }

    with _gen_lock:
        started = time.perf_counter()
        embedding = mrt.embed_style("warmup", use_mapper=True)
        mrt.generate(
            conditioning={MUSICCOCA.key: embedding},
            frames=int(prime_s * FRAMES_PER_S),
            temperature=DEFAULT_TEMPERATURE,
            top_k=DEFAULT_TOP_K,
            cfg_scales=CFG_SCALES,
        )
        _state["warm_s"] = round(time.perf_counter() - started, 1)

    return {
        "model": model,
        "already_warm": False,
        "load_s": round(load_s, 1),
        "warm_s": _state["warm_s"],
        "note": "model is now resident for this process; later generates skip load+JIT",
    }


def slug(text: str, limit: int = 40) -> str:
    """Filesystem-safe short name derived from a prompt."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return cleaned[:limit].rstrip("-") or "clip"


def check_duration(duration_s: float) -> float:
    if not 0.1 <= duration_s <= MAX_DURATION_S:
        raise ValueError(
            f"duration_s must be in (0.1, {MAX_DURATION_S}], got {duration_s}"
        )
    return float(duration_s)


def output_path(name: str, duration_s: float, out_dir: Path | None = None) -> Path:
    """Unique wav path — never overwrite an existing clip."""
    directory = Path(out_dir) if out_dir is not None else OUT_DIR
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{name or 'clip'}_{int(round(duration_s))}s"
    path, suffix = directory / f"{stem}.wav", 1
    while path.exists():
        suffix += 1
        path = directory / f"{stem}_{suffix}.wav"
    return path


def item_key(
    prompt: str,
    model: str = DEFAULT_MODEL,
    duration_s: float = 30.0,
    temperature: float = DEFAULT_TEMPERATURE,
    top_k: int = DEFAULT_TOP_K,
) -> str:
    """Cache/manifest key: hash(prompt + model + params + duration), design.md §4.3."""
    payload = json.dumps(
        {
            "prompt": prompt,
            "model": model,
            "duration_s": round(float(duration_s), 3),
            "temperature": float(temperature),
            "top_k": int(top_k),
            "cfg_scales": CFG_SCALES,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def generate(
    prompt: str,
    duration_s: float = 30.0,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    top_k: int = DEFAULT_TOP_K,
    name: str = "",
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate one clip and return its report (shared by every surface)."""
    from magenta_rt.config import MUSICCOCA

    if not prompt.strip():
        raise ValueError("prompt must not be empty")
    duration_s = check_duration(duration_s)

    mrt = load_model(model)
    # Generation mutates model state: serialize to keep concurrent callers safe.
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

        path = output_path(name or slug(prompt), duration_s, out_dir)
        wav.write(str(path))

    return {
        "key": item_key(prompt, model, duration_s, temperature, top_k),
        "path": str(path),
        "prompt": prompt,
        "model": model,
        "audio_s": round(duration_s, 1),
        "embed_s": round(embed_s, 1),
        "generate_s": round(generate_s, 1),
        "rtf": round(generate_s / duration_s, 2),
    }


def estimate(duration_s: float, model: str = DEFAULT_MODEL) -> dict[str, Any]:
    """Estimate wall-clock time for one clip (an unloaded model also pays load time)."""
    rtf = RTF.get(model)
    loaded = is_loaded(model)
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
            f"no RTF measured for {model!r} — uncalibrated (design.md TBD-1); "
            "run bench/bench.py --size <name> perf, and check RAM first"
        )
        return report

    total_s = load_s + EMBED_S + duration_s * rtf
    report |= {
        "model_load_s": load_s,
        "generate_s": round(duration_s * rtf, 1),
        "total_s": round(total_s, 1),
        "rtf": rtf,
        "realtime": rtf < 1.0,
        "fits_mcp_call_budget": total_s <= MCP_CALL_BUDGET_S,
        "mcp_call_budget_s": MCP_CALL_BUDGET_S,
    }
    if total_s > MCP_CALL_BUDGET_S:
        report["note"] = (
            f"estimated {total_s / 60:.1f} min exceeds the {MCP_CALL_BUDGET_S / 60:.0f} min "
            "MCP call budget — use `python -m mrtlib.batch plan.json` instead"
        )
    return report
