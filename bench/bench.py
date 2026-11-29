"""Local CPU baseline / output check for magenta-rt (JAX CPU, mrt2_small).

Usage:
    python bench/bench.py            # full perf run: load, embed, JIT, steady-state RTF, prompt switch
    python bench/bench.py perf       # same as above
    python bench/bench.py verify     # 4s long-chunk RTF + non-silent output check
    python bench/bench.py shapes     # does a new clip length re-compile? (design.md TBD-7)
    python bench/bench.py --size mrt2_base perf

Numbers land in docs/design.md §8 — re-run and update that table after changing
hardware, backend, or model size.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

PROMPT_A = "calm ambient forest, sparse piano"
PROMPT_B = "driving percussion, tense strings, combat"
OUT_DIR = Path(__file__).resolve().parent / "out"


def _load(size: str):
    from magenta_rt import MagentaRT2Jax

    started = time.perf_counter()
    mrt = MagentaRT2Jax(size=size)
    return mrt, round(time.perf_counter() - started, 2)


def perf(size: str = "mrt2_small") -> dict:
    """Load / embed / JIT / steady-state RTF / prompt-switch latency."""
    from magenta_rt.config import MUSICCOCA

    results: dict = {"python": platform.python_version(), "size": size}

    mrt, results["load_s"] = _load(size)

    started = time.perf_counter()
    emb = mrt.embed_style(PROMPT_A, use_mapper=True)
    results["embed_cold_ms"] = round((time.perf_counter() - started) * 1000, 1)

    # First generate includes JAX JIT compilation.
    started = time.perf_counter()
    wav, state = mrt.generate(conditioning={MUSICCOCA.key: emb}, frames=5)
    results["first_gen_s_incl_jit"] = round(time.perf_counter() - started, 2)

    # Steady state: 25 frames = 1s @ 48kHz, streaming continuation.
    chunk_times = []
    for _ in range(3):
        started = time.perf_counter()
        wav, state = mrt.generate(
            conditioning={MUSICCOCA.key: emb}, frames=25, state=state
        )
        chunk_times.append(round(time.perf_counter() - started, 2))
    results["chunk_1s_s"] = chunk_times
    results["rtf"] = [round(t / 1.0, 2) for t in chunk_times]

    # Control latency: prompt change while streaming (warm embed + next chunk).
    started = time.perf_counter()
    emb_b = mrt.embed_style(PROMPT_B, use_mapper=True)
    results["reembed_ms"] = round((time.perf_counter() - started) * 1000, 1)
    started = time.perf_counter()
    wav_b, state = mrt.generate(
        conditioning={MUSICCOCA.key: emb_b}, frames=25, state=state
    )
    results["prompt_change_chunk_s"] = round(time.perf_counter() - started, 2)
    return results


def verify(size: str = "mrt2_small") -> dict:
    """4s long-chunk RTF plus RMS/peak check proving the output is not silent."""
    import numpy as np
    import soundfile as sf
    from magenta_rt.config import MUSICCOCA

    mrt, _ = _load(size)
    emb = mrt.embed_style(PROMPT_A, use_mapper=True)
    _, state = mrt.generate(conditioning={MUSICCOCA.key: emb}, frames=25)  # warmup

    started = time.perf_counter()
    wav, _ = mrt.generate(conditioning={MUSICCOCA.key: emb}, frames=100, state=state)
    elapsed = time.perf_counter() - started

    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / "verify_out.wav"
    wav.write(str(path))
    data, sample_rate = sf.read(path)
    mono = data.mean(axis=1) if data.ndim > 1 else data
    rms = float(np.sqrt((mono**2).mean()))

    return {
        "long_chunk_s": round(elapsed, 2),
        "long_chunk_rtf": round(elapsed / 4.0, 2),
        "wav": str(path),
        "audio_s": round(len(mono) / sample_rate, 2),
        "sample_rate": int(sample_rate),
        "channels": 1 if data.ndim == 1 else int(data.shape[1]),
        "rms": round(rms, 4),
        "peak": round(float(np.abs(mono).max()), 4),
        "silent": rms < 1e-4,
    }


def shapes(size: str = "mrt2_small", frames: str = "25,100,250") -> dict:
    """Time each clip length twice: a second run that is much faster means run 1
    recompiled. Answers "do different duration_s values each pay a JIT?" (TBD-7),
    which decides whether mrt_estimate can extrapolate linearly for mixed lengths.

    Run this on an idle, cool machine: RTF shifts with thermals and background load,
    so interleaved comparisons must be made back to back in one session."""
    from magenta_rt.config import MUSICCOCA

    lengths = [int(part) for part in frames.split(",") if part.strip()]
    mrt, load_s = _load(size)
    results: dict = {"size": size, "load_s": load_s, "runs": {}}

    for length in lengths:
        emb = mrt.embed_style(PROMPT_A, use_mapper=True)
        _, state = mrt.generate(conditioning={MUSICCOCA.key: emb}, frames=5)
        times = []
        for _ in range(2):
            started = time.perf_counter()
            _, state = mrt.generate(
                conditioning={MUSICCOCA.key: emb}, frames=length, state=state
            )
            times.append(round(time.perf_counter() - started, 2))
        results["runs"][f"frames_{length}"] = {
            "audio_s": round(length / 25, 2),
            "run1_s": times[0],
            "run2_s": times[1],
            "run1_rtf": round(times[0] / (length / 25), 2),
            "run2_rtf": round(times[1] / (length / 25), 2),
            "recompiled": times[0] > times[1] * 2,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "command", nargs="?", default="perf", choices=["perf", "verify", "shapes"]
    )
    parser.add_argument(
        "--size", default="mrt2_small", help="checkpoint size, e.g. mrt2_small"
    )
    parser.add_argument(
        "--frames", default="25,100,250", help="shapes command: clip lengths to time"
    )
    args = parser.parse_args()

    if args.command == "perf":
        run = lambda: perf(args.size)  # noqa: E731
    elif args.command == "verify":
        run = lambda: verify(args.size)  # noqa: E731
    else:
        run = lambda: shapes(args.size, args.frames)  # noqa: E731
    print(json.dumps(run(), indent=2))


if __name__ == "__main__":
    main()
