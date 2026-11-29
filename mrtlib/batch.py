"""Resumable content-pack batch generator (CLI, not MCP).

Why a CLI and not a tool call: a full pack is ~96 clips x 60 s ≈ 10 h of CPU
(design.md §5). No MCP client survives a 10-hour synchronous tool call, and if the
process dies there is no way to resume. This CLI writes the manifest after *every*
clip, so re-running the same command skips finished work and continues.

Usage:
    python -m mrtlib.batch plan.json                 # generate what is missing
    python -m mrtlib.batch plan.json --dry-run       # show plan + estimates, no model
    python -m mrtlib.batch plan.json --limit 4       # smoke 4 clips
    python -m mrtlib.batch plan.json --retry-failed  # re-attempt failed items

plan.json is either a JSON array of items, or an object with `model` / `out_dir` /
`items`. Each item: {"prompt": "...", "duration_s": 60, "name": "forest_night_calm",
"temperature": 1.3, "top_k": 40}. `audio_s` is accepted as an alias for `duration_s`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from mrtlib import core

MANIFEST_VERSION = 1


def _load_plan(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        data = {"items": data}
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise SystemExit(f"{path}: expected a JSON array or an object with 'items'")
    if not data["items"]:
        raise SystemExit(f"{path}: 'items' is empty")
    return data


def _normalize(item: dict[str, Any], index: int) -> dict[str, Any]:
    if not isinstance(item, dict) or not str(item.get("prompt", "")).strip():
        raise SystemExit(f"item {index}: needs a non-empty 'prompt'")
    duration = float(item.get("duration_s", item.get("audio_s", 60)))
    temperature = float(item.get("temperature", core.DEFAULT_TEMPERATURE))
    top_k = int(item.get("top_k", core.DEFAULT_TOP_K))
    return {
        "prompt": item["prompt"],
        "duration_s": duration,
        "name": item.get("name") or core.slug(item["prompt"]),
        "temperature": temperature,
        "top_k": top_k,
    }


def _load_manifest(path: Path) -> dict[str, Any]:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}: manifest is not valid JSON ({exc})") from exc
        if isinstance(data.get("items"), dict):
            return data
    return {"version": MANIFEST_VERSION, "items": {}}


def _save_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Atomic write so a kill mid-save never corrupts resume state."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _is_done(entry: dict[str, Any] | None) -> bool:
    if not entry or entry.get("status") != "ok":
        return False
    path = entry.get("path")
    return bool(path) and Path(path).is_file() and Path(path).stat().st_size > 0


def _human(seconds: float) -> str:
    minutes, sec = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{sec:02d}"
    return f"{minutes:02d}:{sec:02d}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mrtlib.batch",
        description="Resumable MRT2 content-pack batch generator.",
    )
    parser.add_argument("plan", type=Path, help="plan JSON (array or {items, model})")
    parser.add_argument("--model", default=None, help="override plan/model size")
    parser.add_argument("--out", type=Path, default=None, help="output wav dir")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="manifest path (default: <plan dir>/manifest.json)",
    )
    parser.add_argument(
        "--retry-failed", action="store_true", help="re-attempt items marked failed"
    )
    parser.add_argument("--limit", type=int, default=0, help="stop after N new clips")
    parser.add_argument(
        "--dry-run", action="store_true", help="print plan + estimates, load nothing"
    )
    parser.add_argument("--quiet", action="store_true", help="silence progress lines")
    args = parser.parse_args(argv)

    plan = _load_plan(args.plan)
    model = args.model or plan.get("model") or core.DEFAULT_MODEL
    out_dir = Path(args.out) if args.out else plan.get("out_dir") or core.OUT_DIR
    out_dir = Path(out_dir).resolve()  # relative paths are relative to the CWD
    manifest_path = args.manifest or args.plan.parent / "manifest.json"

    items = [_normalize(item, index) for index, item in enumerate(plan["items"])]
    manifest = _load_manifest(manifest_path)
    manifest |= {"version": MANIFEST_VERSION, "model": model, "out_dir": str(out_dir)}

    pending: list[tuple[dict[str, Any], str]] = []
    skipped = 0
    seen: set[str] = set()
    for item in items:
        key = core.item_key(
            item["prompt"],
            model,
            item["duration_s"],
            item["temperature"],
            item["top_k"],
        )
        if key in seen:  # duplicate inside one plan: one clip is enough
            skipped += 1
            continue
        seen.add(key)
        entry = manifest["items"].get(key)
        if _is_done(entry):
            skipped += 1
            continue
        if entry and entry.get("status") == "failed" and not args.retry_failed:
            skipped += 1
            continue
        pending.append((item, key))

    if args.limit:
        pending = pending[: args.limit]

    estimate = core.estimate(pending[0][0]["duration_s"], model) if pending else None
    total_compute = sum(
        (core.RTF.get(model) or 0.0) * item["duration_s"] for item, _ in pending
    )
    if not args.quiet:
        print(
            f"plan={args.plan} model={model} out={out_dir} manifest={manifest_path}",
            file=sys.stderr,
        )
        print(
            f"items={len(items)} pending={len(pending)} skipped={skipped} "
            f"est_compute={_human(total_compute)}",
            file=sys.stderr,
        )
        if estimate and estimate.get("note"):
            print(f"note: {estimate['note']}", file=sys.stderr)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "model": model,
                    "items": len(items),
                    "pending": len(pending),
                    "skipped": skipped,
                    "est_compute_s": round(total_compute, 1),
                    "est_compute": _human(total_compute),
                    "out_dir": str(out_dir),
                    "manifest": str(manifest_path),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if not pending:
        print(
            json.dumps(
                {"items": len(items), "skipped": skipped, "generated": 0, "failed": 0}
            )
        )
        return 0

    # One load for the whole run: this is the process that stays resident.
    started_all = time.perf_counter()
    core.load_model(model)

    ok = failed = 0
    try:
        for index, (item, key) in enumerate(pending, start=1):
            entry = manifest["items"].get(key, {})
            prefix = (
                f"[{index}/{len(pending)}] {item['name']} {item['duration_s']:.0f}s"
            )
            try:
                clip = core.generate(
                    prompt=item["prompt"],
                    duration_s=item["duration_s"],
                    model=model,
                    temperature=item["temperature"],
                    top_k=item["top_k"],
                    name=item["name"],
                    out_dir=out_dir,
                )
                ok += 1
                manifest["items"][key] = (
                    entry
                    | clip
                    | {
                        "status": "ok",
                        "completed_at": time.strftime(
                            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                        ),
                        "error": None,
                    }
                )
                if not args.quiet:
                    done = time.perf_counter() - started_all
                    remaining = total_compute * (1 - index / len(pending))
                    print(
                        f"{prefix}  rtf={clip['rtf']}  {_human(clip['generate_s'])}"
                        f"  eta={_human(max(remaining - done, 0))}",
                        file=sys.stderr,
                    )
            except Exception as exc:  # report the item, keep the pack going
                failed += 1
                manifest["items"][key] = entry | {
                    "prompt": item["prompt"],
                    "name": item["name"],
                    "duration_s": item["duration_s"],
                    "model": model,
                    "status": "failed",
                    "error": repr(exc),
                }
                if not args.quiet:
                    print(f"{prefix}  FAILED {exc!r}", file=sys.stderr)
            _save_manifest(manifest_path, manifest)
    except KeyboardInterrupt:
        _save_manifest(manifest_path, manifest)
        print(
            f"\ninterrupted — progress saved to {manifest_path}; re-run to resume",
            file=sys.stderr,
        )
        print(json.dumps({"items": len(items), "generated": ok, "failed": failed}))
        return 130

    print(
        json.dumps(
            {
                "items": len(items),
                "skipped": skipped,
                "generated": ok,
                "failed": failed,
                "wall_s": round(time.perf_counter() - started_all, 1),
                "manifest": str(manifest_path),
                "out_dir": str(out_dir),
            },
            ensure_ascii=False,
        )
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
