"""End-to-end MCP smoke test: handshake, tools/list, status, warmup, estimate, real

generation, batch guard, batch, outputs.

Run from the repo venv:  python mcp/test_client.py   (expects final line "MCP TEST OK")
Takes ~2 min on CPU: model load + JIT + ~4s of generated audio.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent  # mcp/
PROMPT = "calm ambient forest, sparse piano"


def _payload(result) -> dict:
    """Parse a tool result that returns a JSON string."""
    return json.loads(result.content[0].text)


async def main() -> None:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,  # run inside the repo venv
        args=[str(HERE / "server.py")],
        cwd=str(HERE),
    )
    async with (
        stdio_client(params) as (read, write),
        ClientSession(read, write) as session,
    ):
        init = await session.initialize()
        info = getattr(init, "server_info", None) or init.serverInfo
        print("server:", info.name, getattr(info, "version", "?"))

        tools = await session.list_tools()
        names = [tool.name for tool in tools.tools]
        print("tools:", names)
        missing = {
            "mrt_status",
            "mrt_warmup",
            "mrt_estimate",
            "mrt_generate",
            "mrt_batch_generate",
            "mrt_list_outputs",
        } - set(names)
        assert not missing, f"missing tools: {missing}"

        status = _payload(await session.call_tool("mrt_status", {}))
        print("status:", status)
        assert status["model_loaded"] is False, "fresh server should be cold"

        estimate = _payload(await session.call_tool("mrt_estimate", {"duration_s": 30}))
        print("estimate:", estimate)
        assert estimate["total_s"] > 0

        # Pay load + JIT once, up front: this is what a game-side loading screen does.
        warm = _payload(await session.call_tool("mrt_warmup", {}))
        print("warmup:", warm)
        assert warm["load_s"] >= 0 and not warm["already_warm"]

        again = _payload(await session.call_tool("mrt_warmup", {}))
        assert again["already_warm"] is True, again

        warm_estimate = _payload(
            await session.call_tool("mrt_estimate", {"duration_s": 30})
        )
        assert warm_estimate["model_loaded"] is True
        assert warm_estimate["model_load_s"] == 0.0, warm_estimate

        # Full packs must go to the CLI: the MCP tool refuses work it cannot finish.
        oversized = [{"prompt": PROMPT, "duration_s": 60}] * 4
        guard = _payload(
            await session.call_tool(
                "mrt_batch_generate", {"items": json.dumps(oversized)}
            )
        )
        print("batch guard:", guard)
        assert "error" in guard, "mrt_batch_generate accepted a 4x60s (26 min) batch"
        assert "mrtlib.batch" in guard.get("next_step", ""), guard

        bad = _payload(
            await session.call_tool("mrt_generate", {"prompt": "x", "duration_s": 999})
        )
        assert "error" in bad, bad

        clip = _payload(
            await session.call_tool(
                "mrt_generate",
                {"prompt": PROMPT, "duration_s": 2, "name": "mcp_smoke_test"},
            )
        )
        print("generate:", clip)
        assert Path(clip["path"]).exists(), "wav missing"

        batch = _payload(
            await session.call_tool(
                "mrt_batch_generate",
                {
                    "items": json.dumps(
                        [{"prompt": PROMPT, "duration_s": 1, "name": "mcp_smoke_batch"}]
                    )
                },
            )
        )
        print("batch:", batch)
        assert batch["ok"] == 1, batch

        outputs = _payload(await session.call_tool("mrt_list_outputs", {}))
        print("outputs:", outputs)
        assert Path(clip["path"]).name in {f["name"] for f in outputs["files"]}

    print("MCP TEST OK")


if __name__ == "__main__":
    asyncio.run(main())
