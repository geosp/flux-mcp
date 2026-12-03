"""
MCP Tool: Cancel Video
"""

from typing import Annotated

from fastmcp import FastMCP
from fastmcp.tools import ToolResult
from pydantic import Field

from ...flux_service import FluxService
from ...results import tool_errors


def register_tool(mcp: FastMCP, flux: FluxService) -> None:
    @mcp.tool()
    async def cancel_video(
        job_id: Annotated[str, Field(description="job_id returned by a video tool")],
    ) -> ToolResult:
        """
        Stop a video job: its render in ComfyUI is interrupted or taken off the queue, and
        a long video renders no further parts

        Clips a long video already finished stay stored; their ids are returned, e.g. to
        join them with join_videos.
        """
        with tool_errors():
            outcome = await flux.cancel_video(job_id)
        if outcome["was"] in ("done", "failed", "cancelled"):
            text = f"Video job {job_id} had already {outcome['was'].replace('done', 'finished')}."
        else:
            text = f"Cancelled video job {job_id} (it was at: {outcome['was']})."
        if outcome["clips"]:
            text += f" Finished parts (video ids): {', '.join(outcome['clips'])}."
        return ToolResult(content=text, structured_content={"job_id": job_id, **outcome})
