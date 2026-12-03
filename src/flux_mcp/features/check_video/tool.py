"""
MCP Tool: Check Video
"""

from typing import Annotated

from fastmcp import Context, FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from pydantic import Field

from ...flux_service import FluxService
from ...results import video_job_result
from ..video_options import WaitS


def register_tool(mcp: FastMCP, flux: FluxService) -> None:
    @mcp.tool()
    async def check_video(
        job_id: Annotated[str, Field(description="job_id returned by a video tool")],
        ctx: Context,
        wait_s: WaitS = 50,
    ) -> ToolResult:
        """
        Get the result of a video job (generate_video, animate_image, interpolate_video,
        generate_long_video, regenerate_segment, join_videos, finish_video)

        Waits up to wait_s seconds. Returns the MP4 URL and a preview frame once the video
        is ready, or the job's progress if it is still running (then call it again). The
        progress estimates the time left once a render is under way: poll accordingly.
        Jobs survive a server restart: an unfinished one resumes when checked.
        """
        job = flux.video_job(job_id)
        if job is None:
            raise ToolError(f"Unknown or expired video job '{job_id}'")
        return await video_job_result(flux, job, wait_s, ctx)
