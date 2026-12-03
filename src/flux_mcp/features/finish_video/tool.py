"""
MCP Tool: Finish Video
"""

from typing import Annotated, Literal

from fastmcp import Context, FastMCP
from fastmcp.tools import ToolResult
from pydantic import Field

from ...flux_service import FluxService
from ...results import tool_errors, video_job_result
from ..video_options import Crf, VideoRef


def register_tool(mcp: FastMCP, flux: FluxService) -> None:
    @mcp.tool()
    async def finish_video(
        video: VideoRef,
        ctx: Context,
        upscale: Annotated[
            Literal[2, 4] | None,
            Field(description="Enlarge every frame 2x or 4x with Real-ESRGAN"),
        ] = None,
        fps: Annotated[
            int | None,
            Field(description="New frame rate, a whole multiple of the video's (Wan renders 16 "
                              "fps: 32 or 48). Frames are interpolated, so motion gets smoother "
                              "and the duration stays the same."),
        ] = None,
        crf: Crf = None,
    ) -> ToolResult:
        """
        Post-process a finished video on the server: upscale, smoother motion, encode quality

        Makes a new video and leaves the original as it is. Do it last, on the final cut:
        it takes about as long as rendering a part, longer with upscale=4. Returns a
        job_id for check_video if it takes longer than about a minute.
        """
        with tool_errors():
            job = await flux.finish_video(video, upscale=upscale, fps=fps, crf=crf)
        return await video_job_result(flux, job, flux.config.video_wait_s, ctx)
