"""
MCP Tool: Join Videos
"""

from typing import Annotated

from fastmcp import Context, FastMCP
from fastmcp.tools import ToolResult
from pydantic import Field

from ...flux_service import ClipRange, FluxService
from ...results import tool_errors, video_job_result
from ..video_options import Crf


def register_tool(mcp: FastMCP, flux: FluxService) -> None:
    @mcp.tool()
    async def join_videos(
        clips: Annotated[
            list[ClipRange],
            Field(description="Videos in order, each optionally cut to a frame range "
                              "(e.g. [{video: A, end: 240}, {video: B}])",
                  min_length=1, max_length=flux.workflows["join_videos"].references.max),
        ],
        ctx: Context,
        seamless: Annotated[
            bool,
            Field(description="Each clip continues from the previous clip's last frame (long "
                              "video parts, animate_image from a last_frame): drop the "
                              "repeated frame. Set false for unrelated clips: each join is "
                              "then recorded as a hard cut, which finish_video won't "
                              "interpolate across."),
        ] = True,
        crf: Crf = None,
    ) -> ToolResult:
        """
        Join stored videos, or ranges of their frames, into one MP4

        Use it to splice clips: keep the good part of one take and continue with another,
        cut a clip short, or put separately made clips together. All clips must have the
        same size and frame rate. Use video_contact_sheet to find frame numbers. Returns a
        job_id for check_video if it takes longer than about a minute.
        """
        with tool_errors():
            job = await flux.join_videos(clips, seamless=seamless, crf=crf)
        return await video_job_result(flux, job, flux.config.video_wait_s, ctx)
