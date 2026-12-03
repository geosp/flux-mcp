"""
MCP Tool: Get Video Frame
"""

from typing import Annotated

from fastmcp import FastMCP
from fastmcp.tools import ToolResult
from pydantic import Field

from ...flux_service import FluxService
from ...results import stored_image_result, tool_errors
from ..video_options import VideoRef


def register_tool(mcp: FastMCP, flux: FluxService) -> None:
    @mcp.tool()
    async def get_video_frame(
        video: VideoRef,
        frame: Annotated[
            int | None,
            Field(description="Frame number, from 0; negative counts from the end (-1 = last)"),
        ] = None,
        seconds: Annotated[
            float | None, Field(description="Or a time in the video, in seconds", ge=0)
        ] = None,
    ) -> ToolResult:
        """
        Take one frame of a stored video as an image

        Give `frame` or `seconds`. Returns the frame's image id (with a preview), ready to
        use as a start frame (animate_image, generate_long_video's start_image), as an
        `end` of a long-video part, or as a reference for edit_image. Takes a moment.
        """
        with tool_errors():
            stored, metadata = await flux.video_frame(video, frame=frame, seconds=seconds)
        return stored_image_result(flux, stored, metadata)
