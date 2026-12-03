"""
MCP Tool: Video Contact Sheet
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
    async def video_contact_sheet(
        video: VideoRef,
        every_s: Annotated[
            float, Field(description="Seconds between frames on the sheet", gt=0)
        ] = 1.0,
        columns: Annotated[
            int | None, Field(description="Frames per row; default makes a square-ish grid", ge=1)
        ] = None,
    ) -> ToolResult:
        """
        Show a grid of a video's frames, one every `every_s` seconds plus the last

        Use it to review a video without downloading it: continuity between parts (walls,
        objects that appear or vanish, framing), and to pick frame numbers for
        get_video_frame or join_videos. Each frame is labeled with its number and time.
        """
        with tool_errors():
            stored, metadata = await flux.video_contact_sheet(video, every_s, columns)
        return stored_image_result(flux, stored, metadata)
