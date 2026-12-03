"""
MCP Tool: Generate Long Video
"""

from typing import Annotated

from fastmcp import Context, FastMCP
from fastmcp.tools import ToolResult
from pydantic import Field

from ...flux_service import FluxService, VideoSegment
from ...results import tool_errors, video_job_result
from ..video_options import NegativePrompt, Quality, Seed, Steps


def register_tool(mcp: FastMCP, flux: FluxService) -> None:
    @mcp.tool()
    async def generate_long_video(
        segments: Annotated[
            list[VideoSegment],
            Field(description="The video's parts in order, each about 5 s: what happens, and "
                              "optionally where the part should end up",
                  min_length=1, max_length=flux.config.video_max_segments),
        ],
        ctx: Context,
        start_image: Annotated[
            str | None,
            Field(description="First frame: an image id or http(s) URL. Without it the server "
                              "draws one with FLUX from the first part's prompt."),
        ] = None,
        width: Annotated[
            int | None,
            Field(description="Video width; default 832x480, or the start image's aspect ratio "
                              "at 480p"),
        ] = None,
        height: Annotated[int | None, Field(description="Video height")] = None,
        seed: Seed = None,
        steps: Steps = None,
        quality: Quality = "fast",
        negative_prompt: NegativePrompt = None,
        keyframes_only: Annotated[
            bool,
            Field(description="Only draw the first frame and the parts' text `end` frames (in "
                              "seconds, not minutes) and return them for approval, with "
                              "segments ready to render them. Recommended before a long render "
                              "that uses text ends."),
        ] = False,
    ) -> ToolResult:
        """
        Make a video longer than one clip, in one call: renders each part with Wan 2.2,
        continuing from the previous part, and joins them into one MP4

        Give `end` on parts where the story must reach a particular state (a pose, a place,
        a new object): the server then draws that frame first (matching the video's first
        frame) and renders the part toward it, which keeps characters and setting consistent.
        Each part takes a few minutes, so this returns a job_id: call check_video(job_id)
        until it returns the video. To redo one part later, use regenerate_segment.
        """
        with tool_errors():
            job = await flux.generate_long_video(
                segments, start_image=start_image, width=width, height=height, seed=seed,
                steps=steps, quality=quality, negative_prompt=negative_prompt,
                keyframes_only=keyframes_only,
            )
        return await video_job_result(flux, job, flux.config.video_wait_s, ctx)
