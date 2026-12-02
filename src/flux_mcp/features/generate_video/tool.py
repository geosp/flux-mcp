"""
MCP Tool: Generate Video
"""

from typing import Annotated

from fastmcp import Context, FastMCP
from fastmcp.tools import ToolResult
from pydantic import Field

from ...flux_service import VIDEO_HEIGHT, VIDEO_WIDTH, FluxService
from ...results import tool_errors, video_job_result
from ..video_options import Length, NegativePrompt, Quality, Seed, Steps, VideoPrompt


def register_tool(mcp: FastMCP, flux: FluxService) -> None:
    @mcp.tool()
    async def generate_video(
        prompt: VideoPrompt,
        ctx: Context,
        width: Annotated[
            int, Field(description="Width in pixels (rounded to 16); 832x480 is 480p")
        ] = VIDEO_WIDTH,
        height: Annotated[
            int, Field(description="Height in pixels (rounded to 16); 480x832 for portrait")
        ] = VIDEO_HEIGHT,
        length: Length = 81,
        seed: Seed = None,
        steps: Steps = None,
        quality: Quality = "fast",
        negative_prompt: NegativePrompt = None,
    ) -> ToolResult:
        """
        Generate a short video from a text description with Wan 2.2

        Videos take minutes. If the video is not ready within about a minute, this returns
        a job_id: call check_video(job_id) until it returns the MP4 URL and a preview frame.
        """
        with tool_errors():
            job = await flux.generate_video(
                prompt, width=width, height=height, length=length, seed=seed, steps=steps,
                quality=quality, negative_prompt=negative_prompt,
            )
        return await video_job_result(flux, job, flux.config.video_wait_s, ctx)
