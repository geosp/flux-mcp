"""
MCP Tool: Interpolate Video
"""

from typing import Annotated

from fastmcp import Context, FastMCP
from fastmcp.tools import ToolResult
from pydantic import Field

from ...flux_service import FluxService
from ...results import tool_errors, video_job_result
from ..video_options import Length, NegativePrompt, Quality, Seed, Steps, VideoPrompt

IMAGE_HELP = "an image id from this server or an http(s) URL"


def register_tool(mcp: FastMCP, flux: FluxService) -> None:
    @mcp.tool()
    async def interpolate_video(
        first_image: Annotated[str, Field(description=f"The first frame: {IMAGE_HELP}")],
        last_image: Annotated[str, Field(description=f"The last frame: {IMAGE_HELP}")],
        prompt: VideoPrompt,
        ctx: Context,
        width: Annotated[
            int | None,
            Field(description="Video width; default keeps the first image's aspect ratio "
                              "at 480p"),
        ] = None,
        height: Annotated[
            int | None,
            Field(description="Video height; default keeps the first image's aspect ratio "
                              "at 480p"),
        ] = None,
        length: Length = 81,
        seed: Seed = None,
        steps: Steps = None,
        quality: Quality = "fast",
        negative_prompt: NegativePrompt = None,
    ) -> ToolResult:
        """
        Make a short video that moves from a first frame to a last frame, with Wan 2.2

        Describe how to get from one to the other in the prompt. Both images should have
        the same aspect ratio. Videos take minutes: if it is not ready within about a
        minute, this returns a job_id for check_video.
        """
        with tool_errors():
            job = await flux.interpolate_video(
                first_image, last_image, prompt, width=width, height=height, length=length,
                seed=seed, steps=steps, quality=quality, negative_prompt=negative_prompt,
            )
        return await video_job_result(flux, job, flux.config.video_wait_s, ctx)
