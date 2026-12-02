"""
MCP Tool: Animate Image
"""

from typing import Annotated

from fastmcp import Context, FastMCP
from fastmcp.tools import ToolResult
from pydantic import Field

from ...flux_service import FluxService
from ...results import tool_errors, video_job_result
from ..video_options import Length, NegativePrompt, Quality, Seed, Steps, VideoPrompt


def register_tool(mcp: FastMCP, flux: FluxService) -> None:
    @mcp.tool()
    async def animate_image(
        image: Annotated[
            str,
            Field(description="The first frame: an image id from this server (e.g. from "
                              "generate_image or check_upload) or an http(s) URL"),
        ],
        prompt: VideoPrompt,
        ctx: Context,
        width: Annotated[
            int | None,
            Field(description="Video width; default keeps the image's aspect ratio at 480p"),
        ] = None,
        height: Annotated[
            int | None,
            Field(description="Video height; default keeps the image's aspect ratio at 480p"),
        ] = None,
        length: Length = 81,
        seed: Seed = None,
        steps: Steps = None,
        quality: Quality = "fast",
        negative_prompt: NegativePrompt = None,
    ) -> ToolResult:
        """
        Turn an image into a short video that starts from it, with Wan 2.2

        Describe the motion in the prompt. Videos take minutes: if it is not ready within
        about a minute, this returns a job_id for check_video.
        """
        with tool_errors():
            job = await flux.animate_image(
                image, prompt, width=width, height=height, length=length, seed=seed,
                steps=steps, quality=quality, negative_prompt=negative_prompt,
            )
        return await video_job_result(flux, job, flux.config.video_wait_s, ctx)
