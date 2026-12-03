"""
MCP Tool: Regenerate Segment
"""

from typing import Annotated

from fastmcp import Context, FastMCP
from fastmcp.tools import ToolResult
from pydantic import Field

from ...flux_service import FluxService
from ...results import tool_errors, video_job_result
from ..video_options import Seed, VideoRef


def register_tool(mcp: FastMCP, flux: FluxService) -> None:
    @mcp.tool()
    async def regenerate_segment(
        video: VideoRef,
        part: Annotated[int, Field(description="Which part to redo, from 1", ge=1)],
        ctx: Context,
        prompt: Annotated[
            str | None, Field(description="New prompt for the part; default keeps its prompt")
        ] = None,
        end: Annotated[
            str | None,
            Field(description="New last frame for the part (image id/URL or a description); "
                              "needs ripple=true unless it is the last part"),
        ] = None,
        ripple: Annotated[
            bool,
            Field(description="Also re-render every later part, continuing from the new one. "
                              "Default false: the part is rendered toward the next part's "
                              "first frame, so the later parts are reused as they are."),
        ] = False,
        seed: Seed = None,
    ) -> ToolResult:
        """
        Re-render one part of a long video (from generate_long_video or a previous
        regenerate_segment) and join it with the other parts into a new video

        The part starts from the same frame as before. Only that part is rendered (plus the
        later ones with ripple=true), so it takes minutes instead of the whole video's time.
        The original video is kept. Returns a job_id for check_video.
        """
        with tool_errors():
            job = await flux.regenerate_segment(
                video, part, prompt=prompt, end=end, ripple=ripple, seed=seed,
            )
        return await video_job_result(flux, job, flux.config.video_wait_s, ctx)
