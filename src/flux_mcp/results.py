"""
Shared helpers for the image and video tools: progress reporting, error
mapping and turning a GenerationResult or VideoResult into MCP content
"""

import asyncio
import json
from contextlib import contextmanager
from typing import Any, Iterator

from fastmcp import Context
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from fastmcp.utilities.types import Image

from .comfy_client import ComfyError, ProgressCallback
from .flux_service import FluxService, GenerationResult, KeyframesResult, VideoResult
from .images import StoredImage
from .video_jobs import JobFailed, VideoJob

# How often a waiting video tool reports the job's progress to the client
VIDEO_PROGRESS_INTERVAL_S = 2.0


def progress_reporter(ctx: Context, timeout: float) -> ProgressCallback:
    async def report(elapsed: float, status: str) -> None:
        await ctx.report_progress(elapsed, total=timeout, message=status)
    return report


@contextmanager
def tool_errors() -> Iterator[None]:
    """Report bad input and backend failures to the client as tool errors"""
    try:
        yield
    except (ValueError, ComfyError, JobFailed) as e:
        raise ToolError(str(e)) from e
    except TimeoutError as e:
        raise ToolError(f"{e}. ComfyUI may be busy; try again or lower the size.") from e


def image_result(flux: FluxService, result: GenerationResult, verb: str) -> ToolResult:
    seed = f", seed {result.seed}" if result.seed is not None else ""
    lines = [
        f"{verb} {len(result.images)} image(s) at {result.width}x{result.height}{seed}. "
        "Full-resolution PNG:",
        *(f"- {img.url} (id {img.id})" for img in result.images),
    ]
    if result.caption:
        lines += ["", f"Caption the model received (from the prompt upsampler): {result.caption}"]
    previews = [Image(data=flux.store.preview(img), format="jpeg") for img in result.images]
    return ToolResult(
        content=["\n".join(lines), *previews],
        structured_content={
            "seed": result.seed,
            "width": result.width,
            "height": result.height,
            "caption": result.caption,
            "images": [{"id": img.id, "url": img.url} for img in result.images],
        },
    )


def stored_image_result(
    flux: FluxService, image: StoredImage, metadata: dict[str, Any]
) -> ToolResult:
    lines = [f"Image {image.id}, {image.width}x{image.height}: {image.url}"]
    for key in ("tool", "prompt", "seed", "quality", "model", "steps", "video", "frame",
                "seconds", "created", "caption"):
        if metadata.get(key) is not None:
            lines.append(f"{key}: {metadata[key]}")
    if not metadata:
        lines.append("(no generation details stored, e.g. an upload)")
    return ToolResult(
        content=["\n".join(lines), Image(data=flux.store.preview(image), format="jpeg")],
        structured_content={
            "id": image.id,
            "url": image.url,
            "width": image.width,
            "height": image.height,
            "metadata": metadata,
        },
    )


async def video_job_result(
    flux: FluxService, job: VideoJob, wait_s: float, ctx: Context
) -> ToolResult:
    """
    Wait up to ``wait_s`` for a video job, reporting progress, then return the
    video, or the job id to pass to check_video if it is still running
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait_s
    while not await flux.video_jobs.wait(
        job, min(VIDEO_PROGRESS_INTERVAL_S, max(deadline - loop.time(), 0))
    ):
        if loop.time() >= deadline:
            return _job_status(job)
        await ctx.report_progress(job.elapsed_s, total=flux.config.video_timeout_s,
                                  message=job.status)
    if job.cancelled:
        return ToolResult(
            content=f"Video job {job.job_id} was cancelled.",
            structured_content={"job_id": job.job_id, "status": "cancelled"},
        )
    with tool_errors():
        result = job.result()
    if isinstance(result, KeyframesResult):
        return _keyframes_result(flux, result)
    return _video_result(flux, result)


def _job_status(job: VideoJob) -> ToolResult:
    text = (
        f"Video job {job.job_id} is still running ({job.status}, {job.elapsed_s:.0f} s so far). "
        f"Videos take a few minutes: call check_video with job_id {job.job_id} and wait_s=50 "
        "until it returns the video."
    )
    return ToolResult(
        content=text,
        structured_content={"job_id": job.job_id, "status": job.status,
                            "elapsed_s": round(job.elapsed_s)},
    )


def _video_result(flux: FluxService, result: VideoResult) -> ToolResult:
    video, last = result.video, result.last_frame
    seed = f", seed {result.seed}" if result.seed is not None else ""
    lines = [
        f"Made a {result.width}x{result.height} video, {result.frames} frames at "
        f"{result.fps:g} fps ({result.frames / result.fps:.1f} s){seed}. "
        f"MP4: {video.url} (id {video.id}). The image below is a frame from the middle."
    ]
    if last is not None:
        lines.append(f"Last frame: image id {last.id} (pass it to animate_image to continue).")
    segments = result.metadata.get("segments")
    if segments:
        lines.append(
            f"Joined from {len(segments)} parts (clip ids: "
            f"{', '.join(s['video'] for s in segments)}); keyframes (image ids): "
            f"{', '.join(result.metadata.get('keyframes', []))}. To redo one part, call "
            f"regenerate_segment with this video's id and the part number."
        )
    structured = {
        "status": "done",
        "seed": result.seed,
        "width": result.width,
        "height": result.height,
        "frames": result.frames,
        "fps": result.fps,
        "video": {"id": video.id, "url": video.url},
        "last_frame": {"id": last.id, "url": last.url} if last is not None else None,
    }
    if segments:
        structured["segments"] = segments
        structured["keyframes"] = result.metadata.get("keyframes", [])
    return ToolResult(
        content=[" ".join(lines), Image(data=flux.store.video_poster(video), format="jpeg")],
        structured_content=structured,
    )


def _keyframes_result(flux: FluxService, result: KeyframesResult) -> ToolResult:
    lines = [
        f"Keyframes for approval (seed {result.seed}). First frame: image id {result.start.id}. "
        "The images below are the first frame, then each part's end frame:",
    ]
    for i, (segment, end) in enumerate(zip(result.segments, result.ends), start=1):
        lines.append(f"- part {i}: " + (f"ends on image id {end.id}" if end else
                                         "no end frame (continues the motion)"))
    lines += [
        "",
        "If they look right, render the video with generate_long_video using start_image="
        f"{result.start.id} and the segments below, whose ends are now these image ids. "
        "To change a keyframe, edit it with edit_image (or draw again with another seed) "
        "and put the new id in its segment.",
        json.dumps(result.segments, ensure_ascii=False),
    ]
    images = [result.start, *filter(None, result.ends)]
    return ToolResult(
        content=["\n".join(lines),
                 *(Image(data=flux.store.preview(img), format="jpeg") for img in images)],
        structured_content={
            "status": "keyframes",
            "seed": result.seed,
            "start_image": {"id": result.start.id, "url": result.start.url},
            "segments": result.segments,
        },
    )
