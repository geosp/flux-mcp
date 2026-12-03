"""
Image and video generation on top of ComfyUI

Business logic shared by the MCP tools: validates requests, fills workflows,
runs them and stores the results. No MCP imports.
"""

import asyncio
import io
import logging
import random
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import sqrt
from typing import Annotated, Any, AsyncIterator, Callable, Literal

import httpx
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from .boxes import Box, layout_rows
from .comfy_client import ComfyClient, ComfyError, ProgressCallback, PromptLost, format_eta
from .config import FluxConfig
from .images import ID_PATTERN, ImageStore, StoredImage, StoredVideo
from .long_video import LongVideoPlan, Part, plan_from_metadata
from .uploads import UploadLinks
from .video_files import VideoInfo, contact_sheet, probe, read_frames
from .video_jobs import VideoJob, VideoJobs
from .workflows import Workflow, hold_at_cuts

logger = logging.getLogger(__name__)

# Latent sizes must be multiples of this
SIZE_STEP = 16
MAX_SEED = 2**53 - 1
# Default edit output size, in pixels, when the caller gives none
EDIT_DEFAULT_PIXELS = 1024 * 1024
# Default video size (Wan 2.2's 480p), and the pixel count used for image-to-video sizes
VIDEO_WIDTH, VIDEO_HEIGHT = 832, 480
VIDEO_DEFAULT_FRAMES = 81
# Wan 2.2 A14B renders 16 frames per second
VIDEO_FPS = 16
# Most frames on one contact sheet
CONTACT_SHEET_MAX_FRAMES = 64
# Added to a text `end` when it is drawn with the video's first frame as a second reference,
# so later parts stay in the original setting instead of drifting part by part
ANCHOR_INSTRUCTION = ("Keep the same place, characters and visual style as in the second "
                      "image; do not add anything to the setting that it does not show.")

Quality = Literal["fast", "high"]
# Workflow name suffix per quality
QUALITY_SUFFIX = {"fast": "", "high": "_hq"}


@dataclass(frozen=True)
class GenerationResult:
    images: list[StoredImage]
    seed: int | None
    width: int
    height: int
    # The full caption the prompt upsampler wrote, when it ran
    caption: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VideoResult:
    video: StoredVideo
    # None for joins and finishing, which sample nothing
    seed: int | None
    width: int
    height: int
    frames: int
    fps: int
    # The video's last frame, stored as an image (to continue from it)
    last_frame: StoredImage | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class KeyframesResult:
    """The keyframes of a long video, drawn for approval before rendering it"""
    start: StoredImage
    # Ready to pass back to generate_long_video: {prompt, end (image id or None), length}
    segments: list[dict[str, Any]]
    # Each part's end frame, in order (None for parts without one)
    ends: list[StoredImage | None]
    seed: int


class ClipRange(BaseModel):
    """A stored video, or a range of its frames"""
    video: Annotated[str, Field(description="Video id or URL from this server")]
    start: Annotated[
        int | None,
        Field(description="First frame to keep (0-based; negative counts from the end). "
                          "Default 0, or 1 for later clips when seamless (their first frame "
                          "repeats the previous clip's last)"),
    ] = None
    end: Annotated[
        int | None,
        Field(description="Last frame to keep, inclusive (negative counts from the end, -1 = "
                          "last). Default: the clip's last frame"),
    ] = None


class VideoSegment(BaseModel):
    """One part of a long video"""
    prompt: Annotated[
        str,
        Field(min_length=1, description="What happens in this part: action, motion, camera"),
    ]
    end: Annotated[
        str | None,
        Field(description="Optional last frame of this part: an image id or http(s) URL, or a "
                          "description of it, which the server draws with FLUX from the part's "
                          "first frame (same characters and setting). Keeps long videos on "
                          "track. Without it the part just continues the motion."),
    ] = None
    length: Annotated[
        int, Field(description="Frames, 4k+1: 81 = 5 s at 16 fps (default), 49 = 3 s")
    ] = VIDEO_DEFAULT_FRAMES


class FluxService:
    def __init__(
        self,
        config: FluxConfig,
        comfy: ComfyClient,
        workflows: dict[str, Workflow],
        store: ImageStore,
        downloader: httpx.AsyncClient,
    ):
        """
        Args:
            config: Limits and timeouts
            comfy: ComfyUI client
            workflows: Loaded workflows; needs "t2i" and "edit"
            store: Where results are saved
            downloader: HTTP client used to fetch edit_image inputs given as URLs
        """
        self.config = config
        self.comfy = comfy
        self.workflows = workflows
        self.store = store
        self.downloader = downloader
        # Upload links need the HTTP routes, so the service sets this only over HTTP
        self.uploads: UploadLinks | None = None
        self.video_jobs = VideoJobs(config.video_job_retention_s, store.directory / "jobs",
                                    describe=self._describe_result)
        # How each kind of job runs, also when resumed from its record after a restart
        self._runners = {"graph": self._run_graph_job, "long_video": self._render_long_video}
        # Idle unloading: models count as loaded after a job until unload_models() runs
        self._active_jobs = 0
        self._models_loaded = False
        self._unload_task: asyncio.Task | None = None
        self._unload_at: float | None = None

    async def generate(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        count: int = 1,
        seed: int | None = None,
        steps: int | None = None,
        enhance_prompt: bool = True,
        quality: Quality = "fast",
        boxes: list[Box] | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> GenerationResult:
        """Text to image"""
        self._check_prompt(prompt)
        self._check_count(count)
        width, height = self._check_size(width, height)
        seed = self._seed(seed)
        graph = self._workflow("t2i", quality).fill(
            prompt,
            enhance_prompt,
            width=width,
            height=height,
            batch_size=count,
            seed=seed,
            steps=self._check_steps(steps),
            boxes=layout_rows(boxes) if boxes else None,
        )
        return await self._run(graph, on_progress, {
            "tool": "generate_image", "prompt": prompt, "seed": seed, "quality": quality,
            "width": width, "height": height, "boxes": layout_rows(boxes) if boxes else None,
        })

    async def edit(
        self,
        prompt: str,
        images: list[str],
        width: int | None = None,
        height: int | None = None,
        count: int = 1,
        seed: int | None = None,
        steps: int | None = None,
        enhance_prompt: bool = True,
        quality: Quality = "fast",
        boxes: list[Box] | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> GenerationResult:
        """
        Edit an image, or compose a new one from several reference images

        Args:
            images: Image ids from this server or http(s) URLs, in the order the
                prompt refers to them ("the first image", "the second image", ...)
            width, height: Output size; by default the first image's aspect ratio
                at about one megapixel
            boxes: Regions of the first image the prompt refers to as obj_1, obj_2, ...
        """
        self._check_prompt(prompt)
        self._check_count(count)
        workflow = self._workflow("edit", quality)
        limit = workflow.references.max
        if not 1 <= len(images) <= limit:
            raise ValueError(f"images must hold 1 to {limit} image ids or URLs")
        data = [await self.load_input(image) for image in images]
        if width is None or height is None:
            width, height = _fit_pixels(*_image_size(data[0]), EDIT_DEFAULT_PIXELS)
        width, height = self._check_size(width, height)
        names = [
            await self.comfy.upload(d, f"flux-mcp-{random.getrandbits(64):016x}.png") for d in data
        ]
        seed = self._seed(seed)
        graph = workflow.fill(
            prompt,
            enhance_prompt,
            images=names,
            width=width,
            height=height,
            batch_size=count,
            seed=seed,
            steps=self._check_steps(steps),
            boxes=layout_rows(boxes) if boxes else None,
        )
        return await self._run(graph, on_progress, {
            "tool": "edit_image", "prompt": prompt, "seed": seed, "quality": quality,
            "width": width, "height": height, "inputs": images,
            "boxes": layout_rows(boxes) if boxes else None,
        })

    async def upscale(
        self, image: str, factor: int = 2, on_progress: ProgressCallback | None = None
    ) -> GenerationResult:
        """Enlarge an image 2x or 4x with an upscaling model"""
        if factor not in (2, 4):
            raise ValueError("factor must be 2 or 4")
        data = await self.load_input(image)
        width, height = _image_size(data)
        limit = self.config.max_upscale_side
        if max(width, height) * factor > limit:
            raise ValueError(
                f"A {width}x{height} image upscaled {factor}x would exceed {limit} px; "
                f"use factor 2 or a smaller image"
            )
        return await self._process_one(
            "upscale", data, on_progress, {"tool": "upscale_image", "inputs": [image],
                                           "factor": factor},
            scale=factor / 4,
        )

    async def remove_background(
        self, image: str, on_progress: ProgressCallback | None = None
    ) -> GenerationResult:
        """Cut out the main subject onto a transparent background"""
        return await self._process_one(
            "remove_background", await self.load_input(image), on_progress,
            {"tool": "remove_background", "inputs": [image]},
        )

    async def generate_video(
        self,
        prompt: str,
        width: int = VIDEO_WIDTH,
        height: int = VIDEO_HEIGHT,
        length: int = VIDEO_DEFAULT_FRAMES,
        seed: int | None = None,
        steps: int | None = None,
        quality: Quality = "fast",
        negative_prompt: str | None = None,
    ) -> VideoJob:
        """Start a text-to-video job"""
        return await self._start_video(
            "video_t2v", "generate_video", prompt, [], width, height, length, seed, steps,
            quality, negative_prompt,
        )

    async def animate_image(
        self,
        image: str,
        prompt: str,
        width: int | None = None,
        height: int | None = None,
        length: int = VIDEO_DEFAULT_FRAMES,
        seed: int | None = None,
        steps: int | None = None,
        quality: Quality = "fast",
        negative_prompt: str | None = None,
    ) -> VideoJob:
        """
        Start an image-to-video job: the image is the first frame

        Args:
            width, height: Video size; by default the image's aspect ratio at about 480p
        """
        return await self._start_video(
            "video_i2v", "animate_image", prompt, [image], width, height, length, seed, steps,
            quality, negative_prompt,
        )

    async def interpolate_video(
        self,
        first_image: str,
        last_image: str,
        prompt: str,
        width: int | None = None,
        height: int | None = None,
        length: int = VIDEO_DEFAULT_FRAMES,
        seed: int | None = None,
        steps: int | None = None,
        quality: Quality = "fast",
        negative_prompt: str | None = None,
    ) -> VideoJob:
        """
        Start a job for a video that goes from ``first_image`` to ``last_image``

        Args:
            width, height: Video size; by default the first image's aspect ratio at about 480p
        """
        return await self._start_video(
            "video_flf", "interpolate_video", prompt, [first_image, last_image], width, height,
            length, seed, steps, quality, negative_prompt,
        )

    async def generate_long_video(
        self,
        segments: list[VideoSegment],
        start_image: str | None = None,
        width: int | None = None,
        height: int | None = None,
        seed: int | None = None,
        steps: int | None = None,
        quality: Quality = "fast",
        negative_prompt: str | None = None,
        keyframes_only: bool = False,
    ) -> VideoJob:
        """
        Start a job that renders a video in parts and joins them

        Each part starts from the previous part's last frame (the first from
        ``start_image``, or from a FLUX image of the first prompt). A part with
        an ``end`` frame runs first to last frame, so the video stays on track;
        an ``end`` given as text is drawn with FLUX from the part's first frame,
        with the video's first frame as a second reference so the setting holds.

        Args:
            keyframes_only: Only draw the first frame and the text ends, and return
                them (a KeyframesResult) for approval before the long render
        """
        limit = self.config.video_max_segments
        if not 1 <= len(segments) <= limit:
            raise ValueError(f"segments must hold 1 to {limit} parts")
        for segment in segments:
            self._check_video_request(segment.prompt, negative_prompt, segment.length)
            if segment.end is not None and not self._is_image_ref(segment.end):
                self._check_prompt(segment.end)
        self._check_join_frames(1 + sum(s.length - 1 for s in segments))
        self._workflow("video_flf", quality)  # checks quality
        # Inputs given as URLs are fetched once, now, so a bad one fails this call
        start = await self._store_input(start_image) if start_image else None
        ends = [
            await self._store_input(s.end) if s.end and self._is_image_ref(s.end) else None
            for s in segments
        ]
        if width is None or height is None:
            width, height = (VIDEO_WIDTH, VIDEO_HEIGHT) if start is None else _fit_pixels(
                start.width, start.height, VIDEO_WIDTH * VIDEO_HEIGHT
            )
        width, height = self._check_size(width, height, self.config.video_max_side)
        seed = self._seed(seed)
        parts = [
            Part(s.prompt, s.length, (seed + i) % (MAX_SEED + 1), end=s.end,
                 end_frame=end.id if end else None)
            for i, (s, end) in enumerate(zip(segments, ends))
        ]
        parts[0].start_frame = start.id if start else None
        plan = LongVideoPlan(
            parts, width, height, seed, self._check_steps(steps), quality, negative_prompt,
            anchor=start.id if start else None, keyframes_only=keyframes_only,
        )
        return self._start_job("long_video", plan.to_state())

    async def regenerate_segment(
        self,
        video: str,
        part: int,
        prompt: str | None = None,
        end: str | None = None,
        ripple: bool = False,
        seed: int | None = None,
    ) -> VideoJob:
        """
        Start a job that re-renders one part of a long video and joins it with the
        other parts' clips into a new video

        Args:
            part: 1-based index of the part
            prompt, end: Replace the part's prompt or end (as in VideoSegment)
            ripple: Also re-render every later part, continuing from the new one (their
                end frames are kept). Without it the part is rendered toward the next
                part's first frame, so the later clips still fit and are reused.
            seed: Seed for the new render; random by default, so the same prompt gives
                a different take
        """
        video_id = self._video_id(video)
        metadata = self.store.video_metadata(video_id)
        plan = plan_from_metadata(video_id, metadata, self._last_frame_of)
        parts = plan.parts
        if not 1 <= part <= len(parts):
            raise ValueError(f"part must be between 1 and {len(parts)}")
        index = part - 1
        target, is_last = parts[index], index == len(parts) - 1
        if prompt is not None:
            self._check_video_request(prompt, plan.negative_prompt, target.length)
            target.prompt = prompt
        if end is not None:
            if not ripple and not is_last:
                raise ValueError(
                    f"Part {part} must end on part {part + 1}'s first frame so the later "
                    "parts still fit; pass ripple=true to re-render them too with a new end"
                )
            if self._is_image_ref(end):
                target.end, target.end_frame = end, (await self._store_input(end)).id
            else:
                self._check_prompt(end)
                target.end, target.end_frame = end, None
        if not ripple and not is_last:
            target.end_frame = parts[index + 1].start_frame
        target.seed = self._seed(seed)
        for p in parts[index:] if ripple else [target]:
            p.video = p.prompt_id = None
        plan.regenerated_from, plan.regenerated_part = video_id, part
        return self._start_job("long_video", plan.to_state())

    async def _render_long_video(self, job: VideoJob) -> VideoResult | KeyframesResult:
        """
        Run a long-video plan (job.state), skipping parts that already have a clip

        Saves the plan after each step, so a restarted server resumes where it
        stopped, waiting for the ComfyUI prompt that was in flight.
        """
        plan = LongVideoPlan.from_state(job.state)
        started = time.monotonic()
        durations: list[float] = []

        def checkpoint() -> None:
            job.state = plan.to_state()
            job.save()

        def stage(label: Callable[[], str] | str) -> ProgressCallback:
            async def report(elapsed: float, status: str) -> None:
                text = label() if callable(label) else label
                await job.report(time.monotonic() - started, f"{text}: {status}")
            return report

        parts, count = plan.parts, len(plan.parts)
        if parts[0].start_frame is None:
            parts[0].start_frame = (await self.generate(
                parts[0].prompt, plan.width, plan.height, seed=plan.seed,
                on_progress=stage("first frame"),
            )).images[0].id
            checkpoint()
        plan.anchor = plan.anchor or parts[0].start_frame

        frame = parts[0].start_frame
        for i, part in enumerate(parts):
            if part.video is None:
                part.start_frame = frame
                if part.end and part.end_frame is None:
                    part.end_frame = await self._draw_end(
                        plan, part, stage(f"part {i + 1} of {count}, drawing its last frame")
                    )
                    checkpoint()
                if not plan.keyframes_only:
                    todo = sum(1 for p in parts[i:] if p.video is None)
                    part_started = time.monotonic()

                    def label(i: int = i, todo: int = todo, t0: float = part_started) -> str:
                        text = f"part {i + 1} of {count}"
                        if durations:
                            average = sum(durations) / len(durations)
                            left = max(0.0, average * todo - (time.monotonic() - t0))
                            text += f" ({format_eta(left)} in all)"
                        return text

                    clip = await self._render_part(plan, part, stage(label), checkpoint)
                    durations.append(time.monotonic() - part_started)
                    part.video, part.prompt_id = clip.video.id, None
                    checkpoint()
            if plan.keyframes_only:
                # The clip's last frame isn't known before rendering: draw the next end
                # from this part's end frame, or else its first
                frame = part.end_frame or frame
            else:
                frame = part.end_frame or self._last_frame_of(part.video)

        if plan.keyframes_only:
            return self._keyframes_result(plan)
        if count == 1 and plan.regenerated_from is None:
            return self._stored_video_result(parts[0].video)
        return await self._join_parts(plan, stage("joining the parts"), checkpoint)

    async def _draw_end(
        self, plan: LongVideoPlan, part: Part, on_progress: ProgressCallback
    ) -> str:
        """Draw a part's text end from its first frame, anchored to the video's first frame"""
        images, prompt = [part.start_frame], part.end
        if plan.anchor and plan.anchor != part.start_frame:
            images.append(plan.anchor)
            anchored = f"{part.end.rstrip()}\n{ANCHOR_INSTRUCTION}"
            if len(anchored) <= self.config.max_prompt_chars:
                prompt = anchored
        return (await self.edit(
            prompt, images, plan.width, plan.height, seed=part.seed, on_progress=on_progress,
        )).images[0].id

    async def _render_part(
        self,
        plan: LongVideoPlan,
        part: Part,
        on_progress: ProgressCallback,
        checkpoint: Callable[[], None],
    ) -> VideoResult:
        images = [part.start_frame, part.end_frame] if part.end_frame else [part.start_frame]
        workflow, graph, metadata = await self._video_graph(
            "video_flf" if part.end_frame else "video_i2v", plan.tool, part.prompt, images,
            plan.width, plan.height, part.length, part.seed, plan.steps, plan.quality,
            plan.negative_prompt,
        )

        def submitted(prompt_id: str) -> None:
            part.prompt_id = prompt_id
            checkpoint()

        return await self._run_video(graph, on_progress, metadata, workflow.outputs,
                                     part.prompt_id, submitted)

    async def _join_parts(
        self, plan: LongVideoPlan, on_progress: ProgressCallback, checkpoint: Callable[[], None]
    ) -> VideoResult:
        # Each later clip starts on the previous clip's last frame, so the join drops
        # their first frames; the first clip keeps its own, the video's opening frame
        clips = [
            (p.video, 0 if i == 0 else 1, self._video_info(p.video).frames - 1)
            for i, p in enumerate(plan.parts)
        ]
        workflow, graph, frames = await self._join_graph(clips)
        metadata = {
            "tool": plan.tool, "seed": plan.seed, "quality": plan.quality,
            "steps": plan.steps, "negative_prompt": plan.negative_prompt,
            "width": plan.width, "height": plan.height, "frames": frames, "fps": VIDEO_FPS,
            "anchor": plan.anchor, "keyframes": plan.keyframes(), "segments": plan.segments(),
            "regenerated_from": plan.regenerated_from, "regenerated_part": plan.regenerated_part,
        }

        def submitted(prompt_id: str) -> None:
            plan.join_prompt_id = prompt_id
            checkpoint()

        return await self._run_video(graph, on_progress, metadata, workflow.outputs,
                                     plan.join_prompt_id, submitted)

    def _keyframes_result(self, plan: LongVideoPlan) -> KeyframesResult:
        def image(image_id: str) -> StoredImage:
            stored = self.store.get(image_id)
            if stored is None:
                raise ValueError(f"Keyframe {image_id} is no longer stored")
            return stored

        return KeyframesResult(
            image(plan.parts[0].start_frame),
            [{"prompt": p.prompt, "end": p.end_frame, "length": p.length} for p in plan.parts],
            [image(p.end_frame) if p.end_frame else None for p in plan.parts],
            plan.seed,
        )

    async def join_videos(
        self, clips: list[ClipRange], seamless: bool = True, crf: float | None = None
    ) -> VideoJob:
        """
        Start a job that joins stored videos, or ranges of their frames, into one

        Args:
            seamless: Later clips continue from the previous clip's last frame (as
                long-video parts and clips started from a last_frame do), so their
                first frame is dropped unless a clip gives its own start
            crf: H.264 quality of the result (lower is better)

        The result records its hard cuts (the frames where a new shot starts), so
        finish_video doesn't interpolate across them: every join when not seamless,
        a seamless join where a clip is trimmed, and the clips' own cuts.
        """
        if not 1 <= len(clips) <= self.workflows["join_videos"].references.max:
            raise ValueError(
                f"clips must hold 1 to {self.workflows['join_videos'].references.max} videos"
            )
        self._encoding(crf)  # checks crf before anything is uploaded
        resolved, infos = [], []
        for i, clip in enumerate(clips):
            video_id = self._video_id(clip.video)
            info = self._video_info(video_id)
            start = clip.start if clip.start is not None else int(seamless and i > 0)
            end = clip.end if clip.end is not None else info.frames - 1
            start, end = (v + info.frames if v < 0 else v for v in (start, end))
            if not 0 <= start <= end < info.frames:
                raise ValueError(f"Clip {i + 1} ({video_id}) has frames 0 to {info.frames - 1}; "
                                 f"start {clip.start} and end {clip.end} don't fit")
            resolved.append((video_id, start, end))
            infos.append(info)
        if len({(info.width, info.height) for info in infos}) > 1:
            raise ValueError("All clips must have the same size: "
                             + ", ".join(f"{i.width}x{i.height}" for i in infos))
        if len({round(info.fps, 2) for info in infos}) > 1:
            raise ValueError("All clips must have the same frame rate: "
                             + ", ".join(f"{i.fps:g}" for i in infos))
        workflow, graph, frames = await self._join_graph(resolved, crf)
        metadata = {
            "tool": "join_videos", "width": infos[0].width, "height": infos[0].height,
            "frames": frames, "fps": infos[0].fps, "crf": crf,
            "clips": [{"video": v, "start": s, "end": e} for v, s, e in resolved],
            "cuts": self._join_cuts(resolved, infos, seamless),
        }
        return self._start_job("graph", {"graph": graph, "metadata": metadata,
                                         "outputs": workflow.outputs})

    def _join_cuts(
        self, clips: list[tuple[str, int, int]], infos: list[VideoInfo], seamless: bool
    ) -> list[int]:
        """Frames of a join that start a new shot"""
        cuts, offset = [], 0
        for i, (video_id, start, end) in enumerate(clips):
            # A seamless join continues only from the previous clip's very last frame
            run_on = (seamless and start <= 1 and i > 0
                      and clips[i - 1][2] == infos[i - 1].frames - 1)
            if i > 0 and not run_on:
                cuts.append(offset)
            cuts += [offset + c - start for c in self._stored_cuts(video_id) if start < c <= end]
            offset += end - start + 1
        return cuts

    async def _join_graph(
        self, clips: list[tuple[str, int, int]], crf: float | None = None
    ) -> tuple[Workflow, dict[str, Any], int]:
        """Upload clips and fill the join workflow; clips are (video id, start, end inclusive)"""
        frames = sum(end - start + 1 for _, start, end in clips)
        self._check_join_frames(frames)
        names = [
            await self.comfy.upload(self.store.video_path_for(video_id).read_bytes(),
                                    f"flux-mcp-{random.getrandbits(64):016x}.mp4")
            for video_id, _, _ in clips
        ]
        workflow = self.workflows["join_videos"]
        graph = workflow.fill(
            "", False, images=names,
            image_values=[{"start": start, "length": end - start + 1} for _, start, end in clips],
            poster_frame=frames // 2, **self._encoding(crf),
        )
        return workflow, graph, frames

    async def finish_video(
        self,
        video: str,
        upscale: int | None = None,
        fps: int | None = None,
        crf: float | None = None,
        cuts: list[int] | None = None,
    ) -> VideoJob:
        """
        Start a job that post-processes a stored video into a new one

        Args:
            upscale: 2 or 4: enlarge every frame with Real-ESRGAN
            fps: A multiple of the video's frame rate: add frames in between with a
                frame interpolation model (FILM), keeping the duration
            crf: H.264 quality of the result (lower is better)
            cuts: Frames that start a new shot; interpolation holds the frame before
                each instead of blending across it. Default: the cuts join_videos
                recorded ([] for none)
        """
        if upscale is None and fps is None and crf is None:
            raise ValueError("Give upscale, fps or crf")
        if upscale not in (None, 2, 4):
            raise ValueError("upscale must be 2 or 4")
        encoding = self._encoding(crf)
        video_id = self._video_id(video)
        info = self._video_info(video_id)
        width, height = info.width * (upscale or 1), info.height * (upscale or 1)
        if max(width, height) > self.config.max_upscale_side:
            raise ValueError(f"A {info.width}x{info.height} video upscaled {upscale}x would "
                             f"exceed {self.config.max_upscale_side} px")
        multiplier = 1
        if fps is not None:
            multiplier = round(fps / info.fps)
            if multiplier < 2 or abs(multiplier * info.fps - fps) > 0.01:
                options = ", ".join(f"{info.fps * m:g}" for m in (2, 3, 4))
                raise ValueError(f"fps must be a whole multiple of the video's {info.fps:g} fps "
                                 f"({options}, ...): interpolation adds whole frames between "
                                 "each pair")
            if multiplier > 16:
                raise ValueError("fps can be at most 16 times the video's frame rate")
        if cuts is None:
            cuts = self._stored_cuts(video_id)
        elif any(not 1 <= c < info.frames for c in cuts):
            raise ValueError(f"cuts must be frames 1 to {info.frames - 1} (a cut is the first "
                             "frame of a new shot)")
        cuts = sorted(set(cuts))
        frames = (info.frames - 1) * multiplier + 1
        # Float frames in ComfyUI: the 4x upscale of every frame, then the interpolated set
        # (copied twice more when held at cuts: the shots, then the shots joined)
        held = multiplier > 1 and bool(cuts)
        buffer = max(info.frames * 16 * info.width * info.height if upscale else 0,
                     frames * width * height * (3 if held else 1)) * 3 * 4
        if buffer > self.config.video_finish_max_gib * 1024**3:
            raise ValueError(
                f"Finishing this video needs about {buffer / 1024**3:.0f} GiB in ComfyUI, more "
                f"than the {self.config.video_finish_max_gib:g} GiB allowed; finish a shorter "
                "range (join_videos can cut one) or use a lower factor"
            )
        name = await self.comfy.upload(self.store.video_path_for(video_id).read_bytes(),
                                       f"flux-mcp-{random.getrandbits(64):016x}.mp4")
        workflow = self.workflows["finish_video"]
        graph = workflow.fill(
            "", False,
            bypass=[s for s, used in (("upscale", upscale), ("interpolate", fps)) if not used],
            video=name, scale=(upscale or 4) / 4, interp_model=self.config.video_interp_model,
            multiplier=max(multiplier, 2), fps=info.fps * multiplier,
            poster_frame=frames // 2, **encoding,
        )
        if held:
            hold_at_cuts(graph, workflow.stages["interpolate"].output, info.frames, cuts,
                         multiplier)
        source = self.store.video_metadata(video_id)
        metadata = {
            "tool": "finish_video", "source": video_id, "upscale": upscale, "crf": crf,
            "width": width, "height": height, "frames": frames, "fps": info.fps * multiplier,
            "seed": source.get("seed"), "prompt": source.get("prompt"),
            "cuts": [c * multiplier for c in cuts],
        }
        return self._start_job("graph", {"graph": graph, "metadata": metadata,
                                         "outputs": workflow.outputs})

    async def video_frame(
        self, video: str, frame: int | None = None, seconds: float | None = None
    ) -> tuple[StoredImage, dict[str, Any]]:
        """
        Store one frame of a stored video as an image

        Args:
            frame: 0-based frame number; negative counts from the end (-1 = last)
            seconds: Time in the video instead of a frame number
        """
        if (frame is None) == (seconds is None):
            raise ValueError("Give either frame or seconds")
        video_id = self._video_id(video)
        info = self._video_info(video_id)
        if seconds is not None:
            if seconds < 0:
                raise ValueError("seconds must not be negative")
            index = min(round(seconds * info.fps), info.frames - 1)
        else:
            index = frame + info.frames if frame < 0 else frame
        if not 0 <= index < info.frames:
            raise ValueError(f"The video has frames 0 to {info.frames - 1} "
                             f"({info.frames / info.fps:.2f} s at {info.fps:g} fps)")
        path = self.store.video_path_for(video_id)
        image = (await asyncio.to_thread(read_frames, path, [index]))[index]
        metadata = _finish_metadata({
            "tool": "get_video_frame", "video": video_id, "frame": index,
            "seconds": round(index / info.fps, 3),
        }, {})
        stored = self.store.save(_png(image), metadata)
        return stored, metadata

    async def video_contact_sheet(
        self, video: str, every_s: float = 1.0, columns: int | None = None
    ) -> tuple[StoredImage, dict[str, Any]]:
        """Store a grid of a video's frames, every ``every_s`` seconds plus the last one"""
        if every_s <= 0:
            raise ValueError("every_s must be positive")
        if columns is not None and columns < 1:
            raise ValueError("columns must be at least 1")
        video_id = self._video_id(video)
        info = self._video_info(video_id)
        step = max(1, round(every_s * info.fps))
        indices = list(range(0, info.frames, step))
        if indices[-1] != info.frames - 1:
            indices.append(info.frames - 1)
        if len(indices) > CONTACT_SHEET_MAX_FRAMES:
            shortest = info.frames / info.fps / (CONTACT_SHEET_MAX_FRAMES - 1)
            raise ValueError(f"That is {len(indices)} frames; a sheet holds at most "
                             f"{CONTACT_SHEET_MAX_FRAMES}. Use every_s >= {shortest:.1f}")
        path = self.store.video_path_for(video_id)
        frames = await asyncio.to_thread(read_frames, path, indices)
        sheet = await asyncio.to_thread(contact_sheet, [
            (frames[i], f"#{i}  {i / info.fps:.1f}s") for i in indices
        ], columns)
        metadata = _finish_metadata({
            "tool": "video_contact_sheet", "video": video_id, "every_s": every_s,
            "frames": indices,
        }, {})
        return self.store.save(_png(sheet), metadata), metadata

    def video_job(self, job_id: str) -> VideoJob | None:
        """
        A video job by id: one this process runs, or one from its record after a
        restart (finished jobs come back with their result, unfinished ones resume)
        """
        job = self.video_jobs.get(job_id)
        if job is not None:
            return job
        record = self.video_jobs.record(job_id)
        if record is None:
            return None
        if record["status"] == "running":
            runner = self._runners.get(record.get("kind"))
            if runner is None:
                return None
            logger.info(f"Resuming video job {record['job_id']} from its record")
            return self.video_jobs.start(runner, record["kind"], record["state"],
                                         record["job_id"])
        result = None
        if record["status"] == "done":
            try:
                result = self._load_result(record.get("result") or {})
            except ValueError as e:
                record.update(status="failed", error=str(e))
        return self.video_jobs.restore(record, result)

    async def cancel_video(self, job_id: str) -> dict[str, Any]:
        """
        Cancel a video job: its ComfyUI prompt is removed or interrupted, and a long
        video stops before its next part

        Returns:
            {"status": the job's status now, "was": its status before, "clips":
            clips a long video had already rendered}

        Raises:
            ValueError: Unknown or expired job
        """
        job = self.video_jobs.get(job_id)
        if job is not None:
            was, state = job.status, job.state
            if self.video_jobs.cancel(job):
                await self.video_jobs.wait(job, 30)
        else:
            record = self.video_jobs.record(job_id)
            if record is None:
                raise ValueError(f"Unknown or expired video job '{job_id}'")
            was, state = record["status"], record.get("state", {})
            if was == "running":
                # Its server stopped mid-job: cancel what it left in ComfyUI
                for prompt_id in _prompt_ids(state):
                    await self.comfy.cancel(prompt_id)
                self.video_jobs.mark(record, "cancelled")
        status = job.status if job is not None else record["status"]
        clips = [p["video"] for p in state.get("parts", []) if p.get("video")]
        return {"status": status, "was": was, "clips": clips}

    def _start_job(self, kind: str, state: dict[str, Any]) -> VideoJob:
        return self.video_jobs.start(self._runners[kind], kind, state)

    async def _run_graph_job(self, job: VideoJob) -> VideoResult:
        """A job that runs one filled graph (job.state: graph, metadata, outputs)"""
        state = job.state

        def submitted(prompt_id: str) -> None:
            state["prompt_id"] = prompt_id
            job.save()

        return await self._run_video(state["graph"], job.report, state["metadata"],
                                     state["outputs"], state.get("prompt_id"), submitted)

    @staticmethod
    def _describe_result(result: Any) -> dict[str, Any]:
        """What a job record keeps of its result"""
        if isinstance(result, KeyframesResult):
            return {"keyframes": {"start": result.start.id, "segments": result.segments,
                                  "seed": result.seed}}
        return {"video": result.video.id}

    def _load_result(self, ref: dict[str, Any]) -> VideoResult | KeyframesResult:
        if "keyframes" in ref:
            k = ref["keyframes"]
            ends = [s["end"] for s in k["segments"]]
            images = {i: self.store.get(i) for i in [k["start"], *filter(None, ends)]}
            if None in images.values():
                raise ValueError("The job's keyframes are no longer stored")
            return KeyframesResult(images[k["start"]], k["segments"],
                                   [images[e] if e else None for e in ends], k["seed"])
        return self._stored_video_result(ref.get("video", ""))

    def _stored_video_result(self, video_id: str) -> VideoResult:
        video = self.store.get_video(video_id)
        if video is None:
            raise ValueError(f"Video {video_id} is no longer stored")
        metadata = self.store.video_metadata(video_id)
        last = self.store.get(metadata["last_frame"]) if metadata.get("last_frame") else None
        return VideoResult(video, metadata.get("seed"), video.width, video.height,
                           metadata.get("frames", 0), metadata.get("fps", VIDEO_FPS), last,
                           metadata)

    def _video_id(self, video: str) -> str:
        """The id in a video id or one of this server's video URLs, if that video is stored"""
        video = video.strip()
        own_prefix = f"{self.store.public_base_url}/videos/"
        if video.startswith(own_prefix):
            video = video[len(own_prefix):].removesuffix(".mp4")
        if not ID_PATTERN.match(video):
            raise ValueError("video must be a video id or URL returned by this server")
        if self.store.video_path_for(video) is None:
            raise ValueError(f"No video {video} on this server")
        return video

    def _video_info(self, video_id: str) -> VideoInfo:
        """Size, rate and frame count: from the video's metadata, else read from the file"""
        m = self.store.video_metadata(video_id)
        if all(m.get(k) for k in ("width", "height", "fps", "frames")):
            return VideoInfo(m["width"], m["height"], float(m["fps"]), m["frames"])
        return probe(self.store.video_path_for(video_id))

    def _last_frame_of(self, video_id: str) -> str:
        """Image id of a stored clip's last frame"""
        last = self.store.video_metadata(video_id).get("last_frame")
        if not last or self.store.path_for(last) is None:
            raise ValueError(f"Clip {video_id} has no stored last frame")
        return last

    def _stored_cuts(self, video_id: str) -> list[int]:
        """The hard cuts recorded with a video (join_videos, finish_video)"""
        return list(self.store.video_metadata(video_id).get("cuts") or [])

    def _check_join_frames(self, frames: int) -> None:
        limit = self.config.video_max_join_frames
        if frames > limit:
            raise ValueError(f"The joined video would have {frames} frames; the limit is "
                             f"{limit} (FLUX_VIDEO_MAX_JOIN_FRAMES)")

    def _encoding(self, crf: float | None) -> dict[str, Any]:
        """SaveVideo settings: re-encode at a CRF if one is asked for or configured"""
        crf = crf if crf is not None else self.config.video_crf
        if crf is None:
            return {}
        if not 0 <= crf <= 51:
            raise ValueError("crf must be between 0 and 51 (18 looks lossless, 23 is typical)")
        return {"encoding": "re-encode", "crf": float(crf)}

    async def _start_video(
        self,
        workflow_name: str,
        tool: str,
        prompt: str,
        images: list[str],
        width: int | None,
        height: int | None,
        length: int,
        seed: int | None,
        steps: int | None,
        quality: Quality,
        negative_prompt: str | None,
    ) -> VideoJob:
        """Check the request and upload its images now, then render in the background"""
        workflow, graph, metadata = await self._video_graph(
            workflow_name, tool, prompt, images, width, height, length, seed, steps, quality,
            negative_prompt,
        )
        return self._start_job("graph", {"graph": graph, "metadata": metadata,
                                         "outputs": workflow.outputs})

    async def _video_graph(
        self,
        workflow_name: str,
        tool: str,
        prompt: str,
        images: list[str],
        width: int | None,
        height: int | None,
        length: int,
        seed: int | None,
        steps: int | None,
        quality: Quality,
        negative_prompt: str | None,
    ) -> tuple[Workflow, dict[str, Any], dict[str, Any]]:
        """Check a video request, upload its frames and fill its workflow"""
        self._check_video_request(prompt, negative_prompt, length)
        workflow = self._workflow(workflow_name, quality)
        data = [await self.load_input(image) for image in images]
        if width is None or height is None:
            width, height = (VIDEO_WIDTH, VIDEO_HEIGHT) if not data else _fit_pixels(
                *_image_size(data[0]), VIDEO_WIDTH * VIDEO_HEIGHT
            )
        width, height = self._check_size(width, height, self.config.video_max_side)
        names = [
            await self.comfy.upload(d, f"flux-mcp-{random.getrandbits(64):016x}.png") for d in data
        ]
        seed = self._seed(seed)
        steps = self._check_steps(steps)
        graph = workflow.fill(
            prompt,
            enhance_prompt=False,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            length=length,
            seed=seed,
            steps=steps,
            split=max(1, steps // 2) if steps else None,
            poster_frame=length // 2,
            start_image=names[0] if names else None,
            end_image=names[1] if len(names) > 1 else None,
            **self._encoding(None),
        )
        metadata = {
            "tool": tool, "prompt": prompt, "negative_prompt": negative_prompt, "seed": seed,
            "quality": quality, "width": width, "height": height, "frames": length,
            "fps": VIDEO_FPS, "inputs": images or None,
        }
        return workflow, graph, metadata

    def _check_video_request(
        self, prompt: str, negative_prompt: str | None, length: int
    ) -> None:
        self._check_prompt(prompt)
        if negative_prompt is not None and len(negative_prompt) > self.config.max_prompt_chars:
            raise ValueError(
                f"negative_prompt is longer than {self.config.max_prompt_chars} characters"
            )
        max_frames = self.config.video_max_frames
        if not 5 <= length <= max_frames or length % 4 != 1:
            raise ValueError(
                f"length must be 4k+1 frames between 5 and {max_frames} "
                f"(e.g. 81 for 5 s at {VIDEO_FPS} fps)"
            )

    def _is_image_ref(self, value: str) -> bool:
        """Whether a string names an image (id or URL) rather than describing one"""
        value = value.strip()
        return self._own_image_id(value) is not None or value.startswith(("http://", "https://"))

    async def _store_input(self, image: str) -> StoredImage:
        """An input image as a stored image: own ids as they are, URLs downloaded and stored"""
        image_id = self._own_image_id(image)
        stored = self.store.get(image_id) if image_id else None
        if stored is None:
            stored = self.store.save(await self.load_input(image),
                                     {"tool": "input", "url": image.strip()})
        return stored

    async def get_image(self, image: str | None = None) -> tuple[StoredImage, dict[str, Any]]:
        """
        A stored image and its metadata; the most recent one when ``image`` is None

        Raises:
            ValueError: Unknown or malformed id, or no images yet
        """
        if image is None:
            stored = self.store.latest()
            if stored is None:
                raise ValueError("No images have been stored yet")
        else:
            image_id = self._own_image_id(image)
            stored = self.store.get(image_id) if image_id else None
            if stored is None:
                raise ValueError(f"No image {image!r} on this server")
        return stored, self.store.metadata(stored)

    async def unload_models(self) -> None:
        """Ask ComfyUI to free all model memory now (models reload on the next request)"""
        self._cancel_unload()
        await self.comfy.free()
        self._models_loaded = False
        logger.info("Asked ComfyUI to unload models")

    def memory_status(self) -> dict[str, Any]:
        """Whether flux-mcp has left models loaded, and when the idle unload fires"""
        remaining = None
        if self._unload_at is not None:
            remaining = max(0, round(self._unload_at - time.monotonic()))
        return {
            "models_loaded": self._models_loaded,
            "idle_unload_after_s": self.config.idle_unload_s or None,
            "idle_unload_in_s": remaining,
            "jobs_running": self._active_jobs,
        }

    async def _process_one(
        self,
        workflow: str,
        data: bytes,
        on_progress: ProgressCallback | None,
        metadata: dict[str, Any],
        **values: Any,
    ) -> GenerationResult:
        """Run a single-image workflow (no prompt, no seed)"""
        name = await self.comfy.upload(data, f"flux-mcp-{random.getrandbits(64):016x}.png")
        graph = self.workflows[workflow].fill("", enhance_prompt=False, image=name, **values)
        return await self._run(graph, on_progress, metadata)

    async def load_input(self, image: str) -> bytes:
        """
        Read an edit input given as an image id or an http(s) URL

        Raises:
            ValueError: Unknown id, unsupported URL, too large, or not an image
        """
        image_id = self._own_image_id(image)
        if image_id:
            path = self.store.path_for(image_id)
            if path is None:
                raise ValueError(f"No image with id {image_id} on this server")
            return path.read_bytes()

        image = image.strip()

        if not image.startswith(("http://", "https://")):
            raise ValueError("image must be an image id returned by this server or an http(s) URL")
        data = await self._download(image)
        _image_size(data)  # validates that it is an image
        return data

    async def _download(self, url: str) -> bytes:
        limit = self.config.max_input_bytes
        try:
            async with self.downloader.stream("GET", url, follow_redirects=True) as response:
                if response.status_code >= 400:
                    raise ValueError(f"Fetching {url} returned HTTP {response.status_code}")
                chunks, size = [], 0
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > limit:
                        raise ValueError(f"Image at {url} is larger than {limit} bytes")
                    chunks.append(chunk)
                return b"".join(chunks)
        except httpx.HTTPError as e:
            raise ValueError(f"Could not fetch {url}: {e}") from e

    def _own_image_id(self, image: str) -> str | None:
        """The id in an image id or one of this server's image URLs, else None"""
        image = image.strip()
        own_prefix = f"{self.store.public_base_url}/images/"
        if image.startswith(own_prefix):
            image = image[len(own_prefix):].removesuffix(".png")
        return image if ID_PATTERN.match(image) else None

    async def _run(
        self,
        graph: dict[str, Any],
        on_progress: ProgressCallback | None,
        metadata: dict[str, Any],
    ) -> GenerationResult:
        """Submit a graph, wait for it, and store its images with metadata"""
        async with self._job():
            output = await self.comfy.wait(
                await self.comfy.submit(graph), self.config.timeout_s, on_progress
            )
            self._models_loaded = True
            caption = output.texts[0].strip() if output.texts else None
            metadata = _finish_metadata(metadata, graph)
            if caption:
                metadata["caption"] = caption
            images = [self.store.save(await self.comfy.fetch(o), metadata) for o in output.images]
        return GenerationResult(
            images, metadata.get("seed"), images[0].width, images[0].height, caption, metadata
        )

    async def _run_video(
        self,
        graph: dict[str, Any],
        on_progress: ProgressCallback | None,
        metadata: dict[str, Any],
        outputs: dict[str, str],
        prompt_id: str | None = None,
        on_submit: Callable[[str], None] | None = None,
    ) -> VideoResult:
        """
        Submit a video graph, wait for it, and store the video with its poster
        frame, and its last frame as an image

        Args:
            outputs: The workflow's output nodes: "video", "poster", "last_frame"
            prompt_id: A prompt already submitted for this graph (resuming a job):
                wait for it, or submit again if ComfyUI no longer has it
            on_submit: Called with the prompt id once submitted
        """
        async with self._job():
            output = None
            if prompt_id is not None:
                try:
                    output = await self.comfy.wait(prompt_id, self.config.video_timeout_s,
                                                   on_progress)
                except PromptLost:
                    logger.info(f"ComfyUI no longer has prompt {prompt_id}; submitting again")
            if output is None:
                prompt_id = await self.comfy.submit(graph)
                if on_submit is not None:
                    on_submit(prompt_id)
                output = await self.comfy.wait(prompt_id, self.config.video_timeout_s,
                                               on_progress)
            self._models_loaded = True
            found = {o.node: o for o in [*output.videos, *output.images]}
            if outputs["video"] not in found or outputs["poster"] not in found:
                raise ComfyError("ComfyUI finished the video job without a video and poster")
            video_out = found[outputs["video"]]
            metadata = _finish_metadata(metadata, graph)
            # ComfyUI reports what it actually wrote
            for key, reported in (("frames", "frame_count"), ("width", "width"),
                                  ("height", "height")):
                metadata[key] = video_out.info.get(reported) or metadata[key]
            last_frame = None
            if outputs.get("last_frame") in found:
                last_frame = self.store.save(
                    await self.comfy.fetch(found[outputs["last_frame"]]),
                    {**metadata, "frame": "last frame of a video"},
                )
                metadata["last_frame"] = last_frame.id
            video = self.store.save_video(
                await self.comfy.fetch(video_out),
                await self.comfy.fetch(found[outputs["poster"]]),
                metadata["width"], metadata["height"], metadata,
            )
        return VideoResult(
            video, metadata.get("seed"), video.width, video.height, metadata["frames"],
            metadata["fps"], last_frame, metadata,
        )

    @asynccontextmanager
    async def _job(self) -> AsyncIterator[None]:
        """Count a running ComfyUI job; the idle-unload timer starts when the last one ends"""
        self._active_jobs += 1
        self._cancel_unload()
        try:
            yield
        finally:
            self._active_jobs -= 1
            if self._active_jobs == 0:
                self._schedule_unload()

    def _schedule_unload(self) -> None:
        delay = self.config.idle_unload_s
        if delay <= 0 or not self._models_loaded:
            return
        self._unload_at = time.monotonic() + delay
        self._unload_task = asyncio.create_task(self._unload_when_idle(delay))

    def _cancel_unload(self) -> None:
        if self._unload_task is not None:
            self._unload_task.cancel()
        self._unload_task = None
        self._unload_at = None

    async def _unload_when_idle(self, delay: float) -> None:
        await asyncio.sleep(delay)
        self._unload_task = None  # so unload_models() doesn't cancel this task
        try:
            await self.unload_models()
            logger.info(f"Unloaded models after {delay:.0f} s idle")
        except ComfyError as e:
            logger.warning(f"Idle unload failed: {e}")

    def _workflow(self, name: str, quality: Quality):
        if quality not in QUALITY_SUFFIX:
            raise ValueError("quality must be 'fast' or 'high'")
        return self.workflows[name + QUALITY_SUFFIX[quality]]

    def _check_prompt(self, prompt: str) -> None:
        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty")
        if len(prompt) > self.config.max_prompt_chars:
            raise ValueError(f"prompt is longer than {self.config.max_prompt_chars} characters")

    def _check_count(self, count: int) -> None:
        if not 1 <= count <= self.config.max_count:
            raise ValueError(f"count must be between 1 and {self.config.max_count}")

    def _check_size(self, width: int, height: int, hi: int | None = None) -> tuple[int, int]:
        lo, hi = self.config.min_side, hi or self.config.max_side
        for name, value in (("width", width), ("height", height)):
            if not lo <= value <= hi:
                raise ValueError(f"{name} must be between {lo} and {hi}")
        return _round(width), _round(height)

    @staticmethod
    def _check_steps(steps: int | None) -> int | None:
        if steps is not None and not 1 <= steps <= 100:
            raise ValueError("steps must be between 1 and 100")
        return steps

    @staticmethod
    def _seed(seed: int | None) -> int:
        if seed is None:
            return random.randint(0, MAX_SEED)
        if not 0 <= seed <= MAX_SEED:
            raise ValueError(f"seed must be between 0 and {MAX_SEED}")
        return seed


def _finish_metadata(metadata: dict[str, Any], graph: dict[str, Any]) -> dict[str, Any]:
    """The caller's metadata without empty values, plus graph settings and a timestamp"""
    metadata = {k: v for k, v in metadata.items() if v is not None}
    metadata.update(_graph_settings(graph))
    metadata["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return metadata


def _graph_settings(graph: dict[str, Any]) -> dict[str, Any]:
    """Model and sampler settings worth recording, read from the filled graph"""
    settings = {}
    for node in graph.values():
        inputs = node.get("inputs", {})
        if node.get("class_type") == "UNETLoader":
            # Wan has two experts; the first loader (the high-noise one) names the model
            settings.setdefault("model", inputs.get("unet_name"))
        elif node.get("class_type") in ("KSampler", "KSamplerAdvanced"):
            settings["steps"] = inputs.get("steps")
            settings["cfg"] = inputs.get("cfg")
    return settings


def _prompt_ids(state: Any) -> list[str]:
    """Every ComfyUI prompt id recorded anywhere in a job's state"""
    if isinstance(state, dict):
        found = [v for k, v in state.items() if k.endswith("prompt_id") and isinstance(v, str)]
        return found + [i for v in state.values() for i in _prompt_ids(v)]
    if isinstance(state, list):
        return [i for v in state for i in _prompt_ids(v)]
    return []


def _png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def _round(value: int) -> int:
    return max(SIZE_STEP, round(value / SIZE_STEP) * SIZE_STEP)


def _image_size(data: bytes) -> tuple[int, int]:
    try:
        with Image.open(io.BytesIO(data)) as img:
            return img.width, img.height
    except UnidentifiedImageError as e:
        raise ValueError("The input is not a readable image") from e


def _fit_pixels(width: int, height: int, pixels: int) -> tuple[int, int]:
    scale = sqrt(pixels / (width * height))
    return _round(int(width * scale)), _round(int(height * scale))
