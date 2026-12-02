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
from typing import Annotated, Any, AsyncIterator, Literal

import httpx
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from .boxes import Box, layout_rows
from .comfy_client import ComfyClient, ComfyError, ProgressCallback
from .config import FluxConfig
from .images import ID_PATTERN, ImageStore, StoredImage, StoredVideo
from .uploads import UploadLinks
from .video_jobs import VideoJob, VideoJobs
from .workflows import Workflow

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
    seed: int
    width: int
    height: int
    frames: int
    fps: int
    # The video's last frame, stored as an image (to continue from it)
    last_frame: StoredImage | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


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
        self.video_jobs = VideoJobs(config.video_job_retention_s)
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
    ) -> VideoJob:
        """
        Start a job that renders a video in parts and joins them

        Each part starts from the previous part's last frame (the first from
        ``start_image``, or from a FLUX image of the first prompt). A part with
        an ``end`` frame runs first to last frame, so the video stays on track;
        an ``end`` given as text is drawn with FLUX from the part's first frame.
        """
        limit = self.config.video_max_segments
        if not 1 <= len(segments) <= limit:
            raise ValueError(f"segments must hold 1 to {limit} parts")
        for segment in segments:
            self._check_video_request(segment.prompt, negative_prompt, segment.length)
            if segment.end is not None and not self._is_image_ref(segment.end):
                self._check_prompt(segment.end)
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
        steps = self._check_steps(steps)
        return self.video_jobs.start(lambda on_progress: self._long_video(
            segments, ends, start.id if start else None, width, height, seed, steps, quality,
            negative_prompt, on_progress,
        ))

    async def _long_video(
        self,
        segments: list[VideoSegment],
        ends: list[StoredImage | None],
        frame: str | None,
        width: int,
        height: int,
        seed: int,
        steps: int | None,
        quality: Quality,
        negative_prompt: str | None,
        on_progress: ProgressCallback,
    ) -> VideoResult:
        started = time.monotonic()

        def stage(label: str) -> ProgressCallback:
            async def report(elapsed: float, status: str) -> None:
                await on_progress(time.monotonic() - started, f"{label}: {status}")
            return report

        count = len(segments)
        if frame is None:
            frame = (await self.generate(
                segments[0].prompt, width, height, seed=seed, on_progress=stage("first frame")
            )).images[0].id
        keyframes, clips = [frame], []
        for i, (segment, end) in enumerate(zip(segments, ends)):
            label = f"part {i + 1} of {count}"
            part_seed = (seed + i) % (MAX_SEED + 1)
            end_id = end.id if end else None
            if segment.end and end_id is None:
                end_id = (await self.edit(
                    segment.end, [frame], width, height, seed=part_seed,
                    on_progress=stage(f"{label}, drawing its last frame"),
                )).images[0].id
            images = [frame, end_id] if end_id else [frame]
            workflow, graph, metadata = await self._video_graph(
                "video_flf" if end_id else "video_i2v", "generate_long_video", segment.prompt,
                images, width, height, segment.length, part_seed, steps, quality,
                negative_prompt,
            )
            clip = await self._run_video(graph, stage(label), metadata, workflow.outputs)
            clips.append(clip)
            if end_id:
                keyframes.append(end_id)
            # A drawn end frame is cleaner than the decoded last frame, so continue from it
            frame = end_id or clip.last_frame.id
        if count == 1:
            return clips[0]

        names = [
            await self.comfy.upload(
                clip.video.path.read_bytes(), f"flux-mcp-{random.getrandbits(64):016x}.mp4"
            )
            for clip in clips
        ]
        # Each later clip starts on the previous clip's last frame, so the join drops
        # their first frames; the first clip keeps its own, the video's opening frame
        frames = 1 + sum(clip.frames - 1 for clip in clips)
        workflow = self.workflows["join_videos"]
        graph = workflow.fill("", False, images=names, poster_frame=frames // 2)
        graph[workflow.references.chain[-1]]["inputs"]["batch_index"] = 0
        metadata = {
            "tool": "generate_long_video", "seed": seed, "quality": quality,
            "negative_prompt": negative_prompt, "width": width, "height": height,
            "frames": frames, "fps": VIDEO_FPS, "keyframes": keyframes,
            "segments": [
                {"prompt": s.prompt, "end": s.end, "length": s.length, "video": c.video.id}
                for s, c in zip(segments, clips)
            ],
        }
        return await self._run_video(graph, stage("joining the parts"), metadata,
                                     workflow.outputs)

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
        return self.video_jobs.start(
            lambda on_progress: self._run_video(graph, on_progress, metadata, workflow.outputs)
        )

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
    ) -> VideoResult:
        """
        Submit a video graph, wait for it, and store the video with its poster
        frame, and its last frame as an image

        Args:
            outputs: The workflow's output nodes: "video", "poster", "last_frame"
        """
        async with self._job():
            output = await self.comfy.wait(
                await self.comfy.submit(graph), self.config.video_timeout_s, on_progress
            )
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
            video, metadata["seed"], video.width, video.height, metadata["frames"],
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
