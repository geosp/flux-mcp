"""
Async client for the ComfyUI HTTP API

Plain business logic: no MCP imports. Submits API-format workflows, waits for
them to finish and fetches the resulting images.

Optionally listens on ComfyUI's websocket for sampler progress, which the
HTTP API does not report, so waits can say "step 2/4, ~40 s left".
"""

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import httpx
import websockets

logger = logging.getLogger(__name__)

# Called while waiting: (elapsed seconds, status message)
ProgressCallback = Callable[[float, str], Awaitable[None]]

# A prompt neither queued, running nor in the history for this long is gone (the
# queue was cleared, or ComfyUI restarted); the grace covers the moment between
# leaving the queue and appearing in the history
LOST_AFTER_S = 15.0
WS_RECONNECT_S = 5.0
# What a running node other than a sampler is doing. Counts are shown for nodes whose
# progress has a real total (TextGenerate's is its token limit, so it gets none)
NODE_ACTIVITY = {
    "UNETLoader": "loading models",
    "CLIPLoader": "loading models",
    "VAELoader": "loading models",
    "LoraLoaderModelOnly": "loading models",
    "UpscaleModelLoader": "loading models",
    "FrameInterpolationModelLoader": "loading models",
    "LoadVideo": "reading the video",
    "VAEDecode": "decoding",
    "ImageUpscaleWithModel": "upscaling",
    "FrameInterpolate": "interpolating frames",
    "TextGenerate": "writing the caption",
    "SaveVideo": "encoding",
}
COUNTED = {"VAEDecode", "ImageUpscaleWithModel", "FrameInterpolate"}


class ComfyError(RuntimeError):
    """ComfyUI rejected a workflow, failed while running it, or is unreachable"""


class PromptLost(ComfyError):
    """ComfyUI no longer knows a prompt: not queued, not running, not in its history"""


@dataclass
class _Progress:
    """Latest progress ComfyUI reported for a prompt"""
    node: str | None = None
    value: int = 0
    max: int = 0
    # Sampler steps done when the first step report arrived, and when that was
    first_step: int | None = None
    first_step_at: float = 0.0


@dataclass(frozen=True)
class OutputImage:
    """An image or video ComfyUI wrote, as listed in /history"""
    filename: str
    subfolder: str
    type: str
    # Id of the node that saved it
    node: str = ""
    # What ComfyUI reports about the file: width, height, fps, frame_count, ...
    info: dict[str, Any] = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class JobOutput:
    """
    What a finished prompt produced: saved images, saved videos (SaveVideo reports
    them as animated "images") and text from text-output nodes
    """
    images: list[OutputImage]
    texts: list[str]
    videos: list[OutputImage] = field(default_factory=list)


class ComfyClient:
    """
    Thin wrapper over ComfyUI's /prompt, /history, /view, /upload/image, /queue
    and /system_stats endpoints
    """

    def __init__(
        self,
        http: httpx.AsyncClient,
        poll_interval: float = 0.5,
        ws_url: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        """
        Args:
            http: Client with base_url set to the ComfyUI server
            poll_interval: Seconds between /history checks
            ws_url: ComfyUI's websocket (ws://host:port/ws) for step progress; None
                reports only queued/generating
        """
        self.http = http
        self.poll_interval = poll_interval
        self.ws_url = ws_url
        self.clock = clock
        self.client_id = uuid.uuid4().hex
        # Graphs of the prompts being waited on (to name nodes in progress messages)
        self._graphs: dict[str, dict[str, Any]] = {}
        self._progress: dict[str, _Progress] = {}
        self._listener: asyncio.Task | None = None

    async def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        try:
            response = await self.http.request(method, url, **kwargs)
        except httpx.HTTPError as e:
            raise ComfyError(f"ComfyUI is unreachable: {e}") from e
        if response.status_code >= 400:
            raise ComfyError(f"ComfyUI {method} {url} returned {response.status_code}: "
                             f"{_error_text(response)}")
        return response

    async def submit(self, workflow: dict[str, Any]) -> str:
        """Queue an API-format workflow and return its prompt id"""
        response = await self._request(
            "POST", "/prompt", json={"prompt": workflow, "client_id": self.client_id}
        )
        data = response.json()
        if data.get("node_errors"):
            raise ComfyError(f"ComfyUI rejected the workflow: {data['node_errors']}")
        self._graphs[data["prompt_id"]] = workflow
        return data["prompt_id"]

    async def wait(
        self,
        prompt_id: str,
        timeout: float,
        on_progress: ProgressCallback | None = None,
    ) -> JobOutput:
        """
        Wait for a queued prompt to finish and return what it produced

        Cancelling the waiting task also cancels the prompt in ComfyUI.

        Raises:
            ComfyError: The prompt failed in ComfyUI
            PromptLost: ComfyUI no longer has the prompt (queue cleared, restart)
            TimeoutError: It did not finish within ``timeout`` seconds (it is
                removed from the queue or interrupted)
        """
        self._listen()
        start = time.monotonic()
        missing_since = None
        try:
            while True:
                elapsed = time.monotonic() - start
                entry = (await self._request("GET", f"/history/{prompt_id}")).json().get(prompt_id)
                if entry is not None:
                    return _output_from_history(prompt_id, entry)
                if elapsed > timeout:
                    await self.cancel(prompt_id)
                    raise TimeoutError(f"ComfyUI did not finish the job within {timeout:.0f} s")
                status = await self._queue_status(prompt_id)
                if status is None:
                    missing_since = missing_since or time.monotonic()
                    if time.monotonic() - missing_since > LOST_AFTER_S:
                        raise PromptLost(f"ComfyUI dropped prompt {prompt_id} (its queue was "
                                         "cleared or it restarted)")
                    status = "finishing"
                else:
                    missing_since = None
                if on_progress is not None:
                    await on_progress(elapsed, status)
                await asyncio.sleep(self.poll_interval)
        except asyncio.CancelledError:
            # Finish the cancel even though this task is being cancelled
            await asyncio.shield(self.cancel(prompt_id))
            raise
        finally:
            self._graphs.pop(prompt_id, None)
            self._progress.pop(prompt_id, None)

    async def _queue_status(self, prompt_id: str) -> str | None:
        """Queue position or progress; None if the prompt is neither queued nor running"""
        queue = (await self._request("GET", "/queue")).json()
        if any(item[1] == prompt_id for item in queue.get("queue_running", [])):
            return self._running_status(prompt_id)
        pending = sorted(item[0] for item in queue.get("queue_pending", []))
        mine = [item[0] for item in queue.get("queue_pending", []) if item[1] == prompt_id]
        if mine:
            return f"queued, {pending.index(mine[0]) + 1} of {len(pending)}"
        return None

    def _running_status(self, prompt_id: str) -> str:
        """ "generating", plus the step and an estimate when the websocket reported them"""
        progress = self._progress.get(prompt_id)
        node = (self._graphs.get(prompt_id) or {}).get(progress.node or "") if progress else None
        if not node:
            return "generating"
        class_type, inputs = node.get("class_type"), node.get("inputs", {})
        if class_type in ("KSampler", "KSamplerAdvanced") and progress.max:
            # KSamplerAdvanced reports its own slice of the steps (Wan splits them in two)
            offset = inputs.get("start_at_step", 0) if class_type == "KSamplerAdvanced" else 0
            total = inputs.get("steps", progress.max)
            done = min(offset + progress.value, total)
            if progress.first_step is None:
                progress.first_step, progress.first_step_at = done, self.clock()
            text = f"generating, step {done}/{total}"
            if done > progress.first_step:
                rate = (self.clock() - progress.first_step_at) / (done - progress.first_step)
                text += f", {format_eta(rate * (total - done))}"
            return text
        activity = NODE_ACTIVITY.get(class_type, "generating")
        if class_type in COUNTED and progress.max:
            return f"{activity} {progress.value}/{progress.max}"
        return activity

    def _listen(self) -> None:
        """Start the websocket listener once, if configured"""
        if self.ws_url and (self._listener is None or self._listener.done()):
            self._listener = asyncio.create_task(self._listen_forever())

    async def _listen_forever(self) -> None:
        url = f"{self.ws_url}?clientId={self.client_id}"
        while True:
            try:
                async with websockets.connect(url, max_size=None) as ws:
                    async for message in ws:
                        if isinstance(message, str):
                            self.on_message(json.loads(message))
            except asyncio.CancelledError:
                raise
            except Exception as e:  # progress is optional: keep the waits going without it
                logger.debug(f"ComfyUI websocket closed: {e}")
            await asyncio.sleep(WS_RECONNECT_S)

    def on_message(self, message: dict[str, Any]) -> None:
        """Track a websocket message: progress (sampler steps) and executing (current node)"""
        data = message.get("data") or {}
        prompt_id = data.get("prompt_id")
        if prompt_id not in self._graphs:
            return
        progress = self._progress.setdefault(prompt_id, _Progress())
        if message.get("type") == "executing" and data.get("node") != progress.node:
            self._progress[prompt_id] = _Progress(node=data.get("node"))
        elif message.get("type") == "progress":
            if str(data.get("node")) != progress.node:
                progress = self._progress[prompt_id] = _Progress(node=str(data.get("node")))
            progress.value, progress.max = int(data.get("value", 0)), int(data.get("max", 0))

    async def cancel(self, prompt_id: str) -> None:
        """Remove a prompt from the queue, or interrupt it if it is running"""
        try:
            queue = (await self._request("GET", "/queue")).json()
            if any(item[1] == prompt_id for item in queue.get("queue_running", [])):
                await self._request("POST", "/interrupt", json={"prompt_id": prompt_id})
            else:
                await self._request("POST", "/queue", json={"delete": [prompt_id]})
        except ComfyError as e:
            logger.warning(f"Could not cancel prompt {prompt_id}: {e}")

    async def fetch(self, image: OutputImage) -> bytes:
        """Download an output image or video"""
        response = await self._request(
            "GET",
            "/view",
            params={"filename": image.filename, "subfolder": image.subfolder, "type": image.type},
        )
        return response.content

    async def upload(self, data: bytes, filename: str) -> str:
        """Upload an input image and return the name to put in a LoadImage node"""
        response = await self._request(
            "POST",
            "/upload/image",
            files={"image": (filename, data)},
            data={"type": "input", "overwrite": "true"},
        )
        result = response.json()
        return f"{result['subfolder']}/{result['name']}" if result.get("subfolder") else result["name"]

    async def system_stats(self) -> dict[str, Any]:
        """ComfyUI version, devices and memory"""
        return (await self._request("GET", "/system_stats")).json()

    async def queue_length(self) -> dict[str, int]:
        """Number of running and pending prompts"""
        queue = (await self._request("GET", "/queue")).json()
        return {
            "running": len(queue.get("queue_running", [])),
            "pending": len(queue.get("queue_pending", [])),
        }

    async def free(self) -> None:
        """Ask ComfyUI to unload all models and release cached memory (applied when idle)"""
        await self._request("POST", "/free", json={"unload_models": True, "free_memory": True})

    async def models(self, folder: str) -> list[str]:
        """Model files ComfyUI sees in a folder such as ``diffusion_models``"""
        return (await self._request("GET", f"/models/{folder}")).json()


def _output_from_history(prompt_id: str, entry: dict[str, Any]) -> JobOutput:
    status = entry.get("status", {})
    if status.get("status_str") == "error":
        raise ComfyError(f"ComfyUI failed on prompt {prompt_id}: {_execution_error(status)}")
    images, videos = [], []
    for node, node_output in entry.get("outputs", {}).items():
        found = [
            OutputImage(img["filename"], img.get("subfolder", ""), img.get("type", "output"),
                        str(node), img.get("metadata") or {})
            for img in node_output.get("images", [])
            if img.get("type", "output") == "output"
        ]
        (videos if any(node_output.get("animated") or []) else images).extend(found)
    if not images and not videos:
        raise ComfyError(f"ComfyUI finished prompt {prompt_id} without saving an image")
    texts = [
        text
        for node_output in entry.get("outputs", {}).values()
        for text in node_output.get("text", [])
        if isinstance(text, str)
    ]
    return JobOutput(images, texts, videos)


def format_eta(seconds: float) -> str:
    """ "~40 s left", "~4 min left" """
    if seconds < 90:
        return f"~{max(5, round(seconds / 5) * 5):.0f} s left"
    return f"~{round(seconds / 60):.0f} min left"


def _execution_error(status: dict[str, Any]) -> str:
    for name, details in status.get("messages", []):
        if name == "execution_error":
            node = details.get("node_type", "?")
            return f"{node}: {details.get('exception_message', '').strip()}"
        if name == "execution_interrupted":
            return "the job was interrupted (cancelled)"
    return "unknown error"


def _error_text(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return response.text[:500]
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict):
        text = error.get("message", "")
        if data.get("node_errors"):
            text += f" {data['node_errors']}"
        return text
    return str(data)[:500]
