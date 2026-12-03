"""
A fake ComfyUI served through httpx.MockTransport

It accepts /prompt, reports the prompt as queued once and running once, then
finished, and serves a solid-color PNG of the requested latent size. Graphs
with a SaveVideo node produce a fake MP4 (reported as animated, with the
frame count ComfyUI would report) plus a PNG per SaveImage node.
"""

import io
import json
from fractions import Fraction
from pathlib import Path

import av
import httpx
import pytest
from PIL import Image

from flux_mcp.config import AppConfig, FluxConfig

WORKFLOWS_DIR = Path(__file__).parent.parent / "workflows"
FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42 fake video"


def png(width: int, height: int, color: str = "red", mode: str = "RGB") -> bytes:
    out = io.BytesIO()
    Image.new(mode, (width, height), color).save(out, format="PNG")
    return out.getvalue()


def mp4(width: int = 64, height: int = 48, frames: int = 17, fps: int = 16) -> bytes:
    """A real H.264 MP4 whose frame i is a flat gray of level 10 * i (capped at 250)"""
    out = io.BytesIO()
    with av.open(out, "w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.time_base = Fraction(1, fps)
        for i in range(frames):
            level = min(10 * i, 250)
            image = Image.new("RGB", (width, height), (level, level, level))
            frame = av.VideoFrame.from_image(image)
            frame.pts = i
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return out.getvalue()


class FakeComfy:
    def __init__(self):
        self.prompts: dict[str, dict] = {}
        self.polls: dict[str, int] = {}
        self.uploads: list[str] = []
        self.upload_sizes: dict[str, tuple[int, int]] = {}
        self.fail_with: str | None = None
        self.never_finish = False
        # Prompts that stay running until removed from this set
        self.hold: set[str] = set()
        self.deleted: list[str] = []
        self.remote_images: dict[str, bytes] = {}
        self.freed = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.host != "comfy":
            data = self.remote_images.get(str(request.url))
            return httpx.Response(200, content=data) if data else httpx.Response(404)

        path = request.url.path
        if path == "/prompt":
            graph = json.loads(request.content)["prompt"]
            prompt_id = f"p{len(self.prompts) + 1}"
            self.prompts[prompt_id] = graph
            self.polls[prompt_id] = 0
            return httpx.Response(200, json={"prompt_id": prompt_id, "number": 1, "node_errors": {}})
        if path.startswith("/history/"):
            prompt_id = path.rsplit("/", 1)[1]
            self.polls[prompt_id] += 1
            if self.never_finish or prompt_id in self.hold or self.polls[prompt_id] < 3:
                return httpx.Response(200, json={})
            return httpx.Response(200, json={prompt_id: self._history(prompt_id)})
        if path == "/queue" and request.method == "GET":
            running = [[1, pid, {}, {}, []] for pid, n in self.polls.items()
                       if n == 2 or ((self.never_finish or pid in self.hold) and n >= 2
                                     and pid not in self.deleted)]
            pending = [[0, pid, {}, {}, []] for pid, n in self.polls.items() if n == 1]
            return httpx.Response(200, json={"queue_running": running, "queue_pending": pending})
        if path == "/queue" and request.method == "POST":
            self.deleted += json.loads(request.content).get("delete", [])
            return httpx.Response(200, json={})
        if path == "/interrupt":
            self.deleted.append(json.loads(request.content)["prompt_id"])
            return httpx.Response(200, json={})
        if path == "/view":
            if request.url.params["filename"].endswith(".mp4"):
                return httpx.Response(200, content=FAKE_MP4)
            prompt_id, index = request.url.params["filename"].removesuffix(".png").split("_")
            graph = self.prompts[prompt_id]
            if graph.get("5", {}).get("class_type") == "JoinImageWithAlpha":
                width, height = self.upload_sizes[graph["1"]["inputs"]["image"]]
                return httpx.Response(200, content=png(width, height, (0, 0, 0, 0), "RGBA"))
            width, height = self._output_size(graph)
            return httpx.Response(200, content=png(width, height))
        if path == "/upload/image":
            name = f"upload{len(self.uploads) + 1}.png"
            self.uploads.append(name)
            data = _multipart_file(request)
            if data[4:8] == b"ftyp":  # an MP4
                name = name.removesuffix(".png") + ".mp4"
                self.uploads[-1] = name
                return httpx.Response(200, json={"name": name, "subfolder": "", "type": "input"})
            with Image.open(io.BytesIO(data)) as img:
                self.upload_sizes[name] = img.size
            return httpx.Response(200, json={"name": name, "subfolder": "", "type": "input"})
        if path == "/system_stats":
            return httpx.Response(200, json={
                "system": {"comfyui_version": "0.42.1", "ram_free": 40 * 1024**3},
                "devices": [{"name": "cuda:0 NVIDIA GB10", "vram_total": 121 * 1024**3,
                             "vram_free": 42 * 1024**3}],
            })
        if path == "/free":
            assert json.loads(request.content) == {"unload_models": True, "free_memory": True}
            self.freed += 1
            return httpx.Response(200, json={})
        if path.startswith("/models/"):
            return httpx.Response(200, json=[f"{path.rsplit('/', 1)[1]}-file.safetensors"])
        return httpx.Response(404)

    def _output_size(self, graph: dict) -> tuple[int, int]:
        if graph.get("1", {}).get("class_type") == "LoadVideo":
            scale = 4 * graph["5"]["inputs"]["scale_by"] if "4" in graph and \
                graph["4"]["class_type"] == "ImageUpscaleWithModel" else 1
            return int(832 * scale), int(480 * scale)
        if "7" in graph and "width" in graph["7"]["inputs"]:
            return graph["7"]["inputs"]["width"], graph["7"]["inputs"]["height"]
        width, height = self.upload_sizes[graph["1"]["inputs"]["image"]]
        scale = 4 * graph["4"]["inputs"].get("resize_type.multiplier", 0.25)
        return int(width * scale), int(height * scale)

    def _history(self, prompt_id: str) -> dict:
        if self.fail_with:
            return {"outputs": {}, "status": {"status_str": "error", "completed": False, "messages": [
                ["execution_error", {"node_type": "KSampler", "exception_message": self.fail_with}],
            ]}}
        graph = self.prompts[prompt_id]
        if any(node.get("class_type") == "SaveVideo" for node in graph.values()):
            outputs = {}
            for node_id, node in graph.items():
                if node.get("class_type") == "SaveVideo":
                    outputs[node_id] = {"animated": [True], "images": [{
                        "filename": f"{prompt_id}_video.mp4", "subfolder": "flux-mcp",
                        "type": "output", "metadata": {"frame_count": self._frames(graph)},
                    }]}
                elif node.get("class_type") == "SaveImage":
                    outputs[node_id] = {"images": [{
                        "filename": f"{prompt_id}_{node_id}.png", "subfolder": "flux-mcp",
                        "type": "output",
                    }]}
            return {"outputs": outputs,
                    "status": {"status_str": "success", "completed": True, "messages": []}}
        latent = graph.get("7", {}).get("inputs", {})
        count = latent.get("batch_size", 1)
        images = [{"filename": f"{prompt_id}_{i}.png", "subfolder": "flux-mcp", "type": "output"}
                  for i in range(count)]
        outputs = {"10": {"images": images}}
        if "22" in self.prompts[prompt_id]:
            outputs["22"] = {"text": ["A detailed upsampled caption."]}
        return {"outputs": outputs,
                "status": {"status_str": "success", "completed": True, "messages": []}}


    def _frames(self, graph: dict) -> int:
        """
        Frames a Wan graph renders, a join of the frame ranges its ImageFromBatch nodes
        take from each clip, or a finish of an 81-frame video
        """
        if graph.get("1", {}).get("class_type") == "LoadVideo":
            interpolate = [n for n in graph.values() if n["class_type"] == "FrameInterpolate"]
            if any(n["class_type"] == "CreateVideo" and n["inputs"]["images"] != ["4", 0]
                   for n in graph.values()):
                return 80 * interpolate[0]["inputs"]["multiplier"] + 1 if interpolate else 81
            return sum(node["inputs"]["length"] for node in graph.values()
                       if node.get("class_type") == "ImageFromBatch"
                       and graph[node["inputs"]["image"][0]]["class_type"] == "GetVideoComponents")
        return graph["7"]["inputs"]["length"]


def _multipart_file(request: httpx.Request) -> bytes:
    body = request.read()
    boundary = request.headers["content-type"].split("boundary=")[1].encode()
    for part in body.split(b"--" + boundary):
        if b'name="image"' in part:
            return part.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n", 1)[0]
    raise AssertionError("no image part")


@pytest.fixture
def fake_comfy() -> FakeComfy:
    return FakeComfy()


@pytest.fixture
def transport(fake_comfy: FakeComfy) -> httpx.MockTransport:
    return httpx.MockTransport(fake_comfy.handler)


@pytest.fixture
def app_config(tmp_path: Path) -> AppConfig:
    return AppConfig(flux=FluxConfig(
        comfyui_url="http://comfy",
        public_base_url="http://flux.test:8300",
        output_dir=tmp_path / "images",
        workflows_dir=WORKFLOWS_DIR,
        timeout_s=5,
    ))
