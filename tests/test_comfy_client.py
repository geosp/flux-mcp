import asyncio

import httpx
import pytest

from flux_mcp import comfy_client
from flux_mcp.comfy_client import ComfyClient, ComfyError, PromptLost, format_eta


def client(transport) -> ComfyClient:
    return ComfyClient(httpx.AsyncClient(base_url="http://comfy", transport=transport),
                       poll_interval=0)


def graph(batch_size=1):
    return {"7": {"inputs": {"width": 64, "height": 32, "batch_size": batch_size}}}


async def test_submit_wait_fetch(transport):
    comfy = client(transport)
    progress = []

    async def on_progress(elapsed, status):
        progress.append(status)

    prompt_id = await comfy.submit(graph(batch_size=2))
    output = await comfy.wait(prompt_id, timeout=5, on_progress=on_progress)
    assert [i.filename for i in output.images] == ["p1_0.png", "p1_1.png"]
    assert output.texts == []
    assert progress == ["queued, 1 of 1", "generating"]
    assert (await comfy.fetch(output.images[0])).startswith(b"\x89PNG")


async def test_text_outputs_and_free(fake_comfy, transport):
    comfy = client(transport)
    graph_with_caption = {**graph(), "22": {"inputs": {}}}
    output = await comfy.wait(await comfy.submit(graph_with_caption), timeout=5)
    assert output.texts == ["A detailed upsampled caption."]
    await comfy.free()
    assert fake_comfy.freed == 1


async def test_execution_error(fake_comfy, transport):
    fake_comfy.fail_with = "CUDA out of memory"
    comfy = client(transport)
    with pytest.raises(ComfyError, match="KSampler: CUDA out of memory"):
        await comfy.wait(await comfy.submit(graph()), timeout=5)


async def test_timeout_cancels(fake_comfy, transport):
    fake_comfy.never_finish = True
    comfy = client(transport)
    prompt_id = await comfy.submit(graph())
    with pytest.raises(TimeoutError):
        await comfy.wait(prompt_id, timeout=0)
    assert fake_comfy.deleted == [prompt_id]


async def test_rejected_workflow():
    def handler(request):
        return httpx.Response(400, json={
            "error": {"message": "Prompt outputs failed validation"},
            "node_errors": {"1": {"errors": [{"message": "Value not in list"}]}},
        })
    comfy = client(httpx.MockTransport(handler))
    with pytest.raises(ComfyError, match="failed validation.*Value not in list"):
        await comfy.submit(graph())


async def test_unreachable():
    def handler(request):
        raise httpx.ConnectError("connection refused")
    with pytest.raises(ComfyError, match="unreachable"):
        await client(httpx.MockTransport(handler)).queue_length()


async def test_video_outputs_are_split_from_images(transport):
    comfy = client(transport)
    video_graph = {"7": {"inputs": {"width": 64, "height": 32, "length": 49}},
                   "12": {"class_type": "SaveVideo"}, "14": {"class_type": "SaveImage"}}
    output = await comfy.wait(await comfy.submit(video_graph), timeout=5)
    assert [(v.filename, v.node) for v in output.videos] == [("p1_video.mp4", "12")]
    assert output.videos[0].info == {"frame_count": 49}
    assert [(i.filename, i.node) for i in output.images] == [("p1_14.png", "14")]
    assert (await comfy.fetch(output.videos[0])).endswith(b"fake video")


async def test_video_only_history_is_not_an_error():
    def handler(request):
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "v", "node_errors": {}})
        return httpx.Response(200, json={"v": {
            "outputs": {"12": {"images": [{"filename": "a.mp4", "type": "output"}],
                               "animated": [True]}},
            "status": {"status_str": "success"},
        }})
    comfy = client(httpx.MockTransport(handler))
    output = await comfy.wait(await comfy.submit(graph()), timeout=5)
    assert output.images == [] and [v.filename for v in output.videos] == ["a.mp4"]


async def test_cancelling_the_wait_cancels_the_prompt(fake_comfy, transport):
    fake_comfy.never_finish = True
    comfy = client(transport)
    prompt_id = await comfy.submit(graph())
    waiting = asyncio.create_task(comfy.wait(prompt_id, timeout=60))
    while fake_comfy.polls[prompt_id] < 3:  # running
        await asyncio.sleep(0)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert fake_comfy.deleted == [prompt_id]  # interrupted


async def test_prompt_dropped_by_comfyui_fails(monkeypatch):
    monkeypatch.setattr(comfy_client, "LOST_AFTER_S", 0)

    def handler(request):
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "gone", "node_errors": {}})
        if request.url.path == "/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        return httpx.Response(200, json={})
    comfy = client(httpx.MockTransport(handler))
    statuses = []

    async def on_progress(elapsed, status):
        statuses.append(status)

    with pytest.raises(PromptLost, match="dropped prompt gone"):
        await comfy.wait(await comfy.submit(graph()), timeout=60, on_progress=on_progress)


async def test_interrupted_prompt_says_so():
    def handler(request):
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "x", "node_errors": {}})
        return httpx.Response(200, json={"x": {"outputs": {}, "status": {
            "status_str": "error", "messages": [["execution_interrupted", {"node_id": "8"}]],
        }}})
    with pytest.raises(ComfyError, match="interrupted"):
        comfy = client(httpx.MockTransport(handler))
        await comfy.wait(await comfy.submit(graph()), timeout=5)


async def test_step_progress_from_websocket_messages(transport):
    now = [100.0]
    comfy = ComfyClient(httpx.AsyncClient(base_url="http://comfy", transport=transport),
                        poll_interval=0, clock=lambda: now[0])
    wan = {"1": {"class_type": "UNETLoader", "inputs": {}},
           "8": {"class_type": "KSamplerAdvanced", "inputs": {"steps": 4, "start_at_step": 0}},
           "9": {"class_type": "KSamplerAdvanced", "inputs": {"steps": 4, "start_at_step": 2}},
           "10": {"class_type": "VAEDecode", "inputs": {}},
           "21": {"class_type": "TextGenerate", "inputs": {}},
           "7": {"inputs": {"width": 64, "height": 32, "length": 49}}}
    prompt_id = await comfy.submit(wan)
    assert comfy._running_status(prompt_id) == "generating"
    comfy.on_message({"type": "executing", "data": {"node": "1", "prompt_id": prompt_id}})
    assert comfy._running_status(prompt_id) == "loading models"
    comfy.on_message({"type": "executing", "data": {"node": "8", "prompt_id": prompt_id}})
    assert comfy._running_status(prompt_id) == "generating"
    comfy.on_message({"type": "progress",
                      "data": {"value": 1, "max": 2, "node": "8", "prompt_id": prompt_id}})
    assert comfy._running_status(prompt_id) == "generating, step 1/4"
    now[0] += 15
    comfy.on_message({"type": "progress",
                      "data": {"value": 2, "max": 2, "node": "8", "prompt_id": prompt_id}})
    assert comfy._running_status(prompt_id) == "generating, step 2/4, ~30 s left"
    # The low-noise expert reports its own steps, after the split
    comfy.on_message({"type": "progress",
                      "data": {"value": 1, "max": 2, "node": "9", "prompt_id": prompt_id}})
    assert comfy._running_status(prompt_id) == "generating, step 3/4"
    comfy.on_message({"type": "progress",
                      "data": {"value": 3, "max": 8, "node": "10", "prompt_id": prompt_id}})
    assert comfy._running_status(prompt_id) == "decoding 3/8"
    comfy.on_message({"type": "executing", "data": {"node": "21", "prompt_id": prompt_id}})
    assert comfy._running_status(prompt_id) == "writing the caption"
    # Messages for prompts this client isn't waiting on are ignored
    comfy.on_message({"type": "progress", "data": {"value": 1, "max": 2, "prompt_id": "other"}})
    assert "other" not in comfy._progress


@pytest.mark.parametrize("seconds, text", [(3, "~5 s left"), (42, "~40 s left"),
                                           (240, "~4 min left")])
def test_format_eta(seconds, text):
    assert format_eta(seconds) == text
