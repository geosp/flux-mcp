import asyncio
import io
import json

import pytest
from PIL import Image

from flux_mcp.comfy_client import ComfyError
from flux_mcp.flux_service import VideoSegment
from flux_mcp.service import FluxMCPService

from .conftest import FAKE_MP4, png


@pytest.fixture
def flux(app_config, transport):
    service = FluxMCPService(app_config, transport)
    service.initialize()
    service.flux.comfy.poll_interval = 0
    return service.flux


async def test_generate_rounds_size_and_stores(flux, fake_comfy):
    result = await flux.generate("a fox", width=1000, height=600, count=2, seed=42)
    assert (result.width, result.height, result.seed) == (992, 608, 42)
    assert len(result.images) == 2
    image = result.images[0]
    assert image.url == f"http://flux.test:8300/images/{image.id}.png"
    assert image.path.read_bytes().startswith(b"\x89PNG")
    assert (image.width, image.height) == (992, 608)


@pytest.mark.parametrize("kwargs, message", [
    ({"prompt": ""}, "empty"),
    ({"prompt": "x" * 5000}, "longer than"),
    ({"width": 8192}, "width must be"),
    ({"count": 9}, "count must be"),
    ({"steps": 0}, "steps must be"),
    ({"seed": -1}, "seed must be"),
])
async def test_generate_validation(flux, kwargs, message):
    args = {"prompt": "a fox", **kwargs}
    with pytest.raises(ValueError, match=message):
        await flux.generate(**args)


async def test_edit_by_id_keeps_aspect_ratio(flux, fake_comfy):
    source = flux.store.save(png(2000, 1000))
    result = await flux.edit("make it blue", [source.id])
    assert (result.width, result.height) == (1440, 720)
    graph = fake_comfy.prompts["p1"]
    assert graph["11"]["inputs"]["image"] == "upload1.png"
    assert graph["21"]["inputs"]["prompt"].endswith("User request: make it blue\nOutput the caption.")


async def test_edit_with_several_references(flux, fake_comfy):
    first = flux.store.save(png(1024, 768))
    fake_comfy.remote_images["https://example.com/forest.jpg"] = png(800, 800)
    result = await flux.edit("the person from the first image in the forest from the second "
                             "image", [first.id, "https://example.com/forest.jpg"])
    assert (result.width, result.height) == (1184, 880)
    graph = fake_comfy.prompts["p1"]
    assert fake_comfy.uploads == ["upload1.png", "upload2.png"]
    assert graph["24"]["inputs"]["image"] == "upload2.png"
    assert graph["12"]["inputs"]["images.image1"] == ["24", 0]


@pytest.mark.parametrize("count", [0, 11])
async def test_edit_reference_count(flux, fake_comfy, count):
    with pytest.raises(ValueError, match="1 to 10"):
        await flux.edit("x", [flux.store.save(png(64, 64)).id] * count)
    assert fake_comfy.uploads == []


async def test_edit_accepts_own_url_and_remote_url(flux, fake_comfy):
    source = flux.store.save(png(512, 512))
    assert await flux.load_input(source.url) == source.path.read_bytes()
    fake_comfy.remote_images["https://example.com/cat.png"] = png(64, 64)
    assert await flux.load_input("https://example.com/cat.png") == png(64, 64)


@pytest.mark.parametrize("image, message", [
    ("0" * 32, "No image with id"),
    ("/etc/passwd", "image id returned by this server or an http"),
    ("https://example.com/missing.png", "HTTP 404"),
])
async def test_edit_rejects_bad_input(flux, image, message):
    with pytest.raises(ValueError, match=message):
        await flux.load_input(image)


async def test_edit_rejects_oversized_and_non_images(flux, fake_comfy):
    flux.config.max_input_bytes = 100
    fake_comfy.remote_images["https://example.com/big.png"] = png(512, 512)
    with pytest.raises(ValueError, match="larger than"):
        await flux.load_input("https://example.com/big.png")
    flux.config.max_input_bytes = 10_000_000
    fake_comfy.remote_images["https://example.com/text"] = b"hello"
    with pytest.raises(ValueError, match="not a readable image"):
        await flux.load_input("https://example.com/text")


async def test_quality_selects_workflow(flux, fake_comfy):
    await flux.generate("a fox", quality="high")
    await flux.edit("make it blue", [flux.store.save(png(64, 64)).id], quality="high")
    assert fake_comfy.prompts["p1"]["8"]["inputs"]["steps"] == 50
    assert fake_comfy.prompts["p2"]["1"]["inputs"]["unet_name"].startswith("flux3-image-klein-base")
    with pytest.raises(ValueError, match="quality"):
        await flux.generate("a fox", quality="ultra")


@pytest.mark.parametrize("factor, size", [(2, (200, 100)), (4, (400, 200))])
async def test_upscale(flux, fake_comfy, factor, size):
    source = flux.store.save(png(100, 50))
    result = await flux.upscale(source.id, factor)
    assert (result.width, result.height) == size and result.seed is None
    assert fake_comfy.prompts["p1"]["4"]["inputs"]["resize_type.multiplier"] == factor / 4


async def test_upscale_limits(flux):
    big = flux.store.save(png(3000, 1000))
    with pytest.raises(ValueError, match="would exceed 8192"):
        await flux.upscale(big.id, 4)
    with pytest.raises(ValueError, match="factor must be 2 or 4"):
        await flux.upscale(big.id, 3)


async def test_remove_background_keeps_alpha(flux):
    result = await flux.remove_background(flux.store.save(png(80, 60)).id)
    with Image.open(result.images[0].path) as img:
        assert img.mode == "RGBA" and img.size == (80, 60)
    with Image.open(io.BytesIO(flux.store.preview(result.images[0]))) as preview:
        assert preview.getpixel((0, 0)) == (255, 255, 255)



async def test_idle_unload_after_jobs(flux, fake_comfy):
    flux.config.idle_unload_s = 0.05
    await flux.generate("a fox")
    assert flux.memory_status()["models_loaded"] and flux.memory_status()["idle_unload_in_s"] == 0
    await asyncio.sleep(0.15)
    assert fake_comfy.freed == 1 and not flux.memory_status()["models_loaded"]


async def test_new_job_postpones_idle_unload(flux, fake_comfy):
    flux.config.idle_unload_s = 0.2
    await flux.generate("a fox")
    await asyncio.sleep(0.1)
    await flux.generate("another fox")
    await asyncio.sleep(0.15)
    assert fake_comfy.freed == 0
    await asyncio.sleep(0.15)
    assert fake_comfy.freed == 1


async def test_idle_unload_disabled(flux, fake_comfy):
    flux.config.idle_unload_s = 0
    await flux.generate("a fox")
    assert flux.memory_status()["idle_unload_in_s"] is None


async def test_metadata_without_upsampler_has_no_caption(flux):
    result = await flux.generate("A complete caption.", enhance_prompt=False, seed=4)
    assert result.caption is None
    stored, metadata = await flux.get_image(result.images[0].id)
    assert metadata["prompt"] == "A complete caption." and "caption" not in metadata
    assert (await flux.get_image())[0].id == stored.id


async def test_upload_has_no_metadata(flux):
    stored = flux.store.save(png(8, 8))
    assert (await flux.get_image(stored.url))[1] == {}


async def test_generate_video_stores_mp4_poster_and_metadata(flux, fake_comfy):
    job = await flux.generate_video("a fox runs", width=500, height=300, length=49, seed=5)
    result = await job.task
    assert (result.width, result.height, result.frames, result.fps) == (496, 304, 49, 16)
    graph = fake_comfy.prompts["p1"]
    assert graph["5"]["inputs"]["text"] == "a fox runs"
    assert graph["7"]["inputs"]["length"] == 49 and graph["13"]["inputs"]["batch_index"] == 24
    video = result.video
    assert video.url == f"http://flux.test:8300/videos/{video.id}.mp4"
    assert flux.store.video_path_for(video.id).read_bytes() == FAKE_MP4
    assert flux.store.video_poster(video).startswith(b"\xff\xd8")  # JPEG
    metadata = json.loads((flux.store.directory / f"{video.id}.json").read_text())
    assert metadata["tool"] == "generate_video" and metadata["seed"] == 5
    assert metadata["model"].startswith("wan2.2_t2v_high_noise") and metadata["steps"] == 4
    # The last frame is stored as an image, to continue from; the video itself is not one
    last = result.last_frame
    assert flux.store.latest() == last and (last.width, last.height) == (496, 304)
    assert metadata["last_frame"] == last.id


async def test_video_steps_split_between_experts(flux, fake_comfy):
    await (await flux.generate_video("a", steps=7, quality="high")).task
    graph = fake_comfy.prompts["p1"]
    assert graph["8"]["inputs"]["steps"] == 7 and graph["8"]["inputs"]["end_at_step"] == 3
    assert graph["18"]["inputs"]["strength_model"] == 0.0


@pytest.mark.parametrize("kwargs, message", [
    ({"prompt": ""}, "empty"),
    ({"length": 80}, "4k\\+1"),
    ({"length": 125}, "4k\\+1"),
    ({"width": 1920}, "width must be"),
    ({"negative_prompt": "x" * 5000}, "negative_prompt"),
    ({"quality": "ultra"}, "quality"),
])
async def test_video_validation_fails_before_starting(flux, fake_comfy, kwargs, message):
    with pytest.raises(ValueError, match=message):
        await flux.generate_video(**{"prompt": "a fox", **kwargs})
    assert fake_comfy.prompts == {}


async def test_animate_image_keeps_aspect_ratio(flux, fake_comfy):
    source = flux.store.save(png(1000, 1000))
    result = await (await flux.animate_image(source.id, "it blinks")).task
    assert (result.width, result.height) == (624, 624)
    graph = fake_comfy.prompts["p1"]
    assert graph["22"]["inputs"]["image"] == "upload1.png"
    assert graph["7"]["class_type"] == "WanImageToVideo"
    assert result.metadata["inputs"] == [source.id]


async def test_interpolate_video_uploads_both_frames(flux, fake_comfy):
    first, last = flux.store.save(png(960, 540)), flux.store.save(png(960, 540))
    await (await flux.interpolate_video(first.id, last.id, "day to night")).task
    graph = fake_comfy.prompts["p1"]
    assert (graph["22"]["inputs"]["image"], graph["23"]["inputs"]["image"]) == \
        ("upload1.png", "upload2.png")
    assert (graph["7"]["inputs"]["width"], graph["7"]["inputs"]["height"]) == (848, 480)


async def test_video_job_failure_is_kept(flux, fake_comfy):
    fake_comfy.fail_with = "CUDA out of memory"
    job = await flux.generate_video("a fox")
    assert await flux.video_jobs.wait(job, 5)
    assert job.status == "failed"
    with pytest.raises(ComfyError, match="out of memory"):
        job.result()


def kinds(fake_comfy) -> list[str]:
    """What each submitted graph was, in order"""
    names = {"ReferenceMultiLatent": "edit", "EmptyFlux2LatentImage": "t2i",
             "WanImageToVideo": "i2v", "WanFirstLastFrameToVideo": "flf", "LoadVideo": "join"}
    return [
        next(kind for class_type, kind in names.items()
             if any(n.get("class_type") == class_type for n in g.values()))
        for g in fake_comfy.prompts.values()
    ]


async def test_long_video_plans_keyframes_and_joins(flux, fake_comfy):
    given_end = flux.store.save(png(832, 480))
    segments = [
        VideoSegment(prompt="a fox wakes up"),
        VideoSegment(prompt="it walks to the river", end="the fox drinking at the river"),
        VideoSegment(prompt="it swims across", end=given_end.id, length=49),
    ]
    result = await (await flux.generate_long_video(segments, seed=100)).task

    assert kinds(fake_comfy) == ["t2i", "i2v", "edit", "flf", "flf", "join"]
    p = fake_comfy.prompts
    first_frame, drawn_end = result.metadata["keyframes"][:2]
    # Part 2's end frame is drawn from part 1's last frame, with the first frame as a
    # second reference so the setting holds, and with the part's seed
    assert "User request: the fox drinking at the river\nKeep the same place" in \
        p["p3"]["21"]["inputs"]["prompt"]
    assert p["p3"]["24"]["inputs"]["image"] != p["p3"]["11"]["inputs"]["image"]
    assert p["p3"]["8"]["inputs"]["seed"] == 101
    # Part 3 starts from part 2's drawn end frame, not from its decoded last frame
    assert result.metadata["keyframes"] == [first_frame, drawn_end, given_end.id]
    assert [p[f"p{i}"]["8"]["inputs"]["noise_seed"] for i in (2, 4, 5)] == [100, 101, 102]
    assert p["p5"]["7"]["inputs"]["length"] == 49
    # The join gets one uploaded clip per part
    loaders = [n for n in p["p6"].values() if n["class_type"] == "LoadVideo"]
    assert [n["inputs"]["file"].endswith(".mp4") for n in loaders] == [True] * 3
    # Only the first clip keeps its first frame; the others repeat the previous last frame
    trims = [n["inputs"]["batch_index"] for n in p["p6"].values()
             if n["class_type"] == "ImageFromBatch" and n["inputs"]["length"] > 1]
    assert sorted(trims) == [0, 1, 1]
    assert p["p6"]["3"]["inputs"]["batch_index"] == 0

    assert result.frames == 81 + 80 + 48 and (result.width, result.height) == (832, 480)
    assert result.metadata["anchor"] == first_frame
    stored = result.metadata["segments"]
    assert [s["prompt"] for s in stored] == [s.prompt for s in segments]
    # Each part records where it started and what it rendered toward
    assert stored[0]["start_frame"] == first_frame and stored[0]["end_frame"] is None
    assert stored[1]["start_frame"] == flux.store.video_metadata(stored[0]["video"])["last_frame"]
    assert (stored[1]["end_frame"], stored[2]["start_frame"]) == (drawn_end, drawn_end)
    assert [s["seed"] for s in stored] == [100, 101, 102]
    assert all(flux.store.video_path_for(s["video"]) for s in result.metadata["segments"])
    assert flux.store.video_path_for(result.video.id).read_bytes() == FAKE_MP4
    assert result.last_frame is not None


async def test_long_video_single_part_skips_the_join(flux, fake_comfy):
    start = flux.store.save(png(480, 832))
    result = await (await flux.generate_long_video(
        [VideoSegment(prompt="she turns around")], start_image=start.id
    )).task
    assert kinds(fake_comfy) == ["i2v"]
    assert (result.width, result.height) == (480, 832)


@pytest.mark.parametrize("segments, message", [
    ([], "1 to 8 parts"),
    ([{"prompt": "a"}] * 9, "1 to 8 parts"),
    ([{"prompt": "a"}, {"prompt": "b", "length": 80}], "4k\\+1"),
    ([{"prompt": "a", "end": "0" * 32}], "No image"),
    ([{"prompt": "a", "end": "x" * 5000}], "longer than"),
])
async def test_long_video_validates_every_part_first(flux, fake_comfy, segments, message):
    with pytest.raises(ValueError, match=message):
        await flux.generate_long_video([VideoSegment(**s) for s in segments])
    assert fake_comfy.prompts == {}
