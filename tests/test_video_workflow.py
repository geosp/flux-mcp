"""
The video workflow tools: frames, contact sheets, joins, finishing, re-rendering
parts, keyframe previews, cancelling and resuming jobs
"""

import asyncio
import json

import pytest
from PIL import Image

from flux_mcp.flux_service import ClipRange, KeyframesResult, VideoSegment
from flux_mcp.service import FluxMCPService

from .conftest import mp4, png
from .test_flux_service import kinds


def make_flux(app_config, transport):
    service = FluxMCPService(app_config, transport)
    service.initialize()
    service.flux.comfy.poll_interval = 0
    return service.flux


@pytest.fixture
def flux(app_config, transport):
    return make_flux(app_config, transport)


def real_video(flux, frames=33, fps=16, metadata=True):
    """A stored, decodable 64x48 video; frame i is gray level 10 * i"""
    info = {"width": 64, "height": 48, "fps": fps, "frames": frames} if metadata else {}
    return flux.store.save_video(mp4(64, 48, frames, fps), png(64, 48), 64, 48,
                                 {"tool": "generate_video", **info})


async def long_video(flux, **kwargs):
    start = flux.store.save(png(832, 480))
    segments = [VideoSegment(prompt="a fox wakes up"),
                VideoSegment(prompt="it walks to the river", end="the fox at the river"),
                VideoSegment(prompt="it swims", length=49)]
    return await (await flux.generate_long_video(segments, start_image=start.id, seed=7,
                                                 **kwargs)).task


def gray(image_path) -> int:
    with Image.open(image_path) as img:
        return img.convert("L").getpixel((32, 24))


@pytest.mark.parametrize("metadata", [True, False])
async def test_video_frame_by_number_time_and_from_the_end(flux, metadata):
    video = real_video(flux, metadata=metadata)
    stored, meta = await flux.video_frame(video.id, frame=5)
    assert abs(gray(stored.path) - 50) <= 3 and (stored.width, stored.height) == (64, 48)
    assert (meta["tool"], meta["video"], meta["frame"], meta["seconds"]) == \
        ("get_video_frame", video.id, 5, 0.312)
    assert flux.store.metadata(stored)["frame"] == 5
    assert (await flux.video_frame(video.url, seconds=1.0))[1]["frame"] == 16
    assert (await flux.video_frame(video.id, frame=-1))[1]["frame"] == 32
    # The end of the video in seconds is its last frame
    assert (await flux.video_frame(video.id, seconds=2.06))[1]["frame"] == 32


@pytest.mark.parametrize("kwargs, message", [
    ({}, "either frame or seconds"),
    ({"frame": 1, "seconds": 1.0}, "either frame or seconds"),
    ({"frame": 33}, "frames 0 to 32"),
    ({"frame": -34}, "frames 0 to 32"),
    ({"seconds": -1.0}, "negative"),
])
async def test_video_frame_validation(flux, kwargs, message):
    with pytest.raises(ValueError, match=message):
        await flux.video_frame(real_video(flux).id, **kwargs)


@pytest.mark.parametrize("video, message", [
    ("0" * 32, "No video"),
    ("../etc/passwd", "video id or URL"),
])
async def test_unknown_video(flux, video, message):
    with pytest.raises(ValueError, match=message):
        await flux.video_frame(video, frame=0)


async def test_contact_sheet(flux):
    video = real_video(flux)
    stored, meta = await flux.video_contact_sheet(video.id, every_s=0.5)
    # Every 8th frame, plus the last
    assert meta["frames"] == [0, 8, 16, 24, 32]
    with Image.open(stored.path) as sheet:
        assert sheet.width > sheet.height  # 3 columns, 2 rows
    assert (await flux.video_contact_sheet(video.id, 1.0, columns=1))[1]["frames"] == [0, 16, 32]
    with pytest.raises(ValueError, match="at most 64. Use every_s >= 0.1"):
        await flux.video_contact_sheet(real_video(flux, frames=81).id, every_s=0.01)


async def test_join_videos_with_ranges(flux, fake_comfy):
    a, b = real_video(flux, frames=33), real_video(flux, frames=17)
    job = await flux.join_videos([ClipRange(video=a.id, end=24), ClipRange(video=b.url)])
    result = await job.task
    graph = fake_comfy.prompts["p1"]
    trims = sorted((n["inputs"]["batch_index"], n["inputs"]["length"]) for n in graph.values()
                   if n["class_type"] == "ImageFromBatch"
                   and graph[n["inputs"]["image"][0]]["class_type"] == "GetVideoComponents")
    # Frames 0-24 of A, then B without its first frame (it repeats A's last)
    assert trims == [(0, 25), (1, 16)]
    assert result.frames == 41 and result.seed is None
    assert result.metadata["clips"] == [{"video": a.id, "start": 0, "end": 24},
                                        {"video": b.id, "start": 1, "end": 16}]
    assert job.status == "done"


async def test_join_videos_not_seamless_and_negative_ranges(flux, fake_comfy):
    a = real_video(flux)
    result = await (await flux.join_videos(
        [ClipRange(video=a.id, start=-8), ClipRange(video=a.id, end=-30)], seamless=False,
        crf=23,
    )).task
    assert [(c["start"], c["end"]) for c in result.metadata["clips"]] == [(25, 32), (0, 3)]
    save = fake_comfy.prompts["p1"]["6"]["inputs"]
    assert (save["format.codec.encoding"], save["format.codec.encoding.crf"]) == ("re-encode", 23)


@pytest.mark.parametrize("clips, message", [
    ([], "1 to 50"),
    ([{"start": 10, "end": 5}], "don't fit"),
    ([{"end": 40}], "frames 0 to 32"),
])
async def test_join_videos_validation(flux, fake_comfy, clips, message):
    video = real_video(flux)
    with pytest.raises(ValueError, match=message):
        await flux.join_videos([ClipRange(video=video.id, **c) for c in clips])
    assert fake_comfy.prompts == {}


async def test_join_videos_needs_matching_clips(flux):
    a = real_video(flux)
    other_size = flux.store.save_video(mp4(), png(8, 8), 96, 48,
                                       {"width": 96, "height": 48, "fps": 16, "frames": 17})
    other_rate = real_video(flux, fps=24)
    with pytest.raises(ValueError, match="same size"):
        await flux.join_videos([ClipRange(video=a.id), ClipRange(video=other_size.id)])
    with pytest.raises(ValueError, match="same frame rate"):
        await flux.join_videos([ClipRange(video=a.id), ClipRange(video=other_rate.id)])


async def test_finish_video(flux, fake_comfy):
    source = (await (await flux.generate_video("a fox", seed=3)).task).video
    result = await (await flux.finish_video(source.id, upscale=2, fps=32, crf=20)).task
    graph = fake_comfy.prompts["p2"]
    assert graph["5"]["inputs"]["scale_by"] == 0.5
    assert graph["6"]["inputs"]["model_name"] == "film_net_fp16.safetensors"
    assert graph["7"]["inputs"]["multiplier"] == 2 and graph["8"]["inputs"]["fps"] == 32
    assert graph["9"]["inputs"]["format.codec.encoding.crf"] == 20
    assert (result.width, result.height, result.frames, result.fps) == (1664, 960, 161, 32)
    assert result.metadata["source"] == source.id and result.metadata["seed"] == 3


async def test_finish_video_without_interpolation(flux, fake_comfy):
    source = (await (await flux.generate_video("a fox")).task).video
    result = await (await flux.finish_video(source.id, crf=28)).task
    graph = fake_comfy.prompts["p2"]
    assert not {"3", "4", "5", "6", "7"} & set(graph)
    assert graph["8"]["inputs"]["images"] == ["2", 0] and graph["8"]["inputs"]["fps"] == 16
    assert result.frames == 81


@pytest.mark.parametrize("kwargs, message", [
    ({}, "Give upscale, fps or crf"),
    ({"upscale": 3}, "upscale must be 2 or 4"),
    ({"fps": 24}, "whole multiple of the video's 16 fps \\(32, 48, 64"),
    ({"fps": 16}, "whole multiple"),
    ({"crf": 60}, "crf must be between"),
])
async def test_finish_video_validation(flux, fake_comfy, kwargs, message):
    source = real_video(flux)
    with pytest.raises(ValueError, match=message):
        await flux.finish_video(source.id, **kwargs)
    assert fake_comfy.uploads == []


async def test_finish_video_memory_limit(flux):
    flux.config.video_finish_max_gib = 0.01
    with pytest.raises(ValueError, match="needs about"):
        await flux.finish_video(real_video(flux).id, upscale=4)


def stored(flux, result):
    return flux.store.video_metadata(result.video.id)


async def test_join_records_cuts(flux, fake_comfy):
    a, b = real_video(flux, frames=33), real_video(flux, frames=17)
    # Not seamless: every join is a cut
    hard = await (await flux.join_videos(
        [ClipRange(video=a.id), ClipRange(video=b.id), ClipRange(video=a.id, end=9)],
        seamless=False,
    )).task
    assert stored(flux, hard)["cuts"] == [33, 50]
    # Seamless: a run-on join is no cut, but continuing from a trimmed clip is
    soft = await (await flux.join_videos(
        [ClipRange(video=a.id), ClipRange(video=b.id, end=10), ClipRange(video=a.id)],
    )).task
    assert stored(flux, soft)["cuts"] == [43]
    # A joined video's own cuts move with it, if its range keeps them
    again = await (await flux.join_videos(
        [ClipRange(video=a.id, end=9), ClipRange(video=hard.video.id, start=20, end=40)],
        seamless=False,
    )).task
    assert stored(flux, again)["cuts"] == [10, 23]


async def test_finish_video_holds_at_recorded_cuts(flux, fake_comfy):
    a, b = real_video(flux, frames=33), real_video(flux, frames=17)
    joined = (await (await flux.join_videos(
        [ClipRange(video=a.id), ClipRange(video=b.id)], seamless=False,
    )).task).video
    result = await (await flux.finish_video(joined.id, fps=48)).task
    graph = fake_comfy.prompts["p2"]
    holds = [n for n in graph.values() if n["class_type"] == "RepeatImageBatch"]
    assert [(graph[h["image"][0]]["inputs"]["batch_index"], h["amount"])
            for h in (n["inputs"] for n in holds)] == [(32 * 3, 2)]
    assert graph[graph["8"]["inputs"]["images"][0]]["class_type"] == "BatchImagesNode"
    assert stored(flux, result)["cuts"] == [99]
    # Upscaling alone keeps the cuts where they are; [] blends across them
    upscaled = await (await flux.finish_video(joined.id, upscale=2)).task
    assert stored(flux, upscaled)["cuts"] == [33]
    await (await flux.finish_video(joined.id, fps=32, cuts=[])).task
    assert not any(n["class_type"] == "RepeatImageBatch"
                   for n in fake_comfy.prompts["p4"].values())


async def test_finish_video_with_given_cuts(flux, fake_comfy):
    source = real_video(flux, frames=33)
    await (await flux.finish_video(source.id, fps=32, cuts=[20, 5, 20])).task
    graph = fake_comfy.prompts["p1"]
    assert sorted(graph[n["inputs"]["image"][0]]["inputs"]["batch_index"]
                  for n in graph.values() if n["class_type"] == "RepeatImageBatch") == [8, 38]
    with pytest.raises(ValueError, match="cuts must be frames 1 to 32"):
        await flux.finish_video(source.id, fps=32, cuts=[33])


async def test_configured_crf_applies_to_renders(flux, fake_comfy):
    flux.config.video_crf = 21
    await (await flux.generate_video("a fox")).task
    save = fake_comfy.prompts["p1"]["12"]["inputs"]
    assert (save["format.codec.encoding"], save["format.codec.encoding.crf"]) == ("re-encode", 21)


async def test_keyframes_only_then_render_from_them(flux, fake_comfy):
    segments = [VideoSegment(prompt="a fox wakes up"),
                VideoSegment(prompt="it walks to the river", end="the fox at the river"),
                VideoSegment(prompt="it swims", end="the fox on the far bank")]
    plan = await (await flux.generate_long_video(segments, seed=5, keyframes_only=True)).task
    assert isinstance(plan, KeyframesResult)
    # A first frame and two drawn ends; nothing rendered
    assert kinds(fake_comfy) == ["t2i", "edit", "edit"]
    assert [s["prompt"] for s in plan.segments] == [s.prompt for s in segments]
    ends = [s["end"] for s in plan.segments]
    assert ends[0] is None and all(flux.store.get(e) for e in ends[1:])
    # The second end is drawn from the first end (the part's own first frame isn't
    # known yet), anchored to the video's first frame
    p = fake_comfy.prompts
    assert p["p3"]["11"]["inputs"]["image"] != p["p2"]["11"]["inputs"]["image"]

    # Rendering from the approved keyframes draws nothing more
    fake_comfy.prompts.clear()
    approved = [VideoSegment(**s) for s in plan.segments]
    await (await flux.generate_long_video(approved, start_image=plan.start.id)).task
    assert kinds(fake_comfy) == ["i2v", "flf", "flf", "join"]


async def test_regenerate_part_pinned_to_the_next_part(flux, fake_comfy):
    original = await long_video(flux)
    before = original.metadata["segments"]
    fake_comfy.prompts.clear()
    result = await (await flux.regenerate_segment(original.video.id, 1, prompt="it yawns",
                                                  seed=42)).task

    # Only part 1 renders, toward part 2's first frame, then all three clips are joined
    assert kinds(fake_comfy) == ["flf", "join"]
    after = result.metadata["segments"]
    assert after[0]["prompt"] == "it yawns" and after[0]["seed"] == 42
    assert after[0]["start_frame"] == before[0]["start_frame"]
    assert after[0]["end_frame"] == before[1]["start_frame"]
    assert after[0]["video"] != before[0]["video"]
    assert [s["video"] for s in after[1:]] == [s["video"] for s in before[1:]]
    assert result.metadata["regenerated_from"] == original.video.id
    assert result.metadata["regenerated_part"] == 1
    assert result.metadata["tool"] == "regenerate_segment"
    assert result.frames == original.frames


async def test_regenerate_with_ripple_rerenders_later_parts(flux, fake_comfy):
    original = await long_video(flux)
    before = original.metadata["segments"]
    fake_comfy.prompts.clear()
    result = await (await flux.regenerate_segment(original.video.id, 2, end="the fox at a lake",
                                                  ripple=True)).task
    # Part 2's new end is drawn, then parts 2 and 3 render; part 3 continues from the new end
    assert kinds(fake_comfy) == ["edit", "flf", "i2v", "join"]
    after = result.metadata["segments"]
    assert after[0]["video"] == before[0]["video"]
    assert after[1]["end"] == "the fox at a lake"
    assert after[1]["end_frame"] != before[1]["end_frame"]
    assert after[2]["start_frame"] == after[1]["end_frame"]
    assert after[2]["video"] != before[2]["video"]


async def test_regenerate_last_part_takes_a_new_end(flux, fake_comfy):
    original = await long_video(flux)
    end = flux.store.save(png(832, 480))
    fake_comfy.prompts.clear()
    result = await (await flux.regenerate_segment(original.video.id, 3, end=end.id)).task
    assert kinds(fake_comfy) == ["flf", "join"]
    assert result.metadata["segments"][2]["end_frame"] == end.id


@pytest.mark.parametrize("kwargs, message", [
    ({"part": 0}, "between 1 and 3"),
    ({"part": 4}, "between 1 and 3"),
    ({"part": 1, "end": "a lake"}, "ripple=true"),
    ({"part": 1, "prompt": ""}, "empty"),
])
async def test_regenerate_validation(flux, fake_comfy, kwargs, message):
    original = await long_video(flux)
    fake_comfy.prompts.clear()
    with pytest.raises(ValueError, match=message):
        await flux.regenerate_segment(original.video.id, **kwargs)
    assert fake_comfy.prompts == {}


async def test_regenerate_needs_a_long_video(flux):
    clip = await (await flux.generate_video("a fox")).task
    with pytest.raises(ValueError, match="has no parts"):
        await flux.regenerate_segment(clip.video.id, 1)


async def test_regenerate_video_with_older_metadata(flux, fake_comfy):
    """Videos made before parts recorded their frames only have the keyframes list"""
    original = await long_video(flux)
    metadata_path = flux.store.directory / f"{original.video.id}.json"
    metadata = json.loads(metadata_path.read_text())
    segments = metadata["segments"]
    for s in segments:
        for key in ("start_frame", "end_frame", "seed"):
            del s[key]
    del metadata["anchor"]
    metadata_path.write_text(json.dumps(metadata))
    fake_comfy.prompts.clear()
    result = await (await flux.regenerate_segment(original.video.id, 3)).task
    after = result.metadata["segments"]
    # Part 3 started from part 2's end keyframe, recovered from the keyframes list
    assert after[2]["start_frame"] == original.metadata["keyframes"][1]
    assert after[0]["seed"] == 7 and after[1]["seed"] == 8


async def test_cancel_stops_a_long_video_between_parts(flux, fake_comfy):
    start = flux.store.save(png(832, 480))
    fake_comfy.hold.add("p2")
    job = await flux.generate_long_video(
        [VideoSegment(prompt="a"), VideoSegment(prompt="b"), VideoSegment(prompt="c")],
        start_image=start.id,
    )
    while "p2" not in fake_comfy.prompts or fake_comfy.polls["p2"] < 3:
        await asyncio.sleep(0)
    outcome = await flux.cancel_video(job.job_id)
    assert outcome["status"] == "cancelled" and outcome["was"].startswith("part 2 of 3")
    assert len(outcome["clips"]) == 1  # part 1 finished and stays stored
    assert fake_comfy.deleted == ["p2"] and "p3" not in fake_comfy.prompts
    assert flux.memory_status()["jobs_running"] == 0
    assert (await flux.cancel_video(job.job_id))["was"] == "cancelled"
    with pytest.raises(ValueError, match="Unknown"):
        await flux.cancel_video("0" * 32)


async def crash(flux, job):
    """Stop a job the way a server restart would: no cancel reaches ComfyUI or the record"""
    record = flux.video_jobs.record(job.job_id)

    async def nothing(prompt_id):
        pass
    flux.comfy.cancel = nothing
    job.task.cancel()
    await asyncio.wait({job.task})
    (flux.video_jobs.directory / f"{job.job_id}.json").write_text(json.dumps(record))


async def test_long_video_resumes_after_a_restart(app_config, transport, fake_comfy):
    flux = make_flux(app_config, transport)
    start = flux.store.save(png(832, 480))
    fake_comfy.hold.add("p2")
    job = await flux.generate_long_video([VideoSegment(prompt="a"), VideoSegment(prompt="b")],
                                         start_image=start.id)
    while flux.video_jobs.record(job.job_id)["state"]["parts"][1]["prompt_id"] != "p2":
        await asyncio.sleep(0)
    await crash(flux, job)
    fake_comfy.hold.clear()  # ComfyUI finishes part 2 meanwhile

    restarted = make_flux(app_config, transport)
    resumed = restarted.video_job(job.job_id)
    result = await resumed.task
    # Part 1 is not rendered again and part 2's prompt is waited for, not resubmitted
    assert kinds(fake_comfy) == ["i2v", "i2v", "join"]
    assert len(result.metadata["segments"]) == 2
    assert restarted.video_jobs.record(job.job_id)["status"] == "done"


async def test_lost_prompt_is_submitted_again_on_resume(app_config, transport, fake_comfy,
                                                        monkeypatch):
    from flux_mcp import comfy_client
    monkeypatch.setattr(comfy_client, "LOST_AFTER_S", 0)
    flux = make_flux(app_config, transport)
    fake_comfy.hold.add("p1")
    job = await flux.generate_video("a fox")
    while flux.video_jobs.record(job.job_id)["state"].get("prompt_id") != "p1":
        await asyncio.sleep(0)
    await crash(flux, job)
    # ComfyUI restarted too: it no longer knows p1
    fake_comfy.never_finish, fake_comfy.polls["p1"] = True, 99
    fake_comfy.deleted.append("p1")
    fake_comfy.hold.clear()

    restarted = make_flux(app_config, transport)
    resumed = restarted.video_job(job.job_id)
    await asyncio.sleep(0.05)
    fake_comfy.never_finish = False
    result = await resumed.task
    assert list(fake_comfy.prompts) == ["p1", "p2"] and result.frames == 81


async def test_finished_job_is_restored_after_a_restart(app_config, transport):
    flux = make_flux(app_config, transport)
    job = await flux.generate_video("a fox", seed=9)
    first = await job.task
    restarted = make_flux(app_config, transport)
    restored = restarted.video_job(job.job_id)
    assert restored.done and restored.status == "done"
    result = restored.result()
    assert result.video.id == first.video.id and result.seed == 9
    assert result.last_frame.id == first.last_frame.id
    assert restarted.video_job("0" * 32) is None


async def test_cancel_a_job_left_running_by_a_restart(app_config, transport, fake_comfy):
    flux = make_flux(app_config, transport)
    fake_comfy.hold.add("p1")
    job = await flux.generate_video("a fox")
    while flux.video_jobs.record(job.job_id)["state"].get("prompt_id") != "p1":
        await asyncio.sleep(0)
    await crash(flux, job)

    restarted = make_flux(app_config, transport)
    outcome = await restarted.cancel_video(job.job_id)
    assert (outcome["was"], outcome["status"]) == ("running", "cancelled")
    assert fake_comfy.deleted == ["p1"]
    assert restarted.video_job(job.job_id).status == "cancelled"
