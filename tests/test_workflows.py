import json
from pathlib import Path

import pytest

from flux_mcp import workflows as workflows_module
from flux_mcp.workflows import hold_at_cuts, load_workflows

from .conftest import WORKFLOWS_DIR


@pytest.fixture
def workflows():
    return load_workflows(WORKFLOWS_DIR)


def test_shipped_workflows_load(workflows):
    assert set(workflows) == {
        "t2i", "edit", "t2i_hq", "edit_hq", "upscale", "remove_background",
        "video_t2v", "video_t2v_hq", "video_i2v", "video_i2v_hq", "video_flf", "video_flf_hq",
        "join_videos", "finish_video",
    }


def test_fill_sets_params_without_changing_template(workflows):
    t2i = workflows["t2i"]
    graph = t2i.fill("a fox", width=1536, height=1024, batch_size=2, seed=7, steps=8)
    assert graph["7"]["inputs"] == {"width": 1536, "height": 1024, "batch_size": 2}
    assert graph["8"]["inputs"]["seed"] == 7
    assert graph["21"]["inputs"]["sampling_mode.seed"] == 7
    assert graph["8"]["inputs"]["steps"] == 8
    assert t2i.graph["7"]["inputs"]["width"] == 1024


def test_none_keeps_default(workflows):
    graph = workflows["t2i"].fill("a fox", steps=None)
    assert graph["8"]["inputs"]["steps"] == 16


def test_upsampler_on_formats_request(workflows):
    graph = workflows["t2i"].fill("a fox", True, width=1536, height=1024)
    assert graph["21"]["inputs"]["prompt"] == "TARGET CANVAS: 3:2\na fox"
    assert graph["5"]["inputs"]["text"] == ["21", 0]


def test_upsampler_off_removes_nodes(workflows):
    graph = workflows["edit"].fill("make it blue", False, images=["a.png", "b.png"])
    assert not {"20", "21", "23"} & set(graph)
    assert graph["5"]["inputs"]["text"] == "make it blue"
    assert graph["12"]["inputs"]["images.image1"] == ["24", 0]


def test_one_reference(workflows):
    graph = workflows["edit"].fill("make it blue", images=["a.png"])
    assert graph["11"]["inputs"]["image"] == "a.png"
    assert "images.image1" not in graph["12"]["inputs"]
    assert graph["23"]["inputs"] == {"images.image0": ["11", 0]}


def test_several_references_clone_the_loader(workflows):
    graph = workflows["edit"].fill("combine them", images=["a.png", "b.png", "c.png"])
    assert graph["24"]["class_type"] == "LoadImage" and graph["24"]["inputs"]["image"] == "b.png"
    assert graph["25"]["inputs"]["image"] == "c.png"
    for node in ("12", "23"):
        inputs = graph[node]["inputs"]
        assert [inputs[f"images.image{i}"] for i in range(3)] == [["11", 0], ["24", 0], ["25", 0]]
    assert "24" not in workflows["edit"].graph


@pytest.mark.parametrize("images", [[], [f"{i}.png" for i in range(11)]])
def test_reference_count_checked(workflows, images):
    with pytest.raises(ValueError, match="1 to 10 reference images"):
        workflows["edit"].fill("x", images=images)


def test_t2i_takes_no_references(workflows):
    with pytest.raises(ValueError, match="no reference images"):
        workflows["t2i"].fill("a fox", images=["a.png"])


def test_unknown_param_rejected(workflows):
    with pytest.raises(KeyError):
        workflows["t2i"].fill("a fox", denoise=0.5)


def test_bad_mapping_rejected(tmp_path: Path):
    (tmp_path / "w.json").write_text(json.dumps({"1": {"class_type": "X", "inputs": {"a": 1}}}))
    (tmp_path / "nodes.yaml").write_text("w:\n  file: w.json\n  params:\n    b: [['1', 'b']]\n")
    with pytest.raises(ValueError, match="no input 'b'"):
        load_workflows(tmp_path)


def test_missing_file_rejected(tmp_path: Path):
    (tmp_path / "nodes.yaml").write_text("w:\n  file: nope.json\n  params: {}\n")
    with pytest.raises(ValueError, match="file not found"):
        load_workflows(tmp_path)


def test_hq_uses_base_model_defaults(workflows):
    graph = workflows["t2i_hq"].fill("a fox", seed=1)
    assert graph["1"]["inputs"]["unet_name"] == "flux3-image-klein-base-nvfp4.safetensors"
    assert (graph["8"]["inputs"]["steps"], graph["8"]["inputs"]["cfg"]) == (50, 4.0)
    assert workflows["t2i_hq"].fill("a fox", steps=30)["8"]["inputs"]["steps"] == 30
    fast = workflows["t2i"].fill("a fox")
    assert fast["1"]["inputs"]["unet_name"] == "flux3-image-klein-nvfp4.safetensors"
    assert (fast["8"]["inputs"]["steps"], fast["8"]["inputs"]["cfg"]) == (16, 1.0)


def test_video_fill_sets_both_experts(workflows):
    graph = workflows["video_t2v"].fill(
        "a fox runs", False, width=480, height=832, length=49, seed=7, steps=6, split=3,
        poster_frame=24,
    )
    assert graph["5"]["inputs"]["text"] == "a fox runs"
    assert graph["7"]["inputs"] == {"width": 480, "height": 832, "length": 49,
                                         "batch_size": 1}
    assert graph["8"]["inputs"]["noise_seed"] == 7
    assert (graph["8"]["inputs"]["steps"], graph["9"]["inputs"]["steps"]) == (6, 6)
    assert graph["8"]["inputs"]["end_at_step"] == graph["9"]["inputs"]["start_at_step"] == 3
    assert graph["13"]["inputs"]["batch_index"] == 24
    # Fast quality keeps the template's Lightning settings
    assert graph["18"]["inputs"]["strength_model"] == 1.0 and graph["8"]["inputs"]["cfg"] == 1.0


def test_video_high_quality_drops_lightning(workflows):
    graph = workflows["video_i2v_hq"].fill("waves", False, start_image="in.png")
    assert graph["18"]["inputs"]["strength_model"] == graph["19"]["inputs"]["strength_model"] == 0
    assert graph["8"]["inputs"]["steps"] == 20 and graph["8"]["inputs"]["end_at_step"] == 10
    assert graph["9"]["inputs"]["cfg"] == 3.5 and graph["20"]["inputs"]["shift"] == 8.0
    assert graph["22"]["inputs"]["image"] == "in.png"
    assert graph["7"]["inputs"]["start_image"] == ["22", 0]


def test_video_flf_takes_two_frames(workflows):
    graph = workflows["video_flf"].fill("a", False, start_image="a.png", end_image="b.png")
    assert graph["22"]["inputs"]["image"] == "a.png" and graph["23"]["inputs"]["image"] == "b.png"
    assert graph["7"]["class_type"] == "WanFirstLastFrameToVideo"
    with pytest.raises(KeyError):
        workflows["video_t2v"].fill("a", False, start_image="a.png")


def test_join_clones_the_loader_chain_per_clip(workflows):
    join = workflows["join_videos"]
    ranges = [{"start": 0, "length": 241}, {"start": 1, "length": 80}, {"start": 5, "length": 10}]
    graph = join.fill("", False, images=["a.mp4", "b.mp4", "c.mp4"], image_values=ranges,
                      poster_frame=100)
    assert graph["1"]["inputs"]["file"] == "a.mp4"
    assert (graph["3"]["inputs"]["batch_index"], graph["3"]["inputs"]["length"]) == (0, 241)
    batch = graph["4"]["inputs"]
    assert batch["images.image0"] == ["3", 0]
    for i, name in ((1, "b.mp4"), (2, "c.mp4")):
        trim = batch[f"images.image{i}"][0]  # copy of node 3, fed by copies of 2 and 1
        components = graph[trim]["inputs"]["image"][0]
        loader = graph[components]["inputs"]["video"][0]
        assert graph[trim]["class_type"] == "ImageFromBatch"
        assert graph[trim]["inputs"]["batch_index"] == ranges[i]["start"]
        assert graph[trim]["inputs"]["length"] == ranges[i]["length"]
        assert graph[components]["class_type"] == "GetVideoComponents"
        assert graph[loader]["inputs"]["file"] == name
    assert graph["7"]["inputs"]["batch_index"] == 100
    assert join.outputs == {"video": "6", "poster": "8", "last_frame": "10"}
    assert len(join.graph) == 10  # the template is untouched


def test_per_image_values_must_match_images(workflows):
    join = workflows["join_videos"]
    with pytest.raises(ValueError, match="one entry per image"):
        join.fill("", False, images=["a.mp4", "b.mp4"], image_values=[{"start": 0}])
    with pytest.raises(KeyError, match="per-image value 'speed'"):
        join.fill("", False, images=["a.mp4"], image_values=[{"speed": 2}])


def test_video_encoding_params(workflows):
    graph = workflows["video_i2v"].fill("a", False, start_image="a.png", encoding="re-encode",
                                        crf=23.0)
    assert graph["12"]["inputs"]["format.codec.encoding"] == "re-encode"
    assert graph["12"]["inputs"]["format.codec.encoding.crf"] == 23.0
    default = workflows["video_t2v"].fill("a", False)["12"]["inputs"]
    assert default["format.codec.encoding"] == "auto"


@pytest.mark.parametrize("bypass, kept, feeds_video", [
    ([], {"3", "4", "5", "6", "7"}, ["7", 0]),
    (["upscale"], {"6", "7"}, ["7", 0]),
    (["interpolate"], {"3", "4", "5"}, ["5", 0]),
    (["upscale", "interpolate"], set(), ["2", 0]),
])
def test_finish_stages_are_bypassed(workflows, bypass, kept, feeds_video):
    finish = workflows["finish_video"]
    graph = finish.fill("", False, bypass=bypass, video="v.mp4")
    assert {"3", "4", "5", "6", "7"} & set(graph) == kept
    # Everything that read the last stage's output reads what fed the bypassed stages
    for node in ("8", "10", "12"):
        assert next(iter(v for k, v in graph[node]["inputs"].items() if k in ("images", "image"))
                    ) == feeds_video
    if "7" in graph:
        assert graph["7"]["inputs"]["images"] == (["5", 0] if "5" in graph else ["2", 0])
    assert len(finish.graph) == 13  # the template is untouched


def test_unknown_stage(workflows):
    with pytest.raises(KeyError, match="no stage 'denoise'"):
        workflows["finish_video"].fill("", False, bypass=["denoise"])


def run_frames(graph: dict, node: str, frames: int) -> list:
    """
    Evaluate a finish graph's frames from ``node`` on: source frame i is the label i, a
    frame FrameInterpolate makes between i and i + 1 is the tuple (i, i + 1)
    """
    def run(link):
        n = graph[link[0]]
        kind, inputs = n["class_type"], n["inputs"]
        if kind == "GetVideoComponents":
            return list(range(frames))
        if kind == "FrameInterpolate":
            images, m = run(inputs["images"]), inputs["multiplier"]
            out = [images[0]]
            for a, b in zip(images, images[1:]):
                out += [(a, b)] * (m - 1) + [b]
            return out
        if kind == "ImageFromBatch":
            images = run(inputs["image"])
            return images[inputs["batch_index"]:inputs["batch_index"] + inputs["length"]]
        if kind == "RepeatImageBatch":
            return run(inputs["image"]) * inputs["amount"]
        if kind == "BatchImagesNode":
            return [f for i in range(len(inputs)) for f in run(inputs[f"images.image{i}"])]
        raise AssertionError(kind)
    return run([node, 0])


@pytest.mark.parametrize("cuts, slice_, batch", [
    ([3, 4], 4096, 50),
    ([1, 5, 9], 4096, 50),
    ([2, 6], 5, 3),  # short slices and nested batches
])
def test_hold_at_cuts(workflows, monkeypatch, cuts, slice_, batch):
    monkeypatch.setattr(workflows_module, "MAX_SLICE", slice_)
    monkeypatch.setattr(workflows_module, "MAX_BATCH", batch)
    graph = workflows["finish_video"].fill("", False, bypass=["upscale"], video="v.mp4",
                                           multiplier=3)
    hold_at_cuts(graph, "7", 10, cuts, 3)
    assert graph["8"]["inputs"]["images"] == graph["10"]["inputs"]["image"] != ["7", 0]
    out = run_frames(graph, graph["8"]["inputs"]["images"][0], 10)
    assert len(out) == 9 * 3 + 1
    for i in range(10):
        assert out[3 * i] == i  # every source frame keeps its time
    for c in cuts:
        # The frames between the shots hold the last frame before the cut
        assert out[3 * (c - 1):3 * c + 1] == [c - 1, c - 1, c - 1, c]
    blended = {f for f in out if isinstance(f, tuple)}
    assert blended == {(i, i + 1) for i in range(9) if i + 1 not in cuts}
