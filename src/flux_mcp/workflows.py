"""
API-format ComfyUI workflows and how to fill them

Each workflow is a JSON file exported in ComfyUI's API format. ``nodes.yaml``
maps parameter names (prompt, width, seed, ...) to the node inputs they set,
so a new model or workflow needs no code change. See workflows/nodes.yaml.
"""

import copy
import json
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path
from typing import Any

import yaml

# (node id, input name)
Target = tuple[str, str]


@dataclass(frozen=True)
class BoxVariant:
    """
    How the upsampler is driven when the request carries bounding boxes

    ``system_prompt`` replaces the input at ``system_prompt_target``, and the
    request is formatted with ``prompt_template`` ({prompt}, {aspect}, {boxes}).
    """
    system_prompt_target: Target
    system_prompt: str
    prompt_template: str


@dataclass(frozen=True)
class Upsampler:
    """
    Optional prompt-upsampler nodes

    When enabled, the user's request is formatted with ``prompt_template`` and
    written to ``prompt_target``; the graph already routes the upsampler's
    output to the text encoder. When disabled, ``nodes`` are removed and each
    of ``consumers`` gets the raw prompt instead.
    """
    nodes: list[str]
    prompt_target: Target
    consumers: list[Target]
    prompt_template: str = "{prompt}"
    boxes: BoxVariant | None = None


@dataclass(frozen=True)
class References:
    """
    Reference-image inputs

    The first image name goes into ``loader``'s ``input``. Each further image
    gets a copy of the loader node, and every consumer input gets a link to
    it: ``{i}`` in a consumer's input name is the image's 0-based index.

    ``chain`` lists nodes after the loader that are copied along with it (each
    fed by the one before); consumers then link to the copy of the last one.

    ``per_image`` names inputs of the loader or chain that each image sets for
    itself (e.g. a clip's frame range), from ``fill``'s ``image_values``.
    """
    loader: str
    input: str
    consumers: list[Target]
    max: int = 10
    chain: list[str] = field(default_factory=list)
    per_image: dict[str, Target] = field(default_factory=dict)


@dataclass(frozen=True)
class Stage:
    """
    An optional processing step

    Bypassing it removes ``nodes``; every link to ``output``'s first output
    then takes whatever feeds ``input`` instead.
    """
    nodes: list[str]
    input: Target
    output: str


@dataclass(frozen=True)
class Workflow:
    """A workflow graph plus the inputs each parameter sets"""
    name: str
    graph: dict[str, Any]
    params: dict[str, list[Target]]
    upsampler: Upsampler | None = None
    references: References | None = None
    defaults: dict[str, Any] = field(default_factory=dict)
    # Named output nodes, e.g. {"video": "12", "poster": "14"}
    outputs: dict[str, str] = field(default_factory=dict)
    stages: dict[str, Stage] = field(default_factory=dict)

    def fill(
        self,
        prompt: str,
        enhance_prompt: bool = True,
        images: list[str] | None = None,
        boxes: list[dict[str, Any]] | None = None,
        image_values: list[dict[str, Any]] | None = None,
        bypass: list[str] | None = None,
        **values: Any,
    ) -> dict[str, Any]:
        """
        Return a copy of the graph with the prompt and parameters set

        Args:
            prompt: The user's request
            enhance_prompt: Run the prompt upsampler (if the workflow has one)
            images: Uploaded reference image names, in order (workflows with references)
            boxes: Layout rows ({"id", "bbox", "desc"}), see boxes.py
            image_values: One dict of ``per_image`` values for each image
            bypass: Stages to leave out
            **values: Parameters from nodes.yaml; None means keep the default

        Raises:
            KeyError: A parameter or stage is not defined for this workflow
            ValueError: Wrong number of reference images, or boxes not supported
        """
        graph = copy.deepcopy(self.graph)
        merged = {**self.defaults, **{k: v for k, v in values.items() if v is not None}}

        for name, value in merged.items():
            if name not in self.params:
                raise KeyError(f"Workflow '{self.name}' has no parameter '{name}'")
            for node, input_name in self.params[name]:
                graph[node]["inputs"][input_name] = value

        if self.references is not None:
            self._add_references(graph, images or [], image_values)
        elif images:
            raise ValueError(f"Workflow '{self.name}' takes no reference images")
        for name in bypass or []:
            if name not in self.stages:
                raise KeyError(f"Workflow '{self.name}' has no stage '{name}'")
            _bypass(graph, self.stages[name])

        up = self.upsampler
        if boxes and (up is None or up.boxes is None):
            raise ValueError(f"Workflow '{self.name}' does not support bounding boxes")
        boxes_json = json.dumps(boxes, ensure_ascii=False) if boxes else ""

        if up is not None and enhance_prompt:
            template = up.prompt_template
            if boxes:
                template = up.boxes.prompt_template
                node, input_name = up.boxes.system_prompt_target
                graph[node]["inputs"][input_name] = up.boxes.system_prompt
            text = template.format(
                prompt=prompt.strip(),
                aspect=_aspect(merged.get("width"), merged.get("height")),
                boxes=boxes_json,
            )
            node, input_name = up.prompt_target
            graph[node]["inputs"][input_name] = text
        else:
            # Without the upsampler the element table goes straight after the caption,
            # as ComfyUI's Flux3LayoutPrompt does
            text = f"{prompt.rstrip()} {boxes_json}" if boxes else prompt
            consumers = up.consumers if up is not None else self.params.get("prompt", [])
            for node, input_name in consumers:
                graph[node]["inputs"][input_name] = text
            for node in up.nodes if up is not None else []:
                graph.pop(node, None)

        return graph

    def _add_references(
        self,
        graph: dict[str, Any],
        images: list[str],
        image_values: list[dict[str, Any]] | None,
    ) -> None:
        refs = self.references
        if not 1 <= len(images) <= refs.max:
            raise ValueError(f"Workflow '{self.name}' takes 1 to {refs.max} reference images")
        if image_values is not None and len(image_values) != len(images):
            raise ValueError("image_values needs one entry per image")
        graph[refs.loader]["inputs"][refs.input] = images[0]
        self._set_per_image(graph, {}, image_values[0] if image_values else {})
        group = [refs.loader, *refs.chain]
        next_id = max(int(n) for n in graph if n.isdigit()) + 1
        for i, name in enumerate(images[1:], start=1):
            copies = {}
            for node in group:
                copies[node] = str(next_id)
                next_id += 1
            for node in group:
                clone = copy.deepcopy(graph[node])
                for input_name, value in clone["inputs"].items():
                    if isinstance(value, list) and value and value[0] in copies:
                        clone["inputs"][input_name] = [copies[value[0]], *value[1:]]
                clone.setdefault("_meta", {})["title"] = (
                    f"{clone['_meta'].get('title') or node} ({i + 1})"
                )
                graph[copies[node]] = clone
            graph[copies[refs.loader]]["inputs"][refs.input] = name
            self._set_per_image(graph, copies, image_values[i] if image_values else {})
            for node, input_name in refs.consumers:
                graph[node]["inputs"][input_name.format(i=i)] = [copies[group[-1]], 0]

    def _set_per_image(
        self, graph: dict[str, Any], copies: dict[str, str], values: dict[str, Any]
    ) -> None:
        """Set one image's per_image values, on its copies of the nodes (or the originals)"""
        for name, value in values.items():
            if name not in self.references.per_image:
                raise KeyError(f"Workflow '{self.name}' has no per-image value '{name}'")
            node, input_name = self.references.per_image[name]
            graph[copies.get(node, node)]["inputs"][input_name] = value


def _bypass(graph: dict[str, Any], stage: Stage) -> None:
    node, input_name = stage.input
    source = graph[node]["inputs"][input_name]
    for removed in stage.nodes:
        graph.pop(removed, None)
    for other in graph.values():
        for name, value in other["inputs"].items():
            if value == [stage.output, 0]:
                other["inputs"][name] = source


# ComfyUI limits: ImageFromBatch takes at most 4096 frames, BatchImagesNode 50 inputs
MAX_SLICE = 4096
MAX_BATCH = 50


def hold_at_cuts(
    graph: dict[str, Any], node: str, frames: int, cuts: list[int], multiplier: int
) -> None:
    """
    Replace the frames interpolated across hard cuts with copies of the frame before

    ``node`` interpolates ``frames`` frames into ``(frames - 1) * multiplier + 1``, frame i
    landing at i * multiplier. A cut c (1 to frames - 1, sorted) means frame c starts a new
    shot: the multiplier - 1 frames blended from frames c - 1 and c become copies of frame
    c - 1. The frame count and the time of each cut stay the same. Everything that read
    ``node`` reads the result instead.
    """
    readers = [(other["inputs"], name) for other in graph.values()
               for name, value in other["inputs"].items() if value == [node, 0]]
    next_id = max(int(n) for n in graph if n.isdigit()) + 1

    def add(class_type: str, title: str, **inputs: Any) -> list[Any]:
        nonlocal next_id
        graph[str(next_id)] = {"class_type": class_type, "_meta": {"title": title},
                               "inputs": inputs}
        next_id += 1
        return [str(next_id - 1), 0]

    pieces: list[list[Any]] = []

    def keep(first: int, count: int) -> None:
        for start in range(first, first + count, MAX_SLICE):
            pieces.append(add("ImageFromBatch", "Frames of one shot", image=[node, 0],
                              batch_index=start, length=min(MAX_SLICE, first + count - start)))

    first = 0
    for cut in cuts:
        last = (cut - 1) * multiplier
        keep(first, last - first + 1)
        frame = add("ImageFromBatch", "Last frame before a cut", image=[node, 0],
                    batch_index=last, length=1)
        pieces.append(add("RepeatImageBatch", "Hold it until the cut", image=frame,
                          amount=multiplier - 1))
        first = cut * multiplier
    keep(first, (frames - 1) * multiplier + 1 - first)
    while len(pieces) > 1:
        pieces = [
            add("BatchImagesNode", "Shots in order",
                **{f"images.image{i}": piece for i, piece in enumerate(group)})
            for group in (pieces[i:i + MAX_BATCH] for i in range(0, len(pieces), MAX_BATCH))
        ]
    for inputs, name in readers:
        inputs[name] = pieces[0]


def _aspect(width: int | None, height: int | None) -> str:
    if not width or not height:
        return "1:1"
    d = gcd(width, height)
    return f"{width // d}:{height // d}"


def load_workflows(directory: Path) -> dict[str, Workflow]:
    """
    Load every workflow listed in ``directory/nodes.yaml``

    Raises:
        ValueError: nodes.yaml refers to a missing file, node or input
    """
    spec = yaml.safe_load((directory / "nodes.yaml").read_text())
    workflows = {}
    for name, entry in spec.items():
        path = directory / entry["file"]
        if not path.is_file():
            raise ValueError(f"Workflow '{name}': file not found: {path}")
        graph = json.loads(path.read_text())

        params = {p: [_target(t) for t in targets] for p, targets in entry["params"].items()}
        upsampler = None
        if "upsampler" in entry:
            u = entry["upsampler"]
            box_variant = None
            if "boxes" in u:
                b = u["boxes"]
                box_variant = BoxVariant(
                    system_prompt_target=_target(b["system_prompt_target"]),
                    system_prompt=(directory / b["system_prompt_file"]).read_text(),
                    prompt_template=b["prompt_template"],
                )
            upsampler = Upsampler(
                nodes=[str(n) for n in u["nodes"]],
                prompt_target=_target(u["prompt_target"]),
                consumers=[_target(t) for t in u["consumers"]],
                prompt_template=u.get("prompt_template", "{prompt}"),
                boxes=box_variant,
            )

        references = None
        if "references" in entry:
            r = entry["references"]
            references = References(
                loader=str(r["loader"]),
                input=str(r["input"]),
                consumers=[_target(t) for t in r["consumers"]],
                max=int(r.get("max", 10)),
                chain=[str(n) for n in r.get("chain", [])],
                per_image={k: _target(t) for k, t in r.get("per_image", {}).items()},
            )
        stages = {
            name: Stage([str(n) for n in st["nodes"]], _target(st["input"]), str(st["output"]))
            for name, st in entry.get("stages", {}).items()
        }

        workflow = Workflow(
            name, graph, params, upsampler, references, entry.get("defaults", {}),
            {key: str(node) for key, node in entry.get("outputs", {}).items()},
            stages,
        )
        _check(workflow)
        workflows[name] = workflow
    return workflows


def _target(value: list[Any]) -> Target:
    node, input_name = value
    return str(node), str(input_name)


def _check(workflow: Workflow) -> None:
    targets = [t for ts in workflow.params.values() for t in ts]
    if workflow.upsampler is not None:
        targets += [workflow.upsampler.prompt_target, *workflow.upsampler.consumers]
        targets += [(n, None) for n in workflow.upsampler.nodes]
        if workflow.upsampler.boxes is not None:
            targets.append(workflow.upsampler.boxes.system_prompt_target)
    if workflow.references is not None:
        refs = workflow.references
        targets.append((refs.loader, refs.input))
        targets += [(n, None) for n in refs.chain]
        targets += [(node, name.format(i=0)) for node, name in refs.consumers]
        group = {refs.loader, *refs.chain}
        for node, input_name in refs.per_image.values():
            if node not in group:
                raise ValueError(f"Workflow '{workflow.name}': per-image node {node} is not the "
                                 "loader or in its chain")
            targets.append((node, input_name))
    for stage in workflow.stages.values():
        targets += [(n, None) for n in stage.nodes]
        targets += [stage.input, (stage.output, None)]
    targets += [(n, None) for n in workflow.outputs.values()]
    for node, input_name in targets:
        if node not in workflow.graph:
            raise ValueError(f"Workflow '{workflow.name}': node {node} not in graph")
        if input_name is not None and input_name not in workflow.graph[node]["inputs"]:
            raise ValueError(
                f"Workflow '{workflow.name}': node {node} has no input '{input_name}'"
            )
