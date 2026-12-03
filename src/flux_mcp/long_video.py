"""
The plan of a long video

A long video is a list of parts. Each part records what to render (prompt,
length, seed, an optional end) and, as the job goes, what it got: its first
frame, the frame it renders toward, its clip. The same plan drives a new
render, re-rendering one part of a finished video, drawing only the keyframes,
and resuming a job after a restart: parts that already have a clip are kept.

The plan is plain data, saved with the job (video_jobs.py) and, once the
video is done, in its metadata ("segments"), so a finished video can be
turned back into a plan.
"""

from dataclasses import asdict, dataclass
from typing import Any, Callable


@dataclass
class Part:
    """One part of a long video: what to render and, as the job goes, what it rendered"""
    prompt: str
    length: int
    seed: int
    # As requested: a description of the last frame, an image id or URL, or None
    end: str | None = None
    # Image id of its first frame
    start_frame: str | None = None
    # Image id of the frame it renders toward (given, drawn from `end`, or the next
    # part's first frame when the part is re-rendered in place)
    end_frame: str | None = None
    # Its clip, once rendered
    video: str | None = None
    # The ComfyUI prompt rendering it, while it runs (to wait for it after a restart)
    prompt_id: str | None = None


@dataclass
class LongVideoPlan:
    parts: list[Part]
    width: int
    height: int
    seed: int
    steps: int | None = None
    quality: str = "fast"
    negative_prompt: str | None = None
    # The video's first frame; text ends are drawn to match it
    anchor: str | None = None
    # Draw the first frame and the text ends only, without rendering
    keyframes_only: bool = False
    # Set when re-rendering a part of a finished video
    regenerated_from: str | None = None
    regenerated_part: int | None = None
    # The join's ComfyUI prompt, while it runs
    join_prompt_id: str | None = None

    @property
    def tool(self) -> str:
        return "regenerate_segment" if self.regenerated_from else "generate_long_video"

    def to_state(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "LongVideoPlan":
        values = dict(state)
        values["parts"] = [Part(**p) for p in state["parts"]]
        return cls(**values)

    def keyframes(self) -> list[str]:
        """The first frame, then each part's end frame"""
        return [self.parts[0].start_frame, *(p.end_frame for p in self.parts if p.end_frame)]

    def segments(self) -> list[dict[str, Any]]:
        """The parts as stored in the finished video's metadata"""
        return [
            {"prompt": p.prompt, "end": p.end, "length": p.length, "seed": p.seed,
             "video": p.video, "start_frame": p.start_frame, "end_frame": p.end_frame}
            for p in self.parts
        ]


def plan_from_metadata(
    video_id: str,
    metadata: dict[str, Any],
    last_frame_of: Callable[[str], str],
) -> LongVideoPlan:
    """
    The plan a finished long video was rendered from

    Videos made before parts recorded their own frames have only "keyframes"
    (the first frame, then the end frame of each part that had one); a part
    without an end started from the previous clip's last frame.

    Raises:
        ValueError: The video has no parts (it is not a long video)
    """
    segments = metadata.get("segments")
    if not segments:
        raise ValueError(f"Video {video_id} has no parts: only generate_long_video and "
                         "regenerate_segment results can be re-rendered part by part")
    keyframes = list(metadata.get("keyframes") or [None])
    later_ends = iter(keyframes[1:])
    seed = int(metadata.get("seed", 0))
    frame = keyframes[0]
    parts = []
    for i, s in enumerate(segments):
        if "end_frame" in s:
            end_frame = s["end_frame"]
        else:
            end_frame = next(later_ends, None) if s.get("end") else None
        parts.append(Part(
            prompt=s["prompt"], length=s["length"], seed=s.get("seed", seed + i),
            end=s.get("end"), start_frame=s.get("start_frame", frame), end_frame=end_frame,
            video=s["video"],
        ))
        frame = end_frame or last_frame_of(s["video"])
    return LongVideoPlan(
        parts, int(metadata["width"]), int(metadata["height"]), seed,
        steps=metadata.get("steps"), quality=metadata.get("quality", "fast"),
        negative_prompt=metadata.get("negative_prompt"),
        anchor=metadata.get("anchor") or parts[0].start_frame,
    )
