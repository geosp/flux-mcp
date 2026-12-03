"""
Reading frames from stored videos

Decoded here with PyAV (the library ComfyUI's LoadVideo uses), so a frame grab
or a contact sheet takes a moment and never waits behind a render in
ComfyUI's queue. Frame numbers count decoded frames from 0, as ImageFromBatch
does.
"""

from dataclasses import dataclass
from math import ceil, sqrt
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont

# Longest side of the contact sheet
SHEET_MAX_SIDE = 2048
SHEET_GAP = 4


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int


def probe(path: Path) -> VideoInfo:
    """
    Size, frame rate and frame count of a video file

    Raises:
        ValueError: Not a readable video
    """
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate or stream.base_rate or 0)
            frames = stream.frames or sum(1 for _ in container.decode(stream))
            return VideoInfo(stream.width, stream.height, fps, frames)
    except (av.FFmpegError, IndexError) as e:
        raise ValueError(f"Cannot read video {path.name}: {e}") from e


def read_frames(path: Path, indices: list[int]) -> dict[int, Image.Image]:
    """
    The frames at ``indices`` (0-based, in any order), decoded in one pass

    Raises:
        ValueError: Not a readable video, or an index past its last frame
    """
    wanted, found = set(indices), {}
    try:
        with av.open(str(path)) as container:
            for i, frame in enumerate(container.decode(video=0)):
                if i in wanted:
                    found[i] = frame.to_image()
                    if len(found) == len(wanted):
                        break
    except av.FFmpegError as e:
        raise ValueError(f"Cannot read video {path.name}: {e}") from e
    missing = wanted - found.keys()
    if missing:
        raise ValueError(f"The video has no frame {min(missing)}")
    return found


def contact_sheet(frames: list[tuple[Image.Image, str]], columns: int | None = None) -> Image.Image:
    """
    A grid of frames, left to right then top to bottom, each with its label in a corner

    Args:
        frames: (frame, label) pairs, all the same size
        columns: Frames per row; by default about as many as rows
    """
    count = len(frames)
    columns = max(1, min(columns or ceil(sqrt(count)), count))
    rows = ceil(count / columns)
    width, height = frames[0][0].size
    scale = min(1.0, (SHEET_MAX_SIDE - SHEET_GAP * (columns - 1)) / (width * columns),
                (SHEET_MAX_SIDE - SHEET_GAP * (rows - 1)) / (height * rows))
    tile_w, tile_h = max(1, int(width * scale)), max(1, int(height * scale))
    sheet = Image.new("RGB", (columns * tile_w + (columns - 1) * SHEET_GAP,
                              rows * tile_h + (rows - 1) * SHEET_GAP), "black")
    font = ImageFont.load_default(size=max(10, tile_h // 14))
    draw = ImageDraw.Draw(sheet)
    for n, (frame, label) in enumerate(frames):
        x = (n % columns) * (tile_w + SHEET_GAP)
        y = (n // columns) * (tile_h + SHEET_GAP)
        sheet.paste(frame.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS),
                    (x, y))
        left, top, right, bottom = draw.textbbox((x + 4, y + 4), label, font=font)
        draw.rectangle((left - 3, top - 2, right + 3, bottom + 2), fill="black")
        draw.text((x + 4, y + 4), label, fill="white", font=font)
    return sheet
