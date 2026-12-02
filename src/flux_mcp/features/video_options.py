"""
Parameters shared by the video tools (generate_video, animate_image, interpolate_video)

Not a feature: service.py only registers packages.
"""

from typing import Annotated, Literal

from pydantic import Field

VideoPrompt = Annotated[
    str,
    Field(description="What happens in the video: subject, action, camera movement, style. "
                      "Wan 2.2 follows detailed, concrete descriptions best."),
]
Length = Annotated[
    int,
    Field(description="Frames, 4k+1: 81 = 5 s at 16 fps (default), 49 = 3 s, 121 = 7.5 s. "
                      "Time grows with length."),
]
Seed = Annotated[int | None, Field(description="Seed for a reproducible result")]
Steps = Annotated[
    int | None,
    Field(description="Sampling steps; leave unset (4 for fast, 20 for high)"),
]
Quality = Annotated[
    Literal["fast", "high"],
    Field(description="'fast' (default) uses 4-step Lightning LoRAs, a few minutes per clip. "
                      "'high' runs the full 20 steps, several times slower; use only when the "
                      "user asks for it."),
]
NegativePrompt = Annotated[
    str | None,
    Field(description="What to avoid; only used with quality='high'. Leave unset for Wan's "
                      "default negative prompt."),
]
WaitS = Annotated[
    float,
    Field(description="Seconds to wait for the video before returning a job id", ge=0, le=55),
]
