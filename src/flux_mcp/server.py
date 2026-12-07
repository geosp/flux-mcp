"""
flux-mcp: FLUX image generation over MCP

Run it with:
    flux-mcp --mode stdio
    flux-mcp --mode http --port 8300
"""

import logging

from fastmcp.server.auth import TokenVerifier
from mcp_service_kit import BaseMCPServer, BaseServerConfig, create_main_with_modes

from .auth import BearerTokenVerifier
from .config import AppConfig
from .service import FluxMCPService

logger = logging.getLogger(__name__)

INSTRUCTIONS = """\
This server generates and edits images with FLUX 3 Image Klein, and makes short videos with
Wan 2.2.

- generate_image: create images from a text description. A short request is fine: by default
  a prompt upsampler expands it into a full scene caption. Set enhance_prompt=false only when
  you pass a complete, detailed caption yourself.
- edit_image: change an existing image, or combine up to 10 reference images into a new one.
  Pass image ids returned by generate_image/edit_image (or http(s) URLs) in `images`, and refer
  to them by order in the prompt ("the person from the first image in the scene from the
  second image").
- Layout: generate_image and edit_image take optional `boxes`, each {"bbox": [y_min, x_min,
  y_max, x_max] on a 0-1000 grid, (0,0) top left, "desc": "...", "text": "..."}. Use them when
  the user cares where things go, or to point at a region of an image to edit (boxes are named
  obj_1, obj_2, ... in order; e.g. prompt "remove obj_1").
- To use the user's own image, or one on your shell's filesystem, call create_upload_link. Give
  the link to the user to open in a browser, or upload yourself with the curl command it shows
  (no token needed). Then call check_upload(upload_id, wait_s=60) and pass the returned ids on.
  Images pasted into the chat cannot be passed on; send the user a link instead. Never ask the
  user for the server's token.
- Each result includes a small JPEG preview plus a URL to the full-resolution PNG. Give the
  user the URL; quote the seed if they may want to reproduce the image.
- Results also include the caption the prompt upsampler wrote; show it when the user wants to
  know how their request was interpreted.
- get_image shows a stored image again with its prompt, seed and caption. Without an id it
  returns the latest image: use it if a generation call timed out on your side, since the
  server finishes the job anyway.
- Generation takes from several seconds to a minute (a few minutes if the models were
  unloaded); ask for count > 1 only when the user wants variations.
- Video: generate_video (from text), animate_image (an image becomes the first frame; ideal for
  bringing a generate_image result to life) and interpolate_video (from a first to a last
  frame). Describe the motion and camera in the prompt. A 5 s clip takes a few minutes, so
  these return a job_id when the video is not ready within about a minute: call
  check_video(job_id) until it returns the MP4 URL. Tell the user it is in progress meanwhile.
  Video results include one preview frame; give the user the MP4 URL.
- Longer videos (one clip is about 5 s): use generate_long_video with one segment per ~5 s
  part, in a single call. Give a segment an `end` (a short description of its last frame, or
  an image id) whenever the story must reach a particular state; that keeps characters and
  setting consistent. Every video result also has a last_frame image id, which animate_image
  can continue from.
- Before a long render with text ends, call generate_long_video with keyframes_only=true: it
  draws the keyframes in seconds. Show them to the user, fix any that are wrong (edit_image),
  then render with the returned start_image and segments. A wrong keyframe found after the
  render costs the whole render.
- Fixing a finished long video: regenerate_segment re-renders one part (by number) and rejoins
  it; ripple=true also re-renders the parts after it. video_contact_sheet shows a grid of frames
  to review continuity; get_video_frame takes any frame as an image id (a new start or end
  frame); join_videos splices clips or frame ranges; finish_video upscales, raises the frame
  rate (32 or 48 fps) or re-encodes the final cut; it never blends across the cuts of a
  seamless=false join. Do all of this on the server, never by downloading and re-uploading
  video.
- cancel_video stops a job (a long video stops before its next part). Video jobs survive a
  server restart: check_video picks them up again. Its progress says how long is left; poll at
  about that pace.
- unload_models frees GPU memory; models reload on the next request. The server also unloads
  them by itself after a period without requests.
"""


class FluxMCPServer(BaseMCPServer):
    def __init__(self, config: BaseServerConfig, service: FluxMCPService):
        super().__init__(config, service)
        self.flux_config = service.config.flux

    @property
    def service_title(self) -> str:
        return "FLUX MCP Server"

    @property
    def service_description(self) -> str:
        return ("Generates and edits images with FLUX 3 Image Klein and makes videos with "
                "Wan 2.2, through ComfyUI.")

    @property
    def service_version(self) -> str:
        return "0.1.0"

    @property
    def instructions(self) -> str:
        return INSTRUCTIONS

    def bootstrap_instructions(self) -> str:
        # In dynamic discovery mode this replaces the detailed INSTRUCTIONS in the
        # initialize response (those move behind the get_instructions tool), so it
        # must carry the rules a client needs before it has called anything.
        return (
            "This server generates and edits images (FLUX 3 Image Klein) and makes short "
            "videos (Wan 2.2), through ComfyUI. Its tools are not listed in full. To use them:\n"
            "1. Call get_instructions before your first tool call: it returns the full guide "
            "(per-tool details, layout boxes, long-video keyframes, upload flow, result fields).\n"
            "2. Call search_tools with a description of the task to find the tools you need.\n"
            "3. Call call_tool with a discovered tool's name and arguments to run it.\n"
            "Rules that hold even before you read get_instructions: never ask the user for the "
            "server's token; to use the user's own image, send them the link from "
            "create_upload_link (images pasted into the chat cannot be passed on) and poll "
            "check_upload with the returned upload_id; do video editing on the server, never by "
            "downloading and re-uploading video."
        )

    def create_auth_provider(self) -> TokenVerifier | None:
        token = self.flux_config.mcp_token
        return BearerTokenVerifier(token) if token is not None else None

    def validate_configuration(self) -> None:
        token = self.flux_config.mcp_token
        if (
            self.config.transport == "http"
            and self.config.auth_enabled
            and (token is None or not token.get_secret_value())
        ):
            raise ValueError("FLUX_MCP_TOKEN must be set for HTTP transport (or pass --no-auth)")


main = create_main_with_modes(
    FluxMCPServer,
    FluxMCPService,
    AppConfig,
    "flux-mcp",
    "flux-mcp - FLUX image generation and editing over MCP",
)


if __name__ == "__main__":
    main()
