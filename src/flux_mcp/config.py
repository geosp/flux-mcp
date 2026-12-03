"""
Configuration for flux-mcp

Two sections, each read from its own environment variables:
- server: mcp-service-kit's BaseServerConfig (MCP_TRANSPORT, MCP_HOST, MCP_PORT, ...)
- flux: FluxConfig (FLUX_*)
"""

from pathlib import Path

from mcp_service_kit import BaseServerConfig
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class FluxConfig(BaseSettings):
    """
    ComfyUI backend, auth and request limits

    Environment variables: FLUX_COMFYUI_URL, FLUX_MCP_TOKEN, FLUX_PUBLIC_BASE_URL,
    FLUX_OUTPUT_DIR, FLUX_WORKFLOWS_DIR, FLUX_MAX_SIDE, ...
    """
    model_config = SettingsConfigDict(env_prefix="FLUX_", extra="ignore")

    comfyui_url: str = Field(
        default="http://localhost:8188",
        description="Base URL of the ComfyUI server"
    )
    mcp_token: SecretStr | None = Field(
        default=None,
        description="Bearer token clients must send over HTTP transport"
    )
    public_base_url: str = Field(
        default="http://localhost:8300",
        description="Base URL clients use to fetch full-resolution images"
    )
    output_dir: Path = Field(
        default=Path("data/images"),
        description="Where generated images are stored"
    )
    workflows_dir: Path = Field(
        default=Path("workflows"),
        description="Directory with API-format workflow JSON files and nodes.yaml"
    )
    min_side: int = Field(default=256, ge=64, description="Smallest width or height")
    max_side: int = Field(default=4096, ge=256, description="Largest width or height")
    max_count: int = Field(default=4, ge=1, le=16, description="Most images per call")
    max_prompt_chars: int = Field(default=4000, ge=100, description="Longest prompt accepted")
    preview_max_side: int = Field(
        default=1024,
        ge=128,
        description="Longest side of the JPEG preview returned inline"
    )
    max_upscale_side: int = Field(
        default=8192,
        ge=1024,
        description="Longest side upscale_image may produce"
    )
    max_input_bytes: int = Field(
        default=20 * 1024 * 1024,
        description="Largest input image accepted by edit_image or an upload link"
    )
    upload_link_ttl_s: float = Field(
        default=600.0,
        gt=0,
        description="How long an upload link from create_upload_link stays open"
    )
    upload_link_max_files: int = Field(
        default=10,
        ge=1,
        description="Most files one upload link may accept"
    )
    upload_link_max_active: int = Field(
        default=100,
        ge=1,
        description="Most upload links open at once"
    )
    idle_unload_s: float = Field(
        default=600.0,
        ge=0,
        description="Unload ComfyUI's models after this many idle seconds (0 = never)"
    )
    timeout_s: float = Field(
        default=300.0,
        gt=0,
        description="How long one tool call waits for ComfyUI"
    )
    video_timeout_s: float = Field(
        default=3600.0,
        gt=0,
        description="How long a video job may take in ComfyUI before it is cancelled"
    )
    video_wait_s: float = Field(
        default=50.0,
        ge=0,
        description="How long a video tool call waits before returning a job id to poll"
    )
    video_max_side: int = Field(default=1280, ge=256, description="Largest video width or height")
    video_max_frames: int = Field(
        default=121,
        ge=5,
        description="Most frames in one video (Wan 2.2 renders 16 frames per second)"
    )
    video_max_segments: int = Field(
        default=8,
        ge=1,
        le=50,
        description="Most parts generate_long_video joins into one video"
    )
    video_job_retention_s: float = Field(
        default=86400.0,
        gt=0,
        description="How long a finished video job stays readable with check_video"
    )
    video_crf: float | None = Field(
        default=None,
        ge=0,
        le=51,
        description="H.264 CRF for every saved video (lower is better and larger); unset "
                    "keeps ComfyUI's default encoding"
    )
    video_interp_model: str = Field(
        default="film_net_fp16.safetensors",
        description="Frame interpolation model finish_video uses (ComfyUI models/"
                    "frame_interpolation; FILM or RIFE)"
    )
    video_max_join_frames: int = Field(
        default=2400,
        ge=5,
        description="Most frames join_videos and long videos may join (ComfyUI holds them all "
                    "in memory)"
    )
    video_finish_max_gib: float = Field(
        default=48.0,
        gt=0,
        description="Largest frame buffer finish_video may build in ComfyUI, in GiB (the 4x "
                    "upscale and interpolated frames of the whole video)"
    )


class AppConfig(BaseModel):
    """
    Complete application configuration

    The server section goes to the server; the whole object goes to the service.
    """
    server: BaseServerConfig = Field(default_factory=BaseServerConfig)
    flux: FluxConfig = Field(default_factory=FluxConfig)
