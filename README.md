# flux-mcp

An MCP server that lets any MCP client (Claude Code, Claude Desktop, Open WebUI, your own
agents) generate and edit images with **FLUX 3 Image Klein** and make short videos with
**Wan 2.2**, running locally in ComfyUI.

```
MCP client ──streamable HTTP + bearer token──▶ flux-mcp :8300 ──HTTP──▶ ComfyUI :8188 (GPU)
```

flux-mcp has no GPU or model code: it fills a ComfyUI workflow, submits it, waits, and returns
a JPEG preview plus a link to the full-resolution PNG (or MP4). It is built on
[mcp-service-kit](https://github.com/geosp/mcp-service-kit), which provides the transports,
CLI and configuration.

## Tools

| Tool | What it does |
|---|---|
| `generate_image(prompt, width=1024, height=1024, count=1, seed?, steps?, enhance_prompt=true, quality="fast")` | Text to image. `quality="high"` uses the undistilled Klein Base model (50 steps, CFG 4): more detail and variety, about 3× slower |
| `edit_image(prompt, images, width?, height?, count=1, seed?, steps?, enhance_prompt=true, quality="fast")` | Edit an image, or compose a new one from up to 10 reference images. `images` lists ids (from previous results) or http(s) URLs; the prompt refers to them by order ("the fox from the first image on the porch from the second image"). Output keeps the first image's aspect ratio at about 1 MP unless a size is given |
| `upscale_image(image, factor=2)` | Enlarge 2× or 4× with Real-ESRGAN (output ≤ 8192 px per side) |
| `remove_background(image)` | Cut out the subject onto a transparent PNG (BiRefNet) |
| `get_image(image?)` | Show a stored image again with its prompt, seed, caption and model; without an id, the latest image (recovers a call that timed out on the client) |
| `unload_models()` | Free the models' GPU memory now; they reload on the next request |
| `list_models()` | Workflows and the model files ComfyUI sees |
| `server_status()` | ComfyUI version, queue length, free memory, whether models are loaded and when they will be unloaded |
| `create_upload_link(max_files=5)` | A short-lived, upload-only link for getting the user's images (or files on the agent's shell) onto the server; HTTP only |
| `check_upload(upload_id, wait_s=0)` | The image ids, file names and sizes uploaded through a link; `wait_s` (≤ 120) waits for the first one |
| `generate_video(prompt, width=832, height=480, length=81, seed?, steps?, quality="fast", negative_prompt?)` | Text to video with Wan 2.2 A14B. `length` is in frames (4k+1, 16 fps: 81 = 5 s). `quality="high"` runs the full 20 steps instead of the 4-step Lightning LoRAs |
| `animate_image(image, prompt, width?, height?, length=81, …)` | Image to video: the image (an id or URL, e.g. a `generate_image` result) is the first frame. Keeps its aspect ratio at about 480p unless a size is given |
| `interpolate_video(first_image, last_image, prompt, …)` | A video that goes from the first frame to the last |
| `generate_long_video(segments, start_image?, width?, height?, seed?, steps?, quality="fast", negative_prompt?, keyframes_only=false)` | A video longer than one clip, in one call. `segments` is a list of `{prompt, end?, length=81}` parts (up to 8). Each part continues from the previous one's last frame; a part with `end` (an image id/URL, or a description that FLUX draws from the part's first frame and the video's first frame) renders first→last frame toward it. The parts are joined into one MP4. `keyframes_only=true` only draws the keyframes, for approval |
| `regenerate_segment(video, part, prompt?, end?, ripple=false, seed?)` | Re-render one part of a long video and rejoin it into a new video. By default the part renders toward the next part's first frame, so the other clips are reused; `ripple=true` re-renders the later parts too |
| `get_video_frame(video, frame? \| seconds?)` | Any frame of a stored video as an image id (`frame=-1` is the last) |
| `video_contact_sheet(video, every_s=1, columns?)` | A labeled grid of frames, every `every_s` seconds plus the last, for reviewing a video without downloading it |
| `join_videos(clips, seamless=true, crf?)` | Join stored videos or frame ranges of them (`{video, start?, end?}`) into one MP4; `seamless` drops each later clip's first frame, which repeats the previous clip's last; joins that aren't seamless are recorded as hard cuts |
| `finish_video(video, upscale?, fps?, crf?, cuts?)` | Post-process a video into a new one: Real-ESRGAN `upscale` 2× or 4× per frame, FILM frame interpolation to a multiple of its frame rate (`fps=32` or `48` from Wan's 16), H.264 quality (`crf`). Interpolation doesn't blend across hard cuts (`cuts`, default: the ones `join_videos` recorded) |
| `check_video(job_id, wait_s=50)` | The result of a video job: the MP4, or its progress with the step and time left |
| `cancel_video(job_id)` | Stop a video job: its ComfyUI prompt is interrupted, and a long video renders no further parts |

Each image result contains a text block with the seed and full-resolution URL
(`<FLUX_PUBLIC_BASE_URL>/images/<id>.png`), one JPEG preview (longest side ≤ 1024 px) per image,
and structured content `{seed, width, height, images: [{id, url}]}`.

**What made each image.** Results include the caption the prompt upsampler actually sent to the
model, so you can see how a request was interpreted. Every stored PNG also carries a `flux-mcp`
iTXt chunk with JSON: tool, prompt, seed, quality, size, model, steps, input images, boxes,
caption and time. `get_image` shows it, as does any tool that lists PNG text chunks (for
example `exiftool image.png`, or Pillow's `Image.open(path).text["flux-mcp"]`).

**Prompt upsampler.** FLUX 3 Klein expects full scene captions; a short prompt as typed gives
generic results. By default (`enhance_prompt=true`) the request first goes through Black Forest
Labs' Qwen3.5-9B prompt upsampler. Turn it off only when the client writes a complete caption.

Limits (configurable): sides 256–4096 px (rounded to multiples of 16), up to 4 images per call,
prompts up to 4000 characters, edit inputs up to 20 MB, 300 s per call.

## Layout with bounding boxes

`generate_image` and `edit_image` take optional `boxes`. Each box is
`{"bbox": [y_min, x_min, y_max, x_max], "desc": "...", "text": "..."}` on a 0–1000 grid with
(0, 0) at the top left, stretched over the canvas; `text` is optional and rendered verbatim.
Boxes guide placement and scale; they are not hard masks.

```json
{"prompt": "a snowy forest clearing", "width": 1536, "height": 1024, "boxes": [
  {"bbox": [350, 60, 950, 420], "desc": "a red fox sitting, facing right"},
  {"bbox": [250, 600, 800, 950], "desc": "a weathered wooden trail sign", "text": "FOX TRAIL"}]}
```

For `edit_image`, boxes mark regions of the **first** image and are named `obj_1`, `obj_2`, …
in order, so the prompt can say "remove obj_1" or "replace obj_2 with a bicycle". Behind the
scenes the prompt upsampler switches to BFL's box-aware system prompts
(`workflows/prompts/*_bbox.txt`); with `enhance_prompt=false` the element table is appended to
your caption, as ComfyUI's `Flux3LayoutPrompt` does.

## Uploading your own images

Tools take image ids. To use an image that isn't already at an http(s) URL, the model asks for an
**upload link**; nobody outside the MCP client ever needs `FLUX_MCP_TOKEN`:

1. The model calls `create_upload_link` and gets `http://<host>:8300/upload/<random token>` plus an
   `upload_id`.
2. Either the user opens the link in a browser and drops the images, or an agent with a shell
   (Claude Code, Cline, opencode) uploads them itself:
   ```bash
   curl -F file=@photo.jpg -F file=@style.png http://10.0.0.96:8300/upload/<token>
   # {"files": [{"filename": "photo.jpg", "size": 482113}, {"filename": "style.png", "size": 90210}], "remaining": 3}
   ```
3. The model calls `check_upload(upload_id, wait_s=60)`, gets the image ids and passes them to
   `edit_image`, `upscale_image` or `remove_background`.

A link works for `FLUX_UPLOAD_LINK_TTL_S` (10 min) and up to `max_files` images, and does
nothing but accept uploads. Its response never contains image ids: only the MCP caller gets
those, through `upload_id`. So a link that shows up in a transcript is harmless once it is used
up or expired. Links live in memory, and restarting the server closes them all. Each image is limited to
`FLUX_MAX_INPUT_BYTES` (20 MB), must be readable by Pillow, and is stored as PNG with its
original file name in the metadata. If any file in a POST is rejected, none of them are stored.

**Videos are jobs.** A 5 s clip takes minutes, longer than most clients wait for one tool call.
The video tools wait up to `FLUX_VIDEO_WAIT_S` (50 s); if the video isn't ready by then they
return `{job_id, status}`, and `check_video(job_id)` waits up to another 50 s per call. A
finished video result has the MP4 URL (`<FLUX_PUBLIC_BASE_URL>/videos/<id>.mp4`), one JPEG frame
from the middle as a preview, and `{seed, width, height, frames, fps, video: {id, url}}`. The
MP4 is stored next to a `<id>.json` with the same kind of metadata the PNGs carry. Every video's
last frame is also stored as an image, and its id is in the result (`last_frame`), so a clip can
be continued with `animate_image`. Progress reads like `part 3 of 6 (~12 min in all):
generating, step 2/4, ~40 s left`; the steps come from ComfyUI's websocket. Video limits: sides
256–1280 px, 5–121 frames, an hour per job.

**Jobs survive restarts.** Each job is also a JSON record in `<FLUX_OUTPUT_DIR>/jobs/`: the graph
or long-video plan, the ComfyUI prompt in flight and, once done, the result's id. After flux-mcp
restarts, `check_video(job_id)` returns a finished job's video, and resumes an unfinished one:
it waits for the prompt ComfyUI was running (or submits it again if ComfyUI lost it), and a long
video skips the parts it already rendered. `cancel_video` interrupts the prompt in ComfyUI; a
long video stops before its next part, and the parts it finished stay stored (their ids are in
the reply).

**Long videos.** Wan 2.2 makes clips of about 5 s; longer ones loop or drift.
`generate_long_video` renders a video in parts and joins them in one call (one job id):

1. The first frame is `start_image`, or a FLUX image of the first part's prompt.
2. For each part: if it has a text `end`, FLUX draws that frame from the part's first frame,
   with the video's first frame as a second reference ("keep the same place, characters and
   style as in the second image"), so the setting doesn't drift part by part. Parts with an
   `end` render first→last frame toward it; parts without one continue from the previous
   part's last frame.
3. The next part starts from the drawn end frame when there is one (cleaner than a decoded
   frame, so nothing drifts), otherwise from the last frame of the clip.
4. ComfyUI joins the clips (`join_videos.json`). Every clip after the first loses its first
   frame, because it repeats the previous clip's last; two 81-frame parts make 161 frames.

The result lists each part's clip and the keyframes (image ids). Time is roughly the sum of the
parts. The video's metadata keeps every part's prompt, seed, clip, first frame and end frame.

Working on a long video stays on the server:

- **Approve keyframes first.** `keyframes_only=true` draws the first frame and the text ends in
  seconds and returns them with `segments` whose ends are image ids. Fix a wrong one with
  `edit_image`, then pass `start_image` and the segments back to render. (A part without an
  `end` has no known last frame yet, so the next text end is drawn from the latest keyframe.)
- **Redo a part.** `regenerate_segment(video, part)` renders that part again from the same first
  frame, toward the next part's first frame, and joins it with the existing clips: minutes, not
  the whole render. A new `end` on a middle part needs `ripple=true`, which also re-renders the
  parts after it (keeping their end keyframes).
- **Review and splice.** `video_contact_sheet` shows the frames; `get_video_frame` takes one as
  an image id (a new start or anchor frame); `join_videos` cuts and joins clips.
- **Finish.** `finish_video` upscales, interpolates to 32/48 fps and re-encodes the final cut.
  `join_videos` records where one shot cuts to another (every join with `seamless=false`, a
  seamless join from a trimmed clip), and interpolation holds the last frame before each cut
  instead of blending the two shots. n frames always become `(n - 1) × multiplier + 1`; pass
  `cuts` for a video joined elsewhere.
  Frames are read by flux-mcp itself (PyAV), so frame grabs and contact sheets don't queue
  behind a render in ComfyUI.

Images pasted into a chat cannot be forwarded to a tool, because the model only receives them and
cannot hand the bytes on. In that case the model sends the user a link instead.

## Models

The weights are in the gated repo
[black-forest-labs/flux-3-image-klein-comfy](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy)
(FLUX Kommunity License; accept it on that page with the account your `HF_TOKEN` belongs to).

```bash
cd /mnt/shared/huggingface/comfyui     # the MODELS_DIR mounted into ComfyUI
for f in diffusion_models/flux3-image-klein-nvfp4.safetensors \
         diffusion_models/flux3-image-klein-base-nvfp4.safetensors \
         text_encoders/qwen3vl_4b_bf16.safetensors \
         text_encoders/qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors \
         vae/flux2-vae.safetensors; do
  uvx --from 'huggingface_hub[cli]' hf download black-forest-labs/flux-3-image-klein-comfy "$f" --local-dir .
done
uvx --from 'huggingface_hub[cli]' hf download Comfy-Org/BiRefNet background_removal/birefnet.safetensors --local-dir .
mkdir -p upscale_models && curl -L -o upscale_models/RealESRGAN_x4plus.pth \
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
```

| File | Size | Role |
|---|---|---|
| `flux3-image-klein-nvfp4.safetensors` | 5.3 GB | distilled transformer, NVFP4 (Blackwell) |
| `qwen3vl_4b_bf16.safetensors` | 8.9 GB | text encoder |
| `qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors` | 6.7 GB | prompt upsampler |
| `flux2-vae.safetensors` | 0.3 GB | VAE |
| `flux3-image-klein-base-nvfp4.safetensors` | 5.3 GB | undistilled base model, for `quality="high"` |
| `upscale_models/RealESRGAN_x4plus.pth` | 64 MB | upscaler (BSD-3-Clause) |
| `background_removal/birefnet.safetensors` | 0.4 GB | background removal (MIT) |

To use other files (int8, bf16, the base checkpoint), edit the loader nodes in
`workflows/*.json`.

### Wan 2.2 (video)

`scripts/download_wan22.sh [MODELS_DIR]` downloads these from
[Comfy-Org/Wan_2.2_ComfyUI_Repackaged](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged)
(Apache-2.0, not gated), about 66 GB:

| File | Size | Role |
|---|---|---|
| `wan2.2_t2v_{high,low}_noise_14B_fp8_scaled.safetensors` | 2 × 14.3 GB | text-to-video experts (high-noise, then low-noise steps) |
| `wan2.2_i2v_{high,low}_noise_14B_fp8_scaled.safetensors` | 2 × 14.3 GB | image-to-video and first+last frame experts |
| `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` | 6.7 GB | text encoder |
| `vae/wan_2.1_vae.safetensors` | 0.3 GB | VAE (the A14B models use the 2.1 VAE) |
| `loras/wan2.2_{t2v,i2v}_lightx2v_4steps_lora_*_{high,low}_noise.safetensors` | 4 × 1.2 GB | Lightning LoRAs for `quality="fast"` |

`finish_video` also needs a frame interpolation model for `fps`:
`scripts/download_frame_interpolation.sh [MODELS_DIR]` fetches
`frame_interpolation/film_net_fp16.safetensors` (69 MB, from
[Comfy-Org/frame_interpolation](https://huggingface.co/Comfy-Org/frame_interpolation), the file
ComfyUI's frame interpolation template uses). Upscaling reuses `RealESRGAN_x4plus.pth`.

Only one 14B expert fits on a 24 GB card at a time, so ComfyUI swaps them through system RAM
during each job; keep ~40 GB of RAM free for that. The fp8 weights run on Ampere too (ComfyUI
upcasts them per layer), just without the fp8 speedup.

## Performance (DGX Spark / GB10, next to a running vLLM)

Measured through the MCP endpoint, 1024×1024, one image, 16 steps:

| Call | Time |
|---|---|
| First call after ComfyUI starts (loads ~21 GB of weights from NFS) | ~260 s |
| `generate_image`, upsampler on | ~17 s |
| `generate_image`, `enhance_prompt=false` | ~8.5 s |
| `edit_image`, one reference, upsampler on | ~29 s |
| `edit_image`, two references, 1536×1024 | ~45 s |
| `generate_image` with two boxes, 1536×1024 | ~27 s |
| `generate_image`, `quality="high"` | ~46 s (~58 s when the base model loads) |
| `upscale_image` 2× / 4× from 1024² | ~10 s / ~11 s |
| `remove_background`, 1024² | ~2 s |
| `generate_image` right after an idle unload (models reload) | ~25 s |

Memory: an unload (idle or `unload_models`) gave back about 18–19 GB. With the fast-mode models loaded, the host's available memory dropped by about 10 GB
(the rest came out of page cache); with the base model resident as well, about 27 GB stayed
available next to vLLM. Clients with a short tool-call timeout should allow at least 60 s
(120 s for `quality="high"`), or more for the first call; flux-mcp sends progress notifications
while it waits.

## Run

```bash
cp .env.example .env
sed -i "s/^FLUX_MCP_TOKEN=.*/FLUX_MCP_TOKEN=$(openssl rand -hex 32)/" .env
docker compose up -d --build
docker compose logs -f flux-mcp
```

The ComfyUI web UI is at `http://<host>:8188`, the MCP endpoint at `http://<host>:8300/mcp`.
Both are meant for the LAN only: ComfyUI has no authentication, and image URLs are protected
only by their random ids. `FLUX_MCP_TOKEN` belongs in MCP client configs only. Uploads use
short-lived links (see above), so never put the token in a shell or give it to users.

Configuration (environment or `.env`):

| Variable | Default | |
|---|---|---|
| `FLUX_MCP_TOKEN` | — | bearer token; required for HTTP unless `--no-auth` |
| `FLUX_COMFYUI_URL` | `http://localhost:8188` | compose sets `http://comfyui:8188` |
| `FLUX_PUBLIC_BASE_URL` | `http://localhost:8300` | base of the image URLs returned to clients |
| `FLUX_OUTPUT_DIR` | `data/images` | |
| `FLUX_IDLE_UNLOAD_S` | `600` | unload ComfyUI's models after this many idle seconds, freeing memory for other GPU users such as vLLM (`0` = never). The next call then reloads them (~25 s from page cache, or minutes after a ComfyUI restart) |
| `FLUX_WORKFLOWS_DIR` | `workflows` | |
| `FLUX_UPLOAD_LINK_TTL_S` | `600` | how long an upload link stays open |
| `FLUX_UPLOAD_LINK_MAX_FILES` | `10` | most images one link may accept |
| `FLUX_UPLOAD_LINK_MAX_ACTIVE` | `100` | most upload links open at once |
| `FLUX_VIDEO_WAIT_S` | `50` | how long a video tool call waits before returning a job id; keep it below your client's tool timeout |
| `FLUX_VIDEO_TIMEOUT_S` | `3600` | a video job still running after this is cancelled in ComfyUI |
| `FLUX_VIDEO_MAX_SIDE`, `FLUX_VIDEO_MAX_FRAMES`, `FLUX_VIDEO_JOB_RETENTION_S` | `1280`, `121`, `86400` | video limits; finished jobs (and their records) stay readable by `check_video` this long |
| `FLUX_VIDEO_CRF` | — | H.264 CRF for every saved video (lower is better, 18 looks lossless); unset keeps ComfyUI's default encoding |
| `FLUX_VIDEO_INTERP_MODEL` | `film_net_fp16.safetensors` | frame interpolation model for `finish_video` (FILM or RIFE, in ComfyUI's `frame_interpolation` folder) |
| `FLUX_VIDEO_MAX_JOIN_FRAMES`, `FLUX_VIDEO_FINISH_MAX_GIB` | `2400`, `48` | most frames one join holds; largest frame buffer `finish_video` may build in ComfyUI (4× upscale or interpolation of every frame) |
| `FLUX_MAX_SIDE`, `FLUX_MIN_SIDE`, `FLUX_MAX_COUNT`, `FLUX_MAX_PROMPT_CHARS`, `FLUX_MAX_INPUT_BYTES`, `FLUX_TIMEOUT_S`, `FLUX_PREVIEW_MAX_SIDE` | see `config.py` | limits |
| `COMFYUI_EXTRA_ARGS` | — | extra ComfyUI flags (compose only), e.g. `--default-device 1` on a two-GPU machine (see below) |
| `MCP_PORT`, `MCP_HOST` | `3000`, `0.0.0.0` | from mcp-service-kit (the image sets `MCP_PORT=8300`) |

### Two GPUs

ComfyUI puts every model on one GPU unless told otherwise. The FLUX workflows send the diffusion
model and VAE to `gpu:1` (nodes 18 and 19, `SelectModelDevice`/`SelectVAEDevice`). The text
encoder and prompt upsampler stay on ComfyUI's default device: on any other GPU, text generation
runs about 100 times slower. With `COMFYUI_EXTRA_ARGS=--default-device 1`, ComfyUI makes physical
GPU 1 its default and renumbers the GPUs, so the text models (~15.6 GB) land on GPU 1 and the
diffusion model and VAE on GPU 0. On a single-GPU machine, leave the variable unset; the device
nodes then pass through unchanged.

The Wan video workflows follow the same rule: both 14B experts and the VAE on `gpu:1`, the
UMT5 text encoder on the default device. Anything else using physical GPU 0 (such as Ollama)
competes with Wan for VRAM; pin it to the other GPU or let it unload when idle.

Measured on 2× RTX 3090 Ti, 1024×1024: `generate_image` with the upsampler takes ~13 s (~23 s
with everything on one GPU); upsampler ~100 tokens/s; `quality="high"` ~67 s.

Video, same machine, 832×480 × 81 frames (5 s):

| Call | Time |
|---|---|
| `generate_video` / `animate_image` / `interpolate_video`, `quality="fast"` | ~105 s (each expert ~16 s to set up, then 2 steps of ~15 s) |
| the same with `quality="high"` | ~15 min (20 steps of ~45 s; cfg 3.5 doubles each step) |
| `generate_long_video`, 2 parts, one with a text `end` | ~4 min |
| `generate_long_video`, 2 parts of 17 frames | ~40 s |
| `generate_long_video(keyframes_only=true)`, first frame + one text end | ~35 s |
| `regenerate_segment`, one 17-frame part + join | ~23 s |
| `join_videos`, 62 frames | ~2 s |
| `finish_video(upscale=2)`, 17 frames 848×480 | ~25 s |
| `finish_video(fps=32)`, 17 frames 848×480 (FILM) | ~3 s |
| `finish_video(upscale=2, fps=48)`, 17 frames 848×480 | ~30 s |
| `get_video_frame` / `video_contact_sheet` | well under 1 s (no ComfyUI) |

ComfyUI streams the 14B experts' weights from RAM instead of keeping both in VRAM, so a video
holds only ~5–9 GB on GPU 0 while it samples; the experts are set up again on every job.

### Without Docker (server only)

```bash
uv sync
FLUX_MCP_TOKEN=... FLUX_COMFYUI_URL=http://10.0.0.96:8188 uv run flux-mcp --mode http --port 8300
uv run flux-mcp --mode stdio      # for local clients that launch the server themselves
```

## Connect a client

Any MCP client that supports streamable HTTP: URL `http://10.0.0.96:8300/mcp`, header
`Authorization: Bearer <FLUX_MCP_TOKEN>`.

**Claude Code**

```bash
claude mcp add --transport http flux http://10.0.0.96:8300/mcp \
  --header "Authorization: Bearer $FLUX_MCP_TOKEN"
```

**Claude Desktop** (`claude_desktop_config.json`, via stdio on the same machine as ComfyUI or
with `FLUX_COMFYUI_URL` pointing at it):

```json
{
  "mcpServers": {
    "flux": {
      "command": "uv",
      "args": ["--directory", "/path/to/flux-mcp", "run", "flux-mcp", "--mode", "stdio"],
      "env": {"FLUX_COMFYUI_URL": "http://10.0.0.96:8188"}
    }
  }
}
```

In stdio mode, image URLs point at `FLUX_PUBLIC_BASE_URL`, which only works while an HTTP
instance serves the same `FLUX_OUTPUT_DIR`; the inline previews always work.

**Open WebUI**: Settings → External Tools → add an MCP (Streamable HTTP) server with the URL
above and the bearer token.

**MCP Inspector**: `npx @modelcontextprotocol/inspector`, transport "Streamable HTTP", same URL
and header.

## Workflows

`workflows/flux3_klein_t2i.json` and `flux3_klein_edit.json` are ComfyUI API-format graphs,
flattened by hand from Black Forest Labs' Klein templates (MIT, in the model repo's
`workflows/`). `wan22_{t2v,i2v,flf}.json` follow ComfyUI's `video_wan2_2_14B_*` templates, and
`join_videos.json` concatenates clips (one copy of its loader chain per clip, each with its own
frame range), and `finish_video.json` upscales, interpolates and re-encodes a video. `workflows/nodes.yaml` maps tool parameters to node inputs and describes the
upsampler nodes and the reference-image inputs (extra references get copies of the image
loader node, wired into the reference and upsampler nodes), so you can swap models or add a workflow without code changes. To start from
a workflow built in the web UI, use *Export (API)* and map its node ids in `nodes.yaml`.

## Development

```bash
uv sync
uv run pytest        # fake ComfyUI over httpx.MockTransport; no GPU needed
uv run ruff check
```

How the pieces fit together, with diagrams: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

Layout follows mcp-service-kit's example: `server.py` (server, auth, `main`), `service.py`
(tool discovery, image route), `features/*/tool.py` (one tool each), `flux_service.py` and
`comfy_client.py` (business logic, no MCP imports), `workflows.py`, `images.py`,
`video_jobs.py`, `long_video.py`, `video_files.py`, `config.py`.

## License

Code: Apache License 2.0, see [LICENSE](LICENSE). FLUX 3 Image Klein weights: FLUX Kommunity License. Text encoder and
prompt upsampler: Apache-2.0. Wan 2.2 weights and Lightning LoRAs: Apache-2.0. Workflow
templates: MIT (Comfy Org).
