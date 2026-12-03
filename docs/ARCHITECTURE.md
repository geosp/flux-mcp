# Architecture

flux-mcp turns MCP tool calls into ComfyUI jobs. It owns no GPU code: it validates the request,
fills in a stored ComfyUI workflow, submits it, waits for the result, and hands back a preview and
a link. This page explains how the pieces fit together. For setup and usage, see the
[README](../README.md).

## The big picture

```mermaid
flowchart LR
    subgraph clients["MCP clients (any machine on the LAN)"]
        cc["Claude Code / Cline / opencode"]
        browser["Browser"]
    end

    subgraph spark["spark-01 (docker compose)"]
        mcp["flux-mcp :8300<br/>Python, no GPU"]
        comfy["ComfyUI :8188<br/>GPU, models"]
        vol[("images volume<br/>/data/images")]
    end

    models[("/mnt/shared/.../comfyui<br/>model files, read-only")]

    cc -- "MCP over HTTP<br/>/mcp + bearer token" --> mcp
    cc -- "POST /upload/{token}" --> mcp
    browser -- "GET /images/{id}.png, /videos/{id}.mp4<br/>GET+POST /upload/{token}" --> mcp
    mcp -- "HTTP API<br/>/prompt /history /view /upload/image" --> comfy
    mcp --- vol
    comfy --- models
```

Two containers, one job each:

| Container | Does | Doesn't |
|---|---|---|
| **comfyui** | Loads models, runs workflow graphs on the GPU | Know about MCP, users or tokens |
| **flux-mcp** | Speaks MCP, checks input and auth, fills workflows, stores results | Load models or touch the GPU |

Because flux-mcp is a plain HTTP client of ComfyUI, either side can be restarted, upgraded or
moved independently.

## Code layers

flux-mcp is built on [mcp-service-kit](https://github.com/geosp/mcp-service-kit), which provides
the transports (stdio and streamable HTTP), the CLI and env-based config. The code is split so
that only the outer layer knows about MCP.

```mermaid
flowchart TB
    subgraph mcp_layer["MCP layer"]
        server["server.py<br/>FluxMCPServer: auth, instructions, main()"]
        service["service.py<br/>FluxMCPService: tool discovery, HTTP routes"]
        tools["features/*/tool.py<br/>one tool per folder"]
        results["results.py<br/>errors, progress, previews"]
    end

    subgraph logic["Business logic (no MCP imports)"]
        flux["flux_service.py<br/>FluxService: validate, run, store"]
        wf["workflows.py<br/>load + fill graphs"]
        boxes["boxes.py<br/>layout rows"]
        comfy["comfy_client.py<br/>ComfyUI HTTP API"]
        store["images.py<br/>ImageStore"]
        jobs["video_jobs.py<br/>VideoJobs"]
        long["long_video.py<br/>LongVideoPlan"]
        frames["video_files.py<br/>PyAV frames"]
    end

    data[("workflows/<br/>*.json, nodes.yaml, prompts/")]

    server --> service --> tools --> flux
    tools --> results
    flux --> wf & comfy & store & boxes & jobs & long & frames
    wf --> data
```

| Module | Responsibility |
|---|---|
| `server.py` | Server metadata, the instructions sent to client LLMs, bearer-token auth for `/mcp`, startup checks, `main()` |
| `service.py` | Builds everything at startup, registers every `features/*/tool.py`, serves `/images/<id>.png`, `/videos/<id>.mp4` and, over HTTP, the `/upload/<token>` routes |
| `features/*/tool.py` | Tool signatures and docstrings (what the client LLM sees). Thin: they call `FluxService` |
| `results.py` | Maps errors to MCP tool errors, forwards progress, builds the preview + URL result, waits on video jobs |
| `flux_service.py` | The real work: limits, seeds, sizes, loading input images, choosing a workflow, running it, storing outputs |
| `workflows.py` | Loads workflow JSON + `nodes.yaml` and fills in parameters (see below) |
| `comfy_client.py` | `submit`, `wait`, `fetch`, `upload`, `cancel`, `free` against ComfyUI's HTTP API; sampler steps from its websocket |
| `images.py` | Saves PNGs and MP4s (with a poster frame and JSON sidecar) under random ids, resolves ids, makes JPEG previews |
| `video_jobs.py` | Runs video renders as background tasks under a job id, keeps their progress and result, and a JSON record of each so they survive a restart |
| `long_video.py` | The plan of a long video: its parts, what each rendered, and how to rebuild the plan from a finished video's metadata |
| `video_files.py` | Reads frames from stored videos with PyAV (frame grabs, contact sheets) |
| `boxes.py` | Validates bounding boxes and turns them into the layout rows FLUX 3 expects |
| `uploads.py` | Short-lived upload links: tokens kept as sha256 hashes, per-link file limits, expiry |
| `auth.py` | Constant-time bearer-token check for `/mcp` |
| `config.py` | `FLUX_*` settings (pydantic-settings) and the combined `AppConfig` |

## One tool call, end to end

What happens when a client calls `generate_image`:

```mermaid
sequenceDiagram
    autonumber
    participant C as MCP client
    participant T as generate_image tool
    participant F as FluxService
    participant W as Workflow
    participant Q as ComfyUI
    participant S as ImageStore

    C->>T: tools/call generate_image(prompt, width, ...)
    T->>F: generate(...)
    F->>F: check prompt, size (round to 16), count, seed
    F->>W: fill(prompt, width=..., seed=..., boxes=...)
    W-->>F: API-format graph
    F->>Q: POST /prompt
    Q-->>F: prompt_id
    loop every 0.5 s until done or timeout
        F->>Q: GET /history/{id}
        F->>Q: GET /queue
        F-->>C: progress notification ("queued, 1 of 2" / "generating")
    end
    F->>Q: GET /view (each output image)
    F->>S: save PNG under a new random id,<br/>with prompt, seed, model and caption embedded
    F->>F: restart the idle-unload timer
    F-->>T: GenerationResult(images, seed, size, caption)
    T-->>C: text (seed, URL, caption) + JPEG preview + structured {images: [{id, url}], caption}
```

Errors take the same path back. Bad input (`ValueError`), ComfyUI failures (`ComfyError`) and
timeouts become MCP tool errors with a readable message. On timeout the job is also removed
from ComfyUI's queue, or interrupted if it was already running.

Edits, upscaling and background removal add one step before submitting: each input image (an
id or a URL) is loaded and uploaded to ComfyUI with `POST /upload/image`.

## Workflows are data

Every capability is a ComfyUI graph in **API format** stored in `workflows/`. `nodes.yaml` says
which node inputs each parameter sets, so supporting a new model or tweaking a graph needs no
Python changes.

| Workflow | File | Used by |
|---|---|---|
| `t2i` / `t2i_hq` | `flux3_klein_t2i.json` | `generate_image` (`_hq` = Klein Base model, 50 steps, CFG 4) |
| `edit` / `edit_hq` | `flux3_klein_edit.json` | `edit_image` |
| `upscale` | `upscale.json` | `upscale_image` |
| `remove_background` | `remove_background.json` | `remove_background` |
| `video_t2v` / `video_t2v_hq` | `wan22_t2v.json` | `generate_video` |
| `video_i2v` / `video_i2v_hq` | `wan22_i2v.json` | `animate_image` |
| `video_flf` / `video_flf_hq` | `wan22_flf.json` | `interpolate_video` |
| `join_videos` | `join_videos.json` | `join_videos`, `generate_long_video`, `regenerate_segment` |
| `finish_video` | `finish_video.json` | `finish_video` |

The `_hq` entries reuse the same graphs; only their `defaults` differ. Every `SaveVideo` node has
`encoding` and `crf` parameters: `crf` given (per call or `FLUX_VIDEO_CRF`) sets `encoding` to
`re-encode`.

Two `nodes.yaml` features exist for the video post-processing graphs:

- `references.per_image` names inputs each copy of a reference chain sets for itself, from
  `fill(image_values=[...])`. `join_videos` uses it for each clip's frame range
  (`ImageFromBatch` `batch_index` and `length`).
- `stages` are optional steps. `fill(bypass=[...])` removes a stage's nodes and relinks whatever
  read its output to whatever fed its input. `finish_video` has an `upscale` stage
  (RealESRGAN, then scale to 2× or 4×) and an `interpolate` stage (`FrameInterpolate` with FILM);
  a call that asks only for `crf` bypasses both and just re-encodes.
- Hard cuts: `FrameInterpolate` blends every neighboring pair, one pair at a time, with source
  frame i at output i × m. `workflows.hold_at_cuts` rewires its readers to a rebuilt batch:
  `ImageFromBatch` slices of each shot, and at each cut `RepeatImageBatch` of the frame before
  it in place of the m − 1 blended frames, joined by `BatchImagesNode` (nested past 50 pieces,
  slices of at most 4096 frames). The frame count and the time of each cut stay the same. Cuts
  live in the video's metadata (`cuts`, the first frame of each new shot): `join_videos` writes
  them, carries the clips' own, and `finish_video` scales them by its multiplier.

### The video graphs

Wan 2.2 A14B is two 14B models: a high-noise expert lays out the motion in the first half of
the steps, and a low-noise expert adds the detail in the rest. Two `KSamplerAdvanced` nodes
share one step count and split it (`split` sets the first one's `end_at_step` and the second
one's `start_at_step`).

```mermaid
flowchart LR
    hi["1 UNETLoader<br/>high-noise expert"] --> dhi["15 SelectModelDevice"] --> lhi["18 Lightning LoRA"] --> shi["20 ModelSamplingSD3"] --> ks1
    lo["2 UNETLoader<br/>low-noise expert"] --> dlo["16 SelectModelDevice"] --> llo["19 Lightning LoRA"] --> slo["21 ModelSamplingSD3"] --> ks2
    te["3 CLIPLoader<br/>UMT5-XXL"] --> pos["5 positive"] & neg["6 negative"]
    pos & neg --> lat["7 latent<br/>EmptyHunyuanLatentVideo (t2v)<br/>WanImageToVideo (i2v)<br/>WanFirstLastFrameToVideo (flf)"]
    img["22 / 23 LoadImage<br/>(i2v, flf)"] -.-> lat
    lat --> ks1["8 KSamplerAdvanced<br/>steps 0..split"] --> ks2["9 KSamplerAdvanced<br/>steps split..end"]
    ks2 --> dec["10 VAEDecode"] --> cv["11 CreateVideo 16 fps"] --> sv["12 SaveVideo mp4"]
    dec --> pf["13 ImageFromBatch<br/>middle frame"] --> si["14 SaveImage<br/>poster"]
    dec --> lf["24 ImageFromBatch<br/>last frame"] --> sl["25 SaveImage<br/>last frame"]
```

`nodes.yaml` names each graph's output nodes (`outputs: {video, poster, last_frame}`), and
`comfy_client` reports which node saved each file, so the service doesn't guess from file
names. The last frame is stored as an ordinary image, so any clip can be continued.

`quality="fast"` keeps the template's Lightning LoRAs (4 steps, CFG 1, shift 5). `"high"` sets
their strength to 0, which makes ComfyUI skip them, and runs 20 steps at CFG 3.5, shift 8. The
graphs have no upsampler, so the prompt goes straight to node 5 (`params.prompt`). `SaveVideo`
reports its file in `/history` as an animated "image"; `comfy_client` sorts those into
`JobOutput.videos`.

### Video jobs

```mermaid
sequenceDiagram
    participant C as MCP client
    participant T as video tool
    participant F as FluxService
    participant J as VideoJobs
    participant Q as ComfyUI

    C->>T: generate_video(prompt, ...)
    T->>F: generate_video(...)
    F->>F: validate, upload input frames, fill graph
    F->>J: start(run)
    J-)Q: background task: submit, poll, fetch, store
    T->>J: wait up to FLUX_VIDEO_WAIT_S
    alt finished
        T-->>C: MP4 URL + poster frame
    else still running
        T-->>C: {job_id, status}
        loop until done
            C->>T: check_video(job_id, wait_s)
            T->>J: wait up to wait_s
        end
        T-->>C: MP4 URL + poster frame
    end
```

### Long videos

`generate_long_video` is one job that runs several ComfyUI jobs in turn:

```mermaid
flowchart TD
    s(["segments, start_image?"]) --> f{"start_image?"}
    f -- no --> g["generate (FLUX t2i)<br/>first part's prompt"] --> k0
    f -- yes --> k0["frame"]
    k0 --> e{"part has end?"}
    e -- "text" --> d["edit (FLUX) from frame<br/>→ end keyframe"] --> flf
    e -- "image" --> flf["video_flf: frame → end"]
    e -- no --> i2v["video_i2v from frame"]
    flf --> n["next frame = end keyframe"]
    i2v --> n2["next frame = clip's last frame"]
    n & n2 --> more{"more parts?"}
    more -- yes --> e
    more -- no --> j["join_videos: upload clips,<br/>drop repeated first frames, one MP4"]
```

`join_videos` takes any number of clips through the same reference mechanism as `edit_image`'s
images, extended with `chain`: each extra clip gets a copy of LoadVideo → GetVideoComponents →
ImageFromBatch, linked into `BatchImagesNode`. Progress reads "part 2 of 4: generating".
Everything is checked (part count, lengths, image ids and URLs) before the job starts; input
URLs are downloaded and stored once.

Bad input fails the first call, before anything is queued. A failure in ComfyUI is kept with
the job and returned as a tool error by the call that collects it. Waiting never cancels a
job, so a client that disconnects can pick the result up later.

A text `end` is drawn with two references: the part's first frame and the video's first frame
(the plan's `anchor`), with an instruction to keep that place, those characters and that style.
Drawing from the part's first frame alone let the set drift a little with every part.

The job's state is a `LongVideoPlan` (`long_video.py`): per part its prompt, length, seed,
requested `end`, and as it renders its `start_frame`, `end_frame`, clip id and the ComfyUI
`prompt_id` in flight. The renderer skips parts that already have a clip, which gives three
more uses of the same loop:

- **`keyframes_only`** draws the first frame and the text ends without rendering, and returns
  them with segments whose ends are image ids, for approval.
- **`regenerate_segment`** rebuilds the plan from a finished video's metadata (`segments` lists
  every part's frames, seed and clip; older videos only have `keyframes`, and the frames are
  recovered from it), clears the clip of the part to redo and pins its `end_frame` to the next
  part's `start_frame`, so the clips after it still fit. With `ripple`, the later parts are
  cleared too and continue from the new one.
- **Resuming** after a restart (below) runs the saved plan again.

### Job records, cancelling and progress

`VideoJobs` writes `<FLUX_OUTPUT_DIR>/jobs/<job_id>.json` when a job starts, whenever it records
progress (`job.save()`) and when it ends: its kind (`graph`: one filled graph, or `long_video`:
a plan), its state, and its result's id or its error. Records are deleted
`FLUX_VIDEO_JOB_RETENTION_S` after their last change.

```mermaid
flowchart TD
    c(["check_video(job_id)"]) --> m{"in memory?"}
    m -- yes --> w["wait, report progress"]
    m -- no --> r{"record?"}
    r -- no --> u["unknown job"]
    r -- "done / failed / cancelled" --> rest["rebuild the result<br/>from the stored video"]
    r -- running --> res["start the job again under its id"]
    res --> p{"prompt_id in state?"}
    p -- yes --> wait["wait for that prompt"] -- "ComfyUI lost it" --> sub["submit the graph again"]
    p -- no --> sub
```

Cancelling a job cancels its task; `ComfyClient.wait` catches the cancellation and removes the
prompt from the queue or interrupts it, so ComfyUI stops too, and a long video never starts its
next part. A prompt that is neither queued, running nor in the history for 15 s (someone
cleared ComfyUI's queue, or it restarted) fails the wait with `PromptLost` instead of waiting
"finishing" until the timeout.

ComfyUI's HTTP API only says whether a prompt is queued or running. `ComfyClient` also listens
on `/ws` with its `client_id` (ComfyUI sends a prompt's progress only to the client that
submitted it) and turns `progress` and `executing` messages into "step 3/4, ~40 s left". Wan's
two `KSamplerAdvanced` nodes each report their own slice of the steps; the client adds the
second one's `start_at_step`. Long videos add an estimate for the whole job from the parts
done so far. Without the websocket, progress is just "generating".

### Frames

`get_video_frame` and `video_contact_sheet` decode the stored MP4 in flux-mcp with PyAV, the
library ComfyUI's `LoadVideo` uses, so frame numbers match `ImageFromBatch`. They take a
moment and never wait behind a render in ComfyUI's single queue.

### The text-to-image graph

```mermaid
flowchart LR
    unet["1 UNETLoader<br/>Klein NVFP4"] --> shift["4 ModelSamplingFlux"] --> ks
    te["2 CLIPLoader<br/>Qwen3-VL-4B"] --> pos & neg
    up_model["20 CLIPLoader<br/>prompt upsampler"] --> up["21 TextGenerate<br/>prompt upsampler"]
    up -- "full caption" --> pos["5 CLIPTextEncode"]
    neg["6 CLIPTextEncode (empty)"]
    pos & neg --> ks["8 KSampler<br/>16 steps, cfg 1"]
    latent["7 EmptyFlux2LatentImage<br/>width, height, batch"] --> ks
    ks --> dec["9 VAEDecode"] --> save["10 SaveImage"]
    vae["3 VAELoader"] --> dec
```

The edit graph is the same, plus `11 LoadImage` → `12 ReferenceMultiLatent` (the reference
images) and `23 BatchImagesNode`, which lets the upsampler see the references.

### How a graph is filled

`Workflow.fill()` copies the template and changes it in four steps:

```mermaid
flowchart TD
    start(["fill(prompt, enhance_prompt, images, boxes, **params)"]) --> p
    p["1. Parameters<br/>each value → the inputs listed in nodes.yaml<br/>(defaults first, caller wins)"] --> r
    r{"2. Reference images?"}
    r -- yes --> r2["first image → LoadImage 11<br/>each extra image → a copy of node 11,<br/>linked into nodes 12 and 23 as images.image{i}"]
    r -- no --> u
    r2 --> u{"3. enhance_prompt?"}
    u -- yes --> b{"4. boxes?"}
    b -- no --> plain["format request with prompt_template<br/>→ upsampler input"]
    b -- yes --> box["swap in the box-aware system prompt<br/>and the 'LOCKED BOUNDING-BOX' template"]
    u -- no --> off["delete upsampler nodes<br/>text encoder gets the prompt<br/>(+ box table appended, if any)"]
```

**The prompt upsampler.** FLUX 3 Klein expects full scene captions. Black Forest Labs ships a
Qwen3.5-9B upsampler that rewrites a short request into one. It runs inside the graph
(`TextGenerate`), so flux-mcp only formats its input. There are two flavours, each with its own
system prompt and request template from BFL's templates:

| Request | System prompt | Request template |
|---|---|---|
| plain | in the workflow JSON | `TARGET CANVAS: 3:2` + prompt (t2i); "Reference images follow in order…" (edit) |
| with boxes | `workflows/prompts/*_bbox.txt` | `ORIGINAL PROMPT: …` + `LOCKED BOUNDING-BOX ANNOTATIONS: [rows]` |

**Boxes** are `[y_min, x_min, y_max, x_max]` on a 0–1000 grid. `boxes.py` turns them into rows
`{"id": "obj_1", "bbox": [...], "desc": "..."}`, the same format ComfyUI's `Flux3LayoutPrompt`
produces.

## Images and ids

Every image flux-mcp knows about, whether generated, edited, upscaled or uploaded, lives in one
place and is addressed by a random 32-hex-character id.

```mermaid
flowchart LR
    gen["tool results"] --> store
    upl["POST /upload/{token}"] --> store
    store[("ImageStore<br/>/data/images/{id}.png")]
    store --> url["GET /images/{id}.png<br/>full resolution"]
    store --> prev["JPEG preview ≤ 1024 px<br/>inline in the tool result"]
    store --> input["tool inputs<br/>images=[id, ...]"]
    ext["http(s) URL"] --> input
```

- Ids are `uuid4().hex`, so URLs can't be guessed. They are the only protection on
  `/images/…` (see below).
- Each PNG records how it was made: a `flux-mcp` iTXt chunk holds JSON with the tool, prompt,
  seed, model, steps, inputs, boxes and the upsampled caption. The caption comes from a
  `PreviewAny` node (22) after the upsampler, whose text ComfyUI reports in `/history`.
  `get_image` reads the chunk back; without an id it returns the newest image.
- Videos are stored as `{id}.mp4`, with `{id}.jpg` (the poster frame shown as the preview) and
  `{id}.json` (the metadata, since MP4 has no PNG-style text chunk). They are served at
  `/videos/{id}.mp4` with Range support, so browsers can seek. `get_image` ignores them.
- Images are stored as PNG, so transparency from `remove_background` survives. Previews put
  transparent areas on white.
- Tool inputs accept an id, this server's own image URL, or any http(s) URL (downloaded,
  size-capped, checked to be an image).
- Images pasted into a chat can't reach a tool, because the model can't forward the bytes.
  That's why upload links exist (see below).

## Model memory

ComfyUI keeps models loaded after a job, about 20 GB with everything resident. On spark-01 that
memory is shared with vLLM, so flux-mcp gives it back when nobody is generating:

```mermaid
stateDiagram-v2
    [*] --> Unloaded
    Unloaded --> Running: job starts (models load)
    Running --> Loaded: last running job ends<br/>start idle timer
    Loaded --> Running: new job<br/>cancel timer
    Loaded --> Unloaded: FLUX_IDLE_UNLOAD_S passes<br/>or unload_models tool
```

Unloading is a `POST /free` with `unload_models` and `free_memory`; ComfyUI applies it once its
queue is idle. The timer only starts when no job is running, and each new job cancels it.
`server_status` reports the state and when the next unload will fire.

## Authentication

```mermaid
flowchart TD
    req(["HTTP request"]) --> path{"path"}
    path -- "/mcp" --> fv["FastMCP auth<br/>BearerTokenVerifier"]
    fv --> ok{"token matches<br/>FLUX_MCP_TOKEN?"}
    ok -- no --> deny["401"]
    ok -- yes --> allow["handled"]
    path -- "GET/POST /upload/{token}" --> link{"link token known,<br/>open and not used up?"}
    link -- no --> gone["404"]
    link -- yes --> store["form page / store images"]
    path -- "GET /images/{id}.png" --> open["no token<br/>ids are unguessable"]
```

- One shared token, `FLUX_MCP_TOKEN`, compared in constant time (`auth.py`). It is only ever
  needed by MCP clients. FastMCP's auth covers `/mcp` only, so the custom routes must not accept
  anything the token would.
- HTTP refuses to start without a token unless `--no-auth` is passed. stdio needs no token.
- ComfyUI itself has no authentication. Keep port 8188 on a trusted network.

### Upload links

```mermaid
sequenceDiagram
    participant M as Model (MCP client)
    participant S as flux-mcp
    participant U as User's browser or agent shell

    M->>S: create_upload_link(max_files) over /mcp + bearer token
    S-->>M: /upload/{token}, upload_id
    M->>U: link (or runs curl itself)
    U->>S: POST /upload/{token} (multipart "file" fields, no Authorization)
    S-->>U: {files: [{filename, size}], remaining}
    M->>S: check_upload(upload_id, wait_s)
    S-->>M: image ids, then used in edit_image etc.
```

- The link is the credential, and it can only add images. It is not tied to the MCP session,
  because on newer MCP protocol versions FastMCP's session id changes with every request.
- The token is `secrets.token_urlsafe(32)`, kept only as a sha256 hash, in memory. A restart
  closes every link.
- A link closes after `FLUX_UPLOAD_LINK_TTL_S` or once it has taken its `max_files` images.
  Unknown, expired and used-up tokens all get the same 404. The grant stays readable by
  `upload_id` for 24 h, so `check_upload` still works after the link closes.
- The upload response holds only file names and sizes. Image ids go to the MCP caller alone, so
  a link that leaks into a transcript can't be used to read anything.
- The form page has no token field, posts to its own path, and sends no referrer.
- Files are size-checked (Content-Length, then per file), decoded with Pillow, and stored only
  when every file in the POST is valid. File names are reduced to a safe base name.

## Startup

mcp-service-kit's `create_main_with_modes()` drives startup. flux-mcp plugs in at three points:

```mermaid
sequenceDiagram
    participant K as mcp-service-kit main()
    participant Srv as FluxMCPServer
    participant Svc as FluxMCPService

    K->>K: parse CLI, load .env, read MCP_* and FLUX_* config
    K->>Srv: validate_configuration()
    Note right of Srv: HTTP + auth on + no token → exit
    K->>Svc: initialize()
    Note right of Svc: load workflows (fails fast on a bad nodes.yaml),<br/>create the image store and HTTP clients
    K->>Srv: create_mcp_app()
    Srv->>Svc: register_mcp_tools(mcp)
    Note right of Svc: import features/*/tool.py,<br/>add /images and (HTTP) /upload/{token} routes
    K->>K: serve stdio or HTTP
```

## Extending it

| To… | Do this |
|---|---|
| Use a different model file (int8, bf16, …) | Change the loader node in the workflow JSON, or override `unet_name` in a `nodes.yaml` entry's `defaults` |
| Add a quality preset | A new `nodes.yaml` entry that merges an existing one (`<<: *t2i`) with other `defaults` |
| Add a workflow | Build it in the ComfyUI web UI → *Export (API)* → save in `workflows/` → map its inputs in `nodes.yaml` |
| Add a tool | New folder `features/<name>/` with a `tool.py` that defines `register_tool(mcp, flux)`; put the logic in `FluxService` |

`load_workflows()` checks every node id and input name in `nodes.yaml` against the graph at
startup, so a mapping typo stops the server instead of failing on the first request.

## Testing

Tests run without a GPU or a real ComfyUI. `tests/conftest.py` provides **FakeComfy**, which
answers ComfyUI's endpoints through `httpx.MockTransport`. It queues a job, reports it as
queued, then running, then done, and returns images of the size the graph asked for.

| Test file | Covers |
|---|---|
| `test_workflows.py` | Parameter mapping, reference cloning, upsampler on/off, quality presets |
| `test_boxes.py` | Box validation, layout rows, box-aware upsampler templates |
| `test_comfy_client.py` | Submit / poll / fetch, execution errors, timeouts and cancel |
| `test_flux_service.py` | Limits, sizes, input loading (ids, URLs, oversized, non-images), each tool's logic |
| `test_uploads.py` | Upload-link registry with a fake clock: hashing, limits, expiry, retention; file name cleaning |
| `test_video_jobs.py` | Job registry: waiting without cancelling, failures, retention |
| `test_server.py` | Real MCP calls through an in-memory `fastmcp.Client`, `/images`, `/videos`, the video job flow, the upload-link flow and limits over HTTP (ASGI), auth |

The real workflows are only proven against a running ComfyUI. After changing a graph, run one
call of each affected tool against the stack (the README has the steps).
