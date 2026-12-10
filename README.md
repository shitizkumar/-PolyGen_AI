# PolyGen AI

PolyGen turns an uploaded Wavefront OBJ into a textured, self-contained GLB that you can preview and download in the browser. The offline demo assigns a deterministic solid-color texture. Optional providers add Stable Diffusion texturing and local Shap-E prompt-to-OBJ generation.

## Architecture

```text
React + Three.js -> FastAPI -> durable SQLite queue -> generation workers
                              |-> OBJ validation and UV atlas
                              |-> demo or Stable Diffusion texture
                              |-> verified GLB -> artifact storage
                              |-> optional local Shap-E -> OBJ artifact
```

The browser submits texture jobs and polls their status. The synchronous texture endpoint remains available for scripts. The API validates requests and commits each accepted job to SQLite before returning a job ID. Workers claim jobs transactionally, renew a lease while processing, and store the final outcome. The API can read that outcome from any process using the same local database. Mesh processing preserves authored UVs and fills missing corners with padded triangle charts. The exporter validates geometry, UVs, and embedded image data before publishing the GLB.

| Directory | Responsibility |
|---|---|
| `backend/` | API, upload admission, request telemetry, SQLite job storage, and worker lifecycle |
| `polygen_core.py` | Shared paths and prompt validation for the API and both generation engines |
| `generation_engine/` | Shap-E loading, inference, OBJ validation, and export |
| `mesh_processing/` and `texture_engine/` | OBJ and UV preparation, texture providers, and PNG validation |
| `export_engine/` | Textured OBJ and GLB export |
| `frontend/` | Browser workflow and 3D viewer |

## Local development

Use Python 3.11 and Node.js 24. Run these commands from the repository root in PowerShell. With an existing environment and installed packages, skip the setup commands.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-production.txt pytest==9.2.0 httpx2==2.16.2
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

In a second terminal, run the frontend.

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run dev
```

Open the URL printed by Vite, usually `http://localhost:5173`. The frontend proxies `/api` to `127.0.0.1:8000`. Direct API documentation is at `http://127.0.0.1:8000/docs`. On Linux or macOS, substitute `python3.11`, `.venv/bin/python`, and `npm`.

### Offline demo

Save the following as `triangle.obj`, upload it in the viewer, enter a prompt such as `blue ceramic`, and select **Generate Textured GLB** with the offline provider selected. The finished GLB appears in the preview and export list.

```obj
v 0 0 0
v 1 0 0
v 0 1 0
f 1 2 3
```

## API usage

The following paths are relative to FastAPI. Prefix each path with `/api` when using the frontend proxy.

| Method and path | Result |
|---|---|
| `GET /health` | Liveness |
| `GET /ready` | Verifies the GLB artifact directory is writable |
| `GET /generation/texture/providers` | Available texture modes |
| `POST /generation/texture/jobs` | Accepts a texture job and returns `202`, a job ID, and a status URL |
| `GET /generation/jobs/{id}` | `queued`, `running`, `succeeded` with a result, or `failed` with an error |
| `POST /generation/texture` | Waits for completion and returns `201` with the same result |
| `GET /artifacts/glb` | Lists exported GLBs |
| `GET /artifacts/glb/{filename}` | Previews a GLB. Use `?download=true` for attachment delivery |
| `GET /generation/status` | Reports local Shap-E configuration and dependency availability |
| `POST /generate` | Runs optional Shap-E and waits for an OBJ download path |
| `POST /generation/text/jobs` | Queues an optional Shap-E job and returns its status URL |
| `GET /metrics` | Prometheus-format per-process HTTP and job metrics |

Submit a job from PowerShell and poll the returned URL.

```powershell
$api = 'http://127.0.0.1:8000'
$body = @{ prompt = 'blue ceramic'; provider = 'demo'; obj_source = Get-Content -Raw triangle.obj } | ConvertTo-Json
$job = Invoke-RestMethod "$api/generation/texture/jobs" -Method Post -ContentType 'application/json' -Body $body
Invoke-RestMethod "$api$($job.status_url)"
```

Poll at a modest interval until the job reaches a terminal state. Use the returned `preview_url` or `download_url` on success. A full queue or exceeded request rate returns `429` with `Retry-After`. An incomplete upload returns `408` at the upload deadline.

### Optional AI providers

- **Stable Diffusion texture generation.** Configure `SD_BASE_URL` with the HTTPS base URL of an Automatic1111-compatible API, plus `SD_USERNAME`, `SD_PASSWORD`, and `SD_MODEL`. Optional overrides are `SD_SEED`, `SD_WIDTH`, `SD_HEIGHT`, and `SD_TIMEOUT`. This sends the prompt to the configured service. Depth conditioning is currently unavailable.
- **Shap-E text-to-3D.** Follow the [upstream Shap-E installation instructions](https://github.com/openai/shap-e), with a PyTorch build suited to your CPU or CUDA environment. Set `POLYGEN_TEXT_TO_3D=true` in the server environment, then send `{"prompt":"a ceramic vase"}` to `POST /generate`. The first enabled request initializes the model and may download weights. Successful requests return a `model_path` URL. The default API responds with `503` when optional inference is unavailable. The offline container image excludes model dependencies.

## Deployment

The supplied Compose stack builds a non-root Python API container and a Caddy container serving the Vite production assets. Only Caddy publishes ports. The API runs with a read-only root filesystem and writable temporary storage. Exports and the job database live in a named volume on the API's private network. The default Compose deployment is offline and the API has no external network route.

Create a Caddy bcrypt password hash using `caddy hash-password --plaintext <password>`. In an untracked `.env` file, set `POLYGEN_BASIC_USERNAME` and `POLYGEN_BASIC_PASSWORD_HASH`. Wrap the hash in single quotes so Compose preserves dollar signs. Then start and inspect the stack.

```text
docker compose config --quiet
docker compose up --build --wait
docker compose ps
curl.exe --user YOUR_USERNAME http://127.0.0.1:8080/api/ready
```

The default URL is `http://127.0.0.1:8080`, with Basic authentication for the UI and API. Use this HTTP configuration for loopback only. For public ingress, point `POLYGEN_SITE_ADDRESS` to your DNS name and map `POLYGEN_ACME_HTTP_BIND` and `POLYGEN_HTTPS_BIND` to host ports 80 and 443. Keep the API private and use TLS for credentials. For a separately hosted API, set `POLYGEN_PRODUCTION=true` and `POLYGEN_API_TOKEN` to a secret of at least 32 characters, then send `Authorization: Bearer <token>`. Enable `POLYGEN_AUTH_AT_PROXY` only when all API traffic must pass through an authenticated private proxy. For the provided Compose stack, programmatic clients use Caddy's Basic credentials.

| Environment variable | Default |
|---|---|
| `POLYGEN_ARTIFACT_DIR` | Repository `artifacts/` locally, `/data/artifacts` in Docker |
| `POLYGEN_UPLOAD_TIMEOUT` and `POLYGEN_UPLOAD_SLOTS` | 10 seconds and 4 simultaneous uploads |
| `POLYGEN_JOB_WORKERS` | 1 worker thread per API process |
| `POLYGEN_JOB_CAPACITY` | 5 total queued and in-flight jobs with the default settings. Compose sets 5 explicitly. For local runs without this setting, capacity is the configured worker count plus `POLYGEN_PENDING_JOBS` (default 4). |
| `POLYGEN_JOB_DATABASE` | `jobs.sqlite3` under `POLYGEN_ARTIFACT_DIR` |
| `POLYGEN_JOB_LEASE_SECONDS` and `POLYGEN_JOB_MAX_ATTEMPTS` | 60 seconds per renewable lease and up to 3 claims |
| `POLYGEN_REQUESTS_PER_MINUTE` | 120 generation POSTs per source per minute |
| `POLYGEN_MAX_TRIANGLES` and `POLYGEN_MAX_VERTICES` | 100,000 triangulated faces and 300,000 source vertices |
| `POLYGEN_TEXT_TO_3D` | `false` |
| `POLYGEN_MEMORY_LIMIT` | 1 GiB API container limit in Compose |

Texture JSON has a 16 MiB limit and the encoded OBJ has a 10 MiB limit. Upload slots and request rate limits apply per API process. Queue capacity applies across processes sharing the database. Increase worker count only after measuring CPU and memory. The supplied proxy overwrites the client-IP header used for rate limiting. If you add another proxy in front of Caddy, configure ingress rate limits for the actual client. File responses use safe generated names and private, no-store caching. The trusted workspace shares artifacts among authenticated users.

The API logs JSON request events at INFO with request ID, route template, status, and duration. Responses return the ID in `X-Request-ID`. Scrape `/metrics` through the authenticated ingress. Request timing covers response creation. Job processing counters are per process and exclude time spent queued. Queued and running gauges describe the shared database. Scrape a single replica for those gauges or aggregate with a maximum to avoid double-counting.

## Verification and benchmark

From the root, run the backend suite. From `frontend/`, run lint, build, and the browser smoke test with a Chromium-family browser already installed.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
Set-Location frontend
npm.cmd run lint
npm.cmd run build
$env:POLYGEN_BROWSER = 'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
npm.cmd run test:browser
```

The browser test builds the frontend in a temporary directory and uses a real local API. It uploads an OBJ, checks the GLB preview request and canvas, and downloads the GLB. GitHub Actions runs these checks, scans Python and npm dependencies, and exercises the Compose ingress.

Reproduce the Windows or Linux loopback benchmark from the root. Each run starts fresh Uvicorn processes and uses temporary storage. The sustained scenarios use higher per-source rate limits to isolate queue saturation.

```powershell
.\.venv\Scripts\python.exe -m scripts.benchmark_load --seconds 20 --clients 8
```

| Verified offline scenario | Result |
|---|---|
| 10,000 triangles, five sequential requests | **799 ms median**, compared with **9.51 s** before the mesh optimization and **459 ms** in the earlier in-process-queue benchmark. The durable release remained roughly **12x faster** than the original baseline. |
| One API process, eight concurrent clients, 1,000 triangles per request | **74 completed**, **329 capacity responses (429)**, **3.42 completions/s** over **21.61 s**. Successful p95 **1.73 s** and health p95 **46 ms**. Peak server working set **94.8 MiB**. |
| Two API processes, same SQLite database, same workload | **121 completed**, **250 capacity responses (429)**, **5.84 completions/s** over **20.70 s**. Successful p95 **1.38 s** and health p95 **42 ms**. Peak working sets **92.6 and 93.7 MiB**. Status and download worked from a different process than the one that received the job. |
| Maximum accepted input, one worker | **100,000 triangles**, **300,000 vertices**, **10 MiB OBJ**, and **16 MiB JSON**. Export completed in **8.11 s**. Peak server working set rose from **65.6 MiB** at readiness to **210.1 MiB** after generation. One byte over either byte limit returned **413**. |

The measured two-process throughput was about **71% higher** with the same global queue capacity of five. These measurements use the deterministic demo and synthetic meshes on one Windows host. They do not establish maximum memory with several simultaneous limit-sized jobs or performance with live model inference.

The application entry is about **228 kB** minified, and the largest emitted JavaScript chunk is about **383 kB**. Onscreen sample rendering still loads the Three.js viewer. Pages with an offscreen preview can defer the viewer, and the OBJ and GLB loaders are each fetched only when needed. The browser smoke test checks that behavior and enforces entry and per-chunk limits.

### QEM mesh decimation

Call `mesh_processing.decimate_mesh(mesh, target_triangles=10_000)` with a
geometry-only `trimesh.Trimesh` before UV unwrapping and material assignment.
The engine accepts up to 500,000 triangles and 1,500,000 vertices. It returns
the simplified mesh and metrics for input and output triangle counts,
reduction, processing time, and sampled surface deviation.

Open boundaries are protected. Some meshes cannot meet the requested triangle
budget without exceeding the geometry checks. The default deviation budget is
1% of the input bounding-box diagonal, configurable through
`max_deviation_fraction`. The error estimate uses 128 area-weighted samples
from each surface and can miss small features. A reduction with authored UVs,
materials, colors, or custom vertex or face attributes is rejected. A mesh
already within budget is returned as-is.

Run the 500,000-to-10,000 triangle torus benchmark from the repository root:

```powershell
python -m scripts.benchmark_decimation --sections 500 --target 10000
```

The benchmark reports peak resident memory for the whole process, including
imports, fixture creation, and native allocations, through the end of
decimation. Processing latency covers the decimator and its validation.
The area, bounding-box, and topology diagnostics run afterward.

For a recognizable scan, use `--mesh path/to/bun_zipper.ply --target 10000`.
The Bunny run used the original zippered reconstruction from the Stanford
University Computer Graphics Laboratory. [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/)

**Week 3 Day 2 results.** Windows x64, AMD Ryzen 5 PRO 3500U, Python 3.11.9,
NumPy 2.4.6, trimesh 5.2.2 and fast-simplification 0.2.0.

| Measurement | Torus | Stanford Bunny |
|---|---:|---:|
| Triangles | 500,000 → 10,000 | 69,451 → 9,999 |
| Actual reduction | 98.000% | 85.603% |
| Decimation latency | 3.90 s median | 1.13 s |
| Peak process RSS | 445.62 MiB median | 101.63 MiB |
| Input → output RMS / max deviation | 0.001786 / 0.005858 | 0.00007074 / 0.00018392 |
| Output → input RMS / max deviation | 0.001595 / 0.005237 | 0.00009838 / 0.00043756 |
| Bidirectional maximum as % of input box diagonal | 0.08203% | 0.17485% |
| Surface area, input → output | 39.47751 → 39.76799 (+0.73581%) | 0.0571288 → 0.0573075 (+0.31285%) |
| Largest corresponding bounding-box corner shift | 0.005014 (0.07021% of diagonal) | 0.00008864 (0.03542% of diagonal) |
| Referenced vertex components, input → output | 1 → 1 | 1 → 1 |
| Euler characteristic, input → output | 0 → 0 | −3 → −3 |
| Boundary edges, input → output | 0 → 0 | 223 → 223 |
| Nonmanifold edges, input → output | 0 → 0 | 0 → 0 |
| Watertight, input → output | Yes → Yes | No → No |
| Winding consistent, input → output | Yes → Yes | Yes → Yes |

Distances use each mesh's coordinate units and areas use squared units. The
bounding-box corner shift compares corresponding axis-aligned corners. The
benchmark also emits signed min/max shifts per axis. The Bunny's original
open boundaries remained open. These checks cover sampled geometry and edge
topology. Small unsampled features and self-intersections can escape them.
In a separate Bunny run with 4,096 samples per direction, the maximum rose
to 0.00066078 in mesh units (0.26405% of the box diagonal). All 223 boundary
edges matched their input coordinates when rounded to 12 decimal places.

Across three fresh processes per version, torus latency fell from a 10.35 s
baseline median (9.65–12.31 s) to 3.90 s (3.71–4.06 s), about **2.66× faster**.
Median peak RSS rose from 438.59 MiB to 445.62 MiB. The optimized distance
search groups triangles into spatial blocks and rejects blocks that cannot
contain the closest surface point. The torus output count and sampled
deviation matched the baseline. The Bunny timing and memory are one run.

Verification passed on this host with 15 decimation tests, all 127 Python
regression tests, frontend lint and build, and the Edge upload, preview, and
download smoke test.

### PBR material generation

Set `"pbr": true` on either texture endpoint alongside the existing `prompt`,
`obj_source`, and optional `provider`. The default `demo` provider generates
all maps offline at 512 × 512. The `stable-diffusion` provider makes one
configured txt2img call for base color and generates the data maps
procedurally at the returned size. Provider errors fail the job. The
`pbr` switch defaults to false for existing clients.

For offline Python callers:

```python
from pathlib import Path

from export_engine import export_textured_glb
from texture_engine import MaterialEngine

maps = MaterialEngine().generate("polished copper", width=1024, height=512)
asset = export_textured_glb(Path("mesh.obj"), maps)
```

`MaterialMaps` carries five PNG byte strings and per-map source labels.
Base color uses sRGB. Roughness, metalness, and tangent-space normals use
linear samples. The GLB embeds base color, normal, and the packed map with
roughness in green and metalness in blue. The material's
`extras.polygenMapSources` records provenance. [glTF 2.0 material specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#materials)

Offline generation uses prompt keywords for palette, roughness, metalness,
and relief, and seeds tileable detail from the normalized prompt. Each
dimension is capped at 2048. The generator processes 64 rows at a time and
the existing PNG limits apply to provider responses. Stable Diffusion
latency depends on the configured transport and service. Its base color
may contain lighting or seams and the procedural data channels are
independent of the AI image.

Run QEM before UV preparation and material assignment. Export uses the
existing UVs and expects the viewer to derive a tangent basis from those
UVs. Degenerate or overlapping UVs can affect normal-map rendering.

Run the offline benchmark in fresh processes from the repository root.
It uses a two-triangle OBJ and reports generation latency, combined
validation and GLB export latency, per-map PNG sizes, GLB size, and peak
whole-process resident memory, including imports and native allocations.

```powershell
python -m scripts.benchmark_material --size 512
python -m scripts.benchmark_material --size 2048
```

Windows verification used three fresh processes per size. The timing and
memory figures are medians.

| Texture dimensions | Map generation | Validation + GLB export | Peak process RSS | Five PNGs | GLB |
|---|---:|---:|---:|---:|---:|
| 512 × 512 | 136 ms | 85 ms | 42.6 MiB | 359,456 B | 304,636 B |
| 2048 × 2048 | 2.06 s | 404 ms | 71.6 MiB | 3,739,495 B | 3,194,064 B |

The isolated Python environment passed all 127 baseline tests and 11 new
PBR regressions. Stable Diffusion was tested with a simulated transport.

## Restart recovery and scaling limits

- For multiple processes on one host, point every process to the **same local disk database and artifact directory** and keep queue capacity, geometry limits, and provider settings consistent. Set `POLYGEN_JOB_CAPACITY` explicitly before increasing worker count. SQLite WAL is for same-host storage. Use a shared service such as a database-backed broker or managed queue, shared artifact storage, and coordinated rate limiting for a multi-host installation.
- Workers resume queued work at startup and reclaim interrupted jobs after their lease expires. They reject a stale worker's final result. A retry reuses an already-published GLB when available. Processing is at least once, so a worker failure before publication can repeat a provider call. Text-to-3D retries may leave additional OBJ files.
- The queue clears input fields after completion and keeps up to 128 terminal outcomes. Treat SQLite, its WAL sidecars, and backups as private because they may contain prompts and uploads. Back up a live queue with SQLite's online backup API or stop all writers before copying its files.
- Keep artifact backups and apply a retention policy and volume quota. The application does not automatically expire exported files. Use the asynchronous API behind proxies for long-running inference.
- The UV atlas provides a fallback for geometry without UVs and can show seams. The demo texture is deterministic, and Stable Diffusion texturing does not bake a mesh-aware texture.
- The Docker and hosted CI configurations have a configured deployment smoke test. Local checks covered the application and static configuration. Validate actual container startup, persistent volume permissions, TLS, and hosted CI on the target environment.

Originally developed with Infotact Solutions.

## Week 3 and extended workflows

The workspace offers four input modes.

| Mode | Geometry, materials and delivery |
| --- | --- |
| Text-to-3D | Optional local Shap-E reconstruction from text, followed by UV generation and a downloadable GLB with labeled procedural PBR maps. Existing OBJ routes remain available. |
| Image-to-3D | JPG, PNG and WebP thumbnails and local TripoSR for a single image. Two to four images require a configured multi-view adapter. Successful reconstructions keep the provider's mesh, UV atlas and baked base-color texture. |
| OBJ Upload | Interactive OBJ preview and optional QEM triangle budget before UV generation and GLB export. The geometry-only reducer rejects reductions that would discard authored UVs. Choose a labeled offline demo texture or a configured Stable Diffusion provider. |
| Asset Library | Fifteen original low-poly models across furniture, vehicles, buildings, nature, and game props. Browse generated thumbnails, filter and search, inspect a model, adjust its materials, and download a customized GLB locally. The library works with a locally served production frontend and the API disconnected. |

The viewer uses the glTF base color, roughness, metalness, and normal channels when present. For packed metallic-roughness textures, the inspector previews green for roughness and blue for metalness. Roughness, metalness and normal strength update the preview, and Reset Materials restores the loaded values. Library GLB downloads include edited factors and base colors. Server-produced GLB downloads contain the published materials.

### Local image providers

The base application installs no model dependencies, downloads no image-model weights, and uses no paid service. TripoSR must be provisioned in a separate Python environment using its upstream setup. Use a trusted local checkout and trusted model files. The server invokes the CLI's baked OBJ output and packages the baked PNG as the GLB base-color texture. Consult [TripoSR setup and license](https://github.com/VAST-AI-Research/TripoSR) and the [upstream model card](https://huggingface.co/stabilityai/TripoSR).

| Variable | Expected value |
| --- | --- |
| `POLYGEN_TRIPOSR_PYTHON` | Absolute path to the Python executable in the separate TripoSR environment |
| `POLYGEN_TRIPOSR_ROOT` | Absolute path to the TripoSR checkout containing `run.py` |
| `POLYGEN_TRIPOSR_WEIGHTS` | Absolute directory with `config.yaml` and `model.ckpt` |
| `POLYGEN_TRIPOSR_BACKGROUND_MODEL` | Absolute path to the upstream `u2net.onnx` downloaded for rembg |
| `POLYGEN_MULTIVIEW_ADAPTER` | Optional absolute path to a trusted Python adapter |
| `POLYGEN_IMAGE_TIMEOUT` | Provider subprocess timeout in seconds. Defaults to 300. |

Cache the `facebook/dino-vitb16` tokenizer's `config.json` in the Hugging Face cache visible to the server user. The upstream tokenizer fetches this configuration even when the main TripoSR checkpoint is local. The runner sets Hugging Face offline flags. The current CLI settings use a 128-cell marching-cubes resolution and a 1024-pixel texture atlas. [Upstream tokenizer implementation](https://github.com/VAST-AI-Research/TripoSR/blob/main/tsr/models/tokenizers/image.py)

A multi-view adapter runs as `python adapter.py OUTPUT_DIR VIEW_0 VIEW_1 [VIEW_2 VIEW_3]`, using the API's Python interpreter. It may delegate to a separately provisioned tool. It must decode and bound the images before inference, fuse the ordered views into one reconstruction, and write `mesh.obj` with complete normalized UVs and a baked RGB/RGBA `texture.png` in the output directory. Exit code 3 reports an invalid input image. Configure process resource limits and network policy at deployment if using an adapter. The repo supplies the adapter interface and tests its handoff with a fixture. A multi-view model is provisioned separately.

- `GET /generation/image/status` reports configured single-view and multi-view capabilities.
- `POST /generation/image/jobs` accepts JSON `{"views":["BASE64_IMAGE", "..."]}` and returns a durable job ID and status URL. Omit data-URL prefixes.
- `POST /generation/text/glb/jobs` accepts the existing text prompt schema and publishes a GLB. `/generate` and `/generation/text/jobs` still return OBJ results.
- `target_triangles` is optional on the existing texture request. QEM verifies sampled shape deviation and topology before packaging a reduced mesh.

Image requests share existing authentication, rate limits, upload deadlines and SQLite queue capacity. Limits are four views, 4 MiB per view and 9 MiB decoded total. The TripoSR runner caps decoded images at 16 megapixels, rejects animations, and resizes longer edges to at most 2048 pixels. Provider outputs must pass OBJ, UV and PNG validation and span three dimensions. Inference is serialized per API process. A deployment with replicas sharing a GPU needs an external process or device concurrency limit. Single-view inference estimates hidden surfaces. Texture and depth fidelity depend on the model, framing, and occlusion. Baked image UVs are preserved during export, and the image pipeline applies no procedural replacement materials or texture-destructive QEM reduction.

### Reconstruction scoring

Render the exported mesh against the same camera, crop, resolution and background as each reference photo. Store aligned float grayscale/RGB arrays in `[0, 1]` as NumPy files. Supply binary masks for foreground IoU and, optionally, a pair of image embeddings from the same locally available CLIP model. The command computes local-window SSIM, silhouette IoU and CLIP cosine similarity. It reports unavailable optional metrics as null. Score each reference view separately and record the camera alignment protocol with results.

```powershell
python -m scripts.evaluate_reconstruction reference.npy render.npy --masks reference_mask.npy render_mask.npy --clip-embeddings clip_pair.npy
```

Metric arithmetic was verified on identical and changed fixtures. Real inference quality, latency, and model memory require a provisioned provider and a reference dataset. A successful fixture-based adapter test measures the file and queue contract.

### Week 3 benchmark results

Windows, Python 3.11.9, local loopback. Verification used a separate environment populated from existing installed packages. The UI and backend dependencies were reused from the workspace.

| Scenario | Measured result |
| --- | --- |
| 10,000-triangle sequential OBJ requests, five runs | 919 ms median, 1,080 ms p95 |
| Eight clients, one replica, five-second submission window | 16 completed, 74 capacity responses, 2.36 completions/s, 2,577 ms accepted p95, 94.1 MiB peak process RSS |
| Eight clients, two same-host replicas sharing SQLite and artifacts | 20 completed, 46 capacity responses, 2.88 completions/s, 2,776 ms accepted p95, 90.3/89.9 MiB peak RSS. Cross-replica polling and download passed. |
| 100,000-triangle / 10 MiB OBJ boundary | 11.54 s and 214.1 MiB peak generation RSS. Oversized requests returned HTTP 413. |
| QEM torus, 80,000 to 10,000 triangles | 87.5% reduction in 1.59 s, 109.3 MiB peak RSS. Maximum sampled deviation 0.143% of the bounds diagonal, maximum bounds-corner shift 0.030% of the diagonal, surface area +1.31%. Watertightness, winding, and Euler characteristic were preserved. |
| Offline 512 x 512 PBR material | 191 ms material generation, 171 ms validation and export, 42.8 MiB peak RSS, 304,636-byte GLB. |

Run the checks from an isolated Python environment and reuse the installed frontend packages.

```powershell
python -B -m pytest -q -p no:cacheprovider
python -m scripts.benchmark_load --seconds 5 --clients 8
python -m scripts.benchmark_decimation --sections 200 --target 10000
python -m scripts.benchmark_material --size 512
cd frontend
npm test
npm run lint
npm run build
# Set POLYGEN_BROWSER to a Chromium executable and POLYGEN_PYTHON to the isolated Python executable.
npm run test:browser
```

All 147 backend tests passed, including the original 138. The frontend unit test, lint, production build and Chrome smoke suite passed. The browser covered OBJ upload, four PBR texture previews, framebuffer changes for all three sliders, reset to the original framebuffer, repeated GLB switches, and downloads. It also covered JPG, PNG and WebP previews, unavailable single-view and multi-view inference, all 15 library thumbnails, filtering and search, a material edit stored in a library GLB with the API blocked, and a 390 px layout with no horizontal overflow. The entry bundle was 233.5 kB before gzip and 73.6 kB gzipped.

On the final headless software-rendering run, submitting the PBR job through preview readiness took 7.80 s, with 1.47 s from starting the GLB fetch through preview readiness. Auto-rotation frame times were 133.0 ms median and 149.8 ms p95. Three switch cycles deleted 24 WebGL textures, with post-GC JavaScript heap moving from 5.88 MB to 6.79 MB. These single-run figures describe the software renderer and JavaScript heap. GPU memory and long-session stability remain unmeasured.

### 20-point technical audit

The checkout and visible Git history contained no prior numbered rubric. This audit uses one point per verified item, half a point for implementation with incomplete verification, and zero for an unverified outcome.

| # | Check | Points | Evidence or limitation |
| ---: | --- | ---: | --- |
| 1 | Four input modes | 1 | Production Chrome navigation and workflow smoke checks |
| 2 | JPG, PNG and WebP inputs and previews | 1 | Format admission fixtures and browser previews of all three file types |
| 3 | Single-view image reconstruction | 0.5 | Local TripoSR integration and explicit unavailable response. Real inference pending provider setup. |
| 4 | Multi-view image reconstruction | 0.5 | Ordered input and baked mesh round trip verified with a test adapter. Real fusion pending a compatible provider. |
| 5 | Image shape, appearance and detail fidelity | 0 | No model-generated evaluation samples |
| 6 | SSIM, CLIP and silhouette IoU | 0.5 | Metric calculations verified. Aligned model renders, segmentation masks and actual CLIP embeddings pending. |
| 7 | Recognizable original library catalog | 1 | Fifteen assets, five categories, geometry checks and browser thumbnails |
| 8 | Offline library workflow | 1 | Search, category filter, interactive preview and material-edited export with API requests blocked |
| 9 | Four PBR channels | 1 | Embedded texture validation and four browser previews |
| 10 | Material controls and reset | 1 | Three distinct framebuffer updates and exact reset |
| 11 | Self-contained GLB | 1 | Export round trip, downloaded PBR GLB inspection and customized library GLB |
| 12 | Bounded QEM optimization | 1 | Target reduction and measured geometry and topology |
| 13 | UV preservation and generation | 1 | Exported UV round trips and authored UV protection |
| 14 | Durable jobs | 1 | SQLite recovery tests and shared-replica status and download |
| 15 | Authentication, upload and artifact controls | 1 | Existing production API tests and shared checks on new routes |
| 16 | Resource bounds | 0.5 | Input, output and time limits. Model peak memory and cross-process GPU limits remain unverified. |
| 17 | Backward compatibility | 1 | Original 138 backend tests retained |
| 18 | Frontend verification | 1 | Unit test, lint, production build and real Chrome smoke |
| 19 | Latency, memory and concurrency benchmarks | 0.5 | Offline pipeline and same-host replicas measured. AI inference latency and memory pending. |
| 20 | Reproducibility and documentation | 1 | Isolated checks, provider configuration, commands and explicit limitations |

**Verified audit score: 16.5 / 20.**

## Remote reconstruction and laptop-safe verification

Image-to-3D supports an optional authenticated HTTPS TripoSR worker with individual upload consent, one active remote request per API process, durable job status, cancellation, deadlines and validated OBJ/PNG responses. A free interactive Colab workflow can return completed meshes through **Import hosted notebook result**. That import runs locally without contacting a hosted service and labels the GLB as a notebook result. See the [cloud notebook and worker setup](cloud/README.md).

Read-only hardware check on this host found a Ryzen 5 PRO 3500U with four cores and eight logical processors, integrated Radeon Vega 8 graphics with a reported 2 GiB adapter memory, and no CUDA-capable NVIDIA GPU. Windows reported 5.90 GiB usable RAM and about 0.95 GiB available in the observation. Free space was about 39.1 GiB on C: and 137.8 GiB on D:. The interrupted local checkpoint download was stopped and its partial 405,872,640-byte file was removed. Verification of this revision used the existing isolated test environment and ran no local model inference.

### Matched performance reruns

All numbers below are offline demo jobs on the same host, with identical workload settings within each pair. The first pair used eight clients, 20-second submission windows, and included the maximum-input case. It began under the prior local-setup request, with host activity overlapping parts of the run. A follow-up reversed the order, set OpenBLAS and OpenMP to one thread, and used four clients and eight-second windows without the maximum-input case.

| Configuration | HEAD before Week 3 changes | Working tree |
| --- | ---: | ---: |
| Eight-client run, 10,000-triangle sequential median | 881 ms | 1,309 ms |
| Eight clients, one replica | 1.91/s | 1.58/s |
| Eight clients, two replicas | 2.70/s | 3.93/s |
| Eight-client run, maximum-input latency | 10.45 s | 9.40 s |
| Four-client capped run, 10,000-triangle sequential median | 795 ms | 1,013 ms |
| Four clients, one replica | 2.60/s | 3.37/s |
| Four clients, two replicas | 4.89/s | 5.06/s |
| Four clients, two replicas, peak RSS per process | 90.4 / 90.1 MiB | 90.4 / 90.5 MiB |

Sequential HTTP latency was higher in both matched pairs. One-replica throughput changed direction between runs, and two-replica throughput improved in both pairs. A further direct-pipeline test reversed which version ran first and found the slower result moved to the second run, with parser and export times both varying. These runs do not isolate a repeatable code-level throughput regression. The offline path uses no remote requests. The historical five-second and twenty-second throughput figures should be compared within their respective configurations.

### Current audit evidence

The 20-point audit remains **16.5/20**. The remote transport and notebook import now have fixture evidence for consent, cancellation, URL and size validation, worker authentication, and a textured GLB round trip. The notebook source and code-only ZIP were syntax and integrity checked. The three live reconstructions, multi-angle render inspection, real SSIM, CLIP and silhouette IoU, and remote resource measurements remain pending an authorized hosted session. No simulated output contributes reconstruction quality evidence.

## Native 3D Engine Phase 1

**Native Generation** turns a catalog preset into a procedural GLB through the local API and durable queue. It supports independent width, height and depth in metres, original/tapered/flared shapes, an optional RGB base-color override, and wood, stone, ceramic, metal or plastic material profiles. The source preset palette is used when the override is unset. Native inference uses bounded primitive construction, with no API calls or model execution.

The shared catalog has 100 geometrically distinct presets. It retains the original 15 models and adds 85 designs across furniture, architecture, nature, containers and game props. The offline Asset Library shows 15 thumbnails per page and retains searchable categories, interactive previews, material editing and local GLB downloads. Offline library previews use lightweight Three.js geometry, whereas the Native Generation job provides the validated UV/PBR pipeline and optional QEM.

### Native API and engine

- `GET /generation/native/catalog` returns preset IDs, names and categories.
- `POST /generation/native/jobs` accepts `asset_id`, optional `width`, `height`, `depth`, `shape`, `material`, `color` and `target_triangles`. It returns the existing durable-job status URL.
- A native job validates finite, consistently wound, watertight positive-volume components and rejects duplicate or degenerate faces. QEM runs before UV generation when requested, with an error budget per component. Budgets too aggressive to meet the quality checks are rejected. Small dimension shifts are possible after QEM.
- The exporter uses the existing padded triangle UV atlas, assigns a color band to each component, and embeds base color, packed roughness and metalness, and normal PNGs. Round-trip validation checks float32 geometry, UVs and embedded textures before publishing the GLB.
- `GenerationSpec`, `GenerationBudget`, `GeometryProvider` and `GeneratedGeometry` separate requests, resource limits, geometry creation and export preparation. A versioned recipe-and-parameter fingerprint is available for a future cache. Phase 1 leaves persistent caching, hybrid image reconstruction and intelligent provider routing for later phases.

The engine produces low-poly assembled solids. Parts can intersect by design and are not Boolean-unioned into a single 3D-printable manifold. Topology validation applies to the source parts before UV seam splitting. The asset-level color override and material profile apply to the whole model. Preset selection controls features such as shelf counts, while the shape control changes the overall profile.

Regenerate the new shared catalog from its authored families with `python -B -m native_engine.catalog_source`. Benchmark all 100 presets with `python -B -m scripts.benchmark_native`.

### Phase 1 verified results

Single-process sweep on Windows with Python 3.11 and one OpenBLAS thread. Timings exclude HTTP, queue polling, and browser rendering. All 100 presets exported successfully, and component validation checked 678 closed solids.

| Measure | Result |
| --- | ---: |
| Geometry generation and validation | 23.3 ms median, 46.0 ms p95 |
| Generation, UVs, PBR, GLB and round-trip validation | 137.9 ms median, 262.1 ms p95, 312.5 ms maximum |
| Process peak RSS | 78.4 MiB |
| Geometry size | 48 to 2,608 triangles, 158 median |
| GLB size | 116,470 bytes median, 380,908 bytes maximum |
| River Stone QEM example | 320 to 240 triangles, 0.711% maximum sampled deviation relative to its bounds diagonal, watertight source component preserved |

The isolated backend suite passed 162 tests, including the previous 158. Frontend unit tests, lint, production build and the Chrome smoke suite passed. Chrome exercised Native Generation through the rendered GLB and download link, plus the expanded library's pagination and offline export.

## Phase 2 native text composition

**Text-to-3D** defaults to **Native composition (offline)**. The legacy local Shap-E flow remains selectable. Native text submits to `POST /generation/text/native/jobs` with `prompt`, optional unsigned 32-bit `seed` and optional `target_triangles`. The response uses the existing durable queue and GLB download links. Completed jobs include `cache_hit`.

### Supported prompts

Use up to four catalog presets or named components. All 100 preset names are recognized. The matcher also understands aliases such as chair, desk, bookshelf, planter and pickup truck. Reusable standalone geometry includes beam, panel, platform, post, sphere, wheel, lamp, box, cone, cylinder and shelf.

- **A red ceramic pot on a 2 m wide wooden table beside a steel lamp** places the pot on the table and the lamp beside the table.
- **A blue metal sphere beside a white ceramic box rotated 45 degrees** assigns separate surfaces and rotates the box around its vertical axis.
- **A steel panel attached to a wood post** places the panel against the front face of the post's bounds. Attachment is contact placement for an assembled asset.
- **A wooden platform with a yellow lamp** places the lamp on the platform. Top contact requires a supported flat preset and a compatible footprint.

The parser accepts named colors and RGB hex, material names, size words, numeric `scaled 1.5x`, metric width/height/depth, tapered/flared profiles, and rotations in degrees. Each relation connects its adjacent subjects. Alongside placement accepts left/right, front/behind, beside/next to and and. On/atop and with place touching objects. Above/under leave vertical clearance. The seed adjusts the small orthogonal offset for beside layouts. Syntax, unsupported modifiers, unknown subjects and unsafe attachments receive descriptive errors. There is no generic substitute geometry.

### Geometry, appearance and cache

Each subject starts as a catalog assembly or reusable primitive. The engine scales, rotates, positions and checks the result before optional QEM and UV generation. The world-axis bounding boxes of separate subjects detect conflicts. Ground-level conflicts are pushed clear in the direction the prompt requested. Stacks or attachments with incompatible bounds fail with an explanation. These checks are conservative and can reject layouts where exact meshes would fit. They allow face contact and do not check for exact mesh intersections or physical stability inside an authored preset. Above and under can intentionally leave floating objects.

The existing PBR atlas carries a separate base-color and material band for each distinct appearance, with independently generated roughness, metalness and normal values. The GLB uses a shared atlas material; editing its scalar factors in the viewer affects the entire scene. Parts remain assembled shells. QEM preserves minimal components and rejects simplification outside its sampled error and topology limits. Geometry, UV and embedded texture round trips are validated before publication.

The versioned SHA-256 fingerprint covers the resolved plan, seed, budget and recipe contents. An on-disk cache inside the export directory keeps the newest 128 cache entries. The worker publishes GLBs atomically and hard-links per-job downloads on the same filesystem. The entries survive an API restart. Concurrent first requests may both compute an asset while safely sharing the published bytes. Cache pruning releases cache links while previously published job downloads remain available.

Reproduce the prompt benchmark in the existing isolated environment with `python -B -m scripts.benchmark_composition`. The dataset uses hand-authored intent labels and includes both supported and intentionally unsupported examples. Its accuracy describes this vocabulary and fixture set.

### Phase 2 verified results

The single-process Windows run with one OpenBLAS thread matched all 62 hand-labeled prompts, with 45 validated GLBs and 17 expected rejections. It corrected two inter-object bounding-box collisions. All 45 repeated exports reused the same cached file contents. A separate test started a second Python process and verified a cache hit against the first process's on-disk result.

| Measure | Median | p95 |
| --- | ---: | ---: |
| Successful prompt parsing | 0.162 ms | 0.390 ms |
| Cold generation, UV/PBR, validation and GLB publication | 219.5 ms | 433.5 ms |
| Warm cache lookup and job-artifact publication | 6.23 ms | 32.41 ms |

Peak process RSS was 74.7 MiB. Timings exclude HTTP, queue polling and browser rendering. All 174 backend tests passed, including the previous 162. Frontend lint, unit tests and production build passed. The Chrome smoke test exercised unsupported prompts, a rendered text composition, repeat cache reuse, the legacy provider control, and the existing generation and offline library flows.

## Phase 3 offline hybrid reconstruction

Open **Image-to-3D**, then choose **Offline hybrid**. Upload an upright front image and optionally add a back image and a right-side image of the same object. Refinement can use any one or more of the labeled views. Image segmentation expects one complete subject against transparency or a uniform background, with a margin around the silhouette. The browser normalizes JPG, PNG and WebP to a bounded PNG and previews each reference. No external inference runs in this mode.

- **Automatic fit** compares a small native-preset shortlist with silhouette extrusion and symmetric rotational fitting. You can select any catalog preset explicitly. A preset fit is labeled in the result. The full palette, texture and geometry of the unseen object cannot be identified from a silhouette.
- **Extrusion** follows a convex contour. **Rotational fit** follows a symmetric row profile. Object height is normalized. Side references can constrain depth. Single-view depth is estimated by the chosen geometric hypothesis.
- **Refine Existing Mesh** accepts an oriented OBJ or a restricted GLB. An OBJ with existing UVs can include a separate RGB/RGBA PNG base-color atlas. Without an atlas, unseen areas use a baseline color. GLB refinement preserves its geometry, primary UVs, alpha texels, material factors and other embedded textures. The GLB must contain one static, identity, indexed triangle primitive with a PNG base-color atlas and no external resources or extensions. Bake transformations and base-color factors before import.
- Choose a procedural PBR surface profile for a new fit or OBJ. For an imported GLB, refinement changes the base-color texture and preserves its PBR data maps. The system does not infer measured roughness, metalness or normals from the photographs.
- Use **Before projection** and **After projection** for two interactive 3D previews. The reported SSIM, silhouette IoU and colour similarity use the supplied views after foreground cropping and orthographic alignment. Colour similarity is one minus normalized mean absolute RGB error inside the common foreground. SSIM includes the centered background and does not measure unseen surfaces. The before/after step changes the texture on the same fitted mesh, so its silhouette IoU is the same for both stages.

### Alignment and projection limits

The CPU rasterizer fits orthographic scale and offset for the given front, back or right-side orientation. Take all reference views from matching upright, approximately orthographic angles. The engine rejects mismatched silhouettes and low projected coverage. It does not solve camera pose, perspective, lighting or specular highlights from arbitrary photos. Different objects can share similar silhouettes. The coarse fit is a geometry hypothesis, with separate meshes for imported or supported preset assemblies.

A depth buffer checks occlusion, and the projector weighs face angle, foreground edges, view fit and cross-view colour agreement. Texels that map to conflicting world positions keep their original value. Coincident UV triangle boundaries can still receive a consistent update. New atlases receive two pixels of padding where possible. On existing atlases, untouched texels and alpha remain intact, with no padding written into unseen surfaces.

### API and bounds

Submit `POST /generation/image/hybrid/jobs` with base64 RGB/RGBA PNG fields `front`, `back` and `side`. Optional fields are `method` (auto, extrusion, rotational or preset), `preset`, `material`, `source`, `source_format` (obj or glb), and `base_texture` (OBJ only). The result includes the existing artifact fields plus `before_url`, `quality` and `cache_hit`. The durable queue uses the existing cancellation endpoint `DELETE /generation/image/jobs/{id}`.

Browser input images are checked before decode. The API bounds normalized PNGs to 512 px on either axis, projection views to 128 x 128, source meshes to 3,000 triangles and 9,000 vertices, source OBJ to 2 MiB, source GLB to 6 MiB, and the full request to 14 MiB. The hybrid worker checks cancellation and a 25-second processing budget between bounded stages. Cache entries fingerprint the source bytes, reference orientations, fitting options, presets and engine version. The cache retains up to 32 entries, each containing both meshes and the quality report. The durable exported files are retained separately through hard links.

Run `python -B -m scripts.benchmark_hybrid` to reproduce the labeled synthetic workload. The optional `--examples` path adds a separate probe of four already-local public TripoSR example images. The benchmark sends no image outside the machine.

### Phase 3 measured results

The benchmark used 24 labeled synthetic reference objects on Windows. Eighteen supported objects exported successfully and all six unsupported cases were rejected. That is a 25% rejection rate on the mixed set, with no false acceptances or false rejections in this fixture set. All 18 repeat requests reused the cached GLBs. Four additional public reference files already available locally (chair, flamingo, horse and robot) all failed the automatic-fit confidence check. No model or texture substitute was exported for them.

| Measure | Verified result |
| --- | --- |
| Cold generation with both validated GLBs | 1.73 s median, 4.29 s p95 |
| Warm cache publication | 19.84 ms median, 212.02 ms p95 |
| Peak Python process RSS | 75.2 MiB |
| Median SSIM before and after projection | 0.8431 to 0.9027 |
| Median silhouette IoU | 0.9847 |
| Median colour similarity before and after projection | 0.9024 to 0.9822 |

The successful views include front, back and side inputs. Scores are computed on aligned input views. They do not establish reconstruction accuracy from novel views or photographs taken from arbitrary angles. Latency includes local filesystem publication and reflects the Windows test environment during verification. The four public references were a separate, unscored probe.

All 184 backend tests passed, including the previous 174. Frontend lint, unit tests and the production build passed. Chrome verified reference upload, projected GLB rendering, before/after model and score switching, and cache reuse. Backend tests additionally checked OBJ and GLB refinement, preservation of unseen texels and embedded PBR data maps, and queued job cancellation.

## Phase 4 offline-first routing and inference budget

The dashboard routes preset generation, offline Text-to-3D and the default Image-to-3D workflow through one durable endpoint. **Generation routing and usage** shows the engine decision, fit confidence where measurable, cache hits, coalesced requests, remote HTTP calls, and the monthly inference ledger. The older provider controls and API routes remain available.

Submit exactly one of `native`, `text` or `image` to `POST /generation/router/jobs`. The nested bodies use their existing request schemas. The response includes the existing job status URL and whether the request was coalesced or reused. Cancel via `DELETE /generation/router/jobs/{id}`. Monthly usage is available at `GET /generation/router/usage`.

- Exact preset requests use the native engine. Exact single-preset text with an explicit material and compatible transforms can use the same native pipeline. Other supported phrases use composition. Unknown subjects and unsupported modifiers receive explicit errors.
- Valid image requests try the hybrid engine first. The router will consider the configured TripoSR worker only after a low-confidence fit, when the user grants consent for a single front image. Existing mesh refinements, multi-view inputs, malformed requests and infrastructure failures do not trigger fallback. The text router performs no neural inference.
- The owner-scoped fingerprint includes the normalized request, versioned recipes, geometry limits, and consent. Identical active requests share one job. A prior successful result is returned before engine execution if its published artifacts are still available. Each engine also retains its own established cache. Unsupported results remain explicit and can be retried.
- Foreground segmentation now tolerates smooth planar background gradients with a robust border check. Close preset fits can try two additional yaw angles. Final confidence thresholds remain 0.79 for a fitted result and 0.90 for automatic native-preset matching.

### Budget and identity

The ledger uses integer paise and UTC calendar months. The default cap is 200,000 paise (INR 2,000). Set the following variables on every API replica sharing the same queue database.

| Setting | Default |
| --- | ---: |
| `POLYGEN_MONTHLY_BUDGET_PAISE` | 200000 |
| `POLYGEN_REMOTE_TRIPOSR_PRICE_PAISE` | 2000 |
| `POLYGEN_REMOTE_TEXTURE_PRICE_PAISE` | 1000 |
| `POLYGEN_USER_MONTHLY_GENERATIONS` | 1000 |
| `POLYGEN_USER_MONTHLY_REMOTE_ATTEMPTS` | 100 |

The server reserves the configured ceiling inside a SQLite immediate transaction before remote inference. A dispatched attempt is charged at that ceiling even when the provider fails, times out, or finishes after cancellation. Its status and cancellation requests are counted separately as remote API calls. Cancellation releases unsent reservations. An interrupted job retried by the queue needs a fresh reservation, and the original sent attempt remains charged. Legacy remote texture and image submissions through this API share the same ledger.

Configure an upper bound that covers the worker's actual per-attempt cost. The ledger enforces that configured allowance. Provider invoices, costs incurred outside PolyGen, hosting and other operating costs are outside its measurement. Use zero quotes only with an independently verified free worker. The supplied Compose setup has no outbound API network by default.

Routed job access and quotas use an authenticated proxy principal. The Caddy example overwrites the user header and exposes one operator identity. Use an authenticating private proxy with distinct identities for multiple users. A bearer-only or development installation shares one operator/local quota. Legacy artifact file URLs retain existing access controls. Global budget and remote traffic are shown alongside the current principal's routed activity. Estimated savings are a counterfactual based on one quoted TripoSR attempt per successful request completed without a remote dispatch, including cache reuse.

### Phase 4 verification

The mixed benchmark issued 112 routed requests including 60 repeats and four already-local public reference images. All 112 matched their labeled routing outcomes. This includes expected rejections and does not represent open-world classification accuracy. All 18 supported synthetic image cases reconstructed successfully, with median silhouette IoU **0.9847**, SSIM **0.9027**, and colour similarity **0.9822**. All four public examples were rejected at the existing confidence thresholds. Wide-angle, cluttered and unsupported real-world subjects remain a limit.

| Measure | Verified result |
| --- | ---: |
| First routed request latency | 845.47 ms median, 7,751.32 ms p95 |
| Cached routed request latency | 137.27 ms median, 743.49 ms p95 |
| Cache hits | 48 |
| Requests without remote dispatch | 112/112 |
| Actual external API calls and spending | 0 calls, INR 0 |
| Counterfactual estimated savings at the default quote | INR 1,760 |
| Peak process RSS | 81.0 MiB |
| Separate simulated concurrent budget test | 3 admitted, 13 denied, exactly INR 60 charged against an INR 60 cap |

Timings include the TestClient HTTP path, durable queue, and polling on Windows. The concurrent financial test used only SQLite transactions and made no outbound calls. Reproduce with `python -B -m scripts.benchmark_router`. To include the four already-local public examples, add `--examples <folder>`.

A supplementary local probe of the upstream camera capture, resized from 3024 x 4032 to a 384 x 512 PNG, was rejected at foreground extraction because the background was textured. This probe is outside the 112-request benchmark. The new smooth-background support is verified by a labeled gradient fixture. Real-reference success on the probed set remains unverified.

All 190 backend tests passed, including the existing 184. The frontend unit test, lint, production build and Chrome smoke test passed. Browser checks covered routed preset, text and hybrid generation, the native default image workflow, repeat cache reuse, and the routing and budget dashboard. Backend tests additionally used a transport fixture to verify no dispatch without consent, conservative charging after a failed attempt, and a blocked retry at the budget ceiling.
