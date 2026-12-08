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
