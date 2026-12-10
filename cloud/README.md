# Hosted TripoSR

## Free notebook workflow

Open **evaluate_triposr.ipynb** in managed Google Colab and select a free GPU runtime when available. This is an interactive batch notebook. It downloads the pinned TripoSR code and checkpoint, public example images, and evaluation dependencies into the hosted runtime. For this notebook, the only file sent from the laptop is the code-only source ZIP. Get consent before using any additional image. Colab GPU availability varies. [Colab FAQ](https://research.google.com/colaboratory/faq.html)

1. Add **polygen-cloud-source.zip** to the notebook file pane at /content/polygen-cloud-source.zip. The bundle can be regenerated using the script below.
2. Run the notebook cells in order. The chair, hamburger and teapot are public examples fetched directly by the hosted machine. No user photo is selected by default.
3. Download **polygen-results.zip** from the runtime. It contains one GLB, eight rendered views, reference and render masks, and a **polygen-import.json** for each object, plus the combined **report.json**.
4. In PolyGen, open **Image-to-3D** and select the object's **polygen-import.json** under **Import hosted notebook result**. PolyGen validates and republishes the baked model locally. The import path makes no outbound request and does not install model libraries. The result is labeled as a notebook import.

The evaluation records cold model initialization through texture baking, Linux process peak RSS, PyTorch peak reserved VRAM, and aligned-view scores. Mask IoU uses the source foreground mask saved during TripoSR preprocessing. The scored yaw is selected by silhouette IoU from a fixed eight-view grid. That selection makes IoU optimistic relative to a fixed or independently calibrated camera. Single-photo SSIM, CLIP and silhouette IoU measure view agreement; absolute size, hidden surfaces and 3D shape fidelity require independent reference views or ground-truth geometry. Inspect the saved angles before signing off on recognizability and texture.

Generate the source ZIP from the repository root with any existing Python environment:

    python -B -m cloud.package_notebook

The ZIP contains the cloud scripts and necessary PolyGen Python modules. It excludes images, checkpoints, credentials, local settings, and virtual environments. The local packaging command uses only the Python standard library.

## Optional operator-managed HTTPS worker

The free notebook workflow works without an API endpoint. For a direct integration, deploy the provided **cloud/Dockerfile** with the repository root as build context to an authorized HTTPS service that permits inference workloads under its terms. The container installs dependencies and downloads the checkpoint in the hosted build. Do not build it on this laptop. Do not use Colab as a web server or tunnel. Hugging Face documents a paid-plan requirement for new Docker Spaces. Skip that route unless you already have authorized no-cost hosting. [Hugging Face Spaces availability](https://huggingface.co/docs/hub/spaces-overview)

- Set **POLYGEN_WORKER_TOKEN** as a hosted secret. Use at least 32 high-entropy printable characters.
- In the PolyGen backend environment, set **POLYGEN_REMOTE_TRIPOSR_URL** to the worker's operator-controlled HTTPS base URL and **POLYGEN_REMOTE_TRIPOSR_TOKEN** to the same secret. The browser never receives the token. Deploy only against a trusted worker and DNS configuration.
- The user selects **Remote TripoSR** and must confirm the external transfer for the selected photo. If this is an automated verification session, obtain permission before initiating the transfer. Local and remote providers are selected explicitly, with no automatic fallback.
- The worker protocol is PUT, GET and DELETE on /v1/jobs/{id}. It accepts one image and starts one model subprocess at a time. The remote process has a 300-second timeout. The local client enforces input and response size limits, bounded network operations and a job deadline. Cancellation clears the local durable job data, and the active client sends a best-effort remote cancellation. The hosted worker kills the subprocess when it receives that cancellation. A broken network can delay remote termination until its own timeout.
- The response contains a baked OBJ and PNG. The API validates byte sizes, UVs, finite nonplanar geometry, and PNG content before building a self-contained GLB. Source photos use a temporary hosted directory. Hosting operators and their platform have access to the data they process.

The worker and the notebook have no configured external endpoint in this checkout. The transport, authentication and import contract are tested locally with fixtures. Deployment, live reconstruction and quality measurements require an authorized hosted session.
