import { Component, lazy, Suspense, useEffect, useRef, useState } from "react";
import { generateTexturedGlb } from "./textureJobs";
import InferenceForm from "./components/InferenceForm";
import HybridForm from "./components/HybridForm";
import RoutingUsage from "./components/RoutingUsage";
import NativeForm from "./components/NativeForm";
import "./App.css";

const ModelViewer = lazy(() => import("./components/ModelViewer"));
const AssetLibrary = lazy(() => import("./components/AssetLibrary"));
const MODES = { text: "Text-to-3D", image: "Image-to-3D", obj: "OBJ Upload",
  library: "Asset Library", native: "Native Generation" };

const MAX_OBJ_SIZE = 10 * 1024 * 1024;
const GLB_ENDPOINT = "/api/artifacts/glb";

class PreviewBoundary extends Component {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    return this.state.failed ? (
      <p role="alert">The selected model could not be previewed.</p>
    ) : this.props.children;
  }
}

function DeferredViewer({ glbUrl, objSource, asset }) {
  const placeholder = useRef(null);
  const [visible, setVisible] = useState(() => typeof IntersectionObserver !== "function");
  const needed = visible || Boolean(glbUrl || objSource);

  useEffect(() => {
    if (needed) return;
    const container = placeholder.current;
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        setVisible(true);
        observer.disconnect();
      }
    }, { rootMargin: "160px" });
    observer.observe(container);
    return () => observer.disconnect();
  }, [needed]);

  if (!needed) {
    return <div ref={placeholder} className="viewer" aria-hidden="true" />;
  }
  return (
    <Suspense fallback={<div className="viewer"><p role="status">Loading 3D preview...</p></div>}>
      <ModelViewer glbUrl={glbUrl} objSource={objSource} asset={asset} />
    </Suspense>
  );
}

function App() {
  const [mode, setMode] = useState("obj");
  const [imageWorkflow, setImageWorkflow] = useState("hybrid");
  const [routingResult, setRoutingResult] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [previewStage, setPreviewStage] = useState("after");
  const [asset, setAsset] = useState(null);
  const [assetPreview, setAssetPreview] = useState(null);
  const [assetError, setAssetError] = useState("");
  const [triangleBudget, setTriangleBudget] = useState("");
  const [backendStatus, setBackendStatus] = useState("Checking...");
  const [providers, setProviders] = useState([]);
  const [provider, setProvider] = useState("demo");
  const [generatePbr, setGeneratePbr] = useState(false);
  const [prompt, setPrompt] = useState("");
  const [objSource, setObjSource] = useState(null);
  const [objRevision, setObjRevision] = useState(0);
  const [readingObj, setReadingObj] = useState(false);
  const [fileName, setFileName] = useState("");
  const [fileError, setFileError] = useState("");
  const [generating, setGenerating] = useState(false);
  const generationRequest = useRef(null);
  const [generationMessage, setGenerationMessage] = useState("");
  const [generationError, setGenerationError] = useState("");
  const [glbFiles, setGlbFiles] = useState([]);
  const [glbName, setGlbName] = useState("");
  const [glbError, setGlbError] = useState(false);
  const glbUrl = glbName ? `${GLB_ENDPOINT}/${encodeURIComponent(glbName)}` : null;
  const exportOptions = glbName && !glbFiles.includes(glbName)
    ? [...glbFiles, glbName]
    : glbFiles;
  const showingLibrary = mode === "library";
  const showComparison = mode === "image" && imageWorkflow === "hybrid" && comparison?.filename === glbName;
  const previewUrl = showingLibrary ? (assetPreview?.asset === asset ? assetPreview.url : null) :
    showComparison && previewStage === "before" ? `/api${comparison.before_url}` : glbUrl;
  const previewObj = mode === "obj" ? objSource : null;

  useEffect(() => {
    if (!showingLibrary || !asset) return;
    let active = true;
    let url;
    import("./assets/libraryExport")
      .then(({ makeAssetGlb }) => makeAssetGlb(asset))
      .then(blob => {
        if (!active) return;
        url = URL.createObjectURL(blob);
        setAssetPreview({ asset, url });
      })
      .catch(() => {
        if (active) setAssetError("Could not open this asset.");
      });
    return () => {
      active = false;
      if (url) URL.revokeObjectURL(url);
    };
  }, [showingLibrary, asset]);

  useEffect(() => {
    const controller = new AbortController();

    async function refreshGlbs() {
      try {
        const response = await fetch(GLB_ENDPOINT, { signal: controller.signal });
        if (!response.ok) throw new Error("GLB exports unavailable");
        const files = await response.json();
        if (controller.signal.aborted) return;
        setGlbFiles(files);
        setGlbError(false);
      } catch {
        if (!controller.signal.aborted) setGlbError(true);
      }
    }

    refreshGlbs();
    const interval = setInterval(refreshGlbs, 10000);
    return () => {
      controller.abort();
      clearInterval(interval);
    };
  }, []);

  useEffect(() => {
    let active = true;

    async function checkServices() {
      try {
        const healthResponse = await fetch("/api/health");

        if (!healthResponse.ok) {
          throw new Error("Backend unavailable");
        }

        const health = await healthResponse.json();

        if (health.status !== "ok") {
          throw new Error("Backend unhealthy");
        }

        if (active) {
          setBackendStatus("Online");
        }

        const statusResponse = await fetch("/api/generation/texture/providers");

        if (!statusResponse.ok) {
          throw new Error("Generation status unavailable");
        }

        const available = await statusResponse.json();

        if (active) {
          setProviders(available);
        }
      } catch {
        if (active) {
          setBackendStatus("Offline");
          setProviders([]);
        }
      }
    }

    checkServices();
    const interval = setInterval(checkServices, 10000);

    return () => {
      active = false;
      clearInterval(interval);
    };
  }, []);

  useEffect(() => () => generationRequest.current?.abort(), []);

  async function handleObjUpload(event) {
    const file = event.target.files?.[0];

    if (!file) return;
    event.target.value = "";

    setFileError("");

    if (!file.name.toLowerCase().endsWith(".obj")) {
      setFileError("Please select an OBJ file.");
      return;
    }

    if (file.size > MAX_OBJ_SIZE) {
      setFileError("OBJ files must be at most 10 MiB.");
      return;
    }

    setReadingObj(true);
    try {
      const content = await file.text();

      if (!content.trim()) {
        throw new Error("The selected OBJ file is empty.");
      }

      setObjSource(content);
      setObjRevision((revision) => revision + 1);
      setFileName(file.name);
      setGlbName("");
    } catch (error) {
      setFileError(error.message);
    } finally {
      setReadingObj(false);
    }
  }

  async function handleGenerate(event) {
    event.preventDefault();
    if (generationRequest.current || readingObj || !objSource || !providers.includes(provider)) return;
    await runGeneration(async signal => {
      const result = await generateTexturedGlb({
        prompt: prompt.trim(), obj_source: objSource, provider, pbr: generatePbr,
        target_triangles: triangleBudget ? Number(triangleBudget) : undefined,
      }, signal);
      if (signal.aborted) return;
      setGlbName(result.filename);
      setGenerationMessage(generatePbr ? "PBR GLB ready." :
        result.is_demo ? "Demo GLB ready." : "Textured GLB ready.");
    });
  }

  async function runGeneration(operation) {
    if (generationRequest.current) return;
    const controller = new AbortController();
    generationRequest.current = controller;

    setGenerating(true);
    setGenerationError("");
    setGenerationMessage("Generating and exporting GLB…");
    try {
      await operation(controller.signal);
    } catch (error) {
      if (controller.signal.aborted) return;
      setGenerationMessage("");
      setGenerationError(error.message);
    } finally {
      generationRequest.current = null;
      setGenerating(false);
    }
  }

  return (
    <main className="dashboard">
      <header>
        <h1>PolyGen AI</h1>
        <p>3D asset creation and material workspace</p>

        <div className="backend-status">
          <span
            className={
              backendStatus === "Online"
                ? "status-dot online"
                : "status-dot offline"
            }
          />
          Backend: {backendStatus}
        </div>
      </header>

      <nav className="input-modes" aria-label="Input mode">
        {Object.entries(MODES).map(([id, label]) => (
          <button key={id} type="button" disabled={generating || readingObj} aria-pressed={mode === id}
            onClick={() => {
              if (mode === id) return;
              setMode(id);
              setRoutingResult(null);
              setGlbName("");
              setComparison(null);
              setAsset(null);
              setAssetError("");
              setGenerationError("");
              setGenerationMessage("");
            }}>{label}</button>
        ))}
      </nav>
      <section className={showingLibrary ? "workspace library-workspace" : "workspace"}>
        <div className="prompt-panel">
          {mode === "obj" && <>
          <h2>Textured GLB Generator</h2>
          <form className="texture-form" onSubmit={handleGenerate} aria-busy={generating}>
            <label htmlFor="texture-prompt">Describe the texture for your OBJ</label>
            <textarea
              id="texture-prompt"
              value={prompt}
              onChange={(event) => setPrompt(event.target.value)}
              placeholder="Weathered blue ceramic with copper accents"
              rows={3}
              maxLength={500}
              disabled={generating}
            />
            <label htmlFor="texture-provider">Texture provider</label>
            <select
              id="texture-provider"
              value={provider}
              onChange={(event) => setProvider(event.target.value)}
              disabled={generating}
            >
              <option value="demo">{generatePbr ? "Offline demo (procedural PBR)" : "Offline demo (solid color)"}</option>
              {providers.includes("stable-diffusion") && (
                <option value="stable-diffusion">Stable Diffusion</option>
              )}
              {provider === "stable-diffusion" && !providers.includes(provider) && (
                <option value="stable-diffusion" disabled>Stable Diffusion unavailable</option>
              )}
            </select>
            <label className="pbr-toggle">
              <input type="checkbox" checked={generatePbr} disabled={generating}
                onChange={(event) => setGeneratePbr(event.target.checked)} />
              Generate PBR materials
            </label>
            <label htmlFor="triangle-budget">QEM triangle budget (optional)</label>
            <input id="triangle-budget" type="number" min="4" max="100000" step="1"
              disabled={generating} value={triangleBudget} onChange={event => setTriangleBudget(event.target.value)} />
            {!objSource && <p>Select an OBJ below to generate a GLB.</p>}
            <button
              type="submit"
              disabled={generating || readingObj || !objSource ||
                prompt.trim().length < 3 || !providers.includes(provider)}
            >
              Generate Textured GLB
            </button>
          </form>
          <div className="upload-section">
            <h3>Preview an OBJ Model</h3>
            <p>Upload a local 3D mesh to inspect its geometry.</p>

            <input
              type="file"
              accept=".obj"
              onChange={handleObjUpload}
              disabled={generating || readingObj}
            />

            {fileName && <p>Loaded: {fileName}</p>}
            {fileError && <p role="alert">{fileError}</p>}

            <button
              type="button"
              className="secondary-button"
              disabled={generating || readingObj}
              onClick={() => {
                setObjSource(null);
                setGlbName("");
                setFileName("");
                setFileError("");
              }}
            >
              Show Sample Model
            </button>
          </div>
          </>}

          {mode === "image" && <nav className="input-modes" aria-label="Image workflow">
            {[["provider", "Image providers"], ["hybrid", "Offline hybrid"]].map(([key, label]) =>
              <button key={key} type="button" aria-pressed={imageWorkflow === key} disabled={generating}
                onClick={() => {
                  if (imageWorkflow === key) return;
                  setImageWorkflow(key);
                  setComparison(null);
                  setGlbName("");
                  setGenerationError("");
                  setGenerationMessage("");
                }}>{label}</button>)}
          </nav>}
          {mode === "image" && imageWorkflow === "hybrid" && <HybridForm busy={generating} run={runGeneration}
            onCancel={() => {
              generationRequest.current?.abort();
              setGenerationMessage("Cancellation requested.");
            }}
            onResult={result => {
              setComparison(result.quality && result.before_url ? result : null);
              setRoutingResult(result);
              setPreviewStage("after");
              setGlbName(result.filename);
              setGenerationMessage(result.engine === "remote-triposr" ? "Remote fallback GLB ready." :
                result.cache_hit ? "Hybrid GLB ready from cache." : "Hybrid GLB ready.");
            }} />}
          {(mode === "text" || (mode === "image" && imageWorkflow === "provider")) && <InferenceForm key={mode} mode={mode}
            onCancel={() => {
              generationRequest.current?.abort();
              setGenerationMessage("Cancellation requested.");
            }}
            busy={generating} run={runGeneration} onResult={result => {
              setGlbName(result.filename);
              setRoutingResult(result.engine ? result : null);
              setGenerationMessage(`GLB ready · ${result.provider}${result.cache_hit ? " · Cached" : ""}`);
            }} />}
          {showingLibrary && <Suspense fallback={<p role="status">Loading asset library…</p>}>
            <AssetLibrary selected={asset} onSelect={value => {
              if (value === asset) return;
              setAssetError("");
              setAssetPreview(null);
              setAsset(value);
            }} />
          </Suspense>}
          {mode === "native" && <NativeForm busy={generating} run={runGeneration} onResult={result => {
            setGlbName(result.filename);
            setRoutingResult(result);
            setGenerationMessage("Native procedural GLB ready.");
          }} />}
          {showingLibrary && asset && !previewUrl && !assetError && <p role="status">Preparing asset preview…</p>}
          {assetError && <p role="alert">{assetError}</p>}
          {generating && <progress className="generation-progress" aria-label="GLB generation" />}
          {generating && (mode === "native" || mode === "text") && <button type="button" onClick={() => {
            generationRequest.current?.abort();
            setGenerationMessage("Cancellation requested.");
          }}>Cancel generation</button>}
          {generationMessage && <p className="generation-message" role="status">{generationMessage}</p>}
          {generationError && <p role="alert">{generationError}</p>}

          {!showingLibrary && <div className="upload-section">
            <label htmlFor="glb-export">Exported GLB</label>
            <select
              id="glb-export"
              value={glbName}
              onChange={(event) => setGlbName(event.target.value)}
            >
              <option value="">{exportOptions.length ? "Select a GLB" : "No GLBs available"}</option>
              {exportOptions.map((name) => <option key={name} value={name}>{name}</option>)}
            </select>
            {glbError && <p role="status">Could not load the GLB export list.</p>}
            {glbUrl && <p><a href={`${glbUrl}?download=true`} download={glbName}>Download GLB</a></p>}
          </div>}
        </div>

        <div className="viewer-panel">
          <h2>{asset?.name ?? "3D Preview"}</h2>
          {showComparison && <nav className="input-modes hybrid-comparison" aria-label="Texture comparison">
            {["before","after"].map(stage => <button key={stage} type="button"
              aria-pressed={previewStage === stage} onClick={() => setPreviewStage(stage)}>
              {stage === "before" ? "Before projection" : "After projection"}
            </button>)}
          </nav>}

          {(previewUrl || mode === "obj") ? (
            <PreviewBoundary key={previewUrl ?? (previewObj ? objRevision : "sample")}>
              <DeferredViewer glbUrl={previewUrl} objSource={previewObj} asset={previewUrl && showingLibrary ? asset : null} />
            </PreviewBoundary>
          ) : <div className="viewer viewer-empty"><p>{showingLibrary ?
            "Select an asset to preview it." : "A completed reconstruction or generation will appear here."}</p></div>}

          <p>Left drag: Rotate | Right drag: Pan | Scroll: Zoom</p>
          {showComparison && <div className="hybrid-results">
            <p>{comparison.quality.method === "refinement" ? "Existing mesh refinement" :
              `Fit method: ${comparison.quality.method}${comparison.quality.preset ? ` (${comparison.quality.preset})` : ""}`}.
              {" "}Projected {(comparison.quality.painted_uv_fraction * 100).toFixed(1)}% of occupied UV texels.</p>
            <table>
              <thead><tr><th>Reference</th><th>SSIM</th><th>Silhouette IoU</th><th>Colour similarity</th></tr></thead>
              <tbody>{Object.entries(comparison.quality[previewStage]).map(([view, scores]) => <tr key={view}>
                <th scope="row">{view}</th><td>{scores.ssim.toFixed(3)}</td>
                <td>{scores.silhouette_iou.toFixed(3)}</td><td>{scores.colour_similarity.toFixed(3)}</td>
              </tr>)}</tbody>
            </table>
          </div>}
        </div>
      </section>
      {["text","native","image"].includes(mode) && <RoutingUsage result={routingResult} busy={generating} />}
    </main>
  );
}

export default App;
