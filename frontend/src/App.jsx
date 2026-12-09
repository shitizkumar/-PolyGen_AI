import { Component, lazy, Suspense, useEffect, useRef, useState } from "react";
import { generateTexturedGlb } from "./textureJobs";
import "./App.css";

const ModelViewer = lazy(() => import("./components/ModelViewer"));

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

function DeferredViewer({ glbUrl, objSource }) {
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
      <ModelViewer glbUrl={glbUrl} objSource={objSource} />
    </Suspense>
  );
}

function App() {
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

    const controller = new AbortController();
    generationRequest.current = controller;

    setGenerating(true);
    setGenerationError("");
    setGenerationMessage("Generating texture and exporting GLB…");
    try {
      const result = await generateTexturedGlb({
        prompt: prompt.trim(), obj_source: objSource, provider, pbr: generatePbr,
      }, controller.signal);
      if (controller.signal.aborted) return;
      setGlbName(result.filename);
      setGenerationMessage(generatePbr ? "PBR GLB ready." :
        result.is_demo ? "Demo GLB ready." : "Textured GLB ready.");
    } catch (error) {
      if (controller.signal.aborted) return;
      setGenerationMessage("");
      setGenerationError(error.message);
    } finally {
      generationRequest.current = null;
      if (!controller.signal.aborted) setGenerating(false);
    }
  }

  return (
    <main className="dashboard">
      <header>
        <h1>PolyGen AI</h1>
        <p>Generative Text-to-3D Asset Pipeline</p>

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

      <section className="workspace">
        <div className="prompt-panel">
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
            {!objSource && <p>Select an OBJ below to generate a GLB.</p>}
            <button
              type="submit"
              disabled={generating || readingObj || !objSource ||
                prompt.trim().length < 3 || !providers.includes(provider)}
            >
              Generate Textured GLB
            </button>
          </form>
          {generating && <progress className="generation-progress" aria-label="GLB generation" />}
          <p className="generation-message" role="status">{generationMessage}</p>
          {generationError && <p role="alert">{generationError}</p>}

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

          <div className="upload-section">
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
          </div>
        </div>

        <div className="viewer-panel">
          <h2>3D Preview</h2>

          <PreviewBoundary key={glbUrl ?? (objSource ? objRevision : "sample")}>
            <DeferredViewer glbUrl={glbUrl} objSource={objSource} />
          </PreviewBoundary>

          <p>Left drag: Rotate | Right drag: Pan | Scroll: Zoom</p>
        </div>
      </section>
    </main>
  );
}

export default App;
