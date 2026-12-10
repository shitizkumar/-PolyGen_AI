import { useEffect, useState } from "react";
import { generateGlb } from "../textureJobs";

const types = ["image/jpeg", "image/png", "image/webp"];
const mib = 1024 * 1024;

function dataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(new Error("Could not read the selected image."));
    reader.readAsDataURL(file);
  });
}

export default function InferenceForm({ mode, run, busy, onResult, onCancel }) {
  const [capabilities, setCapabilities] = useState(null);
  const [prompt, setPrompt] = useState("");
  const [textProvider, setTextProvider] = useState("native");
  const [seed, setSeed] = useState("0");
  const [triangleBudget, setTriangleBudget] = useState("");
  const [provider, setProvider] = useState("local");
  const [consent, setConsent] = useState(false);
  const [files, setFiles] = useState([]);
  useEffect(() => () => files.forEach(({ url }) => URL.revokeObjectURL(url)), [files]);
  const [fileError, setFileError] = useState("");
  const image = mode === "image";

  useEffect(() => {
    const controller = new AbortController();
    const endpoint = image ? "image/status" : "status";
    fetch(`/api/generation/${endpoint}`, { signal: controller.signal })
      .then(response => {
        if (!response.ok) throw new Error();
        return response.json();
      })
      .then(setCapabilities)
      .catch(() => {
        if (!controller.signal.aborted) setCapabilities({ message: "Could not reach the inference service." });
      });
    return () => controller.abort();
  }, [image]);

  function select(event) {
    const selected = [...event.target.files];
    setConsent(false);
    const invalid = selected.some(file => !file.size || !types.includes(file.type) || file.size > 4*mib);
    const total = selected.reduce((sum, file) => sum + file.size, 0);
    if (invalid || selected.length > 4 || total > 9*mib) {
      setFileError("Choose up to four JPG, PNG or WebP files, 4 MiB each and 9 MiB total.");
      setFiles([]);
      event.target.value = "";
      return;
    }
    setFileError("");
    setFiles(selected.map(file => ({ file, url: URL.createObjectURL(file) })));
  }

  const multi = files.length > 1;
  const remote = provider === "remote";
  const nativeText = !image && textProvider === "native";
  const available = nativeText || (remote ? capabilities?.remote && !multi :
    multi ? capabilities?.multiview : capabilities?.available);

  function submit(event) {
    event.preventDefault();
    run(async signal => {
      const payload = image ? { views: await Promise.all(files.map(({ file }) => dataUrl(file))),
        provider, allow_remote_upload: remote && consent } :
        { prompt: prompt.trim() };
      if (nativeText) {
        payload.seed = Number(seed);
        if (triangleBudget) payload.target_triangles = Number(triangleBudget);
      }
      const result = await generateGlb(image ? "image" : nativeText ? "text/native" : "text/glb", payload, signal);
      if (!signal.aborted) onResult(result);
    });
  }

  function importNotebook(event) {
    const file = event.target.files[0];
    event.target.value = "";
    if (!file) return;
    run(async signal => {
      if (file.size > 18 * mib) throw new Error("Notebook results must be at most 18 MiB.");
      let payload;
      try {
        payload = JSON.parse(await file.text());
      } catch {
        throw new Error("Choose a polygen-import.json file from the hosted notebook.");
      }
      const result = await generateGlb("image/notebook", payload, signal);
      if (!signal.aborted) onResult(result);
    });
  }

  return (
    <form onSubmit={submit} className="texture-form">
      <h2>{image ? "Image-to-3D" : "Text-to-3D"}</h2>
      <p role="status">{nativeText ? "Offline native composition uses catalog presets and geometry components." :
        remote ? (multi ? "Remote TripoSR requires one photo." : "Remote TripoSR is configured.") :
        multi && !available ? "Multi-view reconstruction requires a configured local adapter." :
        capabilities?.message ?? "Checking inference availability..."}</p>
      {image ? <>
        {capabilities?.remote && <label>Inference provider
          <select value={provider} disabled={busy} onChange={event => {
            setProvider(event.target.value);
            setConsent(false);
          }}>
            <option value="local">Local provider</option>
            <option value="remote">Remote TripoSR</option>
          </select>
        </label>}
        <label htmlFor="image-input">Object photos</label>
        <input id="image-input" type="file" accept={types.join(",")} multiple={!remote} onChange={select} disabled={busy} />
        <small>Choose one photo for TripoSR or two to four views for a compatible local adapter.</small>
        {remote && <label>
          <input type="checkbox" checked={consent} onChange={event => setConsent(event.target.checked)} disabled={busy} />
          Allow this photo to be sent to the configured remote TripoSR worker
        </label>}
        {fileError && <p role="alert">{fileError}</p>}
        <div className="input-previews">
          {files.map(({ file, url }) => <figure key={url}>
            <img src={url} alt={file.name} /><figcaption>{file.name}</figcaption>
          </figure>)}
        </div>
      </> : <>
        <label htmlFor="text-provider">Text-to-3D engine</label>
        <select id="text-provider" value={textProvider} disabled={busy}
          onChange={event => setTextProvider(event.target.value)}>
          <option value="native">Native composition (offline)</option>
          <option value="shap-e">Local Shap-E</option>
        </select>
        <label htmlFor="shape-prompt">Describe your 3D object</label>
        <textarea id="shape-prompt" value={prompt} rows={4} maxLength={500} disabled={busy}
          placeholder={nativeText ? "A red ceramic pot on a wooden table beside a steel lamp" : undefined}
          onChange={event => setPrompt(event.target.value)} />
        {nativeText ? <>
          <small>Use up to four named objects. Describe colors, materials, dimensions, and relations such as on, beside, or attached to.</small>
          <div className="native-dimensions text-native-options">
            <label>Seed <input type="number" min="0" max="4294967295" step="1" value={seed}
              disabled={busy} onChange={event => setSeed(event.target.value)} /></label>
            <label>QEM triangle budget <input type="number" min="4" max="12000" step="1" value={triangleBudget}
              disabled={busy} onChange={event => setTriangleBudget(event.target.value)} /></label>
          </div>
        </> : <small>Local Shap-E geometry with procedural PBR materials.</small>}
      </>}
      <button type="submit" disabled={busy || !available ||
        (image ? !files.length || (remote && !consent) : prompt.trim().length < 3)}>
        {image ? "Reconstruct and Export GLB" : "Generate and Export GLB"}
      </button>
      {image && remote && busy && <button type="button" onClick={onCancel}>Cancel reconstruction</button>}
      {image && <label className="upload-section">Import hosted notebook result
        <input type="file" accept=".json,application/json" disabled={busy} onChange={importNotebook} />
      </label>}
    </form>
  );
}
