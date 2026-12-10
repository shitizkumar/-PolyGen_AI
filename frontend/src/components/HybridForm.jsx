import { useEffect, useRef, useState } from "react";
import { generateGlb } from "../textureJobs";

const mib = 1024 * 1024;
const types = "image/jpeg,image/png,image/webp";
const views = ["front", "back", "side"];

async function checkImage(file) {
  if (file.size > 4 * mib) throw new Error("Images must be at most 4 MiB.");
  const data = new DataView(await file.slice(0, 65536).arrayBuffer());
  const tag = offset => String.fromCharCode(...new Uint8Array(data.buffer, offset, 4));
  let width, height;
  if (data.byteLength >= 28 && data.getUint32(0) === 0x89504e47) {
    width = data.getUint32(16);
    height = data.getUint32(20);
  } else if (data.byteLength >= 30 && tag(0) === "RIFF" && tag(8) === "WEBP") {
    const chunk = tag(12);
    if (chunk === "VP8X") {
      const uint24 = offset => data.getUint8(offset) + (data.getUint8(offset + 1) << 8) +
        (data.getUint8(offset + 2) << 16);
      width = 1 + uint24(24);
      height = 1 + uint24(27);
    } else if (chunk === "VP8L") {
      const dimensions = data.getUint32(21, true);
      width = 1 + (dimensions & 0x3fff);
      height = 1 + ((dimensions >> 14) & 0x3fff);
    } else if (chunk === "VP8 ") {
      width = data.getUint16(26, true) & 0x3fff;
      height = data.getUint16(28, true) & 0x3fff;
    }
  } else if (data.byteLength >= 12 && data.getUint16(0) === 0xffd8) {
    let offset = 2;
    while (offset + 9 < data.byteLength && data.getUint8(offset) === 0xff) {
      const marker = data.getUint8(offset + 1);
      if (marker === 0xff) { offset++; continue; }
      if ([0xc0, 0xc1, 0xc2, 0xc3].includes(marker)) {
        height = data.getUint16(offset + 5);
        width = data.getUint16(offset + 7);
        break;
      }
      const length = data.getUint16(offset + 2);
      if (marker === 0xda || length < 2) break;
      offset += 2 + length;
    }
  }
  if (!width || !height) throw new Error("Could not read JPG, PNG or WebP dimensions.");
  if (width * height > 16000000) throw new Error("Image exceeds the 16 MP browser input limit.");
}

function blobBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(new Error("Could not read the selected file."));
    reader.readAsDataURL(blob);
  });
}

async function normalizedImage(file) {
  await checkImage(file);
  const image = await createImageBitmap(file);
  try {
    if (image.width * image.height > 16000000) throw new Error("Image exceeds the 16 MP browser input limit.");
    const scale = Math.min(1, 512 / Math.max(image.width, image.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(image.width * scale));
    canvas.height = Math.max(1, Math.round(image.height * scale));
    canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
    if (!blob) throw new Error("Could not normalize the selected image.");
    return blobBase64(blob);
  } finally {
    image.close();
  }
}

function ReferencePreview({ file, name }) {
  const image = useRef(null);
  useEffect(() => {
    const element = image.current;
    const url = URL.createObjectURL(file);
    element.src = url;
    return () => {
      element.removeAttribute("src");
      URL.revokeObjectURL(url);
    };
  }, [file]);
  return <figure><img ref={image} alt={`${name} reference`} /><figcaption>{file.name}</figcaption></figure>;
}

export default function HybridForm({ busy, run, onResult, onCancel }) {
  const [files, setFiles] = useState({});
  const [source, setSource] = useState(null);
  const [base, setBase] = useState(null);
  const [method, setMethod] = useState("auto");
  const [catalog, setCatalog] = useState([]);
  const [preset, setPreset] = useState("");
  const [finish, setFinish] = useState("ceramic");
  const [imageError, setImageError] = useState("");
  const [remote, setRemote] = useState(null);
  const [consent, setConsent] = useState(false);
  const requested = useRef({});
  const sourceFormat = source?.name.split(".").pop().toLowerCase();
  useEffect(() => {
    const controller = new AbortController();
    fetch("/api/generation/native/catalog", { signal: controller.signal })
      .then(response => response.ok ? response.json() : [])
      .then(setCatalog).catch(() => {});
    fetch("/api/generation/router/usage", { signal: controller.signal })
      .then(response => response.ok ? response.json() : null)
      .then(setRemote).catch(() => {});
    return () => controller.abort();
  }, []);

  function submit(event) {
    event.preventDefault();
    run(async signal => {
      const payload = { method: source ? "auto" : method, material: finish };
      if (consent && !source && !files.back && !files.side && remote?.remote_available) {
        payload.remote_consent = true;
      }
      if (!source && preset && ["auto", "preset"].includes(method)) payload.preset = preset;
      for (const view of views) {
        if (files[view]) payload[view] = await normalizedImage(files[view]);
        signal.throwIfAborted();
      }
      if (source) {
        if (!["glb","obj"].includes(sourceFormat)) throw new Error("Select an OBJ or GLB.");
        if (source.size > (sourceFormat === "obj" ? 2 : 6) * mib) throw new Error("Source mesh exceeds its size limit.");
        payload.source = await blobBase64(source);
        payload.source_format = sourceFormat;
        if (base && sourceFormat === "obj") {
          if (base.size > 1100 * 1024) throw new Error("The PNG source atlas exceeds its size limit.");
          payload.base_texture = await blobBase64(base);
        }
      }
      signal.throwIfAborted();
      const result = await generateGlb("image/hybrid", payload, signal);
      if (!signal.aborted) onResult(result);
    });
  }

  return <form className="texture-form hybrid-form" onSubmit={submit} aria-busy={busy}>
    <h2>Offline hybrid reconstruction</h2>
    <p>Use upright, axis-aligned views with transparency or a plain background. Reconstruction requires a front view. Refinement accepts any labeled view.</p>
    {views.map(view => <label key={view}>{view[0].toUpperCase() + view.slice(1)} reference
      <input type="file" accept={types} disabled={busy} onChange={async event => {
        const file = event.target.files[0];
        requested.current[view] = file;
        setConsent(false);
        setImageError("");
        setFiles(current => ({ ...current, [view]: undefined }));
        if (!file) return;
        try {
          await checkImage(file);
          if (requested.current[view] === file) setFiles(current => ({ ...current, [view]: file }));
        } catch (error) {
          if (requested.current[view] === file) setImageError(error.message);
        }
      }} />
    </label>)}
    <div className="input-previews">{views.map(view => files[view] &&
      <ReferencePreview key={view} file={files[view]} name={view} />)}</div>
    {imageError && <p role="alert">{imageError}</p>}
    <label>Existing mesh (optional)
      <input type="file" accept=".obj,.glb" disabled={busy} onChange={event => {
        setSource(event.target.files[0] || null);
        setConsent(false);
        setBase(null);
      }} />
    </label>
    {sourceFormat === "obj" && <label>OBJ base-color atlas (optional)
      <input type="file" accept="image/png" disabled={busy} onChange={event => setBase(event.target.files[0] || null)} />
    </label>}
    {!source && <>
      <label>Fit method<select value={method} onChange={event => setMethod(event.target.value)} disabled={busy}>
        <option value="auto">Automatic fit</option><option value="extrusion">Convex silhouette extrusion</option>
        <option value="rotational">Symmetric rotational fit</option><option value="preset">Native preset</option>
      </select></label>
      {["auto","preset"].includes(method) && <label>Native preset<select value={preset}
        onChange={event => setPreset(event.target.value)} disabled={busy}>
        <option value="">Automatic</option>
        {catalog.map(asset => <option key={asset.id} value={asset.id}>{asset.name}</option>)}
      </select></label>}
    </>}
    {sourceFormat !== "glb" && <label>Material profile<select value={finish}
      onChange={event => setFinish(event.target.value)} disabled={busy}>
      {["ceramic","wood","stone","metal","plastic"].map(name => <option key={name}>{name}</option>)}
    </select></label>}
    {remote?.remote_available && !source && !files.back && !files.side && <label className="pbr-toggle">
      <input type="checkbox" checked={consent} disabled={busy || !files.front}
        onChange={event => setConsent(event.target.checked)} />
      Allow sending this front image to the remote worker if offline fitting fails
      {" "}(budget allowance ₹{(remote.remote_quote_paise / 100).toFixed(2)} per attempt)
    </label>}
    <button type="submit" disabled={!(source ? views.some(view => files[view]) : files.front) ||
      busy || (!source && method === "preset" && !preset)}>
      {source ? "Refine Existing Mesh" : "Reconstruct Offline"}
    </button>
    {busy && <button type="button" onClick={onCancel}>Cancel hybrid job</button>}
  </form>;
}
