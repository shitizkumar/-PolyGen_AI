import { useEffect, useState } from "react";
import { generateGlb } from "../textureJobs";

const dimensions = ["width", "height", "depth"];
const materials = ["wood", "stone", "ceramic", "metal", "plastic"];

export default function NativeForm({ busy, run, onResult }) {
  const [catalog, setCatalog] = useState([]);
  const [failed, setFailed] = useState(false);
  const [category, setCategory] = useState("");
  const [assetId, setAssetId] = useState("");
  const [customColor, setCustomColor] = useState(false);
  const filtered = category ? catalog.filter(asset => asset.category === category) : catalog;
  const selected = filtered.find(asset => asset.id === assetId) || filtered[0];

  useEffect(() => {
    const controller = new AbortController();
    fetch("/api/generation/native/catalog", { signal: controller.signal })
      .then(response => {
        if (!response.ok) throw new Error("Native catalog unavailable.");
        return response.json();
      })
      .then(setCatalog)
      .catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, []);

  function submit(event) {
    event.preventDefault();
    const values = new FormData(event.currentTarget);
    if (!selected) return;
    const spec = { asset_id: selected.id, shape: values.get("shape"), material: values.get("material") };
    for (const name of [...dimensions, "target_triangles"]) {
      const value = values.get(name);
      if (value) spec[name] = Number(value);
    }
    if (customColor) spec.color = values.get("color");
    run(async signal => {
      const result = await generateGlb("native", spec, signal);
      if (!signal.aborted) onResult(result);
    });
  }

  return (
    <form className="texture-form native-form" onSubmit={submit} aria-busy={busy}>
      <h2>Native Generation</h2>
      {failed && <p role="alert">The native generation service is unavailable.</p>}
      {!failed && !catalog.length && <p role="status">Loading native presets...</p>}
      <fieldset disabled={busy || !selected}>
        <legend>Asset parameters</legend>
        <label>Category<select value={category} onChange={event => {
          setCategory(event.target.value);
          setAssetId("");
        }}>
          <option value="">All categories</option>
          {[...new Set(catalog.map(asset => asset.category))].map(name => <option key={name}>{name}</option>)}
        </select></label>
        <label>Preset<select value={selected?.id ?? ""} onChange={event => setAssetId(event.target.value)}>
          {filtered.map(asset => <option key={asset.id} value={asset.id}>{asset.name}</option>)}
        </select></label>
        <div className="native-dimensions">
          {dimensions.map(name => <label key={name}>{name[0].toUpperCase() + name.slice(1)} (m)
            <input type="number" name={name} min=".05" max="50" step="any" placeholder="Preset" />
          </label>)}
        </div>
        <label>Shape<select name="shape">
          <option value="original">Original</option>
          <option value="tapered">Tapered</option>
          <option value="flared">Flared</option>
        </select></label>
        <label>Surface material<select name="material">
          {materials.map(name => <option key={name} value={name}>{name[0].toUpperCase() + name.slice(1)}</option>)}
        </select></label>
        <label className="pbr-toggle"><input type="checkbox" checked={customColor}
          onChange={event => setCustomColor(event.target.checked)} /> Override preset colors</label>
        {customColor && <label>Base color <input type="color" name="color" defaultValue="#4e87b5" /></label>}
        <label>QEM triangle budget <input name="target_triangles" type="number"
          min="4" max="12000" step="1" placeholder="Optional" /></label>
        <small>Blank dimensions use the preset. QEM rejects budgets that would damage geometry.</small>
        <button type="submit">Generate Native GLB</button>
      </fieldset>
    </form>
  );
}
