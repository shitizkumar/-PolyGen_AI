import { useEffect, useRef, useState } from "react";

const MAPS = [
  { label: "Base color", property: "map", source: "baseColor" },
  { label: "Roughness", property: "roughnessMap", source: "roughness", channel: 1 },
  { label: "Metalness", property: "metalnessMap", source: "metalness", channel: 2 },
  { label: "Normal", property: "normalMap", source: "normal" },
];

const CONTROLS = [
  { label: "Roughness factor", property: "roughness", max: 1 },
  { label: "Metalness factor", property: "metalness", max: 1 },
  { label: "Normal strength", property: "normalStrength", max: 2, unit: "×" },
];

const SOURCES = { procedural: "Procedural", "stable-diffusion": "Stable Diffusion",
  "reference-projection": "Projected reference", supplied: "Source atlas" };

function TexturePreview({ image, label, channel }) {
  const preview = useRef(null);
  const [available, setAvailable] = useState(false);

  useEffect(() => {
    const canvas = preview.current;
    const context = canvas.getContext("2d", { willReadFrequently: channel !== undefined });
    let drawn = false;
    try {
      const scale = 128 / Math.max(image.width, image.height);
      canvas.width = Math.max(1, Math.round(image.width * scale));
      canvas.height = Math.max(1, Math.round(image.height * scale));
      context.drawImage(image, 0, 0, canvas.width, canvas.height);
      if (channel !== undefined) {
        const pixels = context.getImageData(0, 0, canvas.width, canvas.height);
        for (let offset = 0; offset < pixels.data.length; offset += 4) {
          const value = pixels.data[offset + channel];
          pixels.data.fill(value, offset, offset + 3);
          pixels.data[offset + 3] = 255;
        }
        context.putImageData(pixels, 0, 0);
      }
      drawn = true;
    } catch {
      // Some GLB texture formats have no drawable browser image.
    }
    setAvailable(drawn);
  }, [image, channel]);

  return (
    <>
      <canvas ref={preview} hidden={!available} role="img" aria-label={`${label} texture preview`} />
      {!available && <span>Preview unavailable</span>}
    </>
  );
}

export default function MaterialInspector({ materials, adjustments, setAdjustments, editableColor = false }) {
  const [selected, setSelected] = useState(0);
  const material = materials[selected];
  const maps = material ? MAPS.filter(({ property }) => material[property]) : [];
  const values = adjustments[selected];
  function update(property, value) {
    setAdjustments(previous => ({
      ...previous, [selected]: { ...previous[selected], [property]: value },
    }));
  }

  return (
    <section className="material-inspector" aria-labelledby="material-heading">
      <div className="material-heading">
        <h3 id="material-heading">GLB Materials</h3>
        {material && <button type="button" disabled={!Object.keys(adjustments).length}
          onClick={() => setAdjustments({})}>Reset Materials</button>}
      </div>
      {!material ? <p>This GLB has no editable PBR materials.</p> : (
        <>
          {materials.length > 1 ? (
            <label className="material-select">
              Material
              <select value={selected} onChange={(event) => setSelected(Number(event.target.value))}>
                {materials.map((item, index) => (
                  <option key={item.uuid} value={index}>{item.name || `Material ${index + 1}`}</option>
                ))}
              </select>
            </label>
          ) : <p className="material-name">{material.name || "Material"} · Embedded GLB</p>}
          {maps.length > 0 && <p className="material-hint">Factors scale the embedded maps. Edits apply to the preview.</p>}
          <div className="material-controls">
            {editableColor && <label>Base color <input type="color"
              value={values?.color ?? `#${material.color.getHexString()}`}
              onChange={event => update("color", event.target.value)} /></label>}
            {CONTROLS.map(({ label, property, max, unit }) => {
              const value = values?.[property] ?? (unit ? 1 : material[property]);
              const disabled = Boolean(unit && !material.normalMap);
              return (
                <div key={property}>
                  <label htmlFor={property}>{label}</label>
                  <output htmlFor={property}>{disabled ? "No map" : `${value.toFixed(2)}${unit || ""}`}</output>
                  <input id={property} type="range" min="0" max={max} step="0.01"
                    disabled={disabled} value={value}
                    onChange={event => update(property, event.target.valueAsNumber)} />
                </div>
              );
            })}
          </div>
          {maps.length > 0 && (
            <div className="texture-previews">
              {maps.map(({ label, property, source, channel }) => (
                <figure key={property}>
                  <TexturePreview image={material[property].image} label={label} channel={channel} />
                  <figcaption>
                    {label}
                    <small>{SOURCES[material.userData.polygenMapSources?.[source]] || "Embedded GLB"}</small>
                  </figcaption>
                </figure>
              ))}
            </div>
          )}
        </>
      )}
    </section>
  );
}
