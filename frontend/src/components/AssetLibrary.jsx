import { useEffect, useRef, useState } from "react";
import { Box3, Color, Matrix4, Vector3 } from "three";
import { assets, buildAsset } from "../assets/library";
import { disposeModel } from "./modelResources";

const categories = ["All categories", ...new Set(assets.map(asset => asset.category))];
const PAGE_SIZE = 15;
const light = new Vector3(.4,.7,1).normalize();

function Thumbnail({ asset }) {
  const ref = useRef(null);
  useEffect(() => {
    const model = buildAsset(asset);
    model.rotation.set(.36, -.66, 0, "XYZ");
    model.updateMatrixWorld(true);
    const bounds = new Box3().setFromObject(model, true);
    const center = bounds.getCenter(new Vector3());
    const {x, y} = bounds.getSize(new Vector3());
    const scale = Math.min(140/x, 101/y);
    const ctx = ref.current.getContext("2d");
    const triangles = [];
    const point = (positions, i, matrix) => new Vector3().fromBufferAttribute(positions, i).applyMatrix4(matrix);
    for (const mesh of model.children) {
      const { attributes: { position }, index } = mesh.geometry;
      const matrix = new Matrix4().copy(mesh.matrixWorld);
      for (let i = 0; i < (index?.count ?? position.count); i += 3) {
        const [a,b,c] = [i,i+1,i+2].map(j => point(position, index?.getX(j) ?? j, matrix));
        const normal = b.clone().sub(a).cross(c.clone().sub(a)).normalize();
        if (normal.z < 0) continue;
        const color = new Color().copy(mesh.material.color).multiplyScalar(.48 + .52*Math.max(0, normal.dot(light)));
        triangles.push({ corners: [a,b,c], depth: (a.z+b.z+c.z)/3, color: color.getStyle() });
      }
    }
    ctx.clearRect(0,0,168,120);
    for (const { corners, color } of triangles.sort((a,b) => a.depth-b.depth)) {
      ctx.fillStyle = ctx.strokeStyle = color;
      ctx.beginPath();
      corners.forEach(({x,y}, i) => ctx[i ? "lineTo" : "moveTo"](84+(x-center.x)*scale, 60-(y-center.y)*scale));
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
    disposeModel([model]);
  }, [asset]);
  return <canvas ref={ref} width={168} height={120} aria-hidden="true" />;
}

export default function AssetLibrary({ selected, onSelect }) {
  const [search, setSearch] = useState("");
  const [category, setCategory] = useState(categories[0]);
  const [page, setPage] = useState(0);
  const matches = assets.filter(asset =>
    (category === categories[0] || category === asset.category) &&
    asset.name.toLowerCase().includes(search.trim().toLowerCase()));

  return (
    <section className="asset-library" aria-label="Offline asset library">
      <p>Original low-poly models. Choose an asset to customize its materials and export a GLB.</p>
      <div className="library-filters">
        <label>Search assets<input type="search" value={search} onChange={event => {
          setSearch(event.target.value);
          setPage(0);
        }} /></label>
        <label>Category<select value={category} onChange={event => {
          setCategory(event.target.value);
          setPage(0);
        }}>
          {categories.map(item => <option key={item}>{item}</option>)}
        </select></label>
      </div>
      <div className="asset-grid">
        {matches.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE).map(asset => (
          <button key={asset.id} type="button" aria-pressed={selected?.id === asset.id} onClick={() => onSelect(asset)}>
            <Thumbnail asset={asset} />
            <span>{asset.name}</span>
          </button>
        ))}
      </div>
      {!matches.length && <p role="status">No assets match your search.</p>}
      {matches.length > PAGE_SIZE && <nav className="library-pagination" aria-label="Asset pages">
        <button type="button" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
        <span aria-live="polite">{page * PAGE_SIZE + 1}–{Math.min(matches.length, (page + 1) * PAGE_SIZE)}
          {" "}of {matches.length}</span>
        <button type="button" disabled={(page + 1) * PAGE_SIZE >= matches.length}
          onClick={() => setPage(page + 1)}>Next</button>
      </nav>}
    </section>
  );
}
