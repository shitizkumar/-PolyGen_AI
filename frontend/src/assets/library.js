import { BoxGeometry, ConeGeometry, CylinderGeometry, Group, LatheGeometry, Mesh, MeshStandardMaterial,
  SphereGeometry, TorusGeometry, Vector2 } from "three";

import legacy from "./legacyCatalog.json" with { type: "json" };
import native from "./nativeCatalog.json" with { type: "json" };

export const assets = [...legacy, ...native];

const geometries = { box: BoxGeometry, cylinder: CylinderGeometry, cone: ConeGeometry,
  sphere: SphereGeometry, torus: TorusGeometry };

function createGeometry(shape, args) {
  if (shape === "vessel") {
    const [top, bottom, height, wall, sides] = args;
    const profile = [[0, 0], [bottom, 0], [top, height], [top-wall, height],
      [bottom-wall, wall], [0, wall]];
    return new LatheGeometry(profile.map(([x,y]) => new Vector2(x,y)), sides);
  }
  if (shape !== "sail") return new geometries[shape](...args);
  const geometry = new ConeGeometry(1, 1.55, 3);
  geometry.scale(.65, 1, .04);
  geometry.rotateZ(-.28);
  geometry.translate(.27,.69,0);
  return geometry;
}

export function buildAsset(asset) {
  const group = new Group();
  group.name = asset.name;
  const materials = new Map();
  for (const [shape, args, position, color, rotation = [], scale] of asset.parts) {
    if (!materials.has(color)) materials.set(color, new MeshStandardMaterial({
      color, roughness: .65, metalness: color === "#8a9eac" ? .45 : .05, name: color,
    }));
    const mesh = new Mesh(createGeometry(shape, args), materials.get(color));
    mesh.position.set(...position);
    mesh.rotation.set(rotation[0] || 0, rotation[1] || 0, rotation[2] || 0);
    if (scale) mesh.scale.set(...scale);
    group.add(mesh);
  }
  return group;
}
