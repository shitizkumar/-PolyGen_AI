import assert from "node:assert/strict";
import test from "node:test";
import { Box3, Vector3 } from "three";
import { assets, buildAsset } from "../src/assets/library.js";
import { disposeModel } from "../src/components/modelResources.js";

test("100 offline assets have unique IDs and finite 3D geometry with UVs", () => {
  assert.equal(assets.length, 100);
  assert.equal(new Set(assets.map(asset => asset.id)).size, assets.length);
  assert.equal(new Set(assets.map(asset => asset.category)).size, 7);
  for (const asset of assets) {
    const model = buildAsset(asset);
    try {
      const size = new Box3().setFromObject(model).getSize(new Vector3());
      assert(size.toArray().every(value => Number.isFinite(value) && value > .05), asset.name);
      assert(model.children.every(mesh => mesh.geometry.getAttribute("uv") && mesh.material.isMeshStandardMaterial));
    } finally {
      disposeModel([model]);
    }
  }
});
