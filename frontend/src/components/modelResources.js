export function disposeModel(scenes, extraMaterials = []) {
  const materials = new Set(extraMaterials);
  const geometries = new Set();
  const textures = new Set();
  const bitmaps = new Set();
  const skeletons = new Set();

  for (const scene of scenes) {
    scene.traverse((object) => {
      if (object.geometry) geometries.add(object.geometry);
      if (object.material) [object.material].flat().forEach((material) => materials.add(material));
      if (object.skeleton) skeletons.add(object.skeleton);
      if (object.isInstancedMesh) object.dispose();
    });
  }

  for (const material of materials) {
    for (const value of Object.values(material)) {
      if (value?.isTexture) textures.add(value);
    }
    material.dispose();
  }
  for (const texture of textures) {
    if (typeof ImageBitmap !== "undefined" && texture.image instanceof ImageBitmap) {
      bitmaps.add(texture.image);
    }
    texture.dispose();
  }
  for (const bitmap of bitmaps) bitmap.close();
  for (const geometry of geometries) geometry.dispose();
  for (const skeleton of skeletons) skeleton.dispose();
}
