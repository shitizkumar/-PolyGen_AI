import { useEffect, useLayoutEffect, useState } from "react";
import { useThree } from "@react-three/fiber";
import { PMREMGenerator } from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { disposeModel } from "./modelResources";
import { fitModel } from "./viewerBounds";

function prepareMaterials(scene, copies) {
  function prepare(original) {
    if (copies.has(original)) return copies.get(original);
    if (!original.isMeshStandardMaterial) return original;
    const copy = original.clone();
    copies.set(original, copy);
    return copy;
  }

  scene.traverse((object) => {
    if (!object.isMesh) return;
    object.material = Array.isArray(object.material)
      ? object.material.map(prepare)
      : prepare(object.material);
  });
}

function installLighting(gl, scene) {
  const room = new RoomEnvironment();
  const generator = new PMREMGenerator(gl);
  let environment;
  try {
    environment = generator.fromScene(room);
  } finally {
    room.dispose();
    generator.dispose();
  }
  const previous = scene.environment;
  scene.environment = environment.texture;
  return () => {
    scene.environment = previous;
    environment.dispose();
  };
}

function MaterialLighting() {
  const { gl, scene, invalidate } = useThree();
  useLayoutEffect(() => {
    const dispose = installLighting(gl, scene);
    invalidate();
    return dispose;
  }, [gl, scene, invalidate]);
}

function applyAdjustments(originals, adjustments) {
  let index = 0;
  for (const [original, copy] of originals) {
    const values = adjustments[index++];
    copy.color.copy(original.color);
    if (values?.color) copy.color.set(values.color);
    copy.roughness = values?.roughness ?? original.roughness;
    copy.metalness = values?.metalness ?? original.metalness;
    copy.normalScale.copy(original.normalScale).multiplyScalar(values?.normalStrength ?? 1);
  }
}

export default function GlbModel({ url, onMaterials, adjustments, onExportScene }) {
  const invalidate = useThree((state) => state.invalidate);
  const [model, setModel] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    const controller = new AbortController();
    const originals = new Map();
    let gltf;

    async function load() {
      try {
        const resourceUrl = new URL(url, document.baseURI);
        const response = await fetch(resourceUrl, { signal: controller.signal });
        if (!response.ok) throw new Error(`GLB request failed (${response.status}).`);
        const bytes = await response.arrayBuffer();
        if (controller.signal.aborted) return;
        const base = resourceUrl.protocol === "blob:" ? document.baseURI : new URL(".", resourceUrl).href;
        gltf = await new GLTFLoader().parseAsync(bytes, base);
        if (controller.signal.aborted) {
          disposeModel(gltf.scenes);
          return;
        }
        const { center, scale } = fitModel(gltf.scene);
        prepareMaterials(gltf.scene, originals);
        const useEnvironment = [...originals.keys()].some((material) =>
          material.metalness > 0 || material.metalnessMap || material.userData.polygenMapSources);
        setModel({ scene: gltf.scene, center: center.negate(), scale, originals, useEnvironment });
        onMaterials([...originals.keys()]);
      } catch (cause) {
        if (!controller.signal.aborted) setError(cause);
      }
    }

    load();
    return () => {
      controller.abort();
      if (gltf) disposeModel(gltf.scenes, originals.keys());
    };
  }, [url, onMaterials]);

  useLayoutEffect(() => {
    if (!model) return;
    applyAdjustments(model.originals, adjustments);
    onExportScene?.(model.scene);
    invalidate();
    return () => {
      onExportScene?.(null);
    };
  }, [model, adjustments, invalidate, onExportScene]);

  if (error) throw error;
  if (!model) return null;

  return (
    <group scale={model.scale}>
      {model.useEnvironment && <MaterialLighting />}
      <group position={model.center}>
        <primitive object={model.scene} />
      </group>
    </group>
  );
}
