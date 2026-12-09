import { useLayoutEffect, useRef } from "react";
import { useThree } from "@react-three/fiber";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { DoubleSide, MeshStandardMaterial } from "three";
import { disposeModel } from "./modelResources";
import { fitModel } from "./viewerBounds";

export default function ObjModel({ source }) {
  const groupRef = useRef(null);
  const invalidate = useThree((state) => state.invalidate);
  useLayoutEffect(() => {
    const group = groupRef.current;
    const object = new OBJLoader().parse(source);
    const originals = new Set();
    try {
      const { center, scale } = fitModel(object);
      const preview = new MeshStandardMaterial({
        color: "#a5b4fc",
        metalness: 0.2,
        roughness: 0.65,
        side: DoubleSide,
      });
      object.traverse((child) => {
        if (!child.isMesh) return;
        for (const material of [child.material].flat()) originals.add(material);
        child.material = preview;
      });
      if (!originals.size) preview.dispose();
      object.position.sub(center);
      group.scale.setScalar(scale);
      group.add(object);
      invalidate();
    } catch (error) {
      disposeModel([object], originals);
      throw error;
    }
    return () => {
      group.remove(object);
      disposeModel([object], originals);
    };
  }, [source, invalidate]);

  return <group ref={groupRef} />;
}
