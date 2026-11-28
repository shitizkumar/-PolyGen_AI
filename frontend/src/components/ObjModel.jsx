import { useMemo } from "react";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { MeshStandardMaterial } from "three";
import { fitModel } from "./viewerBounds";

export default function ObjModel({ source }) {
  const model = useMemo(() => {
    const object = new OBJLoader().parse(source);

    const { center, scale } = fitModel(object);
    object.position.sub(center);

    object.traverse((child) => {
      if (child.isMesh) {
        child.material = new MeshStandardMaterial({
          color: "#a5b4fc",
          metalness: 0.2,
          roughness: 0.65,
          side: 2,
        });
      }
    });

    return {
      object,
      scale,
    };
  }, [source]);

  return (
    <primitive
      object={model.object}
      scale={model.scale}
    />
  );
}
