import { useMemo } from "react";
import { useLoader } from "@react-three/fiber";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { fitModel } from "./viewerBounds";

export default function GlbModel({ url }) {
  const { scene } = useLoader(GLTFLoader, url);
  const { center, scale } = useMemo(() => {
    const { center, scale } = fitModel(scene);
    return { center: center.negate(), scale };
  }, [scene]);

  return (
    <group scale={scale}>
      <group position={center}>
        <primitive object={scene} />
      </group>
    </group>
  );
}
