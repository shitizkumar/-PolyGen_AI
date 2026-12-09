import { lazy, Suspense, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei/core/OrbitControls.js";
import MaterialInspector from "./MaterialInspector";

const ObjModel = lazy(() => import("./ObjModel"));
const GlbModel = lazy(() => import("./GlbModel"));
const CAMERA = { position: [0, 1, 5], fov: 45 };

function SampleModel() {
  return (
    <mesh>
      <torusKnotGeometry args={[1, 0.3, 128, 16]} />
      <meshStandardMaterial
        color="#8b7cff"
        metalness={0.5}
        roughness={0.3}
      />
    </mesh>
  );
}

export default function ModelViewer({ objSource = null, glbUrl = null }) {
  const controlsRef = useRef(null);
  const [autoRotate, setAutoRotate] = useState(false);
  const [materials, setMaterials] = useState(null);
  const [adjustments, setAdjustments] = useState({});

  return (
    <>
      <div className="viewer model-viewer">
        <div className="viewer-toolbar">
          <button
            type="button"
            onClick={() => controlsRef.current?.reset()}
          >
            Reset View
          </button>

          <button
            type="button"
            aria-pressed={autoRotate}
            onClick={() => setAutoRotate((value) => !value)}
          >
            {autoRotate ? "Stop Rotation" : "Auto Rotate"}
          </button>
        </div>

        <Canvas frameloop={autoRotate ? "always" : "demand"} camera={CAMERA}>
          <color attach="background" args={["#101827"]} />
          <ambientLight intensity={1.5} />
          <directionalLight position={[4, 6, 5]} intensity={2.5} />
          <directionalLight position={[-4, 2, -3]} intensity={1} />

          <Suspense fallback={null}>
            {glbUrl ? (
              <GlbModel url={glbUrl} onMaterials={setMaterials} adjustments={adjustments} />
            ) : objSource ? (
              <ObjModel source={objSource} />
            ) : (
              <SampleModel />
            )}
          </Suspense>

          <OrbitControls
            ref={controlsRef}
            makeDefault
            autoRotate={autoRotate}
            autoRotateSpeed={1.5}
            enableRotate
            enableZoom
            enablePan
            enableDamping
            dampingFactor={0.08}
            minDistance={1.5}
            maxDistance={20}
          />
        </Canvas>
      </div>
      {glbUrl && (materials ? (
        <MaterialInspector materials={materials} adjustments={adjustments} setAdjustments={setAdjustments} />
      ) : <p role="status">Loading GLB materials…</p>)}
    </>
  );
}
