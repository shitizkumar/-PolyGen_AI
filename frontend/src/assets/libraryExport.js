import { GLTFExporter } from "three/addons/exporters/GLTFExporter.js";
import { buildAsset } from "./library";
import { disposeModel } from "../components/modelResources";

export async function makeAssetGlb(asset) {
  const model = buildAsset(asset);
  try {
    const bytes = await new GLTFExporter().parseAsync(model, { binary: true });
    return new Blob([bytes], { type: "model/gltf-binary" });
  } finally {
    disposeModel([model]);
  }
}
