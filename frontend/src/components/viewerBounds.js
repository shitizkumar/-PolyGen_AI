import { Box3, Vector3 } from "three";

export function fitModel(object) {
  const bounds = new Box3().setFromObject(object);
  const size = bounds.getSize(new Vector3());
  const maxDimension = Math.max(size.x, size.y, size.z);
  if (!Number.isFinite(maxDimension) || maxDimension <= 0) {
    throw new Error("The model has no usable geometry.");
  }
  return { center: bounds.getCenter(new Vector3()), scale: 2.8 / maxDimension };
}
