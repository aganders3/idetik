import { vec3 } from "gl-matrix";
import type { Camera } from "../objects/cameras/camera";
import type { PerspectiveCamera } from "../objects/cameras/perspective_camera";
import type { OrthographicCamera } from "../objects/cameras/orthographic_camera";

/**
 * How large a pixel is at each point of a view, for picking volume LODs.
 *
 * The pixel's world size is `a * clipW + b`, where `clipW = dot(dir, p - eye)`
 * is the distance along the view direction. `clipW` is affine in `p`, so the
 * places wanting each LOD are slabs between planes parallel to the near
 * plane.
 */
export type VolumeLodField = {
  eye: vec3;
  dir: vec3;
  a: number;
  b: number;
};

export function volumeLodField(
  camera: Camera,
  bufferHeightPx: number
): VolumeLodField {
  const m = camera.viewMatrix;
  const dir = vec3.fromValues(-m[2], -m[6], -m[10]);
  vec3.normalize(dir, dir);
  const eye = vec3.clone(camera.position);
  if (camera.type === "PerspectiveCamera") {
    const fov = ((camera as PerspectiveCamera).fov * Math.PI) / 180;
    return { eye, dir, a: (2 * Math.tan(fov / 2)) / bufferHeightPx, b: 0 };
  }
  const height = (camera as OrthographicCamera).viewportSize[1];
  return { eye, dir, a: 0, b: Math.abs(height) / bufferHeightPx };
}

/**
 * The `clipW` where each LOD of `scales` (finest first, world units per
 * voxel) starts being wanted: the coarsest LOD whose voxels are no larger
 * than a pixel times `2^bias`. The first entry is `-Infinity`.
 */
export function levelStartDepths(
  field: VolumeLodField,
  scales: readonly number[],
  bias: number
): number[] {
  const f = 2 ** bias;
  return scales.map((scale, i) => {
    if (i === 0) return -Infinity;
    if (field.a > 0) return (scale / f - field.b) / field.a;
    return field.b * f >= scale ? -Infinity : Infinity;
  });
}

/** The range of `clipW` over a world box, from its corners. */
export function clipWRange(
  field: VolumeLodField,
  min: vec3,
  max: vec3
): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < 8; i++) {
    let w = 0;
    for (let axis = 0; axis < 3; axis++) {
      const p = i & (1 << axis) ? max[axis] : min[axis];
      w += field.dir[axis] * (p - field.eye[axis]);
    }
    lo = Math.min(lo, w);
    hi = Math.max(hi, w);
  }
  return [lo, hi];
}
