import type { SourceDimensionMap } from "./chunk";

export type SpatialExtent = { x: number; y: number; z: number };

// How a source's chunks are cut into bricks, the unit of residency and upload.
// Applied to every spatial axis at every LOD.
export type BrickShapeOptions = {
  // A chunk axis shorter than this is merged with its neighbours, in whole
  // chunks, until it reaches at least this many voxels.
  minEdge?: number;
  // A chunk axis longer than this is split into equal parts no longer than it.
  maxEdge?: number;
};

export function brickShapes(
  dimensions: SourceDimensionMap,
  options: BrickShapeOptions = {}
): SpatialExtent[] {
  const minEdge = options.minEdge ?? 1;
  const maxEdge = options.maxEdge ?? Infinity;
  const edge = (axis: "x" | "y" | "z", lod: number) => {
    const d = dimensions[axis]?.lods[lod];
    if (!d) return 1;
    let e = d.chunkSize;
    if (e < minEdge) e *= Math.ceil(minEdge / e);
    if (e > maxEdge) e = Math.ceil(e / Math.ceil(e / maxEdge));
    return Math.min(e, d.size);
  };
  const shapes: SpatialExtent[] = [];
  for (let lod = 0; lod < dimensions.numLods; ++lod) {
    shapes.push({ x: edge("x", lod), y: edge("y", lod), z: edge("z", lod) });
  }
  return shapes;
}
