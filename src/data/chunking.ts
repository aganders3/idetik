import type { SourceDimensionMap } from "./chunk";

export type SpatialShape = { x: number; y: number; z: number };

/**
 * How Idetik chunks are shaped from a source's stored chunks, per axis.
 *
 * Idetik chunks are the unit of loading, GPU residency and drawing. By default
 * they match the source chunks. Merging small source chunks means fewer,
 * larger textures and draws; splitting large ones means finer residency.
 */
export type ChunkingOptions = {
  /**
   * Merge whole source chunks along any axis shorter than this many voxels,
   * for example `8` to stack eight 1-voxel-thin planes into one chunk.
   */
  minEdge?: number;
  /** Split source chunks along any axis longer than this many voxels. */
  maxEdge?: number;
};

// Idetik chunk shape at each LOD, clamped to the level size.
export function chunkShapes(
  dimensions: SourceDimensionMap,
  options: ChunkingOptions = {}
): SpatialShape[] {
  const minEdge = options.minEdge ?? 1;
  const maxEdge = options.maxEdge ?? Infinity;
  const edge = (axis: "x" | "y" | "z", lod: number) => {
    const dimension = dimensions[axis]?.lods[lod];
    if (!dimension) return 1;
    let e = dimension.chunkSize;
    if (e < minEdge) e *= Math.ceil(minEdge / e);
    if (e > maxEdge) e = Math.ceil(e / Math.ceil(e / maxEdge));
    return Math.min(e, dimension.size);
  };
  const shapes: SpatialShape[] = [];
  for (let lod = 0; lod < dimensions.numLods; lod++) {
    shapes.push({ x: edge("x", lod), y: edge("y", lod), z: edge("z", lod) });
  }
  return shapes;
}
