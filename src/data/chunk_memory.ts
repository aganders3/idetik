import { Chunk, ChunkData } from "./chunk";
import type { TextureRegion } from "../objects/textures/texture_3d";

// Running totals for CPU-resident chunk voxel data. All mutations of
// `chunk.data` must route through setChunkData/clearChunkData so these stay
// accurate. Module-level (not per-store) because chunk loaders are created
// per-source and have no back-reference to their store; this means the totals
// are summed across all Idetik instances in the page, which is fine for the
// single-instance debug/instrumentation use case.

let cpuChunkBytes = 0;
let cpuChunkCount = 0;

export function setChunkData(chunk: Chunk, data: ChunkData): void {
  forget(chunk);
  chunk.data = data;
  cpuChunkBytes += data.byteLength;
  cpuChunkCount += 1;
}

// Regions point into cached source chunks; count the bytes they will upload.
export function setChunkRegions(chunk: Chunk, regions: TextureRegion[]): void {
  forget(chunk);
  chunk.regions = regions;
  cpuChunkBytes += regionBytes(regions);
  cpuChunkCount += 1;
}

function regionBytes(regions: TextureRegion[]): number {
  let bytes = 0;
  for (const { data, size } of regions) {
    bytes += size.x * size.y * size.z * data.BYTES_PER_ELEMENT;
  }
  return bytes;
}

export function clearChunkData(chunk: Chunk): void {
  forget(chunk);
  chunk.texture?.releaseCpuData();
}

function forget(chunk: Chunk): void {
  if (chunk.data) {
    cpuChunkBytes -= chunk.data.byteLength;
    cpuChunkCount -= 1;
  }
  if (chunk.regions) {
    cpuChunkBytes -= regionBytes(chunk.regions);
    cpuChunkCount -= 1;
  }
  chunk.data = undefined;
  chunk.regions = undefined;
}

export function chunkMemoryStats() {
  return { cpuChunkBytes, cpuChunkCount };
}
