import { describe, expect, test } from "vitest";
import {
  ChunkCache,
  SourceChunkLru,
  extractChunkData,
} from "@/data/chunk_cache";
import type {
  ChunkLoader,
  SourceChunk,
  SourceDimensionMap,
} from "@/data/chunk";
import { clipToArray } from "@/data/ome_zarr/chunk_processing";
import { makeChunk } from "./helpers";

const lod = (size: number, chunkSize: number) => [
  { size, chunkSize, scale: 1, translation: 0 },
];

// t, c, z, y, x with two channels per source chunk.
const dims: SourceDimensionMap = {
  t: { name: "t", index: 0, lods: lod(1, 1) },
  c: { name: "c", index: 1, lods: lod(2, 2) },
  z: { name: "z", index: 2, lods: lod(2, 2) },
  y: { name: "y", index: 3, lods: lod(2, 2) },
  x: { name: "x", index: 4, lods: lod(3, 3) },
  numLods: 1,
};
const shape = { x: 3, y: 2, z: 2, c: 1 };

function sourceChunk(): SourceChunk {
  return {
    data: Uint16Array.from({ length: 24 }, (_, i) => i),
    shape: [1, 2, 2, 2, 3],
  };
}

function makeLoader() {
  const calls: { signal: AbortSignal; resolve: () => void }[] = [];
  const loader: ChunkLoader = {
    getSourceDimensionMap: () => dims,
    getBytesPerElement: () => 2,
    loadSourceChunk: (_lod, _index, signal) =>
      new Promise((resolve) =>
        calls.push({ signal, resolve: () => resolve(sourceChunk()) })
      ),
  };
  return { loader, calls };
}

describe("extractChunkData", () => {
  test("selects a channel as a view of the source chunk", () => {
    const source = sourceChunk();
    const chunk = makeChunk({ shape, chunkIndex: { c: 1 } });
    const data = extractChunkData(source, dims, chunk);
    expect(data.buffer).toBe(source.data.buffer);
    expect(Array.from(data)).toEqual(
      Array.from({ length: 12 }, (_, i) => 12 + i)
    );
  });

  test("copies when the channel axis is innermost", () => {
    const cLast: SourceDimensionMap = {
      z: { name: "z", index: 0, lods: lod(2, 2) },
      y: { name: "y", index: 1, lods: lod(2, 2) },
      x: { name: "x", index: 2, lods: lod(3, 3) },
      c: { name: "c", index: 3, lods: lod(2, 2) },
      numLods: 1,
    };
    const source = {
      data: Uint16Array.from({ length: 24 }, (_, i) => i),
      shape: [2, 2, 3, 2],
    };
    const chunk = makeChunk({ shape, chunkIndex: { c: 1 } });
    const data = extractChunkData(source, cLast, chunk);
    expect(Array.from(data)).toEqual(
      Array.from({ length: 12 }, (_, i) => 2 * i + 1)
    );
  });
});

describe("clipToArray", () => {
  test("clips an edge chunk to the array bounds", () => {
    const data = Uint8Array.from({ length: 16 }, (_, i) => i);
    const clipped = clipToArray(data, [4, 4], [4, 1], [1, 0], [6, 3]);
    expect(clipped.shape).toEqual([2, 3]);
    expect(Array.from(clipped.data)).toEqual([0, 1, 2, 4, 5, 6]);
  });
});

describe("ChunkCache", () => {
  test("channels sharing a source chunk share one request", async () => {
    const { loader, calls } = makeLoader();
    const cache = new ChunkCache(loader, new SourceChunkLru(1 << 20));
    const c0 = cache.loadChunkData(
      makeChunk({ shape, chunkIndex: { c: 0 } }),
      new AbortController().signal
    );
    const c1 = cache.loadChunkData(
      makeChunk({ shape, chunkIndex: { c: 1 } }),
      new AbortController().signal
    );
    expect(calls.length).toBe(1);
    calls[0].resolve();
    expect((await c0)[0]).toBe(0);
    expect((await c1)[0]).toBe(12);

    await cache.loadChunkData(
      makeChunk({ shape }),
      new AbortController().signal
    );
    expect(calls.length).toBe(1);
  });

  test("a shared request is cancelled only when every waiter cancels", async () => {
    const { loader, calls } = makeLoader();
    const cache = new ChunkCache(loader, new SourceChunkLru(0));
    const a = new AbortController();
    const b = new AbortController();
    const pa = cache.loadChunkData(
      makeChunk({ shape, chunkIndex: { c: 0 } }),
      a.signal
    );
    const pb = cache.loadChunkData(
      makeChunk({ shape, chunkIndex: { c: 1 } }),
      b.signal
    );
    a.abort();
    await expect(pa).rejects.toThrow();
    expect(calls[0].signal.aborted).toBe(false);
    b.abort();
    await expect(pb).rejects.toThrow();
    expect(calls[0].signal.aborted).toBe(true);
  });
});
