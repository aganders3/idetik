import { describe, expect, test } from "vitest";
import {
  ChunkCache,
  LoadedChunk,
  SourceChunkLru,
  selectChannel,
} from "@/data/chunk_cache";
import { chunkShapes } from "@/data/chunking";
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

describe("selectChannel", () => {
  test("selects a channel as a view of the source chunk", () => {
    const source = sourceChunk();
    const { data } = selectChannel(
      source,
      dims,
      0,
      makeChunk({ chunkIndex: { c: 1 } }).chunkIndex
    );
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
    const { data } = selectChannel(
      source,
      cLast,
      0,
      makeChunk({ chunkIndex: { c: 1 } }).chunkIndex
    );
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

const spatial = { x: 3, y: 2, z: 2 };
const load = (
  cache: ChunkCache,
  chunk: ReturnType<typeof makeChunk>,
  signal: AbortSignal
) => cache.loadChunk(chunk, spatial, signal).then((loaded) => dataOf(loaded));
const dataOf = (loaded: LoadedChunk) => {
  if (!("data" in loaded)) throw new Error("expected data");
  return loaded.data;
};

describe("ChunkCache", () => {
  test("channels sharing a source chunk share one request", async () => {
    const { loader, calls } = makeLoader();
    const cache = new ChunkCache(loader, new SourceChunkLru(1 << 20));
    const c0 = load(
      cache,
      makeChunk({ shape, chunkIndex: { c: 0 } }),
      new AbortController().signal
    );
    const c1 = load(
      cache,
      makeChunk({ shape, chunkIndex: { c: 1 } }),
      new AbortController().signal
    );
    expect(calls.length).toBe(1);
    calls[0].resolve();
    expect((await c0)[0]).toBe(0);
    expect((await c1)[0]).toBe(12);

    await load(cache, makeChunk({ shape }), new AbortController().signal);
    expect(calls.length).toBe(1);
  });

  test("a shared request is cancelled only when every waiter cancels", async () => {
    const { loader, calls } = makeLoader();
    const cache = new ChunkCache(loader, new SourceChunkLru(0));
    const a = new AbortController();
    const b = new AbortController();
    const pa = load(
      cache,
      makeChunk({ shape, chunkIndex: { c: 0 } }),
      a.signal
    );
    const pb = load(
      cache,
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

describe("chunkShapes", () => {
  test("merges whole source chunks and splits evenly, clamped to the level", () => {
    const thin: SourceDimensionMap = {
      z: { name: "z", index: 0, lods: [...lod(10, 1), ...lod(5, 1)] },
      y: { name: "y", index: 1, lods: [...lod(300, 300), ...lod(150, 150)] },
      x: { name: "x", index: 2, lods: [...lod(1000, 512), ...lod(500, 512)] },
      numLods: 2,
    };
    expect(chunkShapes(thin, { minEdge: 8, maxEdge: 128 })).toEqual([
      { x: 128, y: 100, z: 8 },
      { x: 128, y: 75, z: 5 },
    ]);
  });
});

describe("ChunkCache.loadChunk regions", () => {
  // z, y, x of 4 x 2 x 4 with source chunks 1 x 2 x 4 (thin planes).
  const thin: SourceDimensionMap = {
    z: { name: "z", index: 0, lods: lod(4, 1) },
    y: { name: "y", index: 1, lods: lod(2, 2) },
    x: { name: "x", index: 2, lods: lod(4, 4) },
    numLods: 1,
  };
  const loader: ChunkLoader = {
    getSourceDimensionMap: () => thin,
    getBytesPerElement: () => 1,
    loadSourceChunk: async (_lod, index) => ({
      data: Uint8Array.from({ length: 8 }, (_, i) => 10 * index[0] + i),
      shape: [1, 2, 4],
    }),
  };
  const signal = new AbortController().signal;

  test("merges planes into one box per source chunk", async () => {
    const cache = new ChunkCache(loader, new SourceChunkLru(1 << 20));
    const chunk = makeChunk({
      shape: { x: 4, y: 2, z: 2 },
      chunkIndex: { z: 1 },
    });
    const loaded = await cache.loadChunk(chunk, { x: 4, y: 2, z: 2 }, signal);
    if (!("regions" in loaded)) throw new Error("expected regions");
    expect(loaded.regions.map((r) => [r.data[0], r.to.z, r.size])).toEqual([
      [20, 0, { x: 4, y: 2, z: 1 }],
      [30, 1, { x: 4, y: 2, z: 1 }],
    ]);
  });

  test("splits a source chunk into boxes without copying", async () => {
    const cache = new ChunkCache(loader, new SourceChunkLru(1 << 20));
    const chunk = makeChunk({
      shape: { x: 2, y: 2, z: 1 },
      chunkIndex: { x: 1, z: 3 },
    });
    const loaded = await cache.loadChunk(chunk, { x: 2, y: 2, z: 1 }, signal);
    if (!("regions" in loaded)) throw new Error("expected regions");
    const [region] = loaded.regions;
    expect(region.data.length).toBe(8);
    expect(region.from).toEqual({ x: 2, y: 0, z: 0 });
    expect(region.size).toEqual({ x: 2, y: 2, z: 1 });
  });
});
