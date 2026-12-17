import { Chunk, ChunkData, ChunkLoader, SourceDimensionMap } from "./chunk";
import { clearChunkData } from "./chunk_memory";

export type ChunkKey = {
  lod: number;
  t: number;
  c: number;
  z: number;
  y: number;
  x: number;
};

export type DecodedChunk = {
  data: ChunkData;
  shape: { x: number; y: number; z: number };
};

type Entry = {
  key: string;
  decoded?: DecodedChunk;
  pending?: Promise<DecodedChunk>;
  controller?: AbortController;
  waiters: number;
};

export type ChunkCacheStats = {
  fetches: number;
  hits: number;
  merged: number;
  bytes: number;
  entries: number;
};

// Source chunks, fetched and decoded once. Concurrent requests for the same
// chunk share one fetch, which is cancelled only when every requester has
// gone away. Decoded chunks stay in an LRU bounded by `capacityBytes`.
export class ChunkCache {
  public capacityBytes: number;
  private readonly loader_: ChunkLoader;
  private readonly dimensions_: SourceDimensionMap;
  // Map iteration order doubles as LRU order for decoded entries.
  private readonly entries_ = new Map<string, Entry>();
  private bytes_ = 0;
  private readonly stats_ = { fetches: 0, hits: 0, merged: 0 };

  constructor(
    loader: ChunkLoader,
    dimensions: SourceDimensionMap,
    capacityBytes: number
  ) {
    this.loader_ = loader;
    this.dimensions_ = dimensions;
    this.capacityBytes = capacityBytes;
  }

  public get stats(): ChunkCacheStats {
    return {
      ...this.stats_,
      bytes: this.bytes_,
      entries: this.entries_.size,
    };
  }

  public chunkShape(lod: number) {
    return {
      x: this.dimensions_.x.lods[lod].chunkSize,
      y: this.dimensions_.y.lods[lod].chunkSize,
      z: this.dimensions_.z?.lods[lod].chunkSize ?? 1,
    };
  }

  public async get(key: ChunkKey, signal: AbortSignal): Promise<DecodedChunk> {
    const id = `${key.lod}/${key.t}/${key.c}/${key.z}/${key.y}/${key.x}`;
    let entry = this.entries_.get(id);
    if (entry?.decoded) {
      this.stats_.hits++;
      this.entries_.delete(id);
      this.entries_.set(id, entry);
      return entry.decoded;
    }
    if (entry?.pending) {
      this.stats_.merged++;
    } else {
      this.stats_.fetches++;
      entry = { key: id, waiters: 0, controller: new AbortController() };
      entry.pending = this.fetch(entry, key);
      this.entries_.set(id, entry);
    }
    return this.wait(entry, signal);
  }

  private async wait(entry: Entry, signal: AbortSignal): Promise<DecodedChunk> {
    entry.waiters++;
    const onAbort = () => {
      entry.waiters--;
      if (entry.waiters === 0 && entry.pending) {
        entry.controller?.abort();
        this.entries_.delete(entry.key);
      }
    };
    signal.addEventListener("abort", onAbort, { once: true });
    try {
      const decoded = await entry.pending!;
      if (signal.aborted) throw new Error("Operation was canceled");
      return decoded;
    } finally {
      signal.removeEventListener("abort", onAbort);
      if (!signal.aborted) entry.waiters--;
    }
  }

  private async fetch(entry: Entry, key: ChunkKey): Promise<DecodedChunk> {
    const desc = this.describe(key);
    try {
      await this.loader_.loadChunkData(desc, entry.controller!.signal);
    } catch (error) {
      this.entries_.delete(entry.key);
      throw error;
    }
    const decoded = { data: desc.data!, shape: desc.shape };
    clearChunkData(desc);
    entry.pending = undefined;
    entry.controller = undefined;
    entry.decoded = decoded;
    this.bytes_ += decoded.data.byteLength;
    this.evict();
    return decoded;
  }

  private evict(): void {
    for (const [id, entry] of this.entries_) {
      if (this.bytes_ <= this.capacityBytes) return;
      if (!entry.decoded) continue;
      this.bytes_ -= entry.decoded.data.byteLength;
      this.entries_.delete(id);
    }
  }

  // A chunk-shaped descriptor so the existing loaders can fetch it.
  private describe(key: ChunkKey): Chunk {
    const { lod, t, c, z, y, x } = key;
    const size = this.chunkShape(lod);
    const xLod = this.dimensions_.x.lods[lod];
    const yLod = this.dimensions_.y.lods[lod];
    const zLod = this.dimensions_.z?.lods[lod];
    return {
      state: "loading",
      lod,
      visible: false,
      prefetch: false,
      priority: null,
      orderKey: null,
      shape: {
        x: Math.min(size.x, xLod.size - x * size.x),
        y: Math.min(size.y, yLod.size - y * size.y),
        z: Math.min(size.z, (zLod?.size ?? 1) - z * size.z),
        c: 1,
      },
      rowAlignmentBytes: 1,
      chunkIndex: { x, y, z, c, t },
      scale: { x: xLod.scale, y: yLod.scale, z: zLod?.scale ?? 1 },
      offset: { x: 0, y: 0, z: 0 },
    };
  }
}
