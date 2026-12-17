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

type Pending = {
  key: string;
  promise: Promise<DecodedChunk>;
  controller: AbortController;
  waiters: number;
};

// Decoded chunks of every source, least recently used first, bounded by one
// byte budget. Holding a decoded chunk after its brick is uploaded makes
// reloading it after GPU eviction free.
export class DecodedChunkLru {
  public capacityBytes: number;
  private readonly entries_ = new Map<string, DecodedChunk>();
  private bytes_ = 0;

  constructor(capacityBytes: number) {
    this.capacityBytes = capacityBytes;
  }

  public get bytes(): number {
    return this.bytes_;
  }

  public get size(): number {
    return this.entries_.size;
  }

  public get(key: string): DecodedChunk | undefined {
    const decoded = this.entries_.get(key);
    if (decoded) {
      this.entries_.delete(key);
      this.entries_.set(key, decoded);
    }
    return decoded;
  }

  public set(key: string, decoded: DecodedChunk): void {
    if (decoded.data.byteLength > this.capacityBytes) return;
    this.delete(key);
    this.entries_.set(key, decoded);
    this.bytes_ += decoded.data.byteLength;
    for (const [id, entry] of this.entries_) {
      if (this.bytes_ <= this.capacityBytes) return;
      this.bytes_ -= entry.data.byteLength;
      this.entries_.delete(id);
    }
  }

  public deletePrefix(prefix: string): void {
    for (const key of [...this.entries_.keys()]) {
      if (key.startsWith(prefix)) this.delete(key);
    }
  }

  private delete(key: string): void {
    const old = this.entries_.get(key);
    if (!old) return;
    this.bytes_ -= old.data.byteLength;
    this.entries_.delete(key);
  }
}

let nextCacheId = 0;

export type ChunkCacheStats = {
  fetches: number;
  hits: number;
  merged: number;
  bytes: number;
  entries: number;
};

// Source chunks of one source, fetched and decoded once. Concurrent requests
// for the same chunk share one fetch, which is cancelled only when every
// requester has gone away. Decoded chunks go to the shared LRU.
export class ChunkCache {
  private readonly loader_: ChunkLoader;
  private readonly dimensions_: SourceDimensionMap;
  private readonly lru_: DecodedChunkLru;
  private readonly prefix_ = `${nextCacheId++}:`;
  private readonly pending_ = new Map<string, Pending>();
  private readonly stats_ = { fetches: 0, hits: 0, merged: 0 };

  constructor(
    loader: ChunkLoader,
    dimensions: SourceDimensionMap,
    lru: DecodedChunkLru
  ) {
    this.loader_ = loader;
    this.dimensions_ = dimensions;
    this.lru_ = lru;
  }

  public get stats(): ChunkCacheStats {
    return {
      ...this.stats_,
      bytes: this.lru_.bytes,
      entries: this.lru_.size,
    };
  }

  public dispose(): void {
    for (const p of this.pending_.values()) p.controller.abort();
    this.pending_.clear();
    this.lru_.deletePrefix(this.prefix_);
  }

  public chunkShape(lod: number) {
    return {
      x: this.dimensions_.x.lods[lod].chunkSize,
      y: this.dimensions_.y.lods[lod].chunkSize,
      z: this.dimensions_.z?.lods[lod].chunkSize ?? 1,
    };
  }

  public async get(key: ChunkKey, signal: AbortSignal): Promise<DecodedChunk> {
    const id = `${this.prefix_}${key.lod}/${key.t}/${key.c}/${key.z}/${key.y}/${key.x}`;
    const decoded = this.lru_.get(id);
    if (decoded) {
      this.stats_.hits++;
      return decoded;
    }
    let entry = this.pending_.get(id);
    if (entry) {
      this.stats_.merged++;
    } else {
      this.stats_.fetches++;
      const controller = new AbortController();
      entry = { key: id, waiters: 0, controller, promise: undefined! };
      entry.promise = this.fetch(entry, key);
      this.pending_.set(id, entry);
    }
    return this.wait(entry, signal);
  }

  private async wait(
    entry: Pending,
    signal: AbortSignal
  ): Promise<DecodedChunk> {
    entry.waiters++;
    const onAbort = () => {
      entry.waiters--;
      if (entry.waiters === 0 && this.pending_.get(entry.key) === entry) {
        entry.controller.abort();
        this.pending_.delete(entry.key);
      }
    };
    signal.addEventListener("abort", onAbort, { once: true });
    try {
      const decoded = await entry.promise;
      if (signal.aborted) throw new Error("Operation was canceled");
      return decoded;
    } finally {
      signal.removeEventListener("abort", onAbort);
      if (!signal.aborted) entry.waiters--;
    }
  }

  private async fetch(entry: Pending, key: ChunkKey): Promise<DecodedChunk> {
    const desc = this.describe(key);
    try {
      await this.loader_.loadChunkData(desc, entry.controller.signal);
    } finally {
      if (this.pending_.get(entry.key) === entry) {
        this.pending_.delete(entry.key);
      }
    }
    const decoded = { data: desc.data!, shape: desc.shape };
    clearChunkData(desc);
    if (!entry.controller.signal.aborted) this.lru_.set(entry.key, decoded);
    return decoded;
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
