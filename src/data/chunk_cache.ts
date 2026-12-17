import {
  Chunk,
  ChunkData,
  ChunkDataConstructor,
  ChunkLoader,
  SourceChunk,
  SourceDimensionMap,
} from "./chunk";

// Decoded source chunks of every source, least recently used first, bounded by
// one byte budget. Holding a source chunk after its chunks are uploaded makes
// reloading them after GPU eviction free.
export class SourceChunkLru {
  private readonly capacityBytes_: number;
  private readonly entries_ = new Map<string, SourceChunk>();
  private bytes_ = 0;

  constructor(capacityBytes: number) {
    this.capacityBytes_ = capacityBytes;
  }

  public get bytes(): number {
    return this.bytes_;
  }

  public get size(): number {
    return this.entries_.size;
  }

  public get(key: string): SourceChunk | undefined {
    const entry = this.entries_.get(key);
    if (entry) {
      this.entries_.delete(key);
      this.entries_.set(key, entry);
    }
    return entry;
  }

  public set(key: string, entry: SourceChunk): void {
    this.delete(key);
    if (entry.data.byteLength > this.capacityBytes_) return;
    this.entries_.set(key, entry);
    this.bytes_ += entry.data.byteLength;
    for (const oldest of this.entries_.keys()) {
      if (this.bytes_ <= this.capacityBytes_) return;
      this.delete(oldest);
    }
  }

  private delete(key: string): void {
    const entry = this.entries_.get(key);
    if (!entry) return;
    this.bytes_ -= entry.data.byteLength;
    this.entries_.delete(key);
  }
}

type Pending = {
  key: string;
  promise: Promise<SourceChunk>;
  controller: AbortController;
  waiters: number;
};

let nextCacheId = 0;

// Source chunks of one source, each fetched and decoded once. Chunks that
// share a source chunk, such as the channels of a zarr chunk that spans
// several channels, share one request. The request is cancelled only when
// every chunk waiting on it is cancelled.
export class ChunkCache {
  private readonly loader_: ChunkLoader;
  private readonly dimensions_: SourceDimensionMap;
  private readonly lru_: SourceChunkLru;
  private readonly prefix_ = `${nextCacheId++}:`;
  private readonly pending_ = new Map<string, Pending>();

  constructor(loader: ChunkLoader, lru: SourceChunkLru) {
    this.loader_ = loader;
    this.dimensions_ = loader.getSourceDimensionMap();
    this.lru_ = lru;
  }

  public async loadChunkData(
    chunk: Chunk,
    signal: AbortSignal
  ): Promise<ChunkData> {
    const index = sourceChunkIndex(this.dimensions_, chunk);
    const source = await this.get(chunk.lod, index, signal);
    return extractChunkData(source, this.dimensions_, chunk);
  }

  private get(
    lod: number,
    index: number[],
    signal: AbortSignal
  ): Promise<SourceChunk> {
    const key = `${this.prefix_}${lod}/${index.join(",")}`;
    const cached = this.lru_.get(key);
    if (cached) return Promise.resolve(cached);

    let pending = this.pending_.get(key);
    if (!pending) {
      const controller = new AbortController();
      pending = { key, waiters: 0, controller, promise: undefined! };
      pending.promise = this.fetch(pending, lod, index);
      this.pending_.set(key, pending);
    }
    return this.wait(pending, signal);
  }

  private async fetch(
    pending: Pending,
    lod: number,
    index: number[]
  ): Promise<SourceChunk> {
    try {
      const source = await this.loader_.loadSourceChunk(
        lod,
        index,
        pending.controller.signal
      );
      if (!pending.controller.signal.aborted) {
        this.lru_.set(pending.key, source);
      }
      return source;
    } finally {
      if (this.pending_.get(pending.key) === pending) {
        this.pending_.delete(pending.key);
      }
    }
  }

  // Rejects as soon as `signal` aborts, even while other chunks still wait on
  // the shared request, so a cancelled chunk frees its queue slot at once.
  private wait(pending: Pending, signal: AbortSignal): Promise<SourceChunk> {
    if (signal.aborted) return Promise.reject(signal.reason);
    pending.waiters++;
    return new Promise((resolve, reject) => {
      const onAbort = () => {
        pending.waiters--;
        if (
          pending.waiters === 0 &&
          this.pending_.get(pending.key) === pending
        ) {
          pending.controller.abort();
          this.pending_.delete(pending.key);
        }
        reject(signal.reason);
      };
      signal.addEventListener("abort", onAbort, { once: true });
      const settle = () => {
        signal.removeEventListener("abort", onAbort);
        if (!signal.aborted) pending.waiters--;
        return !signal.aborted;
      };
      pending.promise.then(
        (source) => settle() && resolve(source),
        (error) => settle() && reject(error)
      );
    });
  }
}

// The index, in source axis order, of the source chunk holding `chunk`.
export function sourceChunkIndex(
  dimensions: SourceDimensionMap,
  chunk: Chunk
): number[] {
  const index: number[] = [];
  for (const axis of ["x", "y", "z", "c", "t"] as const) {
    const dimension = dimensions[axis];
    if (!dimension) continue;
    const chunkSize = dimension.lods[chunk.lod].chunkSize;
    // Chunks have size 1 in c and t, so their index is an element index.
    index[dimension.index] =
      axis === "c" || axis === "t"
        ? Math.floor(chunk.chunkIndex[axis] / chunkSize)
        : chunk.chunkIndex[axis];
  }
  for (let i = 0; i < index.length; i++) index[i] ??= 0;
  return index;
}

// The data of `chunk`, one channel and timepoint of `source`. When c and t
// come before the spatial axes, as OME-Zarr requires, this is a view of the
// source chunk with no copy.
export function extractChunkData(
  source: SourceChunk,
  dimensions: SourceDimensionMap,
  chunk: Chunk
): ChunkData {
  const { data, shape } = source;
  const stride = new Array<number>(shape.length);
  let size = 1;
  for (let i = shape.length - 1; i >= 0; i--) {
    stride[i] = size;
    size *= shape[i];
  }

  let base = 0;
  for (const axis of ["c", "t"] as const) {
    const dimension = dimensions[axis];
    if (!dimension) continue;
    const chunkSize = dimension.lods[chunk.lod].chunkSize;
    base += (chunk.chunkIndex[axis] % chunkSize) * stride[dimension.index];
  }

  const x = dimensions.x.index;
  const y = dimensions.y.index;
  const z = dimensions.z?.index;
  const nx = shape[x];
  const ny = shape[y];
  const nz = z === undefined ? 1 : shape[z];
  if (nx !== chunk.shape.x || ny !== chunk.shape.y || nz !== chunk.shape.z) {
    throw new Error(
      `Source chunk shape ${JSON.stringify(shape)} does not match chunk shape ${JSON.stringify(chunk.shape)}`
    );
  }

  const length = nx * ny * nz;
  const sz = z === undefined ? 0 : stride[z];
  const contiguous =
    stride[x] === 1 && stride[y] === nx && (nz === 1 || sz === nx * ny);
  if (contiguous) {
    return length === data.length ? data : data.subarray(base, base + length);
  }

  const out = new (data.constructor as ChunkDataConstructor)(length);
  let offset = 0;
  for (let k = 0; k < nz; k++) {
    for (let j = 0; j < ny; j++) {
      const start = base + k * sz + j * stride[y];
      for (let i = 0; i < nx; i++) out[offset++] = data[start + i * stride[x]];
    }
  }
  return out;
}
