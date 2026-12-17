import {
  Chunk,
  ChunkData,
  ChunkDataConstructor,
  ChunkLoader,
  SourceChunk,
  SourceDimensionMap,
} from "./chunk";
import type { SpatialShape } from "./chunking";
import type { TextureRegion } from "../objects/textures/texture_3d";

export type LoadedChunk = { data: ChunkData } | { regions: TextureRegion[] };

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

// Caps source chunk requests in flight across all sources. Requests start in
// the order they were made, and a queued request leaves when it is aborted.
export class RequestLimiter {
  private readonly max_: number;
  private running_ = 0;
  private readonly queue_: (() => void)[] = [];

  constructor(max: number) {
    this.max_ = Math.max(1, max);
  }

  public async run<T>(signal: AbortSignal, fn: () => Promise<T>): Promise<T> {
    if (this.running_ < this.max_) {
      this.running_++;
    } else {
      // A finishing request hands its slot straight to the next one.
      await new Promise<void>((resolve, reject) => {
        const start = () => {
          signal.removeEventListener("abort", onAbort);
          resolve();
        };
        const onAbort = () => {
          this.queue_.splice(this.queue_.indexOf(start), 1);
          reject(signal.reason);
        };
        this.queue_.push(start);
        signal.addEventListener("abort", onAbort, { once: true });
      });
    }
    try {
      return await fn();
    } finally {
      const next = this.queue_.shift();
      if (next) next();
      else this.running_--;
    }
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
  private readonly limiter_: RequestLimiter;
  private readonly prefix_ = `${nextCacheId++}:`;
  private readonly pending_ = new Map<string, Pending>();

  constructor(
    loader: ChunkLoader,
    lru: SourceChunkLru,
    limiter: RequestLimiter = new RequestLimiter(Infinity)
  ) {
    this.loader_ = loader;
    this.dimensions_ = loader.getSourceDimensionMap();
    this.lru_ = lru;
    this.limiter_ = limiter;
  }

  // Loads `chunk`, whose grid has `shape` at its LOD, from the source chunks
  // it overlaps. A chunk that is exactly one source chunk gets its data with
  // no copy; any other chunk gets the boxes to assemble on the GPU.
  public async loadChunk(
    chunk: Chunk,
    shape: SpatialShape,
    signal: AbortSignal
  ): Promise<LoadedChunk> {
    const { lod, chunkIndex } = chunk;
    const origin = {
      x: chunkIndex.x * shape.x,
      y: chunkIndex.y * shape.y,
      z: chunkIndex.z * shape.z,
    };
    const step = {
      x: this.dimensions_.x.lods[lod].chunkSize,
      y: this.dimensions_.y.lods[lod].chunkSize,
      z: this.dimensions_.z?.lods[lod].chunkSize ?? 1,
    };
    const range = (axis: "x" | "y" | "z") => [
      Math.floor(origin[axis] / step[axis]),
      Math.ceil((origin[axis] + chunk.shape[axis]) / step[axis]),
    ];
    const [x0, x1] = range("x");
    const [y0, y1] = range("y");
    const [z0, z1] = range("z");
    const positions: SpatialShape[] = [];
    for (let z = z0; z < z1; z++) {
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) positions.push({ x, y, z });
      }
    }

    const sources = await Promise.all(
      positions.map((p) =>
        this.get(lod, this.sourceIndex(lod, p, chunkIndex), signal)
      )
    );
    const channels = sources.map((source) =>
      selectChannel(source, this.dimensions_, lod, chunkIndex)
    );

    const regions: TextureRegion[] = [];
    for (let i = 0; i < positions.length; i++) {
      const { data, shape: dataShape } = channels[i];
      const at = {
        x: positions[i].x * step.x,
        y: positions[i].y * step.y,
        z: positions[i].z * step.z,
      };
      const from = { x: 0, y: 0, z: 0 };
      const to = { x: 0, y: 0, z: 0 };
      const size = { x: 0, y: 0, z: 0 };
      for (const axis of ["x", "y", "z"] as const) {
        const start = Math.max(origin[axis], at[axis]);
        const end = Math.min(
          origin[axis] + chunk.shape[axis],
          at[axis] + dataShape[axis]
        );
        from[axis] = start - at[axis];
        to[axis] = start - origin[axis];
        size[axis] = end - start;
      }
      regions.push({ data, dataShape, from, to, size });
    }

    const only = regions.length === 1 ? regions[0] : undefined;
    if (
      only &&
      only.from.x === 0 &&
      only.from.y === 0 &&
      only.from.z === 0 &&
      only.dataShape.x === chunk.shape.x &&
      only.dataShape.y === chunk.shape.y &&
      only.dataShape.z === chunk.shape.z
    ) {
      return { data: channels[0].data };
    }
    return { regions };
  }

  // Source chunk index, in source axis order, at spatial `position` holding
  // the channel and timepoint of `chunkIndex`.
  private sourceIndex(
    lod: number,
    position: SpatialShape,
    chunkIndex: Chunk["chunkIndex"]
  ): number[] {
    const index: number[] = [];
    for (const axis of ["x", "y", "z", "c", "t"] as const) {
      const dimension = this.dimensions_[axis];
      if (!dimension) continue;
      index[dimension.index] =
        axis === "c" || axis === "t"
          ? Math.floor(chunkIndex[axis] / dimension.lods[lod].chunkSize)
          : position[axis];
    }
    for (let i = 0; i < index.length; i++) index[i] ??= 0;
    return index;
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
      const { signal } = pending.controller;
      const source = await this.limiter_.run(signal, () =>
        this.loader_.loadSourceChunk(lod, index, signal)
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

// One channel and timepoint of `source`, as a 3D array with x fastest. When c
// and t come before the spatial axes, as OME-Zarr requires, this is a view of
// the source chunk with no copy.
export function selectChannel(
  source: SourceChunk,
  dimensions: SourceDimensionMap,
  lod: number,
  chunkIndex: Chunk["chunkIndex"]
): { data: ChunkData; shape: SpatialShape } {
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
    const chunkSize = dimension.lods[lod].chunkSize;
    base += (chunkIndex[axis] % chunkSize) * stride[dimension.index];
  }

  const x = dimensions.x.index;
  const y = dimensions.y.index;
  const z = dimensions.z?.index;
  const spatial = {
    x: shape[x],
    y: shape[y],
    z: z === undefined ? 1 : shape[z],
  };

  const length = spatial.x * spatial.y * spatial.z;
  const sz = z === undefined ? 0 : stride[z];
  const contiguous =
    stride[x] === 1 &&
    stride[y] === spatial.x &&
    (spatial.z === 1 || sz === spatial.x * spatial.y);
  if (contiguous) {
    const view =
      length === data.length ? data : data.subarray(base, base + length);
    return { data: view, shape: spatial };
  }

  const out = new (data.constructor as ChunkDataConstructor)(length);
  let offset = 0;
  for (let k = 0; k < spatial.z; k++) {
    for (let j = 0; j < spatial.y; j++) {
      const start = base + k * sz + j * stride[y];
      for (let i = 0; i < spatial.x; i++) {
        out[offset++] = data[start + i * stride[x]];
      }
    }
  }
  return { data: out, shape: spatial };
}
