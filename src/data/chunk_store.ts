import { Chunk, ChunkLoader, SourceDimensionMap } from "./chunk";
import { SliceAxes } from "../math/axes";
import { almostEqual } from "../utilities/almost_equal";
import { Logger } from "../utilities/logger";
import { ChunkStoreView } from "./chunk_store_view";
import { ImageSourcePolicy } from "../core/image_source_policy";
import { Texture } from "../objects/textures/texture";
import { BrickShapeOptions, SpatialExtent, brickShapes } from "./brick_shape";
import { ChunkCache, ChunkKey } from "./chunk_cache";
import { setChunkData } from "./chunk_memory";

// Decoded chunks are only reused when a chunk feeds several bricks, i.e. when
// bricks split chunks; otherwise the cache just merges in-flight requests.
const SPLICING_CHUNK_CACHE_BYTES = 256 * 1024 * 1024;

// The store's Chunks are bricks: the residency grid shared by every view of the
// source. Brick shape starts from the source chunk shape and is tuned by
// BrickShapeOptions.
export class ChunkStore {
  // One map per LOD, keyed by the brick's index within that LOD's grid.
  private readonly chunks_: Map<number, Chunk>[] = [];
  private readonly grids_: SpatialExtent[] = [];
  private readonly brickShapes_: SpatialExtent[];
  private readonly cache_?: ChunkCache;
  private readonly chunksT_: number;
  private readonly chunksC_: number;
  private readonly lowestResLOD_: number;
  private readonly dimensions_: SourceDimensionMap;
  private readonly views_: ChunkStoreView[] = [];
  private hasHadViews_ = false;
  private readonly resident_ = new Set<Chunk>();

  constructor(
    dimensions: SourceDimensionMap,
    loader?: ChunkLoader,
    brickOptions?: BrickShapeOptions
  ) {
    this.dimensions_ = dimensions;
    this.lowestResLOD_ = this.dimensions_.numLods - 1;

    this.validateXYScaleRatios();
    this.chunksT_ = this.getAndValidateTimeDimension().size;
    this.chunksC_ = this.getAndValidateChannelDimension().size;

    this.brickShapes_ = brickShapes(dimensions, brickOptions);
    for (let lod = 0; lod < this.dimensions_.numLods; ++lod) {
      const shape = this.brickShapes_[lod];
      const xLod = this.dimensions_.x.lods[lod];
      const yLod = this.dimensions_.y.lods[lod];
      const zLod = this.dimensions_.z?.lods[lod];
      const x = Math.ceil(xLod.size / shape.x);
      const y = Math.ceil(yLod.size / shape.y);
      const z = zLod ? Math.ceil(zLod.size / shape.z) : 1;
      this.grids_.push({ x, y, z });
      this.chunks_.push(new Map());
    }

    if (loader) {
      this.cache_ = new ChunkCache(
        loader,
        dimensions,
        this.bricksSplitChunks() ? SPLICING_CHUNK_CACHE_BYTES : 0
      );
    }
  }

  public get chunkCache(): ChunkCache | undefined {
    return this.cache_;
  }

  public brickShape(lod: number): Readonly<SpatialExtent> {
    return this.brickShapes_[lod];
  }

  private bricksSplitChunks(): boolean {
    return this.brickShapes_.some((shape, lod) =>
      (["x", "y", "z"] as const).some((axis) => {
        const d = this.dimensions_[axis]?.lods[lod];
        return d !== undefined && shape[axis] < Math.min(d.chunkSize, d.size);
      })
    );
  }

  // Fills `brick.data` from the source chunks it overlaps. A brick that is
  // exactly one chunk takes the decoded buffer without a copy.
  public async loadBrick(brick: Chunk, signal: AbortSignal): Promise<void> {
    const cache = this.cache_;
    if (!cache) throw new Error("ChunkStore has no loader");
    const { lod } = brick;
    const { t, c } = brick.chunkIndex;
    const cs = cache.chunkShape(lod);
    const bs = this.brickShapes_[lod];
    const o = {
      x: brick.chunkIndex.x * bs.x,
      y: brick.chunkIndex.y * bs.y,
      z: brick.chunkIndex.z * bs.z,
    };
    const e = brick.shape;

    const keys: ChunkKey[] = [];
    const [z0, z1] = chunkRange(o.z, e.z, cs.z);
    const [y0, y1] = chunkRange(o.y, e.y, cs.y);
    const [x0, x1] = chunkRange(o.x, e.x, cs.x);
    for (let z = z0; z < z1; ++z)
      for (let y = y0; y < y1; ++y)
        for (let x = x0; x < x1; ++x) keys.push({ lod, t, c, z, y, x });
    const chunks = await Promise.all(keys.map((k) => cache.get(k, signal)));
    if (signal.aborted) return;

    const first = chunks[0];
    if (
      chunks.length === 1 &&
      keys[0].x * cs.x === o.x &&
      keys[0].y * cs.y === o.y &&
      keys[0].z * cs.z === o.z &&
      first.shape.x === e.x &&
      first.shape.y === e.y &&
      first.shape.z === e.z
    ) {
      setChunkData(brick, first.data);
      return;
    }

    const Ctor = first.data.constructor as new (n: number) => typeof first.data;
    const out = new Ctor(e.x * e.y * e.z);
    for (let i = 0; i < keys.length; ++i) {
      const k = keys[i];
      const src = chunks[i];
      const co = { x: k.x * cs.x, y: k.y * cs.y, z: k.z * cs.z };
      const xa = Math.max(o.x, co.x);
      const xb = Math.min(o.x + e.x, co.x + src.shape.x);
      const ya = Math.max(o.y, co.y);
      const yb = Math.min(o.y + e.y, co.y + src.shape.y);
      const za = Math.max(o.z, co.z);
      const zb = Math.min(o.z + e.z, co.z + src.shape.z);
      const w = xb - xa;
      for (let z = za; z < zb; ++z) {
        for (let y = ya; y < yb; ++y) {
          const s =
            ((z - co.z) * src.shape.y + (y - co.y)) * src.shape.x + (xa - co.x);
          const d = ((z - o.z) * e.y + (y - o.y)) * e.x + (xa - o.x);
          out.set(src.data.subarray(s, s + w), d);
        }
      }
    }
    setChunkData(brick, out);
  }

  public getChunk(
    lod: number,
    t: number,
    c: number,
    z: number,
    y: number,
    x: number
  ): Chunk {
    const grid = this.grids_[lod];
    const key =
      (((t * this.chunksC_ + c) * grid.z + z) * grid.y + y) * grid.x + x;
    const chunks = this.chunks_[lod];
    let chunk = chunks.get(key);
    if (chunk === undefined) {
      chunk = this.createChunk(lod, t, c, z, y, x);
      chunks.set(key, chunk);
    }
    return chunk;
  }

  private createChunk(
    lod: number,
    t: number,
    c: number,
    z: number,
    y: number,
    x: number
  ): Chunk {
    const xLod = this.dimensions_.x.lods[lod];
    const yLod = this.dimensions_.y.lods[lod];
    const zLod = this.dimensions_.z?.lods[lod];
    const shape = this.brickShapes_[lod];
    return {
      state: "unloaded",
      lod,
      visible: false,
      prefetch: false,
      priority: null,
      orderKey: null,
      shape: {
        x: Math.min(shape.x, xLod.size - x * shape.x),
        y: Math.min(shape.y, yLod.size - y * shape.y),
        z: Math.min(shape.z, (zLod?.size ?? 1) - z * shape.z),
        c: 1,
      },
      rowAlignmentBytes: 1,
      chunkIndex: { x, y, z, c, t },
      scale: {
        x: xLod.scale,
        y: yLod.scale,
        z: zLod?.scale ?? 1,
      },
      offset: {
        x: xLod.translation + x * shape.x * xLod.scale,
        y: yLod.translation + y * shape.y * yLod.scale,
        z: zLod !== undefined ? zLod.translation + z * shape.z * zLod.scale : 0,
      },
    };
  }

  public forgetUnusedChunks(onForget: (chunk: Chunk) => void): void {
    for (const chunks of this.chunks_) {
      for (const [key, chunk] of chunks) {
        if (chunk.texture !== undefined || chunk.priority !== null) continue;
        if (chunk.state === "queued" || chunk.state === "loading") continue;
        if (this.views_.some((view) => view.chunkViewStates.has(chunk))) {
          continue;
        }
        chunks.delete(key);
        onForget(chunk);
      }
    }
  }

  public get chunkCount(): number {
    return this.chunks_.reduce((count, chunks) => count + chunks.size, 0);
  }

  public getChunkCounts(lod: number): { x: number; y: number; z: number } {
    return this.grids_[lod];
  }

  public hasChunksAtTime(timeIndex: number): boolean {
    return (
      Number.isInteger(timeIndex) && timeIndex >= 0 && timeIndex < this.chunksT_
    );
  }

  public get lodCount() {
    return this.lowestResLOD_ + 1;
  }

  public get channelCount(): number {
    return this.dimensions_.c?.lods[0].size ?? 1;
  }

  public get dimensions() {
    return this.dimensions_;
  }

  public getLowestResLOD(): number {
    return this.lowestResLOD_;
  }

  public addView(policy: ImageSourcePolicy, axes?: SliceAxes): ChunkStoreView {
    const view = new ChunkStoreView(this, policy, axes);
    this.views_.push(view);
    this.hasHadViews_ = true;
    return view;
  }

  public get views(): ReadonlyArray<ChunkStoreView> {
    return this.views_;
  }

  public get residentChunks(): ReadonlySet<Chunk> {
    return this.resident_;
  }

  public setChunkTexture(chunk: Chunk, texture: Texture): void {
    chunk.texture = texture;
    this.resident_.add(chunk);
  }

  public clearChunkTexture(chunk: Chunk): Texture | undefined {
    const texture = chunk.texture;
    chunk.texture = undefined;
    this.resident_.delete(chunk);
    return texture;
  }

  public canDispose(): boolean {
    return this.hasHadViews_ && this.views_.length === 0;
  }

  public updateAndCollectChunkChanges(): Set<Chunk> {
    const affectedChunks = new Set<Chunk>();
    for (const view of this.views_) {
      for (const [chunk, _viewState] of view.chunkViewStates) {
        affectedChunks.add(chunk);
      }
    }

    for (const chunk of affectedChunks) {
      this.aggregateChunkViewStates(chunk);
    }

    this.removeDisposedViews();

    return affectedChunks;
  }

  private removeDisposedViews(): void {
    for (let i = this.views_.length - 1; i >= 0; i--) {
      if (this.views_[i].isDisposed) {
        this.views_.splice(i, 1);
      }
    }
  }

  private aggregateChunkViewStates(chunk: Chunk): void {
    let anyVisible = false;
    let anyPrefetch = false;
    let minPriority: number | null = null;
    let orderKeyForMinPriority: number | null = null;

    for (const view of this.views_) {
      const viewState = view.chunkViewStates.get(chunk);
      if (!viewState) continue;

      if (viewState.visible) anyVisible = true;
      if (viewState.prefetch) anyPrefetch = true;

      if (viewState.priority !== null) {
        if (minPriority === null || viewState.priority < minPriority) {
          minPriority = viewState.priority;
          orderKeyForMinPriority = viewState.orderKey;
        }
      }

      if (
        !viewState.visible &&
        !viewState.prefetch &&
        viewState.priority === null
      ) {
        view.maybeForgetChunk(chunk);
      }
    }

    chunk.visible = anyVisible;
    chunk.prefetch = anyPrefetch;
    chunk.priority = minPriority;
    chunk.orderKey = orderKeyForMinPriority;

    const shouldEnqueueChunk =
      chunk.priority !== null && chunk.state === "unloaded";
    if (shouldEnqueueChunk) {
      chunk.state = "queued";
      return;
    }

    const shouldCancelQueuedChunk =
      chunk.priority === null && chunk.state === "queued";
    if (shouldCancelQueuedChunk) {
      chunk.state = "unloaded";
    }
  }

  private validateXYScaleRatios(): void {
    // Validates that each LOD level is downsampled by a factor of 2 in X and Y.
    // Z downsampling is not validated here because it's not guaranteed.
    const xDim = this.dimensions_.x;
    const yDim = this.dimensions_.y;
    for (let i = 1; i < this.dimensions_.numLods; i++) {
      const rx = xDim.lods[i].scale / xDim.lods[i - 1].scale;
      const ry = yDim.lods[i].scale / yDim.lods[i - 1].scale;

      if (!almostEqual(rx, 2, 0.02) || !almostEqual(ry, 2, 0.02)) {
        throw new Error(
          `Invalid downsampling factor between levels ${i - 1} → ${i}: ` +
            `expected (2× in X and Y), but got ` +
            `(${rx.toFixed(2)}×, ${ry.toFixed(2)}×) from scale ` +
            `[${xDim.lods[i - 1].scale}, ${yDim.lods[i - 1].scale}] → [${xDim.lods[i].scale}, ${yDim.lods[i].scale}]`
        );
      }
    }
  }

  private getAndValidateTimeDimension() {
    for (let lod = 0; lod < this.dimensions_.numLods; ++lod) {
      const tLod = this.dimensions_.t?.lods[lod];
      if (!tLod) continue;
      const prevTLod = this.dimensions_.t?.lods[lod - 1];
      if (!prevTLod) continue;
      if (tLod.size !== prevTLod.size) {
        throw new Error(
          `ChunkStore does not support downsampling in t. Found ${prevTLod.size} at LOD ${lod - 1} → ${tLod.size} at LOD ${lod}`
        );
      }
    }
    return {
      size: this.dimensions_.t?.lods[0].size ?? 1,
    };
  }

  private getAndValidateChannelDimension() {
    for (let lod = 0; lod < this.dimensions_.numLods; ++lod) {
      const cLod = this.dimensions_.c?.lods[lod];
      if (!cLod) continue;
      if (cLod.scale !== 1) {
        Logger.warn(
          "ChunkStore",
          `Idetik does not make use of non-unity scale in c. Found ${cLod.scale} at LOD ${lod}`
        );
      }
      if (cLod.translation !== 0) {
        throw new Error(
          `ChunkStore does not support translation in c. Found ${cLod.translation} at LOD ${lod}`
        );
      }
      const prevCLod = this.dimensions_.c?.lods[lod - 1];
      if (!prevCLod) continue;
      if (cLod.size !== prevCLod.size) {
        throw new Error(
          `ChunkStore does not support downsampling in c. Found ${prevCLod.size} at LOD ${lod - 1} → ${cLod.size} at LOD ${lod}`
        );
      }
    }
    return {
      size: this.dimensions_.c?.lods[0].size ?? 1,
    };
  }
}

function chunkRange(origin: number, extent: number, chunk: number) {
  return [
    Math.floor(origin / chunk),
    Math.ceil((origin + extent) / chunk),
  ] as const;
}
