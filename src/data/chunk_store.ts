import { Chunk, ChunkLoader, SourceDimensionMap } from "./chunk";
import { SliceAxes } from "../math/axes";
import { almostEqual } from "../utilities/almost_equal";
import { Logger } from "../utilities/logger";
import { ChunkStoreView } from "./chunk_store_view";
import { ImageSourcePolicy } from "../core/image_source_policy";
import { Texture } from "../objects/textures/texture";
import {
  BrickLayout,
  LayoutKey,
  ViewKind,
  brickConfig,
  layoutOf,
} from "./brick_layout";
import { ChunkCache, ChunkKey } from "./chunk_cache";
import { setChunkData } from "./chunk_memory";

// Decoded chunks are only reused when bricks differ from chunks. While every
// layout is the identity, the cache just merges in-flight requests.
const IDENTITY_CHUNK_CACHE_BYTES = 0;
const SPLICING_CHUNK_CACHE_BYTES = 256 * 1024 * 1024;

export class ChunkStore {
  private readonly chunksT_: number;
  private readonly lowestResLOD_: number;
  private readonly dimensions_: SourceDimensionMap;
  private readonly views_: ChunkStoreView[] = [];
  private hasHadViews_ = false;
  private readonly layouts_ = new Map<LayoutKey, BrickLayout>();
  private readonly cache_?: ChunkCache;

  constructor(dimensions: SourceDimensionMap, loader?: ChunkLoader) {
    this.dimensions_ = dimensions;
    this.lowestResLOD_ = this.dimensions_.numLods - 1;

    this.validateXYScaleRatios();
    this.chunksT_ = this.getAndValidateTimeDimension().size;
    this.getAndValidateChannelDimension();
    if (loader) {
      this.cache_ = new ChunkCache(
        loader,
        dimensions,
        IDENTITY_CHUNK_CACHE_BYTES
      );
    }
  }

  public get chunkCache(): ChunkCache | undefined {
    return this.cache_;
  }

  // Fills `brick.data` from the source chunks it overlaps. A brick that is
  // exactly one chunk takes the decoded buffer without a copy.
  public async loadBrick(brick: Chunk, signal: AbortSignal): Promise<void> {
    const cache = this.cache_;
    if (!cache) throw new Error("ChunkStore has no loader");
    const { lod } = brick;
    const { t, c } = brick.chunkIndex;
    const cs = cache.chunkShape(lod);
    const bs = this.layoutOfBrick(brick).brickShape(lod);
    const o = {
      x: brick.chunkIndex.x * bs.x,
      y: brick.chunkIndex.y * bs.y,
      z: brick.chunkIndex.z * bs.z,
    };
    const e = brick.shape;

    const keys: ChunkKey[] = [];
    for (let z = Math.floor(o.z / cs.z); z < Math.ceil((o.z + e.z) / cs.z); ++z)
      for (
        let y = Math.floor(o.y / cs.y);
        y < Math.ceil((o.y + e.y) / cs.y);
        ++y
      )
        for (
          let x = Math.floor(o.x / cs.x);
          x < Math.ceil((o.x + e.x) / cs.x);
          ++x
        )
          keys.push({ lod, t, c, z, y, x });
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
      const x0 = Math.max(o.x, co.x);
      const x1 = Math.min(o.x + e.x, co.x + src.shape.x);
      const y0 = Math.max(o.y, co.y);
      const y1 = Math.min(o.y + e.y, co.y + src.shape.y);
      const z0 = Math.max(o.z, co.z);
      const z1 = Math.min(o.z + e.z, co.z + src.shape.z);
      const w = x1 - x0;
      for (let z = z0; z < z1; ++z) {
        for (let y = y0; y < y1; ++y) {
          const s =
            ((z - co.z) * src.shape.y + (y - co.y)) * src.shape.x + (x0 - co.x);
          const d = ((z - o.z) * e.y + (y - o.y)) * e.x + (x0 - o.x);
          out.set(src.data.subarray(s, s + w), d);
        }
      }
    }
    setChunkData(brick, out);
  }

  public get layouts(): ReadonlyMap<LayoutKey, BrickLayout> {
    return this.layouts_;
  }

  // Views that would choose the same bricks get the same layout, so they share
  // residency. Slices sample bricks on the GPU, so they can share with volumes.
  // Source-shaped bricks are used unless a chunk axis is thin; then only a
  // slice whose normal is that thin axis keeps them (thin along its normal is
  // what it wants), and every other view uses cubes.
  public layoutFor(kind: ViewKind, axes?: SliceAxes): BrickLayout {
    const thin = this.thinAxes();
    const w = axes?.w ?? "z";
    const wantsSource =
      thin.length === 0 ||
      (kind === "slice" && thin.every((axis) => axis === w));
    const key: LayoutKey = wantsSource ? "source" : "cube";
    let layout = this.layouts_.get(key);
    if (!layout) {
      layout =
        key === "cube"
          ? BrickLayout.cubes(this.dimensions_)
          : BrickLayout.fromSourceChunks(this.dimensions_);
      this.layouts_.set(key, layout);
      if (key !== "source" && this.cache_) {
        this.cache_.capacityBytes = SPLICING_CHUNK_CACHE_BYTES;
      }
    }
    return layout;
  }

  private thinAxes(): ("x" | "y" | "z")[] {
    return (["x", "y", "z"] as const).filter((axis) => {
      const d = this.dimensions_[axis]?.lods[0];
      return (
        d !== undefined &&
        d.chunkSize < brickConfig.thinChunk &&
        d.size > d.chunkSize
      );
    });
  }

  private layoutOfBrick(brick: Chunk): BrickLayout {
    const layout = layoutOf(brick);
    if (!layout) throw new Error("Brick has no layout");
    return layout;
  }

  public forgetUnusedChunks(onForget: (chunk: Chunk) => void): void {
    for (const layout of this.layouts_.values()) {
      layout.forgetUnusedBricks(this.viewsOf(layout), onForget);
    }
  }

  public get chunkCount(): number {
    let count = 0;
    for (const layout of this.layouts_.values()) count += layout.brickCount;
    return count;
  }

  private viewsOf(layout: BrickLayout): ChunkStoreView[] {
    return this.views_.filter((view) => view.layout === layout);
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

  public addView(
    policy: ImageSourcePolicy,
    axes?: SliceAxes,
    kind: ViewKind = "slice"
  ): ChunkStoreView {
    const view = new ChunkStoreView(
      this,
      this.layoutFor(kind, axes),
      policy,
      axes
    );
    this.views_.push(view);
    this.hasHadViews_ = true;
    return view;
  }

  public get views(): ReadonlyArray<ChunkStoreView> {
    return this.views_;
  }

  public get residentChunks(): ReadonlySet<Chunk> {
    if (this.layouts_.size === 1) {
      return this.layouts_.values().next().value!.residentBricks;
    }
    const all = new Set<Chunk>();
    for (const layout of this.layouts_.values()) {
      for (const brick of layout.residentBricks) all.add(brick);
    }
    return all;
  }

  public setChunkTexture(chunk: Chunk, texture: Texture): void {
    this.layoutOfBrick(chunk).setBrickTexture(chunk, texture);
  }

  public clearChunkTexture(chunk: Chunk): Texture | undefined {
    return this.layoutOfBrick(chunk).clearBrickTexture(chunk);
  }

  public canDispose(): boolean {
    return this.hasHadViews_ && this.views_.length === 0;
  }

  public updateAndCollectChunkChanges(): Set<Chunk> {
    const affected = new Set<Chunk>();
    for (const layout of this.layouts_.values()) {
      for (const brick of layout.aggregateViewStates(this.viewsOf(layout))) {
        affected.add(brick);
      }
    }
    this.removeDisposedViews();
    return affected;
  }

  private removeDisposedViews(): void {
    for (let i = this.views_.length - 1; i >= 0; i--) {
      if (this.views_[i].isDisposed) {
        this.views_.splice(i, 1);
      }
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
