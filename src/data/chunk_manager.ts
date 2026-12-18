import { Chunk, ChunkSource } from "./chunk";
import { SliceAxes } from "../math/axes";
import { ChunkQueue, comparePriority } from "./chunk_queue";
import {
  chunkMemoryStats,
  clearChunkData,
  setChunkData,
  setChunkRegions,
} from "./chunk_memory";
import { ChunkingOptions } from "./chunking";
import { ChunkAtlas } from "./chunk_atlas";
import { ChunkCache, RequestLimiter, SourceChunkLru } from "./chunk_cache";
import { ChunkStore } from "./chunk_store";
import { computeSourceChunkStats, SourceChunkStats } from "./chunk_stats";
import { ChunkStoreView } from "./chunk_store_view";
import { ImageSourcePolicy } from "../core/image_source_policy";
import {
  isTextureUnpackRowAlignment,
  Texture,
  textureStorageBytes,
} from "../objects/textures/texture";
import { Texture3D, TextureRegion } from "../objects/textures/texture_3d";
import { Logger } from "../utilities/logger";

/**
 * A snapshot of the chunk request queue.
 */
export type QueueStats = {
  /** Number of requests waiting to start. */
  pending: number;
  /** Number of requests currently in flight. */
  running: number;
  /** Number of loaded chunks waiting for GPU upload. */
  awaitingUpload: number;
};

const DEFAULT_MAX_CONCURRENT_REQUESTS = 8;
const DEFAULT_GPU_UPLOAD_BUDGET_MS = 4;
const DEFAULT_CHUNK_CACHE_BYTES = 512 * 1024 * 1024;

type StoreEntry = {
  source: ChunkSource;
  store: ChunkStore;
  cache: ChunkCache;
};

export class ChunkManager {
  private readonly stores_: StoreEntry[] = [];
  private readonly sourceChunks_: SourceChunkLru;
  private readonly chunking_: ChunkingOptions;
  private readonly requests_: RequestLimiter;
  // Outlives stores so a source shown again reuses its cached source chunks.
  private readonly caches_ = new WeakMap<ChunkSource, ChunkCache>();
  private readonly awaitingUpload_ = new Map<Chunk, ChunkStore>();
  // One atlas per store and LOD when atlases are on.
  private readonly atlases_ = new Map<ChunkStore, Map<number, ChunkAtlas>>();
  private readonly atlasMaxTextureSize_?: number;
  private readonly queue_: ChunkQueue;

  private readonly uploadTexture_?: (texture: Texture) => void;
  private readonly disposeTexture_?: (texture: Texture) => void;
  private readonly getGpuResidentBytes_: () => number;
  private memoryLimitBytes_: number;
  private oversizedWarned_ = false;
  private readonly gpuUploadBudgetMs_: number;

  constructor(
    uploadTexture?: (texture: Texture) => void,
    disposeTexture?: (texture: Texture) => void,
    getGpuResidentBytes: () => number = () => 0,
    memoryLimitBytes: number = Infinity,
    maxConcurrentRequests: number = DEFAULT_MAX_CONCURRENT_REQUESTS,
    gpuUploadBudgetMs: number = DEFAULT_GPU_UPLOAD_BUDGET_MS,
    chunkCacheBytes: number = DEFAULT_CHUNK_CACHE_BYTES,
    chunking: ChunkingOptions = {},
    atlasMaxTextureSize?: number
  ) {
    this.chunking_ = chunking;
    this.atlasMaxTextureSize_ = atlasMaxTextureSize;
    this.sourceChunks_ = new SourceChunkLru(chunkCacheBytes);
    this.uploadTexture_ = uploadTexture;
    this.disposeTexture_ = disposeTexture;
    this.getGpuResidentBytes_ = getGpuResidentBytes;
    this.memoryLimitBytes_ = memoryLimitBytes;
    this.gpuUploadBudgetMs_ = Math.max(0, gpuUploadBudgetMs);
    this.requests_ = new RequestLimiter(maxConcurrentRequests);
    // Requests are capped below the queue, so chunks sharing source chunks
    // or needing several still keep every request slot busy.
    this.queue_ = new ChunkQueue(2 * maxConcurrentRequests);
  }

  /** Whether chunks upload into atlases, see `chunkAtlas` on Idetik. */
  public get atlasEnabled(): boolean {
    return this.atlasMaxTextureSize_ !== undefined;
  }

  public get memoryLimitBytes(): number {
    return this.memoryLimitBytes_;
  }

  public set memoryLimitBytes(value: number) {
    this.memoryLimitBytes_ = value;
  }

  public get queueStats(): QueueStats {
    return {
      pending: this.queue_.pendingCount,
      running: this.queue_.runningCount,
      awaitingUpload: this.awaitingUpload_.size,
    };
  }

  public get memoryStats() {
    return {
      ...chunkMemoryStats(),
      chunkCacheBytes: this.sourceChunks_.bytes,
      chunkCacheCount: this.sourceChunks_.size,
    };
  }

  public get sourceChunkStats(): SourceChunkStats[] {
    return this.stores_.map(({ source, store }) =>
      computeSourceChunkStats(source, store)
    );
  }

  public addView(
    source: ChunkSource,
    policy: ImageSourcePolicy,
    axes?: SliceAxes
  ): ChunkStoreView {
    let store = this.stores_.find((s) => s.source === source)?.store;
    if (!store) {
      store = new ChunkStore(source.loader.getSourceDimensionMap(), {
        ...this.chunking_,
        ...source.chunking,
      });
      let cache = this.caches_.get(source);
      if (!cache) {
        cache = new ChunkCache(
          source.loader,
          this.sourceChunks_,
          this.requests_
        );
        this.caches_.set(source, cache);
      }
      this.stores_.push({ source, store, cache });
    }
    return store.addView(policy, axes);
  }

  public update() {
    const candidates: (StoreEntry & { chunk: Chunk })[] = [];

    for (const { source, store, cache } of this.stores_) {
      const updatedChunks = store.updateAndCollectChunkChanges();

      for (const chunk of updatedChunks) {
        if (chunk.priority === null) {
          this.releaseChunk(chunk);
        } else {
          chunk.releasedAt = undefined;
          if (chunk.state === "queued") {
            candidates.push({ source, store, cache, chunk });
          }
        }
      }
    }

    this.uploadLoadedChunks();
    this.enqueueWithinBudget(candidates);
    this.queue_.flush();

    for (const { store } of this.stores_) {
      store.forgetUnusedChunks((chunk) => {
        this.awaitingUpload_.delete(chunk);
        clearChunkData(chunk);
      });
    }

    for (let i = this.stores_.length - 1; i >= 0; i--) {
      const { store } = this.stores_[i];
      if (!store.canDispose()) continue;

      for (const chunk of [...store.residentChunks]) {
        this.disposeChunkTexture(store, chunk);
        chunk.state = "unloaded";
      }
      for (const atlas of this.atlases_.get(store)?.values() ?? []) {
        for (const page of atlas.pages) this.disposeTexture_?.(page);
      }
      this.atlases_.delete(store);
      this.stores_.splice(i, 1);
    }
  }

  private releaseChunk(chunk: Chunk) {
    this.queue_.cancel(chunk);

    if (chunk.texture !== undefined) {
      chunk.releasedAt ??= performance.now();
      return;
    }

    this.awaitingUpload_.delete(chunk);
    clearChunkData(chunk);
    if (chunk.state === "loaded") chunk.state = "unloaded";
  }

  private enqueueWithinBudget(candidates: (StoreEntry & { chunk: Chunk })[]) {
    if (candidates.length === 0) {
      this.oversizedWarned_ = false;
      return;
    }

    candidates.sort((a, b) => comparePriority(a.chunk, b.chunk));

    let committedBytes = this.residentBytes();
    const victims = this.evictionCandidates();
    let oversized = false;

    for (const { source, store, cache, chunk } of candidates) {
      const bytes = this.chunkBytes(source, chunk);

      // A chunk that can never fit must not trigger eviction. It would drain
      // the entire cache and still be skipped.
      if (bytes > this.memoryLimitBytes_) {
        oversized = true;
        continue;
      }

      if (committedBytes + bytes > this.memoryLimitBytes_) {
        committedBytes = this.evictWorseChunks(
          committedBytes,
          bytes,
          chunk,
          victims
        );
      }

      if (committedBytes + bytes > this.memoryLimitBytes_) continue;

      committedBytes += bytes;
      if (this.queue_.has(chunk)) continue;
      this.queue_.enqueue(chunk, async (signal) => {
        const shape = store.chunkShape(chunk.lod);
        const loaded = await cache.loadChunk(chunk, shape, signal);
        if (signal.aborted) return;
        const data = "data" in loaded ? loaded.data : loaded.regions[0].data;
        const rowAlignment = data.BYTES_PER_ELEMENT;
        if (!isTextureUnpackRowAlignment(rowAlignment)) {
          throw new Error(`Unsupported row alignment ${rowAlignment}`);
        }
        chunk.rowAlignmentBytes = rowAlignment;
        if ("data" in loaded) setChunkData(chunk, loaded.data);
        else setChunkRegions(chunk, loaded.regions);
        this.awaitingUpload_.set(chunk, store);
      });
    }

    if (oversized && !this.oversizedWarned_) {
      Logger.warn(
        "ChunkManager",
        "Some visible chunks exceed the memory limit and will not load"
      );
    }
    this.oversizedWarned_ = oversized;
  }

  private evictionCandidates(): {
    store: ChunkStore;
    chunk: Chunk;
    drawn: boolean;
  }[] {
    const victims: { store: ChunkStore; chunk: Chunk; drawn: boolean }[] = [];

    for (const { store } of this.stores_) {
      const drawn = new Set(
        store.views.flatMap((view) => view.getChunksToRender())
      );
      for (const chunk of store.residentChunks) {
        if (chunk.visible) continue;
        victims.push({ store, chunk, drawn: drawn.has(chunk) });
      }
    }

    return victims.sort((x, y) => {
      if (x.drawn !== y.drawn) return x.drawn ? 1 : -1;
      const byRankDescending = -comparePriority(x.chunk, y.chunk);
      if (byRankDescending !== 0) return byRankDescending;
      return (x.chunk.releasedAt ?? 0) - (y.chunk.releasedAt ?? 0);
    });
  }

  private evictWorseChunks(
    committedBytes: number,
    pendingBytes: number,
    candidate: Chunk,
    victims: { store: ChunkStore; chunk: Chunk; drawn: boolean }[]
  ): number {
    while (
      committedBytes + pendingBytes > this.memoryLimitBytes_ &&
      victims.length > 0 &&
      comparePriority(victims[0].chunk, candidate) > 0 &&
      (!victims[0].drawn || candidate.visible)
    ) {
      const victim = victims.shift()!;
      if (victim.chunk.texture === undefined) continue;

      committedBytes -= this.chunkResidentBytes(victim.store, victim.chunk);
      this.disposeChunkTexture(victim.store, victim.chunk);
      victim.chunk.state = "unloaded";
      victim.chunk.releasedAt = undefined;
    }

    return committedBytes;
  }

  private chunkBytes(source: ChunkSource, chunk: Chunk): number {
    const bytesPerElement = source.loader.getBytesPerElement();
    return chunk.shape.x * chunk.shape.y * chunk.shape.z * bytesPerElement;
  }

  private uploadLoadedChunks() {
    if (!this.uploadTexture_ || this.awaitingUpload_.size === 0) return;

    const pending = [...this.awaitingUpload_.keys()].sort(comparePriority);
    const deadline = performance.now() + this.gpuUploadBudgetMs_;

    // At least one upload per update, so a chunk that takes longer than the
    // whole budget still makes progress.
    for (const chunk of pending) {
      const store = this.awaitingUpload_.get(chunk)!;
      if (this.atlasMaxTextureSize_) {
        // A full atlas leaves the chunk waiting until eviction frees a slot.
        if (!this.uploadToAtlas(store, chunk)) continue;
      } else {
        const texture = Texture3D.createWithChunk(chunk);
        this.uploadTexture_(texture);
        store.setChunkTexture(chunk, texture);
      }
      this.awaitingUpload_.delete(chunk);
      clearChunkData(chunk);
      if (performance.now() >= deadline) break;
    }
  }

  private uploadToAtlas(store: ChunkStore, chunk: Chunk): boolean {
    const atlas = this.atlasFor(store, chunk);
    const { x, y, z, t } = chunk.chunkIndex;
    const slot = atlas.allocate(`${t}:${z}:${y}:${x}`);
    if (slot === undefined) return false;
    const texture = atlas.write(
      slot,
      chunk.regions ?? [wholeChunkRegion(chunk)]
    );
    this.uploadTexture_!(texture);
    chunk.atlasSlot = slot;
    store.setChunkTexture(chunk, texture);
    return true;
  }

  private atlasFor(store: ChunkStore, chunk: Chunk): ChunkAtlas {
    let atlases = this.atlases_.get(store);
    if (!atlases) {
      atlases = new Map();
      this.atlases_.set(store, atlases);
    }
    let atlas = atlases.get(chunk.lod);
    if (!atlas) {
      const sample = chunk.data ?? chunk.regions![0].data;
      const shape = store.chunkShape(chunk.lod);
      const slotBytes = shape.x * shape.y * shape.z * sample.BYTES_PER_ELEMENT;
      const counts = store.getChunkCounts(chunk.lod);
      // Enough slots for every chunk of one timepoint at this LOD, within
      // the memory limit.
      const slots = Math.max(
        1,
        Math.min(
          counts.x * counts.y * counts.z * store.channelCount,
          Math.floor(this.memoryLimitBytes_ / slotBytes)
        )
      );
      atlas = new ChunkAtlas(
        sample,
        { ...shape },
        slots,
        this.atlasMaxTextureSize_!
      );
      atlases.set(chunk.lod, atlas);
    }
    return atlas;
  }

  // GPU bytes held by resident chunks. Atlases count only their used slots,
  // so the memory limit is enforced against chunks, not reserved space.
  private residentBytes(): number {
    let bytes = this.getGpuResidentBytes_();
    for (const atlases of this.atlases_.values()) {
      for (const atlas of atlases.values()) {
        for (const page of atlas.pages) bytes -= textureStorageBytes(page);
        bytes += atlas.usedSlots * atlas.slotBytes;
      }
    }
    return bytes;
  }

  private chunkResidentBytes(store: ChunkStore, chunk: Chunk): number {
    if (chunk.atlasSlot) {
      return this.atlases_.get(store)!.get(chunk.lod)!.slotBytes;
    }
    return textureStorageBytes(chunk.texture!);
  }

  private disposeChunkTexture(store: ChunkStore, chunk: Chunk) {
    const texture = store.clearChunkTexture(chunk);
    if (chunk.atlasSlot) {
      this.atlases_.get(store)?.get(chunk.lod)?.release(chunk.atlasSlot);
      chunk.atlasSlot = undefined;
      return;
    }
    if (texture !== undefined) this.disposeTexture_?.(texture);
  }
}

function wholeChunkRegion(chunk: Chunk): TextureRegion {
  const shape = { x: chunk.shape.x, y: chunk.shape.y, z: chunk.shape.z };
  return {
    data: chunk.data!,
    dataShape: shape,
    from: { x: 0, y: 0, z: 0 },
    to: { x: 0, y: 0, z: 0 },
    size: shape,
  };
}
