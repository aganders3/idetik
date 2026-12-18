import { Chunk, ChunkSource, SliceCoordinates } from "../data/chunk";
import type { ChunkStore } from "../data/chunk_store";
import { Layer } from "../core/layer";
import { Viewport } from "../core/viewport";
import {
  AtlasVolumeLevel,
  AtlasVolumeMode,
  AtlasVolumeRenderable,
} from "../objects/renderable/atlas_volume_renderable";
import type { IdetikContext } from "../idetik";
import {
  ChunkStoreView,
  INTERNAL_POLICY_KEY,
  VolumeLodState,
} from "../data/chunk_store_view";
import type { ChunkManager } from "../data/chunk_manager";
import {
  createExplorationPolicy,
  ImageSourcePolicy,
} from "../core/image_source_policy";
import {
  ChannelProps,
  ChannelsEnabled,
  validateChannelPropsCount,
} from "../core/channel";
import type { VolumeLayerProps } from "./volume_layer";

const INTERACTIVE_STEP_SIZE_SCALE = 2.0;
// Share of the memory limit the volume's chunks may plan to use.
const VOLUME_BUDGET_FRACTION = 0.8;

/**
 * Debug views of {@link AtlasVolumeLayer}: `"lod"` colours each sample by the
 * LOD it used, `"fallback"` marks in red samples that fell back to a coarser
 * LOD than wanted, `"chunks"` outlines the chunks rays pass through.
 */
export type AtlasVolumeDebugMode = "none" | "lod" | "fallback" | "chunks";
const DEBUG_MODES: AtlasVolumeDebugMode[] = [
  "none",
  "lod",
  "fallback",
  "chunks",
];

/**
 * An experimental volume layer that draws the whole volume in one pass.
 *
 * Unlike {@link VolumeLayer}, which draws a box per chunk, this layer draws
 * one box and marches each ray once through every resident chunk, looking
 * chunks up in a table of chunk atlas slots. So drawing costs the same for
 * any number of chunks, rays stop early across the whole volume, and steps
 * do not restart at chunk boundaries.
 *
 * Each region is drawn at the LOD whose voxels are about a pixel times
 * `2^bias` at its depth, between the policy's `lod.min` and `lod.max`; the
 * bias rises from the policy's until the chunks fit 80% of the memory limit.
 * Rays step farther in coarser regions. Where a chunk isn't resident yet,
 * the ray samples the next coarser LOD that is, and the whole of `lod.max`
 * stays resident as the last fallback.
 *
 * Requires `chunkAtlas: true` on {@link Idetik}. Up to 8 visible channels.
 *
 * @group Layers
 */
export class AtlasVolumeLayer extends Layer implements ChannelsEnabled {
  public readonly type = "AtlasVolumeLayer";

  /** Highlights rays of zero length for debugging. Defaults to `false`. */
  public debugShowDegenerateRays = false;

  /** Ray march step size relative to voxel size. Defaults to `1`. */
  public relativeStepSize = 1.0;

  /** Scales sample opacity during compositing. Defaults to `1`. */
  public opacityMultiplier = 1.0;

  /** Alpha where a ray stops early. Defaults to `0.99`. */
  public earlyTerminationAlpha = 0.99;

  /**
   * How samples along a ray combine. `"composite"` blends them by opacity
   * (`opacityMultiplier`, `earlyTerminationAlpha`); `"mip"` draws each
   * channel's maximum intensity, dimmed by {@link attenuation}. Channels add
   * in both. Defaults to `"composite"`.
   */
  public mode: AtlasVolumeMode = "composite";

  /**
   * MIP only: dims each sample by `exp(-attenuation * s)`, where `s` sums the
   * normalized intensity in front of it per voxel, so near structures win
   * over far ones. `0` is a plain MIP. Defaults to `0`.
   */
  public attenuation = 0;

  /** A debug view of LODs and chunks. Defaults to `"none"`. */
  public debugMode: AtlasVolumeDebugMode = "none";

  protected override requiresSceneDepth_ = true;

  private readonly source_: ChunkSource;
  private readonly sliceCoords_: SliceCoordinates;
  private readonly volume_ = new AtlasVolumeRenderable();
  private readonly initialChannelProps_?: ChannelProps[];
  private readonly channelChangeCallbacks_: Array<() => void> = [];
  private renderedChunks_: {
    chunk: Chunk;
    atlasSlot: Chunk["atlasSlot"];
  }[] = [];
  private renderedLod_?: VolumeLodState;
  private chunkManager_?: ChunkManager;
  private policy_: ImageSourcePolicy;
  private chunkStoreView_?: ChunkStoreView;
  private channelProps_?: ChannelProps[];
  private interactiveStepSizeScale_ = 1.0;
  private appearance_ = "";

  constructor({ source, sliceCoords, policy, channelProps }: VolumeLayerProps) {
    super({ blendMode: "premultipliedOver" });
    this.source_ = source;
    this.sliceCoords_ = sliceCoords;
    this.policy_ = policy ?? createExplorationPolicy();
    this.initialChannelProps_ = channelProps;
    this.channelProps_ = channelProps;
    this.volume_.setChannelProps(channelProps ?? []);
    this.setState("initialized");
  }

  /** Sets the streaming policy, which bounds the LODs drawn. */
  public set imageSourcePolicy(newPolicy: ImageSourcePolicy) {
    if (this.policy_ === newPolicy) return;
    this.policy_ = newPolicy;
    this.chunkStoreView_?.setImageSourcePolicy(newPolicy, INTERNAL_POLICY_KEY);
  }

  public setChannelProps(channelProps: ChannelProps[]) {
    this.channelProps_ = channelProps;
    this.volume_.setChannelProps(channelProps);
    this.invalidate();
    this.channelChangeCallbacks_.forEach((callback) => callback());
  }

  public get channelProps(): ChannelProps[] | undefined {
    return this.channelProps_;
  }

  public resetChannelProps(): void {
    if (this.initialChannelProps_ !== undefined) {
      this.setChannelProps(this.initialChannelProps_);
    }
  }

  public addChannelChangeCallback(callback: () => void): void {
    this.channelChangeCallbacks_.push(callback);
  }

  public removeChannelChangeCallback(callback: () => void): void {
    const index = this.channelChangeCallbacks_.indexOf(callback);
    if (index === -1) {
      throw new Error(`Callback to remove could not be found: ${callback}`);
    }
    this.channelChangeCallbacks_.splice(index, 1);
  }

  /** @hidden */
  protected attach(context: IdetikContext) {
    if (!context.chunkManager.atlasEnabled) {
      throw new Error("AtlasVolumeLayer requires chunkAtlas: true on Idetik");
    }
    this.chunkStoreView_ = context.chunkManager.addView(
      this.source_,
      this.policy_
    );
    if (!this.chunkStoreView_.store.dimensions.z) {
      throw new Error("AtlasVolumeLayer requires a source with a z axis");
    }
    validateChannelPropsCount(
      this.channelProps_,
      this.chunkStoreView_.channelCount
    );
    this.chunkManager_ = context.chunkManager;
  }

  /** @hidden */
  protected detach(context: IdetikContext) {
    this.clearObjects();
    for (const texture of this.volume_.ownedTextures) {
      context.disposeTexture(texture);
    }
    this.renderedChunks_ = [];
    this.renderedLod_ = undefined;
    this.chunkStoreView_?.dispose();
    this.chunkStoreView_ = undefined;
  }

  /** @hidden */
  public get chunkStoreView(): ChunkStoreView | undefined {
    return this.chunkStoreView_;
  }

  public update(viewport?: Viewport): boolean {
    const view = this.chunkStoreView_;
    if (!viewport || !view) return false;

    const budgetVoxels =
      (this.chunkManager_!.memoryLimitBytes * VOLUME_BUDGET_FRACTION) /
      this.source_.loader.getBytesPerElement();
    view.updateChunksForVolumeLod(
      this.sliceCoords_,
      viewport.camera,
      viewport.getBufferRect().height,
      budgetVoxels
    );
    if (this.state !== "ready") this.setState("ready");

    const isCameraMoving = viewport.cameraControls?.isMoving ?? false;
    const stepSizeScale = isCameraMoving ? INTERACTIVE_STEP_SIZE_SCALE : 1.0;
    const stepSizeChanged = stepSizeScale !== this.interactiveStepSizeScale_;
    this.interactiveStepSizeScale_ = stepSizeScale;

    const chunksChanged = this.updateChunks(view);

    this.volume_.mode = this.mode;
    this.volume_.debug = this.debugMode !== "none";
    const appearance = [
      this.mode,
      this.debugMode,
      this.attenuation,
      this.debugShowDegenerateRays,
      this.relativeStepSize,
      this.opacityMultiplier,
      this.earlyTerminationAlpha,
    ].join();
    const appearanceChanged = appearance !== this.appearance_;
    this.appearance_ = appearance;

    return chunksChanged || stepSizeChanged || appearanceChanged;
  }

  private updateChunks(view: ChunkStoreView): boolean {
    const chunks = view.getChunksToRender();
    const lod = view.volumeLod;
    if (!lod) return false;
    const changed =
      lod !== this.renderedLod_ ||
      chunks.length !== this.renderedChunks_.length ||
      chunks.some(
        (chunk, i) =>
          chunk !== this.renderedChunks_[i].chunk ||
          chunk.atlasSlot !== this.renderedChunks_[i].atlasSlot
      );
    if (!changed) return false;

    const levels: AtlasVolumeLevel[] = [];
    for (let i = lod.lodMin; i <= lod.lodMax; i++) {
      levels.push(levelFor(view.store, i));
    }
    this.volume_.setChunks(chunks, levels, {
      starts: lod.starts,
      eye: [...lod.field.eye],
      dir: [...lod.field.dir],
    });

    if (lod.lodMin !== this.renderedLod_?.lodMin) {
      const { size, scale, translation } = levels[0];
      this.volume_.transform.setScale([
        size.x * scale.x,
        size.y * scale.y,
        size.z * scale.z,
      ]);
      this.volume_.transform.setTranslation([
        translation.x + (size.x * scale.x) / 2,
        translation.y + (size.y * scale.y) / 2,
        translation.z + (size.z * scale.z) / 2,
      ]);
    }

    if (!this.coverageGroups.get(null)?.length) this.addObject(this.volume_);
    this.renderedLod_ = lod;
    this.renderedChunks_ = chunks.map((chunk) => ({
      chunk,
      atlasSlot: chunk.atlasSlot,
    }));
    return true;
  }

  public getUniforms(): Record<string, unknown> {
    return {
      u_debugShowDegenerateRays: Number(this.debugShowDegenerateRays),
      u_relativeStepSize:
        this.relativeStepSize * this.interactiveStepSizeScale_,
      u_opacityMultiplier: this.opacityMultiplier,
      u_earlyTerminationAlpha: this.earlyTerminationAlpha,
      u_attenuation: this.attenuation,
      u_debugMode: DEBUG_MODES.indexOf(this.debugMode),
    };
  }
}

function levelFor(store: ChunkStore, lod: number): AtlasVolumeLevel {
  const { x, y, z } = store.dimensions;
  const axes = { x: x.lods[lod], y: y.lods[lod], z: z!.lods[lod] };
  const pick = (key: "size" | "scale" | "translation") => ({
    x: axes.x[key],
    y: axes.y[key],
    z: axes.z[key],
  });
  return {
    lod,
    size: pick("size"),
    scale: pick("scale"),
    translation: pick("translation"),
    chunkShape: store.chunkShape(lod),
    grid: store.getChunkCounts(lod),
    channelCount: store.channelCount,
  };
}
