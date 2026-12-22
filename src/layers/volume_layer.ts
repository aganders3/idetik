import { Chunk, ChunkSource, SliceCoordinates } from "../data/chunk";
import { Layer } from "../core/layer";
import { Camera } from "../objects/cameras/camera";
import { Viewport } from "../core/viewport";
import { VolumeRenderable } from "../objects/renderable/volume_renderable";
import type { Texture } from "../objects/textures/texture";
import type { IdetikContext } from "../idetik";
import { ChunkStoreView, INTERNAL_POLICY_KEY } from "../data/chunk_store_view";
import {
  DataDistribution,
  DataDistributionOptions,
  estimateDataDistributions,
} from "../data/data_distribution";
import {
  createExplorationPolicy,
  ImageSourcePolicy,
} from "../core/image_source_policy";
import { RenderablePool } from "../utilities/renderable_pool";
import { mat4, vec3, vec4 } from "gl-matrix";
import {
  ChannelProps,
  ChannelsEnabled,
  validateChannelPropsCount,
} from "../core/channel";

/**
 * Initialization properties for constructing a volume layer.
 */
export type VolumeLayerProps = {
  /** The chunked image source to stream from. */
  source: ChunkSource;
  /** Selects `t` and `c`. Spatial axes are ignored. */
  sliceCoords: SliceCoordinates;
  /** Streaming policy. Defaults to the exploration policy. */
  policy?: ImageSourcePolicy;
  /** Per-channel appearance. Length must match the source. */
  channelProps?: ChannelProps[];
};

const INTERACTIVE_STEP_SIZE_SCALE = 2.0;

/**
 * Settings for the synthetic projection, which shows each ray's most
 * salient depth instead of compositing along it.
 */
export type SyntheticProjection = {
  /** `-1` when dense material is dark, `1` when it is bright. */
  sign: number;
  /**
   * Noise standard deviation in data units of the fine, mid and coarse
   * bands (differences of successive mip levels) and of the selection band
   * (second level minus fourth).
   */
  sigma: [number, number, number, number];
  /** Selection band strength, in noise deviations, where weight saturates. */
  saturation: number;
  /** How strongly the most salient depth dominates the ray. */
  sharpness: number;
  /** Weight given to every sample, so empty rays show a plain average. */
  floor: number;
  /** Mip level the bands start from. */
  lod: number;
  /** Mip level of the values shown. */
  valueLod: number;
  /**
   * Data range the values are clipped to before anything else, so a few
   * extreme voxels cannot own the selection.
   */
  clip: [number, number];
  /**
   * Radius in voxels over which salience is averaged across the view, which
   * makes neighbouring rays agree on a depth. `0` turns it off.
   */
  smoothRadius: number;
  /**
   * Data value of empty background, which `flatten` and `spreadGain` keep and
   * `maskDensity` is measured from.
   */
  baseline: number;
  /**
   * How much of the slow variation in density is removed from the values
   * shown, from `0` to `1`. Slow means wider than 16 voxels.
   */
  flatten: number;
  /**
   * Leaves out contamination: material whose density, averaged over about 4
   * voxels, passes `baseline` by more than this. Rays through it show what
   * lies in front or behind. `0` turns it off.
   */
  maskDensity: number;
  /** How far around contamination the mask reaches, in voxels. */
  maskRadius: number;
  /**
   * Extra contrast for rays that average many depths, which would otherwise
   * look washed out next to rays that found one feature. Rays average when
   * their salience does not rise above `floor`.
   */
  spreadGain: number;
  /**
   * Takes the depth tint from the mean depth of the ray's salience raised to
   * twice this power, leaving out `floor`, so averaged rays keep a color.
   * `0` uses the same weights as the values. Ignored while `relief` is on.
   */
  tintSharpness: number;
  /**
   * Salience range, in noise deviations, over which the tint fades in when
   * `tintSharpness` is on, so noise in empty rays stays gray.
   */
  tintConfidence: [number, number];
  /** What color encodes. */
  tint: "none" | "depth" | "scale" | "spread" | "orientation";
  /** Salience range, in noise deviations, over which the tint fades in. */
  confidence: [number, number];
  /** Shows dense material bright when `sign` is `-1`. */
  invert: boolean;
  gamma: number;
  /** Brightness of the scale tint. */
  scaleGain: number;
  /** How far the depth tint replaces gray, from `0` to `1`. */
  tintStrength: number;
  /** Stretches depth about the middle of the volume before coloring. */
  depthContrast: number;
  /** How much the farthest material is dimmed, from `0` to `1`. */
  depthFade: number;
  /**
   * Spread of depths along a ray, as a fraction of the slab, over which
   * the depth tint fades because the pixel shows more than one feature.
   */
  spread: [number, number];
  /** Strength of the relief shading, `0` for none. */
  relief: number;
  /** How steep the relief is for a given gradient. */
  reliefScale: number;
  /**
   * How strongly material nearer the camera wins over material behind it,
   * per slab thickness. Stands in for occlusion in thick or hollow samples.
   * `0` turns it off.
   */
  frontBias: number;
  /** Depth through the slab that is in focus, from `0` to `1`. */
  focus: number;
  /** Width of the focus window as a fraction of the slab. `0` turns it off. */
  focusWidth: number;
  /** Weight left to material outside the focus window, from `0` to `1`. */
  focusContext: number;
};

/**
 * A layer that renders a chunked multi-channel image source as a 3D
 * volume.
 *
 * Volume layer ray marches the loaded chunks with premultiplied blending
 * and composites all visible channels in a single pass. The volume renders
 * at a single level of detail taken from the policy's `lod.min`, so pin
 * one with the policy when constructing the layer. While the camera moves
 * the ray march step size is doubled to keep interaction responsive.
 *
 * ```ts
 * const source = await OmeZarrImageSource.fromHttp({ url });
 *
 * const layer = new VolumeLayer({
 *   source,
 *   sliceCoords: { t: 0, c: undefined },
 *   policy: createExplorationPolicy({ lod: { min: 2, max: 2 } }),
 *   channelProps: [
 *     { color: "#00ffff", contrastLimits: [300, 1500] },
 *     { color: "#ff00ff", contrastLimits: [75, 500] },
 *   ],
 * });
 *
 * viewport.addLayer(layer);
 * ```
 *
 * @see {@link ImageLayer} for 2D slicing of the same data.
 *
 * @group Layers
 */
export class VolumeLayer extends Layer implements ChannelsEnabled {
  /** Identifies the layer type as `VolumeLayer`. */
  public readonly type = "VolumeLayer";

  /** Highlights rays of zero length for debugging. Defaults to `false`. */
  public debugShowDegenerateRays = false;

  /** Ray march step size relative to voxel size. Defaults to `1`. */
  public relativeStepSize = 1.0;

  /** Scales sample opacity during compositing. Defaults to `1`. */
  public opacityMultiplier = 1.0;

  /** Alpha where a ray stops early. Defaults to `0.99`. */
  public earlyTerminationAlpha = 0.99;

  /**
   * How rays turn into pixels. `"synthetic"` needs chunk mipmaps, see
   * `chunkMipmapLevels` on {@link Idetik}. Defaults to `"composite"`.
   */
  public projection: "composite" | "synthetic" = "composite";

  /** Settings used when {@link projection} is `"synthetic"`. */
  public synthetic: SyntheticProjection = {
    sign: 1,
    sigma: [1, 1, 1, 1],
    saturation: 40,
    sharpness: 3,
    floor: 1e-10,
    lod: 0,
    valueLod: 0,
    clip: [-3e38, 3e38],
    smoothRadius: 5,
    baseline: 0,
    flatten: 0,
    maskDensity: 0,
    maskRadius: 6,
    spreadGain: 0,
    tintSharpness: 0,
    tintConfidence: [0.5, 1.5],
    tint: "depth",
    confidence: [0.3, 1.5],
    invert: false,
    gamma: 1,
    scaleGain: 0.12,
    tintStrength: 1,
    depthContrast: 2,
    depthFade: 0.25,
    spread: [0.1, 0.3],
    relief: 0,
    reliefScale: 2,
    frontBias: 0,
    focus: 0.5,
    focusWidth: 0,
    focusContext: 0.05,
  };

  private readonly slabPlane_ = vec4.create();
  private slabViewDepth_ = 0;

  /** Volume ray marching reads scene depth to composite with occluding layers. */
  protected override requiresSceneDepth_ = true;

  private readonly source_: ChunkSource;
  private readonly sliceCoords_: SliceCoordinates;
  private readonly currentVolumes_: Map<string, VolumeRenderable> = new Map();
  private renderedChunks_: { chunk: Chunk; texture: Texture | undefined }[] =
    [];
  private readonly volumeToPoolKey_: Map<VolumeRenderable, string> = new Map();
  private readonly pool_ = new RenderablePool<VolumeRenderable>();
  private readonly initialChannelProps_?: ChannelProps[];
  private readonly channelChangeCallbacks_: Array<() => void> = [];
  private policy_: ImageSourcePolicy;
  private chunkStoreView_?: ChunkStoreView;
  private channelProps_?: ChannelProps[];

  private interactiveStepSizeScale_ = 1.0;

  private previousAppearanceState_ = {
    debugShowDegenerateRays: this.debugShowDegenerateRays,
    relativeStepSize: this.relativeStepSize,
    opacityMultiplier: this.opacityMultiplier,
    earlyTerminationAlpha: this.earlyTerminationAlpha,
  };

  // TODO: Make a debug config object to manage debug options
  private debugShowWireframes_ = false;

  /** Whether chunk bounding wireframes are drawn for debugging. */
  public get debugShowWireframes() {
    return this.debugShowWireframes_;
  }

  /** @param value - Whether to draw chunk wireframes. */
  public set debugShowWireframes(value: boolean) {
    if (this.debugShowWireframes_ === value) return;
    for (const volume of this.currentVolumes_.values()) {
      volume.wireframeEnabled = value;
    }
    this.debugShowWireframes_ = value;
    this.invalidate();
  }

  /**
   * Sets the streaming policy at runtime and reschedules loading. The
   * volume renders the level of detail given by the policy's `lod.min`.
   *
   * @param newPolicy - The policy to apply.
   */
  public set imageSourcePolicy(newPolicy: ImageSourcePolicy) {
    if (this.policy_ !== newPolicy) {
      this.policy_ = newPolicy;
      if (this.chunkStoreView_) {
        this.chunkStoreView_.setImageSourcePolicy(
          newPolicy,
          INTERNAL_POLICY_KEY
        );
      }
    }
  }

  /**
   * Applies new per-channel appearance settings to all visible volumes
   * and notifies channel change callbacks.
   *
   * @param channelProps - One entry per source channel.
   */
  public setChannelProps(channelProps: ChannelProps[]) {
    this.channelProps_ = channelProps;
    for (const volume of this.currentVolumes_.values()) {
      volume.setChannelProps(channelProps);
    }
    this.invalidate();
    this.channelChangeCallbacks_.forEach((callback) => {
      callback();
    });
  }

  /** The current per-channel appearance settings. */
  public get channelProps(): ChannelProps[] | undefined {
    return this.channelProps_;
  }

  /** Restores the channel settings passed at construction. */
  public resetChannelProps(): void {
    if (this.initialChannelProps_ !== undefined) {
      this.setChannelProps(this.initialChannelProps_);
    }
  }

  /**
   * Registers a callback invoked after every channel settings change.
   *
   * @param callback - The callback to add.
   */
  public addChannelChangeCallback(callback: () => void): void {
    this.channelChangeCallbacks_.push(callback);
  }

  /**
   * Removes a previously registered channel change callback.
   *
   * @param callback - The callback to remove.
   */
  public removeChannelChangeCallback(callback: () => void): void {
    const index = this.channelChangeCallbacks_.indexOf(callback);
    if (index === -1) {
      throw new Error(`Callback to remove could not be found: ${callback}`);
    }
    this.channelChangeCallbacks_.splice(index, 1);
  }

  /**
   * Creates a volume layer for the given source.
   *
   * @param props - Initialization properties.
   */
  constructor({ source, sliceCoords, policy, channelProps }: VolumeLayerProps) {
    super({ blendMode: "premultipliedOver" });
    this.source_ = source;
    this.sliceCoords_ = sliceCoords;
    this.policy_ = policy ?? createExplorationPolicy();
    this.initialChannelProps_ = channelProps;
    this.channelProps_ = channelProps;
    this.setState("initialized");
  }

  private getOrCreateVolume(key: string, chunks: Chunk[]): VolumeRenderable {
    const existing = this.currentVolumes_.get(key);
    if (existing) {
      for (const chunk of chunks) existing.updateVolumeWithChunk(chunk);
      return existing;
    }

    const poolKey = poolKeyForChunk(chunks[0]);
    const volume = this.pool_.acquire(poolKey) ?? new VolumeRenderable();
    volume.setChannelProps(this.channelProps_ ?? []);
    this.volumeToPoolKey_.set(volume, poolKey);

    for (const chunk of chunks) volume.updateVolumeWithChunk(chunk);
    this.updateVolumeTransform(volume, chunks[0]);
    return volume;
  }

  /** @hidden */
  protected attach(context: IdetikContext) {
    this.chunkStoreView_ = context.chunkManager.addView(
      this.source_,
      this.policy_
    );

    validateChannelPropsCount(
      this.channelProps_,
      this.chunkStoreView_.channelCount
    );
  }

  /** @hidden */
  protected detach(_context: IdetikContext) {
    for (const volume of this.currentVolumes_.values()) {
      this.releaseAndRemoveVolume(volume);
    }
    this.currentVolumes_.clear();
    this.renderedChunks_ = [];
    this.clearObjects();
    this.chunkStoreView_?.dispose();
    this.chunkStoreView_ = undefined;
  }

  private updateChunks(): boolean {
    if (!this.chunkStoreView_) {
      return false;
    }

    if (this.state !== "ready") this.setState("ready");

    const chunksToRender = this.chunkStoreView_.getChunksToRender();

    const chunksChanged =
      chunksToRender.length !== this.renderedChunks_.length ||
      chunksToRender.some(
        (chunk, index) =>
          chunk !== this.renderedChunks_[index].chunk ||
          chunk.texture !== this.renderedChunks_[index].texture
      );

    if (!chunksChanged) return false;

    const groupedChunks = groupBySpatialIndex(chunksToRender);
    for (const [key, volume] of this.currentVolumes_) {
      if (!groupedChunks.has(key)) {
        this.releaseAndRemoveVolume(volume);
        this.currentVolumes_.delete(key);
      }
    }

    for (const [key, chunks] of groupedChunks) {
      const volume = this.getOrCreateVolume(key, chunks);
      volume.wireframeEnabled = this.debugShowWireframes;
      this.currentVolumes_.set(key, volume);
    }

    this.renderedChunks_ = chunksToRender.map((chunk) => ({
      chunk,
      texture: chunk.texture,
    }));

    return true;
  }

  private updateVolumeTransform(volume: VolumeRenderable, chunk: Chunk) {
    const worldSize = {
      x: chunk.shape.x * chunk.scale.x,
      y: chunk.shape.y * chunk.scale.y,
      z: chunk.shape.z * chunk.scale.z,
    };
    volume.transform.setScale([worldSize.x, worldSize.y, worldSize.z]);
    vec3.set(volume.voxelScale, chunk.scale.x, chunk.scale.y, chunk.scale.z);
    const originOffset = {
      x: (chunk.shape.x * chunk.scale.x) / 2,
      y: (chunk.shape.y * chunk.scale.y) / 2,
      z: (chunk.shape.z * chunk.scale.z) / 2,
    };
    volume.transform.setTranslation([
      chunk.offset.x + originOffset.x,
      chunk.offset.y + originOffset.y,
      chunk.offset.z + originOffset.z,
    ]);
  }

  private releaseAndRemoveVolume(volume: VolumeRenderable) {
    volume.reset();
    this.pool_.release(this.volumeToPoolKey_.get(volume)!, volume);
    this.volumeToPoolKey_.delete(volume);
  }

  /**
   * Streams chunks for the current view and rebuilds the volume set
   * sorted front to back. Called automatically once per frame.
   *
   * @param viewport - The viewport being rendered.
   */
  public update(viewport?: Viewport): boolean {
    if (!viewport || !this.chunkStoreView_) {
      return false;
    }

    this.chunkStoreView_.updateChunksForVolume(
      this.sliceCoords_,
      viewport.camera.getViewProjection()
    );

    const isCameraMoving = viewport.cameraControls?.isMoving ?? false;
    // The synthetic projection picks one depth per ray, and coarser steps
    // make that pick jump while the camera moves
    const stepSizeScale =
      isCameraMoving && this.projection !== "synthetic"
        ? INTERACTIVE_STEP_SIZE_SCALE
        : 1.0;
    const stepSizeChanged = stepSizeScale !== this.interactiveStepSizeScale_;

    this.interactiveStepSizeScale_ = stepSizeScale;

    const chunksChanged = this.updateChunks();
    const orderChanged = this.rebuildObjects(viewport.camera);
    const appearanceChanged = this.updateAppearanceState();
    if (this.projection === "synthetic") {
      this.updateSlabPlane(viewport.camera);
    }

    return (
      chunksChanged || orderChanged || stepSizeChanged || appearanceChanged
    );
  }

  // Depth is measured through the slab along the layer's z axis, from 0 at
  // its start, so a feature keeps its color as the camera moves
  private updateSlabPlane(camera: Camera) {
    let near = -Infinity;
    let far = Infinity;
    const center = vec3.create();
    for (const volume of this.currentVolumes_.values()) {
      near = Math.max(near, volume.boundingBox.max[2]);
      far = Math.min(far, volume.boundingBox.min[2]);
      vec3.add(center, center, volume.boundingBox.max);
      vec3.add(center, center, volume.boundingBox.min);
    }
    vec3.scale(center, center, 0.5 / Math.max(this.currentVolumes_.size, 1));
    vec3.transformMat4(center, center, camera.viewMatrix);
    this.slabViewDepth_ = -center[2];
    const toWorld = mat4.invert(mat4.create(), camera.viewMatrix);
    if (!(far < near) || !toWorld) return;
    const scale = 1 / (near - far);
    vec4.set(
      this.slabPlane_,
      toWorld[2] * scale,
      toWorld[6] * scale,
      toWorld[10] * scale,
      (toWorld[14] - far) * scale
    );
  }

  /** Marks the synthetic projection settings as changed. */
  public invalidateProjection() {
    this.invalidate();
  }

  private get usesTintMoment() {
    const { tint, relief, tintSharpness } = this.synthetic;
    return tint === "depth" && relief <= 0 && tintSharpness > 0;
  }

  /** @hidden */
  public override get resolveUniforms() {
    if (this.projection !== "synthetic") return null;
    const s = this.synthetic;
    const [low, high] = this.channelProps_?.find((c) => c.visible !== false)
      ?.contrastLimits ?? [0, 1];
    return {
      u_baseline: (s.baseline - low) / (high - low),
      u_spreadGain: s.spreadGain,
      u_tintMoment: Number(this.usesTintMoment),
      u_tintConfidence: s.tintConfidence,
      u_tint: ["none", "depth", "scale", "spread", "orientation"].indexOf(
        s.tint
      ),
      u_spread: s.spread,
      u_relief: s.relief,
      u_reliefScale: s.reliefScale,
      u_invert: Number(s.invert),
      u_gamma: s.gamma,
      u_confidence: s.confidence,
      u_scaleGain: s.scaleGain,
      u_tintStrength: s.tintStrength,
      u_depthContrast: s.depthContrast,
      u_depthCenter: s.focusWidth > 0 ? s.focus : 0.5,
      u_depthFade: s.depthFade,
    };
  }

  private updateAppearanceState(): boolean {
    const previous = this.previousAppearanceState_;

    const changed =
      this.debugShowDegenerateRays !== previous.debugShowDegenerateRays ||
      this.relativeStepSize !== previous.relativeStepSize ||
      this.opacityMultiplier !== previous.opacityMultiplier ||
      this.earlyTerminationAlpha !== previous.earlyTerminationAlpha;

    if (!changed) return false;

    this.previousAppearanceState_ = {
      debugShowDegenerateRays: this.debugShowDegenerateRays,
      relativeStepSize: this.relativeStepSize,
      opacityMultiplier: this.opacityMultiplier,
      earlyTerminationAlpha: this.earlyTerminationAlpha,
    };

    return true;
  }

  private rebuildObjects(camera: Camera): boolean {
    const volumes = Array.from(this.currentVolumes_.values());
    sortBackToFront(volumes, camera);

    const previous = this.coverageGroups.get(null) ?? [];
    const orderChanged =
      volumes.length !== previous.length ||
      volumes.some((volume, index) => volume !== previous[index]);
    if (!orderChanged) return false;

    this.clearObjects();
    for (const volume of volumes) {
      this.addObject(volume);
    }
    return true;
  }

  /**
   * Estimates each channel's value distribution from the chunks the layer
   * draws, using voxels sampled from each chunk when it loaded. Channels
   * with nothing drawn yet are omitted. The estimate changes as chunks load.
   */
  public estimateDataDistribution(
    options?: DataDistributionOptions
  ): DataDistribution[] {
    const view = this.chunkStoreView_;
    if (!view) return [];
    return estimateDataDistributions(
      view.getChunksToRender(),
      view.currentLOD,
      options
    );
  }

  /** @hidden */
  public get chunkStoreView(): ChunkStoreView | undefined {
    return this.chunkStoreView_;
  }

  /** Returns the ray marching uniforms for this layer. */
  public getUniforms(): Record<string, unknown> {
    return {
      u_debugShowDegenerateRays: Number(this.debugShowDegenerateRays),
      u_relativeStepSize:
        this.relativeStepSize * this.interactiveStepSizeScale_,
      u_opacityMultiplier: this.opacityMultiplier,
      u_earlyTerminationAlpha: this.earlyTerminationAlpha,
      u_projectionMode:
        this.projection !== "synthetic"
          ? 0
          : this.synthetic.tint === "scale"
            ? 2
            : 1,
      u_slabPlane: this.slabPlane_,
      u_synthSign: this.synthetic.sign,
      u_synthSigma: this.synthetic.sigma,
      u_synthSaturation: this.synthetic.saturation,
      u_synthSharpness: this.synthetic.sharpness,
      u_synthFloor: this.synthetic.floor,
      u_synthLod: this.synthetic.lod,
      u_synthValueLod: this.synthetic.valueLod,
      u_synthClip: this.synthetic.clip,
      u_synthFlatten: [this.synthetic.flatten, this.synthetic.baseline],
      u_synthSmoothRadius: this.synthetic.smoothRadius,
      u_synthMask: [
        this.synthetic.maskDensity,
        this.synthetic.baseline,
        this.synthetic.maskRadius,
      ],
      u_synthExtra:
        this.synthetic.tint === "orientation"
          ? 2
          : this.synthetic.relief > 0
            ? 1
            : this.usesTintMoment
              ? 3
              : 0,
      u_synthTintSharpness: this.synthetic.tintSharpness,
      u_synthFront: [this.synthetic.frontBias, this.slabViewDepth_],
      u_synthFocus: [
        this.synthetic.focus,
        this.synthetic.focusWidth,
        this.synthetic.focusContext,
      ],
    };
  }
}

function spatialKey(chunk: Chunk): string {
  const { x, y, z, t } = chunk.chunkIndex;
  return `${x}:${y}:${z}:${t}`;
}

function groupBySpatialIndex(chunks: Chunk[]): Map<string, Chunk[]> {
  const grouped = new Map<string, Chunk[]>();
  for (const chunk of chunks) {
    const key = spatialKey(chunk);
    let group = grouped.get(key);
    if (!group) {
      group = [];
      grouped.set(key, group);
    }
    group.push(chunk);
  }
  return grouped;
}

export function poolKeyForChunk(chunk: Chunk) {
  return [
    `lod${chunk.lod}`,
    `shape${chunk.shape.x}x${chunk.shape.y}x${chunk.shape.z}`,
    `align${chunk.rowAlignmentBytes}`,
  ].join(":");
}

function sortBackToFront(objects: VolumeRenderable[], camera: Camera) {
  const cameraPosition = camera.position;
  const depths = new Map<VolumeRenderable, number>();

  for (const object of objects) {
    const center = object.transform.translation;
    depths.set(object, vec3.squaredDistance(cameraPosition, center));
  }

  objects.sort((a, b) => depths.get(b)! - depths.get(a)!);
}
