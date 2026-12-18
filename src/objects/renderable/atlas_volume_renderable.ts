import { RenderableObject } from "../../core/renderable_object";
import { BoxGeometry } from "../geometry/box_geometry";
import { Texture3D } from "../textures/texture_3d";
import { type Texture, TextureDataType } from "../textures/texture";
import {
  ChannelProps,
  getColorMapColors,
  validateChannel,
} from "../../core/channel";
import type { Chunk } from "../../data/chunk";
import type { SpatialShape } from "../../data/chunking";
import { Logger } from "../../utilities/logger";

/** The chunk grid of one LOD of a volume. */
export type AtlasVolumeLevel = {
  lod: number;
  /** Size in voxels. */
  size: SpatialShape;
  chunkShape: SpatialShape;
  grid: SpatialShape;
  /** World units per voxel. */
  scale: SpatialShape;
  /** World position of the first voxel's corner. */
  translation: SpatialShape;
  channelCount: number;
};

/**
 * `"composite"` blends samples front to back by opacity; `"mip"` keeps each
 * channel's brightest sample, optionally attenuated by what lies in front.
 */
export type AtlasVolumeMode = "composite" | "mip";

/** Where each LOD is wanted, by depth along the view (see `VolumeLodState`). */
export type AtlasVolumeLodField = {
  /** `clipW` where each level starts being wanted, finest first. */
  starts: readonly number[];
  eye: readonly number[];
  dir: readonly number[];
};

const MAX_CHANNELS = 8;
const MAX_PAGES = 8;
export const MAX_LEVELS = 8;

/**
 * One box covering a whole volume, ray marched in a single pass across
 * chunks resident in a chunk atlas. A table texture maps each chunk of each
 * LOD and channel to its atlas slot. Each sample wants the LOD its depth
 * calls for and falls back to coarser LODs where that chunk is missing. Up to
 * 8 visible channels, 8 atlas pages and 8 LODs.
 *
 * @group Renderables
 */
export class AtlasVolumeRenderable extends RenderableObject {
  private channels_: ChannelProps[] = [];
  private pages_: Texture[] = [];
  private levels_: AtlasVolumeLevel[] = [];
  private levelZ_: number[] = [];
  private lod_?: AtlasVolumeLodField;
  private table_?: { data: Uint32Array; texture: Texture3D };
  private readonly colorMaps_: number[] = new Array(MAX_CHANNELS * 48 * 3).fill(
    0
  );
  private warnedPages_ = false;
  private mode_: AtlasVolumeMode = "composite";
  private debug_ = false;

  constructor() {
    super();
    this.geometry = new BoxGeometry(1, 1, 1, 1, 1, 1);
    this.cullFaceMode = "front";
    this.depthTest = false;
  }

  public get type() {
    return "AtlasVolumeRenderable";
  }

  /** Textures this renderable created, for disposal. */
  public get ownedTextures(): Texture[] {
    return this.table_ ? [this.table_.texture] : [];
  }

  /**
   * Points the slot table at the atlas slots of `chunks`. `levels` are the
   * LODs drawn, finest first; the ray marches in voxels of the first and the
   * last is the fallback. Chunks of other LODs or without a slot are ignored.
   */
  public setChunks(
    chunks: readonly Chunk[],
    levels: AtlasVolumeLevel[],
    lod: AtlasVolumeLodField
  ): void {
    if (levels.length > MAX_LEVELS) {
      throw new Error(`AtlasVolumeRenderable draws at most ${MAX_LEVELS} LODs`);
    }
    this.levels_ = levels;
    this.lod_ = lod;
    const table = this.tableFor(levels);

    this.pages_ = [];
    const levelOf = new Map(levels.map((level, i) => [level.lod, i]));
    for (const chunk of chunks) {
      const slot = chunk.atlasSlot;
      const level = levelOf.get(chunk.lod);
      if (!slot || !chunk.texture || level === undefined) continue;

      let page = this.pages_.indexOf(chunk.texture);
      if (page === -1) {
        if (this.pages_.length >= MAX_PAGES) {
          if (!this.warnedPages_) {
            Logger.warn(
              "VolumeRenderable",
              `Volume spans more than ${MAX_PAGES} atlas pages; skipping chunks`
            );
            this.warnedPages_ = true;
          }
          continue;
        }
        page = this.pages_.length;
        this.pages_.push(chunk.texture);
      }

      const { grid } = levels[level];
      const { x, y, z, c } = chunk.chunkIndex;
      const texture = table.texture;
      const layer = this.levelZ_[level] + c * grid.z + z;
      const i = 4 * ((layer * texture.height + y) * texture.width + x);
      table.data[i] = slot.origin.x;
      table.data[i + 1] = slot.origin.y;
      table.data[i + 2] = slot.origin.z;
      table.data[i + 3] = page + 1;
    }

    this.clearTextures();
    this.pages_.forEach((page, i) => this.setTexture(i, page));
    this.setTexture(this.pages_.length, table.texture);
    table.texture.data = table.data;

    this.updateProgram();
  }

  /** How samples along a ray combine. Defaults to `"composite"`. */
  public get mode(): AtlasVolumeMode {
    return this.mode_;
  }

  public set mode(mode: AtlasVolumeMode) {
    this.mode_ = mode;
    this.updateProgram();
  }

  /** Compiles in the debug modes, which slow every sample. */
  public get debug(): boolean {
    return this.debug_;
  }

  public set debug(debug: boolean) {
    this.debug_ = debug;
    this.updateProgram();
  }

  private updateProgram() {
    if (this.pages_.length === 0) return;
    const shader = dataTypeToShader(this.pages_[0].dataType);
    const mode = this.mode_ === "mip" ? "Mip" : "";
    this.programName = `${shader}${mode}${this.debug_ ? "Debug" : ""}`;
  }

  // Every level's grid stacked in z, channels within a level. Reused, and
  // cleared, while the size is unchanged.
  private tableFor(levels: AtlasVolumeLevel[]) {
    let width = 1;
    let height = 1;
    let depth = 0;
    this.levelZ_ = levels.map((level) => {
      width = Math.max(width, level.grid.x);
      height = Math.max(height, level.grid.y);
      const z = depth;
      depth += level.grid.z * level.channelCount;
      return z;
    });
    const texture = this.table_?.texture;
    if (
      this.table_ &&
      texture?.width === width &&
      texture.height === height &&
      texture.depth === depth
    ) {
      this.table_.data.fill(0);
      return this.table_;
    }
    this.markStaleTexture(texture);
    const data = new Uint32Array(4 * width * height * depth);
    const newTexture = new Texture3D(data, width, height, depth);
    newTexture.dataFormat = "rgba";
    this.table_ = { data, texture: newTexture };
    return this.table_;
  }

  public setChannelProps(channels: ChannelProps[]) {
    this.channels_ = channels;
  }

  public override getUniforms(): Record<string, unknown> {
    const volume = this.levels_[0];
    if (!volume || !this.lod_) return {};

    const channel: number[] = [];
    const colors: number[] = [];
    const hasColorMap: number[] = [];
    const valueOffset: number[] = [];
    const valueScale: number[] = [];
    const channelOpacity: number[] = [];
    const channelEmission: number[] = [];
    const texture = this.pages_[0] ?? null;
    const count = Math.max(this.channels_.length, volume.channelCount);
    for (let c = 0; c < count && channel.length < MAX_CHANNELS; c++) {
      const props = validateChannel(texture, this.channels_[c] ?? {});
      if (!props.visible) continue;
      const k = channel.length;
      channel.push(c);
      colors.push(...props.color.rgb);
      if (props.colorMap !== undefined) {
        const mapColors = getColorMapColors(props.colorMap);
        for (let j = 0; j < mapColors.length; j++) {
          this.colorMaps_[k * mapColors.length + j] = mapColors[j];
        }
        hasColorMap.push(1);
      } else {
        hasColorMap.push(0);
      }
      valueOffset.push(-props.contrastLimits[0]);
      valueScale.push(1 / (props.contrastLimits[1] - props.contrastLimits[0]));
      channelOpacity.push(props.opacity);
      channelEmission.push(props.emission);
    }

    const k = channel.length;
    const n = Math.max(k, 1);
    const pad = (values: number[], fill: number, width = 1) =>
      values.length > 0 ? values : new Array(width).fill(fill);
    const uniforms: Record<string, unknown> = {
      u_channelCount: k,
      "u_channel[0]": pad(channel, 0),
      "u_color[0]": pad(colors, 1, 3),
      "u_hasColorMap[0]": pad(hasColorMap, 0),
      ...(hasColorMap.includes(1) && {
        "u_colorMap[0]": this.colorMaps_.slice(0, n * 48 * 3),
      }),
      "u_valueOffset[0]": pad(valueOffset, 0),
      "u_valueScale[0]": pad(valueScale, 1),
      "u_channelOpacity[0]": pad(channelOpacity, 1),
      "u_channelEmission[0]": pad(channelEmission, 1),
      ...this.levelUniforms(volume),
      u_slots: this.pages_.length,
    };
    this.pages_.forEach((_, i) => {
      uniforms[`u_page${i}`] = i;
    });
    return uniforms;
  }

  // Each level relative to the volume's: voxel scale and offset from volume
  // voxels, its size, chunk grid, table layer and starting depth. Depth is
  // affine in volume voxels: clipW = dot(grad, p) + w0.
  private levelUniforms(volume: AtlasVolumeLevel) {
    const lod = this.lod_!;
    const axes = ["x", "y", "z"] as const;
    const flat = (
      f: (level: AtlasVolumeLevel, a: (typeof axes)[number]) => number
    ) => this.levels_.flatMap((level) => axes.map((a) => f(level, a)));
    const finite = (w: number) => Math.max(-1e30, Math.min(1e30, w));
    return {
      u_levelCount: this.levels_.length,
      u_lodMin: volume.lod,
      u_voxelScale: axes.map((a) => volume.scale[a]),
      u_volumeSize: axes.map((a) => volume.size[a]),
      "u_levelScale[0]": flat((l, a) => volume.scale[a] / l.scale[a]),
      "u_levelOffset[0]": flat(
        (l, a) => (volume.translation[a] - l.translation[a]) / l.scale[a]
      ),
      "u_levelSize[0]": flat((l, a) => l.size[a]),
      "u_levelChunkShape[0]": flat((l, a) => l.chunkShape[a]),
      "u_levelGrid[0]": flat((l, a) => l.grid[a]),
      "u_levelZ[0]": this.levelZ_,
      "u_levelStart[0]": this.levels_.map((_, i) => finite(lod.starts[i])),
      "u_levelStep[0]": this.levels_.map((l) =>
        Math.min(...axes.map((a) => l.scale[a] / volume.scale[a]))
      ),
      u_clipWGrad: axes.map((a, i) => lod.dir[i] * volume.scale[a]),
      u_clipW0: axes.reduce(
        (w, a, i) => w + lod.dir[i] * (volume.translation[a] - lod.eye[i]),
        0
      ),
    };
  }
}

function dataTypeToShader(
  dataType: TextureDataType
): "intAtlasVolume" | "uintAtlasVolume" | "floatAtlasVolume" {
  switch (dataType) {
    case "byte":
    case "int":
    case "short":
      return "intAtlasVolume";
    case "unsigned_short":
    case "unsigned_byte":
    case "unsigned_int":
      return "uintAtlasVolume";
    case "float":
    case "half_float":
      return "floatAtlasVolume";
  }
}
