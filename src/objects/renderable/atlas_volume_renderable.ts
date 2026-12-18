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

type SlotTable = {
  level: AtlasVolumeLevel;
  data: Uint32Array;
  texture: Texture3D;
};

const MAX_CHANNELS = 8;
const MAX_PAGES = 8;

/**
 * One box covering a whole volume, ray marched in a single pass across
 * chunks resident in a chunk atlas. A table texture per LOD maps each chunk
 * and channel to its atlas slot; where a chunk is missing the ray samples a
 * coarser fallback LOD instead. Up to 8 visible channels and 8 atlas pages.
 *
 * @group Renderables
 */
export class AtlasVolumeRenderable extends RenderableObject {
  private channels_: ChannelProps[] = [];
  private pages_: Texture[] = [];
  private volume_?: SlotTable;
  private fallback_?: SlotTable;
  private readonly colorMaps_: number[] = new Array(MAX_CHANNELS * 48 * 3).fill(
    0
  );
  private warnedPages_ = false;
  private mode_: AtlasVolumeMode = "composite";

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
    return [this.volume_?.texture, this.fallback_?.texture].filter(
      (texture): texture is Texture3D => texture !== undefined
    );
  }

  /**
   * Points the slot tables at the atlas slots of `chunks`. Chunks of other
   * LODs or without a slot are ignored.
   */
  public setChunks(
    chunks: readonly Chunk[],
    volume: AtlasVolumeLevel,
    fallback?: AtlasVolumeLevel
  ): void {
    this.volume_ = this.tableFor(this.volume_, volume);
    this.fallback_ = fallback && this.tableFor(this.fallback_, fallback);

    this.pages_ = [];
    for (const chunk of chunks) {
      const slot = chunk.atlasSlot;
      if (!slot || !chunk.texture) continue;
      const table: SlotTable | undefined =
        chunk.lod === volume.lod
          ? this.volume_
          : chunk.lod === fallback?.lod
            ? this.fallback_
            : undefined;
      if (!table) continue;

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

      const grid: SpatialShape = table.level.grid;
      const { x, y, z, c } = chunk.chunkIndex;
      const i = 4 * (((c * grid.z + z) * grid.y + y) * grid.x + x);
      table.data[i] = slot.origin.x;
      table.data[i + 1] = slot.origin.y;
      table.data[i + 2] = slot.origin.z;
      table.data[i + 3] = page + 1;
    }

    this.clearTextures();
    this.pages_.forEach((page, i) => this.setTexture(i, page));
    this.setTexture(this.pages_.length, this.volume_.texture);
    this.setTexture(
      this.pages_.length + 1,
      (this.fallback_ ?? this.volume_).texture
    );
    for (const table of [this.volume_, this.fallback_]) {
      if (table) table.texture.data = table.data;
    }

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

  private updateProgram() {
    if (this.pages_.length === 0) return;
    const shader = dataTypeToShader(this.pages_[0].dataType);
    this.programName = this.mode_ === "mip" ? `${shader}Mip` : shader;
  }

  // Reuses the table when the grid is unchanged, clearing it.
  private tableFor(
    table: SlotTable | undefined,
    level: AtlasVolumeLevel
  ): SlotTable {
    const { x, y, z } = level.grid;
    const depth = z * level.channelCount;
    const texture = table?.texture;
    if (
      texture &&
      texture.width === x &&
      texture.height === y &&
      texture.depth === depth
    ) {
      table.data.fill(0);
      return { ...table, level };
    }
    this.markStaleTexture(texture);
    const data = new Uint32Array(4 * x * y * depth);
    const newTexture = new Texture3D(data, x, y, depth);
    newTexture.dataFormat = "rgba";
    return { level, data, texture: newTexture };
  }

  public setChannelProps(channels: ChannelProps[]) {
    this.channels_ = channels;
  }

  public override getUniforms(): Record<string, unknown> {
    const volume = this.volume_;
    if (!volume) return {};

    const channel: number[] = [];
    const colors: number[] = [];
    const hasColorMap: number[] = [];
    const valueOffset: number[] = [];
    const valueScale: number[] = [];
    const channelOpacity: number[] = [];
    const channelEmission: number[] = [];
    const texture = this.pages_[0] ?? null;
    const count = Math.max(this.channels_.length, volume.level.channelCount);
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
    const vec = (s: SpatialShape) => [s.x, s.y, s.z];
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
      u_voxelScale: vec(volume.level.scale),
      u_volumeSize: vec(volume.level.size),
      u_chunkShape: vec(volume.level.chunkShape),
      u_grid: vec(volume.level.grid),
      u_slots: this.pages_.length,
      u_fallbackSlots: this.pages_.length + 1,
      u_hasFallback: Number(this.fallback_ !== undefined),
    };
    this.pages_.forEach((_, i) => {
      uniforms[`u_page${i}`] = i;
    });

    const fallback = this.fallback_?.level ?? volume.level;
    const v = volume.level;
    uniforms.u_fallbackSize = vec(fallback.size);
    uniforms.u_fallbackChunkShape = vec(fallback.chunkShape);
    uniforms.u_fallbackGrid = vec(fallback.grid);
    uniforms.u_fallbackScale = (["x", "y", "z"] as const).map(
      (a) => v.scale[a] / fallback.scale[a]
    );
    uniforms.u_fallbackOffset = (["x", "y", "z"] as const).map(
      (a) => (v.translation[a] - fallback.translation[a]) / fallback.scale[a]
    );
    return uniforms;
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
