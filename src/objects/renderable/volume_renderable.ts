import { RenderableObject } from "../../core/renderable_object";
import { BoxGeometry } from "../geometry/box_geometry";
import { type Texture, TextureDataType } from "../textures/texture";
import {
  Channel,
  ChannelProps,
  getColorMapColors,
  validateChannel,
  validateChannels,
} from "../../core/channel";
import { vec3 } from "gl-matrix";
import type { Chunk } from "../../data/chunk";

/**
 * Initialization properties for constructing a volume renderable.
 */
export type VolumeRenderableProps = {
  /** Channel appearance settings. Defaults to `[]`. */
  channelProps?: ChannelProps[];
};

/**
 * A ray-marched box that draws multi-channel volumetric data.
 *
 * The renderable draws a unit box and ray marches through 3D chunk
 * textures in the fragment shader. Up to 4 channels, or 8 from a chunk
 * atlas, blend in a single pass and all loaded channels must share one texture data type. Front
 * faces are culled and depth testing is off by default.
 * {@link VolumeLayer} constructs and pools one instance per spatial chunk
 * group, streams chunk textures in with {@link updateVolumeWithChunk},
 * and sizes the box through the transform.
 *
 * @group Renderables
 */
export class VolumeRenderable extends RenderableObject {
  /**
   * World size of a voxel along each axis. Layers set it from the chunk
   * scale so ray march steps account for anisotropic voxels. Defaults to
   * `[1, 1, 1]`.
   */
  public voxelScale: vec3 = vec3.fromValues(1, 1, 1);

  private channels_: Required<Channel>[];
  private loadedChannels_: Set<number> = new Set();
  private readonly colorMaps_: number[] = new Array(
    MAX_ATLAS_CHANNELS * 48 * 3
  ).fill(0);
  // Set when channels are slots of a chunk atlas, which is texture 0.
  private atlas_?: { chunkSize: vec3; slotOrigins: Map<number, vec3> };

  private readonly channelToTextureIndex_: Map<number, number> = new Map();

  /**
   * Creates an empty volume renderable.
   *
   * @param props - Initialization properties.
   */
  constructor({ channelProps = [] }: VolumeRenderableProps = {}) {
    super();
    this.geometry = new BoxGeometry(1, 1, 1, 1, 1, 1);
    this.cullFaceMode = "front";
    this.depthTest = false;
    this.channels_ = [];
    this.setChannelProps(channelProps);
  }

  /** Identifies the renderable type as `VolumeRenderable`. */
  public get type() {
    return "VolumeRenderable";
  }

  /**
   * Loads or refreshes the texture for the chunk's channel. The channel
   * index comes from the chunk and the texture's data type selects the
   * volume shader, so every channel must share one data type. Chunks
   * without a texture are ignored.
   *
   * @param chunk - The chunk holding the channel texture.
   */
  public updateVolumeWithChunk(chunk: Chunk): void {
    if (!chunk.texture) return;

    const channelIndex = chunk.chunkIndex.c;

    if (chunk.atlasSlot) {
      const { x, y, z } = chunk.atlasSlot.origin;
      this.atlas_ ??= {
        chunkSize: vec3.fromValues(chunk.shape.x, chunk.shape.y, chunk.shape.z),
        slotOrigins: new Map(),
      };
      this.atlas_.slotOrigins.set(channelIndex, vec3.fromValues(x, y, z));
      let page = this.textures.indexOf(chunk.texture);
      if (page === -1) {
        if (this.textures.length >= MAX_ATLAS_PAGES) {
          throw new Error(
            `A volume chunk's channels span more than ${MAX_ATLAS_PAGES} atlas pages`
          );
        }
        page = this.textures.length;
        this.setTexture(page, chunk.texture);
      }
      this.channelToTextureIndex_.set(channelIndex, page);
      this.programName = `${dataTypeToVolumeShader(chunk.texture.dataType)}Atlas`;
      this.loadedChannels_.add(channelIndex);
      return;
    }

    const textureIndex = this.channelToTextureIndex_.get(channelIndex);
    if (textureIndex !== undefined) {
      this.updateChannelTexture(textureIndex, chunk.texture);
    } else {
      this.addChannelTexture(channelIndex, chunk.texture);
    }

    this.loadedChannels_.add(channelIndex);
  }

  private addChannelTexture(channelIndex: number, texture: Texture): void {
    const textureIndex = this.textures.length;

    this.setTexture(textureIndex, texture);
    this.channelToTextureIndex_.set(channelIndex, textureIndex);

    const newProgramName = dataTypeToVolumeShader(texture.dataType);
    if (this.programName && this.programName !== newProgramName) {
      throw new Error(
        `Volume renderable does not support multiple channels with different data types. Existing program: ${this.programName}, new channel data type: ${texture.dataType} and program: ${newProgramName}`
      );
    }

    this.programName = newProgramName;
  }

  private updateChannelTexture(textureIndex: number, texture: Texture): void {
    this.setTexture(textureIndex, texture);
  }

  /**
   * Marks all channels as not loaded so they stop rendering until the
   * next chunk update. The textures themselves are kept.
   */
  public clearLoadedChannels() {
    this.loadedChannels_ = new Set();
  }

  /**
   * Clears all textures and channel state so the renderable can be
   * pooled and reused for another chunk.
   */
  public reset() {
    this.clearTextures();
    this.channelToTextureIndex_.clear();
    this.clearLoadedChannels();
    this.atlas_ = undefined;
  }

  /**
   * Returns per-channel color, contrast, opacity, emission and visibility
   * uniforms for the loaded channels, up to 4 with one texture per channel or
   * 8 from an atlas, plus the voxel scale and the textures to sample.
   */
  public override getUniforms(): Record<string, number[] | number> {
    const atlas = this.atlas_;
    const maxChannels = atlas ? MAX_ATLAS_CHANNELS : MAX_TEXTURE_CHANNELS;
    const colors = new Array(maxChannels * 3).fill(1);
    const hasColorMap = new Array(maxChannels).fill(0);
    const valueOffset = new Array(maxChannels).fill(0);
    const valueScale = new Array(maxChannels).fill(1);
    const channelOpacity = new Array(maxChannels).fill(1);
    const channelEmission = new Array(maxChannels).fill(1);
    const slotOrigins = new Array(maxChannels * 3).fill(0);
    const slotPages = new Array(maxChannels).fill(0);
    const samplerUniforms: number[] = [];

    // Allow to render without channel props specified
    const numTotalChannels = Math.max(
      this.channels_.length,
      this.channelToTextureIndex_.size
    );

    let k = 0;
    for (let i = 0; i < numTotalChannels && k < maxChannels; i++) {
      const textureIndex = this.channelToTextureIndex_.get(i);
      if (textureIndex === undefined || !this.loadedChannels_.has(i)) continue;

      const texture = this.textures[textureIndex];
      const channel = validateChannel(texture, this.channels_[i] || {});
      if (!channel.visible) continue;

      const [r, g, b] = channel.color.rgb;
      colors[k * 3] = r;
      colors[k * 3 + 1] = g;
      colors[k * 3 + 2] = b;
      if (channel.colorMap !== undefined) {
        const mapColors = getColorMapColors(channel.colorMap);
        for (let j = 0; j < mapColors.length; j++) {
          this.colorMaps_[k * mapColors.length + j] = mapColors[j];
        }
        hasColorMap[k] = 1;
      }

      if (atlas) {
        slotOrigins.splice(k * 3, 3, ...atlas.slotOrigins.get(i)!);
        slotPages[k] = textureIndex;
      } else {
        samplerUniforms.push(textureIndex);
      }
      valueOffset[k] = -channel.contrastLimits[0];
      valueScale[k] =
        1 / (channel.contrastLimits[1] - channel.contrastLimits[0]);

      channelOpacity[k] = channel.opacity;
      channelEmission[k] = channel.emission;
      k++;
    }

    // Upload only the visible channels' entries; uniform uploads dominate
    // the CPU cost of drawing many chunks.
    const n = Math.max(k, 1);
    const uniforms: Record<string, number[] | number> = {
      u_channelCount: k,
      "u_color[0]": colors.slice(0, n * 3),
      "u_hasColorMap[0]": hasColorMap.slice(0, n),
      ...(hasColorMap.includes(1) && {
        "u_colorMap[0]": this.colorMaps_.slice(0, n * 48 * 3),
      }),
      "u_valueOffset[0]": valueOffset.slice(0, n),
      "u_valueScale[0]": valueScale.slice(0, n),
      "u_channelOpacity[0]": channelOpacity.slice(0, n),
      "u_channelEmission[0]": channelEmission.slice(0, n),
      u_voxelScale: [
        this.voxelScale[0],
        this.voxelScale[1],
        this.voxelScale[2],
      ],
    };
    if (atlas) {
      this.textures.forEach((_, page) => {
        uniforms[`u_atlas${page}`] = page;
      });
      uniforms["u_slotPage[0]"] = slotPages.slice(0, n);
      uniforms["u_slotOrigin[0]"] = slotOrigins.slice(0, n * 3);
      uniforms.u_chunkSize = [...atlas.chunkSize];
    } else {
      samplerUniforms.forEach((textureIndex, i) => {
        uniforms[`u_channel${i}Sampler`] = textureIndex;
      });
    }
    return uniforms;
  }

  /**
   * Get an available texture for a channel. If desiredChannelIndex is provided, it will try to return the texture for that channel index. If that texture is not available, or no desiredChannelIndex is passed, return the first available channel texture. This is used to determine which texture to use when updating channel properties, since channel properties can be updated even if the channel's texture hasn't been loaded yet. If no textures are available, it returns null, which signals that default contrast limits should be used when validating the channel properties.
   */
  private getAvailableChannelTexture(
    desiredChannelIndex?: number
  ): Texture | null {
    if (desiredChannelIndex !== undefined) {
      const textureIndex = this.channelToTextureIndex_.get(desiredChannelIndex);
      if (textureIndex !== undefined) return this.textures[textureIndex];
    }

    const firstTextureIndex = this.channelToTextureIndex_.values().next().value;
    return firstTextureIndex !== undefined
      ? this.textures[firstTextureIndex]
      : null;
  }

  /**
   * Replaces the appearance settings for all channels.
   *
   * @param channels - The new channel settings.
   */
  public setChannelProps(channels: ChannelProps[]) {
    this.channels_ = validateChannels(
      this.getAvailableChannelTexture(),
      channels
    );
  }

  /**
   * Updates one property of the channel at the given index and
   * revalidates it against the channel's texture when available.
   *
   * @param channelIndex - The channel to update.
   * @param property - The property name to set.
   * @param value - The new value.
   */
  public setChannelProperty<K extends keyof ChannelProps>(
    channelIndex: number,
    property: K,
    value: Required<ChannelProps>[K]
  ) {
    const newChannel = validateChannel(
      this.getAvailableChannelTexture(channelIndex),
      {
        ...this.channels_[channelIndex],
        [property]: value,
      }
    );

    this.channels_[channelIndex] = newChannel;
  }
}

const MAX_TEXTURE_CHANNELS = 4;
const MAX_ATLAS_CHANNELS = 8;
const MAX_ATLAS_PAGES = 4;

function dataTypeToVolumeShader(
  dataType: TextureDataType
): "intVolume" | "uintVolume" | "floatVolume" {
  switch (dataType) {
    case "byte":
    case "int":
    case "short":
      return "intVolume";
    case "unsigned_short":
    case "unsigned_byte":
    case "unsigned_int":
      return "uintVolume";
    case "float":
    case "half_float":
      return "floatVolume";
  }
}
