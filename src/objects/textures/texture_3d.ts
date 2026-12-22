import { DataTextureTypedArray, Texture, bufferToDataType } from "./texture";
import { Chunk } from "../../data/chunk";

export class Texture3D extends Texture {
  private readonly width_: number;
  private readonly height_: number;
  private readonly depth_: number;

  constructor(
    data: DataTextureTypedArray,
    width: number,
    height: number,
    depth: number
  ) {
    super();
    this.dataFormat = "scalar";
    this.dataType = bufferToDataType(data);

    this.data_ = data;
    this.width_ = width;
    this.height_ = height;
    this.depth_ = depth;
  }

  public get type() {
    return "Texture3D";
  }

  public get width() {
    return this.width_;
  }

  public get height() {
    return this.height_;
  }

  public get depth() {
    return this.depth_;
  }

  public static createWithChunk(chunk: Chunk, mipmapLevels = 1) {
    const source = chunk.data;
    if (!source) {
      throw new Error(
        "Unable to create texture, chunk data is not initialized."
      );
    }

    // Integer textures cannot be filtered or mipmapped
    const data =
      mipmapLevels > 1 && !(source instanceof Float32Array)
        ? Float32Array.from(source)
        : source;
    const texture = new Texture3D(
      data,
      chunk.shape.x,
      chunk.shape.y,
      chunk.shape.z
    );
    texture.unpackAlignment = chunk.rowAlignmentBytes;
    const isFloat =
      texture.dataType === "float" || texture.dataType === "half_float";
    if (mipmapLevels > 1 && isFloat) {
      const maxDim = Math.max(chunk.shape.x, chunk.shape.y, chunk.shape.z);
      texture.mipmapLevels = Math.min(
        mipmapLevels,
        Math.floor(Math.log2(maxDim)) + 1
      );
      texture.minFilter = "linear";
      texture.maxFilter = "linear";
    }
    return texture;
  }
}
