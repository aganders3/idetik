import { DataTextureTypedArray, Texture, bufferToDataType } from "./texture";
import { Chunk } from "../../data/chunk";

type Extent = { x: number; y: number; z: number };

/**
 * A box of a larger 3D array, uploaded to part of a texture.
 *
 * `data` holds the whole array of `dataShape`, x fastest. The box of `size`
 * starting at `from` in the array is written to `to` in the texture, so
 * assembling a texture from several arrays needs no CPU copy.
 */
export type TextureRegion = {
  data: DataTextureTypedArray;
  dataShape: Extent;
  from: Extent;
  to: Extent;
  size: Extent;
};

export class Texture3D extends Texture {
  private readonly width_: number;
  private readonly height_: number;
  private readonly depth_: number;
  private regions_: TextureRegion[] | null = null;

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

  /** Boxes to upload instead of `data`, when the texture is assembled. */
  public get regions(): readonly TextureRegion[] | null {
    return this.regions_;
  }

  /** Queues boxes to upload into the existing texture on its next bind. */
  public setRegions(regions: TextureRegion[]): void {
    this.data_ = null;
    this.regions_ = regions;
    this.needsUpdate = true;
  }

  /** A texture with storage but no data, filled later with regions. */
  public static createEmpty(
    sample: DataTextureTypedArray,
    width: number,
    height: number,
    depth: number
  ): Texture3D {
    const texture = new Texture3D(sample, width, height, depth);
    texture.setRegions([]);
    return texture;
  }

  public override releaseCpuData(): void {
    super.releaseCpuData();
    this.regions_ = null;
  }

  public static createWithChunk(chunk: Chunk) {
    const regions = chunk.regions;
    const source = chunk.data ?? regions?.[0]?.data;
    if (!source) {
      throw new Error(
        "Unable to create texture, chunk data is not initialized."
      );
    }

    const texture = new Texture3D(
      source,
      chunk.shape.x,
      chunk.shape.y,
      chunk.shape.z
    );
    if (!chunk.data && regions) {
      texture.data_ = null;
      texture.regions_ = regions;
    }
    texture.unpackAlignment = chunk.rowAlignmentBytes;
    return texture;
  }
}
