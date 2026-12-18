import { Texture3D, TextureRegion } from "../objects/textures/texture_3d";
import type { DataTextureTypedArray } from "../objects/textures/texture";
import type { SpatialShape } from "./chunking";

// Browsers refuse single textures of a few GB, so an atlas is split into
// pages no larger than this.
const MAX_PAGE_BYTES = 512 * 1024 * 1024;

export type AtlasSlot = {
  index: number;
  page: number;
  /** Texel position of the slot's first voxel in its page. */
  origin: SpatialShape;
};

/**
 * Chunks of one store and LOD, each in a slot of the store's chunk shape in
 * one of a few large 3D textures (pages). Chunks upload into free slots, so
 * residency changes allocate no textures and a volume samples many channels
 * through a few samplers. Pages are created when first needed.
 */
export class ChunkAtlas {
  public readonly slotShape: Readonly<SpatialShape>;
  public readonly slotBytes: number;
  private readonly sample_: DataTextureTypedArray;
  private readonly grid_: SpatialShape;
  private readonly capacity_: number;
  private readonly pages_: Texture3D[] = [];
  private readonly free_: number[][] = [];
  // Page holding each chunk position, so a position's channels share a page.
  private readonly positionPage_ = new Map<string, number>();

  constructor(
    sample: DataTextureTypedArray,
    slotShape: SpatialShape,
    capacity: number,
    maxTextureSize: number
  ) {
    this.sample_ = sample;
    this.slotShape = slotShape;
    this.capacity_ = capacity;
    this.slotBytes =
      slotShape.x * slotShape.y * slotShape.z * sample.BYTES_PER_ELEMENT;
    const perPage = Math.max(
      1,
      Math.min(capacity, Math.floor(MAX_PAGE_BYTES / this.slotBytes))
    );
    this.grid_ = pageGrid(slotShape, perPage, maxTextureSize);
  }

  public get pages(): readonly Texture3D[] {
    return this.pages_;
  }

  public get slotsPerPage(): number {
    return this.grid_.x * this.grid_.y * this.grid_.z;
  }

  public get usedSlots(): number {
    let free = 0;
    for (const slots of this.free_) free += slots.length;
    return this.pages_.length * this.slotsPerPage - free;
  }

  /**
   * Takes a free slot, preferring the page of other chunks at `position`.
   * Returns `undefined` when every slot is taken.
   */
  public allocate(position: string): AtlasSlot | undefined {
    const preferred = this.positionPage_.get(position);
    let page =
      preferred !== undefined && this.free_[preferred].length > 0
        ? preferred
        : this.free_.findIndex((slots) => slots.length > 0);
    if (page === -1) {
      if (this.pages_.length * this.slotsPerPage >= this.capacity_) {
        return undefined;
      }
      page = this.addPage();
    }
    const local = this.free_[page].pop()!;
    this.positionPage_.set(position, page);
    return {
      index: page * this.slotsPerPage + local,
      page,
      origin: this.origin(local),
    };
  }

  public release(slot: AtlasSlot): void {
    this.free_[slot.page].push(slot.index - slot.page * this.slotsPerPage);
  }

  /** Queues `regions`, relative to a chunk, for upload into `slot`. */
  public write(slot: AtlasSlot, regions: TextureRegion[]): Texture3D {
    const { origin } = slot;
    const texture = this.pages_[slot.page];
    texture.setRegions(
      regions.map((region) => ({
        ...region,
        to: {
          x: origin.x + region.to.x,
          y: origin.y + region.to.y,
          z: origin.z + region.to.z,
        },
      }))
    );
    return texture;
  }

  private origin(local: number): SpatialShape {
    const { x, y } = this.grid_;
    return {
      x: (local % x) * this.slotShape.x,
      y: (Math.floor(local / x) % y) * this.slotShape.y,
      z: Math.floor(local / (x * y)) * this.slotShape.z,
    };
  }

  private addPage(): number {
    const { x, y, z } = this.grid_;
    const texture = Texture3D.createEmpty(
      this.sample_,
      x * this.slotShape.x,
      y * this.slotShape.y,
      z * this.slotShape.z
    );
    texture.unpackAlignment = this.sample_.BYTES_PER_ELEMENT as 1 | 2 | 4 | 8;
    this.pages_.push(texture);
    const free: number[] = [];
    for (let i = this.slotsPerPage - 1; i >= 0; i--) free.push(i);
    this.free_.push(free);
    return this.pages_.length - 1;
  }
}

// The smallest grid of slots holding `slots` within the size limit, as
// close to a cube as possible.
function pageGrid(
  slotShape: SpatialShape,
  slots: number,
  maxTextureSize: number
): SpatialShape {
  const fit = (axis: "x" | "y" | "z") =>
    Math.max(1, Math.floor(maxTextureSize / slotShape[axis]));
  let best = { x: 1, y: 1, z: 1 };
  let bestCount = Infinity;
  let bestEdge = Infinity;
  for (let x = 1; x <= Math.min(fit("x"), slots); x++) {
    for (let y = 1; y <= Math.min(fit("y"), Math.ceil(slots / x)); y++) {
      const z = Math.min(fit("z"), Math.ceil(slots / (x * y)));
      const count = x * y * z;
      const edge = Math.max(x * slotShape.x, y * slotShape.y, z * slotShape.z);
      const better =
        count >= slots
          ? bestCount < slots ||
            count < bestCount ||
            (count === bestCount && edge < bestEdge)
          : bestCount < slots && count > bestCount;
      if (better) {
        best = { x, y, z };
        bestCount = count;
        bestEdge = edge;
      }
    }
  }
  return best;
}
