import { Chunk, SourceDimensionMap } from "./chunk";
import type { ChunkStoreView } from "./chunk_store_view";
import { Texture } from "../objects/textures/texture";

export type SpatialExtent = { x: number; y: number; z: number };

export type ViewKind = "slice" | "volume";
export type LayoutKey = "source" | "cube";

// Prototype knobs, settable from the benchmark page.
export const brickConfig = {
  // Edge of a cube brick in voxels.
  cube: 64,
  // A source chunk axis shorter than this makes a volume view use cubes.
  thinChunk: 16,
};

const owners = new WeakMap<Chunk, BrickLayout>();

export function layoutOf(brick: Chunk): BrickLayout | undefined {
  return owners.get(brick);
}

// One brick grid over a source: the brick shape at every LOD and the
// residency of the bricks in it. Views of the same kind share a layout.
export class BrickLayout {
  // One map per LOD, keyed by the brick's index within that LOD's grid.
  private readonly bricks_: Map<number, Chunk>[] = [];
  private readonly grids_: SpatialExtent[] = [];
  private readonly brickShapes_: SpatialExtent[];
  private readonly dimensions_: SourceDimensionMap;
  private readonly channelCount_: number;
  private readonly resident_ = new Set<Chunk>();
  public readonly key: LayoutKey;

  constructor(
    key: LayoutKey,
    dimensions: SourceDimensionMap,
    brickShapes: SpatialExtent[]
  ) {
    this.key = key;
    this.dimensions_ = dimensions;
    this.brickShapes_ = brickShapes;
    this.channelCount_ = dimensions.c?.lods[0].size ?? 1;

    for (let lod = 0; lod < dimensions.numLods; ++lod) {
      const shape = brickShapes[lod];
      const zLod = dimensions.z?.lods[lod];
      this.grids_.push({
        x: Math.ceil(dimensions.x.lods[lod].size / shape.x),
        y: Math.ceil(dimensions.y.lods[lod].size / shape.y),
        z: zLod ? Math.ceil(zLod.size / shape.z) : 1,
      });
      this.bricks_.push(new Map());
    }
  }

  // Bricks are exactly the source chunks.
  public static fromSourceChunks(dimensions: SourceDimensionMap): BrickLayout {
    const shapes: SpatialExtent[] = [];
    for (let lod = 0; lod < dimensions.numLods; ++lod) {
      shapes.push({
        x: dimensions.x.lods[lod].chunkSize,
        y: dimensions.y.lods[lod].chunkSize,
        z: dimensions.z?.lods[lod].chunkSize ?? 1,
      });
    }
    return new BrickLayout("source", dimensions, shapes);
  }

  // Roughly cubic bricks, independent of the source chunks.
  public static cubes(dimensions: SourceDimensionMap): BrickLayout {
    const edge = brickConfig.cube;
    const shapes: SpatialExtent[] = [];
    for (let lod = 0; lod < dimensions.numLods; ++lod) {
      shapes.push({
        x: Math.min(edge, dimensions.x.lods[lod].size),
        y: Math.min(edge, dimensions.y.lods[lod].size),
        z: Math.min(edge, dimensions.z?.lods[lod].size ?? 1),
      });
    }
    return new BrickLayout("cube", dimensions, shapes);
  }

  public get isSourceChunks(): boolean {
    return this.key === "source";
  }

  public brickShape(lod: number): Readonly<SpatialExtent> {
    return this.brickShapes_[lod];
  }

  public gridShape(lod: number): Readonly<SpatialExtent> {
    return this.grids_[lod];
  }

  public get brickCount(): number {
    return this.bricks_.reduce((count, bricks) => count + bricks.size, 0);
  }

  public get residentBricks(): ReadonlySet<Chunk> {
    return this.resident_;
  }

  public getBrick(
    lod: number,
    t: number,
    c: number,
    z: number,
    y: number,
    x: number
  ): Chunk {
    const grid = this.grids_[lod];
    const key =
      (((t * this.channelCount_ + c) * grid.z + z) * grid.y + y) * grid.x + x;
    const bricks = this.bricks_[lod];
    let brick = bricks.get(key);
    if (brick === undefined) {
      brick = this.createBrick(lod, t, c, z, y, x);
      bricks.set(key, brick);
      owners.set(brick, this);
    }
    return brick;
  }

  public setBrickTexture(brick: Chunk, texture: Texture): void {
    brick.texture = texture;
    this.resident_.add(brick);
  }

  public clearBrickTexture(brick: Chunk): Texture | undefined {
    const texture = brick.texture;
    brick.texture = undefined;
    this.resident_.delete(brick);
    return texture;
  }

  public forgetUnusedBricks(
    views: ReadonlyArray<ChunkStoreView>,
    onForget: (brick: Chunk) => void
  ): void {
    for (const bricks of this.bricks_) {
      for (const [key, brick] of bricks) {
        if (brick.texture !== undefined || brick.priority !== null) continue;
        if (brick.state === "queued" || brick.state === "loading") continue;
        if (views.some((view) => view.chunkViewStates.has(brick))) continue;
        bricks.delete(key);
        onForget(brick);
      }
    }
  }

  // Combines the per-view states of every brick any view touched.
  public aggregateViewStates(views: ReadonlyArray<ChunkStoreView>): Set<Chunk> {
    const affected = new Set<Chunk>();
    for (const view of views) {
      for (const brick of view.chunkViewStates.keys()) affected.add(brick);
    }
    for (const brick of affected) aggregateBrickViewStates(brick, views);
    return affected;
  }

  private createBrick(
    lod: number,
    t: number,
    c: number,
    z: number,
    y: number,
    x: number
  ): Chunk {
    const shape = this.brickShapes_[lod];
    const xLod = this.dimensions_.x.lods[lod];
    const yLod = this.dimensions_.y.lods[lod];
    const zLod = this.dimensions_.z?.lods[lod];
    return {
      state: "unloaded",
      lod,
      visible: false,
      prefetch: false,
      priority: null,
      orderKey: null,
      shape: {
        x: Math.min(shape.x, xLod.size - x * shape.x),
        y: Math.min(shape.y, yLod.size - y * shape.y),
        z: Math.min(shape.z, (zLod?.size ?? 1) - z * shape.z),
        c: 1,
      },
      rowAlignmentBytes: 1,
      chunkIndex: { x, y, z, c, t },
      scale: {
        x: xLod.scale,
        y: yLod.scale,
        z: zLod?.scale ?? 1,
      },
      offset: {
        x: xLod.translation + x * shape.x * xLod.scale,
        y: yLod.translation + y * shape.y * yLod.scale,
        z: zLod !== undefined ? zLod.translation + z * shape.z * zLod.scale : 0,
      },
    };
  }
}

function aggregateBrickViewStates(
  brick: Chunk,
  views: ReadonlyArray<ChunkStoreView>
): void {
  let anyVisible = false;
  let anyPrefetch = false;
  let minPriority: number | null = null;
  let orderKeyForMinPriority: number | null = null;

  for (const view of views) {
    const viewState = view.chunkViewStates.get(brick);
    if (!viewState) continue;

    if (viewState.visible) anyVisible = true;
    if (viewState.prefetch) anyPrefetch = true;

    if (viewState.priority !== null) {
      if (minPriority === null || viewState.priority < minPriority) {
        minPriority = viewState.priority;
        orderKeyForMinPriority = viewState.orderKey;
      }
    }

    if (
      !viewState.visible &&
      !viewState.prefetch &&
      viewState.priority === null
    ) {
      view.maybeForgetChunk(brick);
    }
  }

  brick.visible = anyVisible;
  brick.prefetch = anyPrefetch;
  brick.priority = minPriority;
  brick.orderKey = orderKeyForMinPriority;

  if (brick.priority !== null && brick.state === "unloaded") {
    brick.state = "queued";
    return;
  }
  if (brick.priority === null && brick.state === "queued") {
    brick.state = "unloaded";
  }
}
