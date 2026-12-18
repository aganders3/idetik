import { expect, test } from "vitest";
import { ChunkAtlas } from "@/data/chunk_atlas";
import { textureStorageBytes } from "@/objects/textures/texture";

const sample = new Uint16Array(0);

test("pages stay under the size limits and slots are reused", () => {
  // 16 MiB slots, so a 512 MiB page holds 32 of them.
  const atlas = new ChunkAtlas(sample, { x: 256, y: 256, z: 128 }, 90, 2048);
  const slots = [];
  for (let slot; (slot = atlas.allocate(`${slots.length}`)); ) slots.push(slot);
  // Pages are whole, so 90 slots round up to 3 pages of 32.
  expect(slots.length).toBe(96);
  expect(atlas.pages.length).toBe(3);
  for (const page of atlas.pages) {
    expect(textureStorageBytes(page)).toBeLessThanOrEqual(512 * 1024 * 1024);
    expect(Math.max(page.width, page.height, page.depth)).toBeLessThanOrEqual(
      2048
    );
  }

  atlas.release(slots[40]);
  expect(atlas.usedSlots).toBe(95);
  expect(atlas.allocate("again")).toEqual(slots[40]);
});

test("channels at one position share a page", () => {
  const atlas = new ChunkAtlas(sample, { x: 256, y: 256, z: 128 }, 64, 2048);
  for (let i = 0; i < 31; i++) atlas.allocate(`filler ${i}`);
  const first = atlas.allocate("0:0:0:0")!;
  atlas.allocate("elsewhere");
  // Page 0 is full now, so the next channel goes to page 1 ...
  expect(atlas.allocate("0:0:0:0")!.page).toBe(1);
  // ... but once page 0 has room, the position's page is preferred.
  atlas.release(first);
  const third = atlas.allocate("0:1:0:0")!;
  expect(third.page).toBe(0);
});
