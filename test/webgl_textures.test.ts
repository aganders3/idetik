import { expect, test } from "vitest";
import { WebGLTextures } from "@/renderers/webgl_textures";
import { Texture3D } from "@/objects/textures/texture_3d";
import { makeChunk } from "./helpers";

test("assembles a 3D texture from boxes of larger arrays", () => {
  const gl = document.createElement("canvas").getContext("webgl2")!;
  const textures = new WebGLTextures(gl);

  // Two 4 x 3 x 2 arrays (x fastest) with value = 100 * array + index.
  const array = (n: number) =>
    Uint16Array.from({ length: 24 }, (_, i) => 100 * n + i);
  const dataShape = { x: 4, y: 3, z: 2 };
  const chunk = makeChunk({
    shape: { x: 2, y: 2, z: 2 },
    rowAlignmentBytes: 2,
    regions: [
      // x 1..2, y 1..2 of z 1 of array 0, to z 0.
      {
        data: array(0),
        dataShape,
        from: { x: 1, y: 1, z: 1 },
        to: { x: 0, y: 0, z: 0 },
        size: { x: 2, y: 2, z: 1 },
      },
      // x 2..3, y 0..1 of z 0 of array 1, to z 1.
      {
        data: array(1),
        dataShape,
        from: { x: 2, y: 0, z: 0 },
        to: { x: 0, y: 0, z: 1 },
        size: { x: 2, y: 2, z: 1 },
      },
    ],
  });
  const texture = Texture3D.createWithChunk(chunk);
  textures.uploadTexture(texture);

  const read = (x: number, y: number, z: number) =>
    textures.readTexel(texture, x, y, z);
  expect([read(0, 0, 0), read(1, 1, 0)]).toEqual([17, 22]);
  expect([read(0, 0, 1), read(1, 1, 1)]).toEqual([102, 107]);
  expect(gl.getParameter(gl.UNPACK_ROW_LENGTH)).toBe(0);
});
