import { ChunkDataConstructor, ChunkData, SourceChunk } from "../chunk";

// Zarr stores edge chunks at the full chunk shape. This clips a decoded chunk
// to the part inside the array, copying only for edge chunks.
export function clipToArray(
  data: ChunkData,
  shape: number[],
  stride: number[],
  index: number[],
  arrayShape: number[]
): SourceChunk {
  let expected = 1;
  for (let i = shape.length - 1; i >= 0; i--) {
    if (stride[i] !== expected) {
      throw new Error(
        `Chunk data is not tightly packed, stride=${JSON.stringify(stride)}, shape=${JSON.stringify(shape)}`
      );
    }
    expected *= shape[i];
  }

  const clipped = shape.map((n, i) =>
    Math.min(n, arrayShape[i] - index[i] * n)
  );
  if (clipped.every((n, i) => n === shape[i])) return { data, shape };

  const size = clipped.reduce((a, b) => a * b, 1);
  const out = new (data.constructor as ChunkDataConstructor)(size);
  const last = shape.length - 1;
  const rowLength = clipped[last];
  const rows = size / rowLength;
  const position = new Array<number>(last).fill(0);
  for (let row = 0; row < rows; row++) {
    let start = 0;
    for (let i = 0; i < last; i++) start += position[i] * stride[i];
    out.set(data.subarray(start, start + rowLength), row * rowLength);
    for (let i = last - 1; i >= 0; i--) {
      if (++position[i] < clipped[i]) break;
      position[i] = 0;
    }
  }
  return { data: out, shape: clipped };
}
